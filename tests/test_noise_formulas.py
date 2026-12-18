"""Замкнутые формулы шумовых вкладов (`noise_contributions`) против симулятора."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import signal

from mwp_converter import analytic
from mwp_converter.analytic import field_lines, noise_approx, noise_contributions
from mwp_converter.budget import noise_budget
from mwp_converter.dataset.record import build_config
from mwp_converter.dataset.spec import load_spec, scenarios
from mwp_converter.model import run_channel
from mwp_converter.params import Impairments, load_config, quick, resolve_sps
from mwp_converter.response import Response
from mwp_converter.spectra import coherent_length, line_amplitudes

NONE_SOURCES = ["drivers (OIP3, HD2)", "bias drift (1 draw)"]
# Допуски, дБ (формула - симулятор), по измерениям (12 зёрен на realistic; прямой замер) с запасом 2-3x.
# realistic, бюджет: вход -0,38 (систематика: входной C/N с каскадом по Фриису, причина не искалась);
# RIN -0,69 (WDM: оптический шум ослабляется WDM сильнее, чем сигнал, формула это не учитывает);
# ФД +0,05 / усилитель +0,17 (статистика, разброс ±0,6 по зёрнам); ASE +0,02 (допуск 1,0 дБ — ×3 от максимума по
# 12 зёрнам, 0,36 дБ: тест статистический, одна реализация);
# ФШ synth -0,54 (WDM approx и остаток формулы +0,36 дБ при идеальных компонентах).
TOL_BUDGET = {"input C/N + NF": 1.0, "RIN + linewidth": 1.5, "PD shot + thermal": 1.5,
              "amplifier after PD": 1.5, "EDFA ASE": 1.0, "LO phase noise (synth)": 1.5}
# прямой замер (CW, несоизмеримые несущие), разность PSD «источник включён минус база» в слоте f_out +- Rs/2;
# измерено на realistic / router_realistic: ФШ -0,27 / +0,22, RIN -0,74 / -0,64, ФД +0,30 / +0,30,
# усилитель +0,28 / +0,26, ASE -0,17 / -0,58 (ФД, усилитель и RIN — сигнал без АЧХ WDM, RIN ещё и шум)
TOL_DIRECT = {"LO phase noise (synth)": 0.7, "RIN + linewidth": 2.0, "PD shot + thermal": 0.9,
              "amplifier after PD": 0.8, "EDFA ASE": 1.5}
# прямой замер при bias2_err = 0,3 (router_realistic, wdm=True): RIN +0,30, ФД +0,23, усилитель +0,04, ASE -0,45;
# допуски ×2-3 (усилитель 0,3 дБ — нижний предел допуска при замере около нуля; тест детерминирован: зерно из
# router_realistic.toml (seed = 1)). При wdm=False RIN и ASE расходятся
# до -2,01 и -1,44 дБ (неучтённая АЧХ WDM), поэтому тест идёт с wdm=True
TOL_DIRECT_BIAS2 = {"RIN + linewidth": 0.9, "PD shot + thermal": 0.7, "amplifier after PD": 0.3, "EDFA ASE": 1.2}
TOL_PHASE = 2e-10                   # рад, фазы линий поля (измерено до 7·10⁻¹¹, ×3)
N_REC = 2 ** 20                     # длина записи, отсчётов
NPERSEG = 2 ** 17                   # разрешение Welch ~ f_cut фазового шума


def test_noise_contributions_realistic():
    """Против `noise_budget` (realistic, quick): дельта 1/SNR источника относительно пола искажений."""
    cfg = quick(load_config("configs/realistic.toml"))
    formula = noise_contributions(cfg, 0)
    rows = {r["name"]: r for r in noise_budget(cfg, 0, 20.0)}
    for n, tol in TOL_BUDGET.items():
        assert formula[n] == pytest.approx(-10 * np.log10(rows[n]["delta_inv"]), abs=tol), n
    for n in NONE_SOURCES:
        assert formula[n] is None
    for n in ("LO phase noise (DVB-S2, ref.)",):
        assert np.isfinite(formula[n])


def direct_snr(cfg, sources):
    """SNR по прямому замеру шума в слоте: A^2/2 / N, N — PSD разности фототоков «источник - база» в f_out +- Rs/2.

    CW-вход. Несущие router (равный шаг) заменены несоизмеримыми, иначе IM3 ложатся на несущие когерентно.
    Фазовый шум: вырез отстроек < Rs/n_sym и вес 1 - sinc^2(d block/Rs), как в формуле.
    """
    plan, sim, ci, comps = cfg.plan, cfg.sim, cfg.imp, cfg.comps
    sps = resolve_sps(plan, sim)
    fs, rs = sps * sim.Rs * 1e9, sim.Rs * 1e9
    f_out = plan.line_info(0)[0]
    base = Impairments(er_dB=ci.er_dB, bias_err=ci.bias_err, bias2_err=ci.bias2_err, rx_power_dBm=ci.rx_power_dBm, loss_dB=ci.loss_dB,
                       nf_lna_dB=ci.nf_lna_dB, g_lna_dB=ci.g_lna_dB, nf_driver_dB=ci.nf_driver_dB,
                       input_bw_factor=ci.input_bw_factor, edfa=ci.edfa, edfa_G_dB=ci.edfa_G_dB,
                       edfa_NF_dB=ci.edfa_NF_dB, edfa_lambda_nm=ci.edfa_lambda_nm, edfa_ase=False)
    I0 = run_channel(0, plan, sim, base, comps, n=N_REC).I
    nA = coherent_length(fs, [f_out, 0.0], 2 ** 16)
    A = float(line_amplitudes(run_channel(0, plan, sim, base, comps, n=nA).I, fs, [f_out])[0])
    out = {}
    for nm, kw in sources.items():
        d = run_channel(0, plan, sim, replace(base, **kw), comps, n=N_REC).I - I0
        f, p = signal.welch(d, fs=fs, nperseg=NPERSEG, window="boxcar")
        dd = f - f_out * 1e9
        m = np.abs(dd) <= rs / 2
        w = np.ones_like(f)
        if nm.startswith("LO"):
            m &= np.abs(dd) >= rs / sim.n_sym
            w = 1 - np.sinc(dd * sim.rx_block / rs) ** 2
        out[nm] = float(10 * np.log10(A ** 2 / 2 / (np.sum(p[m] * w[m]) * (f[1] - f[0]))))
    return out


def test_noise_contributions_direct_router_realistic():
    """Против прямого замера шума в слоте (router_realistic, K = 4, quick): без приёмника и без пола искажений."""
    cfg = quick(load_config("configs/router_realistic.toml"))
    fc4 = (29.62, 29.87, 30.16, 30.53)
    plan = replace(cfg.plan, carriers=tuple(replace(c, f_GHz=f) for c, f in zip(cfg.plan.carriers, fc4)))
    cfg = replace(cfg, plan=plan)
    ci = cfg.imp
    srcs = {"LO phase noise (synth)": dict(lo_pn=True, lo_profile="synth_typical"),
            "RIN + linewidth": dict(rin_dBHz=ci.rin_dBHz, linewidth_Hz=ci.linewidth_Hz),
            "PD shot + thermal": dict(pd_noise=True), "amplifier after PD": dict(amp_nf_dB=ci.amp_nf_dB),
            "EDFA ASE": dict(edfa=True, edfa_ase=True)}
    formula = noise_contributions(cfg, 0)
    got = direct_snr(cfg, srcs)
    for n, tol in TOL_DIRECT.items():
        assert formula[n] == pytest.approx(got[n], abs=tol), n


def test_noise_contributions_bias2_direct():
    """Против прямого замера шума в слоте при уходе МЦМ2 (bias2_err = 0,3; router_realistic, K = 4, quick)."""
    cfg = quick(load_config("configs/router_realistic.toml"))
    fc4 = (29.62, 29.87, 30.16, 30.53)
    plan = replace(cfg.plan, carriers=tuple(replace(c, f_GHz=f) for c, f in zip(cfg.plan.carriers, fc4)))
    cfg = replace(cfg, plan=plan, imp=replace(cfg.imp, bias2_err=0.3))
    ci = cfg.imp
    srcs = {"RIN + linewidth": dict(rin_dBHz=ci.rin_dBHz, linewidth_Hz=ci.linewidth_Hz),
            "PD shot + thermal": dict(pd_noise=True), "amplifier after PD": dict(amp_nf_dB=ci.amp_nf_dB),
            "EDFA ASE": dict(edfa=True, edfa_ase=True)}
    formula = noise_contributions(cfg, 0, wdm=True)
    got = direct_snr(cfg, srcs)
    for n, tol in TOL_DIRECT_BIAS2.items():
        assert formula[n] == pytest.approx(got[n], abs=tol), n


# ---------- WDM в формулах RIN и ASE, входной C/N: формула против эталона `delta_inv_wave` ----------
PILOT = {sc["scenario_id"]: sc for sc in scenarios(load_spec("configs/dataset_pilot.toml"))}


def formula_minus_ref(sid, i, names, kws=({},)):
    """Формула минус эталон `delta_inv_wave`, дБ, для ветки i сценария пилота: список dict (имя -> расхождение) по kws.

    kws — наборы параметров `noise_contributions`; эталон считается один раз. cfg — как в `record.py`: bias2_err = 0,
    для фазового шума вычитается `lo_offset_dB` сценария.
    """
    cfg = build_config(PILOT[sid])
    cfg = replace(cfg, imp=replace(cfg.imp, bias2_err=0.0))
    rows = {r["name"]: r for r in noise_budget(cfg, i, sources=names)}
    out = []
    for kw in kws:
        nc = noise_contributions(cfg, i, **kw)
        nc["LO phase noise (synth)"] -= PILOT[sid]["params"]["lo_offset_dB"]
        out.append({n: nc[n] + 10 * np.log10(rows[n]["delta_inv_wave"]) for n in names})
    return out


def test_field_lines_vs_cw_spectrum():
    """Линии оптического поля `field_lines` против БПФ поля `g` CW-прогона (`P0013-d3-r1`, K = 2, шумы выключены).

    Сценарий пилота: β_m = 0,60, ER 29,4 дБ — из спецификации, смещения МЦМ₁ (до 0,75 %) и МЦМ₂ (−0,3 %) с уходом, ветки 0 и 2 (на них несущие
    укладываются в бины, длина 960000). Сверка амплитуд и фаз сильных линий (не меньше 1 % наибольшей, 33 линии) — фаза
    после вычета общей (по весам |v|²). Измерено: отн. расхождение амплитуд не более 3,3·10⁻¹³ (WDM идеален и из
    сценария), расхождение фаз не более 7·10⁻¹¹ рад (допуск 2·10⁻¹⁰).
    """
    c0 = build_config(PILOT["P0013-d3-r1"])
    imp = Impairments(er_dB=c0.imp.er_dB, loss_dB=c0.imp.loss_dB, bias_err=c0.imp.bias_err, bias2_err=c0.imp.bias2_err)
    cfg, plan = replace(c0, imp=imp), c0.plan
    p0 = 1e-3 * 10 ** (cfg.sim.P_dBm / 10)
    gain = np.prod([10 ** (-d / 20) for d in imp.loss_dB])
    for wdm_ideal, tol in ((True, 1e-6), (False, 1e-3)):
        c = replace(cfg, comps=replace(cfg.comps, wdm=Response())) if wdm_ideal else cfg
        for i in (0, 2):
            fl = field_lines(c, i)
            pred = {}
            for nu, S in zip(fl["nu"], fl["S"]):
                key = round(nu / 1e9, 6)
                pred[key] = pred.get(key, 0) + S * np.sqrt(p0) * gain / 2
            fs = resolve_sps(plan, c.sim) * c.sim.Rs * 1e9
            n = coherent_length(fs, list(pred), 2 ** 16)
            assert n is not None, i
            E = np.fft.fft(run_channel(i, plan, c.sim, imp, c.comps, n=n).fields["g"]) / n
            top = max(abs(v) for v in pred.values())
            strong = [(f, v) for f, v in pred.items() if abs(v) >= 1e-2 * top]
            assert len(strong) > 10
            for f, v in strong:
                assert abs(E[int(round(f * 1e9 * n / fs)) % n]) == pytest.approx(abs(v), rel=tol), (wdm_ideal, i, f)
            v = np.array([v for _, v in strong])
            e = np.array([E[int(round(f * 1e9 * n / fs)) % n] for f, _ in strong])
            ratio = e / v
            dph = np.angle(ratio * np.exp(-1j * np.angle(np.sum(ratio * np.abs(v) ** 2))))   # фаза после вычета общей
            assert np.abs(dph).max() <= TOL_PHASE, (wdm_ideal, i, np.abs(dph).max())


@pytest.mark.parametrize("sid,i", [("P0001-d0-r2", 0), ("P0015-d0-r2", 9), ("P0007-d2-r1", 1), ("P0013-d4-r0", 0)])
def test_wdm_true_ideal_equals_plain(sid, i):
    """`wdm=True` при идеальном WDM даёт прежние числа (усечение линий поля). Измерено: до 0,010 дБ (RIN, β_m = 1,1), прочие 0."""
    cfg = build_config(PILOT[sid])
    cfg = replace(cfg, imp=replace(cfg.imp, bias2_err=0.0), comps=replace(cfg.comps, wdm=Response()))
    a, b = noise_contributions(cfg, i, wdm=True), noise_contributions(cfg, i)
    for n in ("RIN + linewidth", "EDFA ASE", "PD shot + thermal", "amplifier after PD", "LO phase noise (synth)"):
        assert a[n] == pytest.approx(b[n], abs=0.02), n
    c = noise_contributions(cfg, i, wdm=False, input_bw=False)
    assert all(c[n] == b[n] for n in b)                      # параметры по умолчанию — прежние числа побитно


# Измерено 10.12.2026 (формула минус `delta_inv_wave`, дБ; одна реализация, разброс эталона ~0,14 дБ при n_sym = 1024):
#   F3 `P0001-d0-r2`/0: RIN −2,23 -> +0,24; ASE −1,16 -> +0,13; F4 `P0015-d0-r2`/9: RIN −2,87 -> +0,04; ASE −1,71 -> +0,07;
#   F1 `P0007-d2-r1`/1: RIN −0,57 -> −0,16; ASE −0,24 -> −0,25 (WDM почти идеален, поправка мала).
# Допуск 0,5 дБ (порог принятия; ×2 от наибольшего остатка 0,24).
TOL_WDM = 0.5


@pytest.mark.parametrize("sid,i", [("P0001-d0-r2", 0), ("P0015-d0-r2", 9), ("P0007-d2-r1", 1)])
def test_rin_ase_wdm_vs_wave_reference(sid, i):
    """RIN и ASE с WDM из сценария: `wdm=True` лежит в пределах допуска от эталона и не хуже `wdm=False`."""
    names = ("RIN + linewidth", "EDFA ASE")
    before, after = formula_minus_ref(sid, i, names, ({}, dict(wdm=True)))
    for n in names:
        assert abs(after[n]) <= TOL_WDM, (n, after[n])
        assert abs(after[n]) <= abs(before[n]) + 0.1, (n, before[n], after[n])


# Входной C/N, формула минус эталон, `P0003-d2-r1` (K = 4, равные уровни), ветки 0 / 1 / 3: без поправки +1,96 / −0,38 / +1,65,
# с `input_bw=True` +0,11 / −0,38 / −0,20 (причина — входной BPF режет край спектра крайней несущей: ошибка ISI D ≈ 2·10⁻³
# против шума 3,7·10⁻³). Допуск 0,8 дБ (порог принятия 0,5).
@pytest.mark.parametrize("i", [0, 1, 3])
def test_input_cn_bw_vs_wave_reference(i):
    n = "input C/N + NF"
    plain, corrected = formula_minus_ref("P0003-d2-r1", i, (n,), ({}, dict(input_bw=True)))
    assert abs(corrected[n]) <= 0.8
    if i != 1:
        assert abs(plain[n]) > 1.0                                         # без поправки — выброс


def test_noise_approx_rules(monkeypatch):
    """Флаги `noise_approx` на контрольных ветках: F3, F4 — без WDM-поправки помечены RIN и ASE, с ней нет; F1 — нет.
    ФШ гетеродина (synth) помечен всегда (последним), пока `LO_PN_APPROX`."""
    def cfg(sid, ideal=False):
        c = build_config(PILOT[sid])
        return replace(c, comps=replace(c.comps, wdm=Response())) if ideal else c

    lo = "LO phase noise (synth)"
    rin_ase = ("RIN + linewidth", "EDFA ASE", lo)
    for sid, i in (("P0001-d0-r2", 0), ("P0015-d0-r2", 9)):
        assert noise_approx(cfg(sid), i) == rin_ase
        assert noise_approx(cfg(sid), i, wdm=True) == (lo,)
        assert noise_approx(cfg(sid, ideal=True), i) == (lo,)                  # WDM идеален — не помечаются
    assert noise_approx(cfg("P0007-d2-r1"), 1) == (lo,)                     # ослабление WDM около 0,2 дБ
    # входной C/N: β_m = 1,1 — компрессия; крайняя несущая при K = 4 — пока не включена поправка BPF
    assert noise_approx(cfg("P0013-d4-r0"), 0, wdm=True, input_bw=True) == ("input C/N + NF", lo)
    assert noise_approx(cfg("P0003-d2-r1"), 0, wdm=True) == ("input C/N + NF", lo)
    assert noise_approx(cfg("P0003-d2-r1"), 0, wdm=True, input_bw=True) == (lo,)
    assert noise_approx(cfg("P0003-d2-r1"), 1, wdm=True) == (lo,)               # средняя несущая — нет
    monkeypatch.setattr(analytic, "LO_PN_APPROX", False)
    assert noise_approx(cfg("P0007-d2-r1"), 1) == ()                        # флаг ФШ выключен
