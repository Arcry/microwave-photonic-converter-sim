"""Замкнутые формулы шумовых вкладов (`noise_contributions`) против симулятора."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import signal

from mwp_converter.analytic import noise_contributions
from mwp_converter.budget import noise_budget
from mwp_converter.model import run_channel
from mwp_converter.params import Impairments, load_config, quick, resolve_sps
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
    base = Impairments(er_dB=ci.er_dB, bias_err=ci.bias_err, rx_power_dBm=ci.rx_power_dBm, loss_dB=ci.loss_dB,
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
