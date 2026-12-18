"""Запись сценария: прогон модели, сигналы и метки по веткам, оценка стоимости."""
import functools
import json
import math
import platform
import re
import subprocess
import time
import warnings
from dataclasses import replace

import numpy as np
import scipy
from scipy import signal

from .. import __version__
from ..analytic import ci_envelope, lines_multitone, noise_approx, noise_contributions
from ..bpf import apply_bpf
from ..budget import noise_budget
from ..interference import ci_runs, static_imp
from ..model import run_all
from ..noise import LO_PRESETS
from ..params import Components, Config, Impairments, SimParams, resolve_sps
from ..response import Bpf, Response
from ..signals import carrier_weights, make_multicarrier_baseband, measure, receive_line
from .spec import SOURCES, build_plan

SPS_ALIGN = 64                 # SpS модели кратно 64: прореживание до частоты записи целочисленное
REC_SPS_MIN, REC_SPS_MAX = 16, 64   # пределы частоты записи, отсчётов на символ
N_WIDE = 4096                  # бинов psd_wide после прореживания по максимуму
N_BAND = 1024                  # бинов psd_band
WIDE_NPERSEG_MAX = 2 ** 16     # сегмент Welch для psd_wide (не больше)
TRIM = 32                      # символов, отбрасываемых приёмником с каждого края
NC_NAMES = ("input C/N + NF", "RIN + linewidth", "PD shot + thermal", "amplifier after PD", "EDFA ASE",
            "LO phase noise (synth)")        # источники с формулой в `noise_contributions`
NB_SOURCES = NC_NAMES + ("drivers (OIP3, HD2)",)   # источники, считаемые разностными прогонами (drivers — без формулы)
NB_NAMES = ("distortion floor", "input C/N + NF", "LO phase noise (synth)", "RIN + linewidth", "PD shot + thermal",
            "amplifier after PD", "EDFA ASE", "drivers (OIP3, HD2)", "all sources")
LINE_NAMES = ("DC", "fi", "2fi", "fc", "out", "fi+fc", "fi-fc", "2fi+fc", "2fi-fc")
NAN = float("nan")
BIAS2_NC_MAX = 0.01   # |bias2_err| не больше этого (доля Vpi): нужные для шума формулы считаются при bias2_err = 0 (ошибка cos 2d2 < 0,02 дБ)
CI_P0_FACTOR = 2.0    # помеха P2 (или ACI-прогон P3) меньше этого числа P0 — неотличима от пола слота (линий гетеродина)
CI_IMD_FLOOR = 0.1    # C/IMD при aci_floor определена, если вклад пола P0·(β_m/β₃)² в ACI не больше этой доли I
CI_ACI_SPLIT = 0.5    # ACI больше этой доли I — разбиение на ACI и IMD неустойчиво
CI_BETA3_MIN = 0.05   # β₃ = max(β_m/10, CI_BETA3_MIN), как в `interference.ci_runs` (держать согласованным)
LO_SYNTH = "LO phase noise (synth)"   # метка с профилем synth_typical со сдвигом lo_offset_dB (справочная строка DVB-S2 без сдвига)


def slug(name):
    """Имя столбца из названия источника: нижний регистр, всё, кроме букв и цифр, — в «_»."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def line_col(name):
    """Имя столбца амплитуды линии (`+` и `-` в именах линий заменены словами)."""
    return "line_" + slug(name.replace("+", "_plus_").replace("-", "_minus_"))


def align_sps(plan, sim):
    """Копия `sim` с SpS модели, округлённым вверх до кратного SPS_ALIGN (прореживание до частоты записи целое)."""
    return replace(sim, SpS=-(-resolve_sps(plan, sim) // SPS_ALIGN) * SPS_ALIGN)


def build_config(sc):
    """Config по сценарию (параметры сценария -> SimParams, Impairments, Components)."""
    plan_d, P = sc["plan"], sc["params"]
    plan = build_plan(plan_d)
    sim = SimParams(Rs=plan_d["Rs"], alpha=plan_d["alpha"], n_sym=sc["n_sym"], M=4, beta1=P["beta1"],
                    beta_m=P["beta_m"], Vpi=P["Vpi"], P_dBm=P["P_dBm"], R=P["R"], RL=P["RL"], Tc=P["Tc"],
                    seed=P["seed"], SpS="auto", pulse="rrc", equalizer="lms", eq_taps=int(P["eq_taps"]),
                    rx_block=sc["rx_block"] or None)
    sim = align_sps(plan, sim)
    imp = Impairments(rin_dBHz=P["rin_dBHz"], linewidth_Hz=P["linewidth_Hz"], er_dB=P["er_dB"], pd_noise=True,
                      bias_err=tuple(P["bias1"]), bias2_err=P["bias2"], laser_dP_dB=tuple(P["dP"]),
                      loss_dB=tuple(P["loss_dB"]), input_cn_dB=P["input_cn_dB"], nf_lna_dB=P["nf_lna_dB"],
                      g_lna_dB=P["g_lna_dB"], nf_driver_dB=P["nf_driver_dB"], input_bw_factor=P["input_bw_factor"],
                      amp_nf_dB=P["amp_nf_dB"], edfa=True, edfa_G_dB=P["edfa_G_dB"], edfa_NF_dB=P["edfa_NF_dB"],
                      edfa_lambda_nm=P["edfa_lambda_nm"], lo_pn=True, lo_profile="table",
                      lo_table=tuple((f, L + P["lo_offset_dB"]) for f, L in LO_PRESETS["synth_typical"]),
                      drivers=True, oip3_dBm=P["oip3_dBm"], hd2_lo_dBc=P["hd2_lo_dBc"], hd2_sig_dBc=P["hd2_sig_dBc"])
    center = tuple("auto" if off == 0 else plan.line_info(i)[0] + off for i, off in enumerate(P["bpf_detune_GHz"]))
    comps = Components(mzm1_rf=Response(P["mzm_kind"], P["mzm_f3dB_GHz"]), mzm2_rf=Response(P["mzm_kind"], P["mzm_f3dB_GHz"]),
                       pd=Response(P["pd_kind"], P["pd_f3dB_GHz"], int(P["pd_order"])),
                       wdm=Response(P["wdm_kind"], P["wdm_f3dB_GHz"], int(P["wdm_order"])),
                       wdm_isolation_dB=P["wdm_isolation_dB"],
                       bpf=Bpf(kind=P["bpf_kind"], order=int(P["bpf_order"]), bw_factor=P["bpf_bw_factor"],
                               ripple_dB=P["bpf_ripple_dB"], stop_dB=P["bpf_stop_dB"], center=center))
    imp.check(plan.N)
    return Config(name=sc["scenario_id"], plan=plan, sim=sim, imp=imp, comps=comps, sweeps={}, scenarios={})


def rec_sps(plan, sim):
    """Частота записи, отсчётов на символ: наименьшая степень двойки не меньше 3·(ширина входной полосы)/R_s, в 16…64."""
    lo, hi = plan.band_GHz((1 + sim.alpha_eff) * sim.Rs)
    p = REC_SPS_MIN
    while p < 3 * (hi - lo) / sim.Rs and p < REC_SPS_MAX:
        p *= 2
    return p


def _psd_wide(I, fs):
    """Welch-спектр фототока 0…fs/2, прореженный по максимуму до N_WIDE бинов, дБ (А²/Гц). Возвращает (дБ, nperseg, пул)."""
    nper = min(WIDE_NPERSEG_MAX, 2 ** int(np.floor(np.log2(len(I)))))
    _, p = signal.welch(I, fs=fs, nperseg=nper)
    pool = (nper // 2) // N_WIDE
    p = p[:pool * N_WIDE].reshape(N_WIDE, pool).max(1)
    return (10 * np.log10(p + 1e-40)).astype(np.float32), nper, pool


def _psd_band(y, fs_rec):
    """Welch-спектр записи y (комплексной, на нуле), N_BAND бинов от -fs/2, дБ."""
    _, p = signal.welch(y, fs=fs_rec, nperseg=N_BAND, return_onesided=False)
    return (10 * np.log10(np.fft.fftshift(p) + 1e-40)).astype(np.float32)


def rec_x(plan, sim, x):
    """Композитная входная огибающая на частоте записи: прореживание в SpS/sps_rec раз, complex64 (sim.SpS кратно SPS_ALIGN)."""
    return signal.resample_poly(x, 1, int(sim.SpS) // rec_sps(plan, sim)).astype(np.complex64)


def rec_y(plan, sim, i, I):
    """Фототок ветки i на частоте записи (sim.SpS кратно SPS_ALIGN): перенос на нуль с перенесённой середины входной
    полосы, ФНЧ и прореживание, complex64. Возвращает (y, f_cen): f_cen — перенесённая середина полосы, ГГц."""
    fs = int(sim.SpS) * sim.Rs * 1e9
    f_cen = plan._transfer(i, plan.f_mid())
    t = np.arange(len(I)) / fs
    y = signal.resample_poly(I * np.exp(-2j * np.pi * f_cen * 1e9 * t), 1, int(sim.SpS) // rec_sps(plan, sim))
    return y.astype(np.complex64), f_cen


def _f(v):
    return NAN if v is None else float(v)


def _neg_dB(v):
    """−10·lg(v), дБ; NaN, если v не положительна (или NaN)."""
    return -10 * math.log10(v) if v > 0 else NAN


def _nb_labels(rows):
    """Метки бюджета: (nb, nb_evm). У «distortion floor» (в nb) — SNR пола, дБ; у остальных строк — вклад источника
    относительно пола: nb = −10·lg(delta_inv_wave) (мощность разности отсчётов приёмника), nb_evm = −10·lg(delta_inv)
    (разность двух EVM, прежний эталон). Сопоставимо с `nc_*`; NaN, если величина не положительна."""
    nb, nb_evm = {}, {}
    for r in rows:
        if r["name"] == "distortion floor":
            nb[r["name"]] = r["snr_dB"]
        else:
            nb[r["name"]] = _neg_dB(r["delta_inv_wave"])
            nb_evm[r["name"]] = _neg_dB(r["delta_inv"])
    return nb, nb_evm


def _ratio_dB(c, p):
    """10·lg(c/p), дБ; NaN, если c или p не положительны."""
    return 10 * math.log10(c / p) if c > 0 and p > 0 else NAN


def ci_labels(r, K, beta_m):
    """Столбцы C/I по результату `ci_runs(split=True)` (ключи P0, P1, P2, P3, ACI, ci_lo_dB) без потолка 100 дБ.

    C = P1 − P2, I = P2 − P0 (полная помеха), ACI — как в `ci_runs`, IMD = max(I − ACI, 0). Правила по порядку:
    K = 1 — всё NaN, `k1`; C ≤ 0 — `c0`; P2 < CI_P0_FACTOR·P0 (или I ≤ 0) — помеха неотличима от пола слота, `p0`;
    P3 < CI_P0_FACTOR·P0 — ACI у пола, `aci_floor` (C/I есть, C/ACI = NaN, C/IMD — только если вклад пола в ACI
    P0·(β_m/β₃)² ≤ CI_IMD_FLOOR·I); ACI > CI_ACI_SPLIT·I — разбиение неустойчиво, `split` (C/I есть, C/ACI — если
    ACI ≤ I, C/IMD = NaN); иначе все три и пустая `ci_note`. β₃ = max(β_m/10, CI_BETA3_MIN).
    Возвращает dict: ci_dB, ci_aci_dB, ci_imd_dB, ci_lo_dB, ci_note.
    """
    out = dict(ci_dB=NAN, ci_aci_dB=NAN, ci_imd_dB=NAN, ci_lo_dB=_f(r.get("ci_lo_dB")), ci_note="")
    P0, P1, P2, P3, aci = r["P0"], r["P1"], r["P2"], r["P3"], r["ACI"]
    C, I = P1 - P2, P2 - P0
    if K == 1:
        out["ci_note"] = "k1"
    elif C <= 0:
        out["ci_note"] = "c0"
    elif P2 < CI_P0_FACTOR * P0 or I <= 0:
        out["ci_note"] = "p0"
    else:
        imd = max(I - aci, 0.0)
        out["ci_dB"] = _ratio_dB(C, I)
        b3 = max(beta_m / 10, CI_BETA3_MIN)
        if P3 < CI_P0_FACTOR * P0:
            out["ci_note"] = "aci_floor"
            if P0 * (beta_m / b3) ** 2 <= CI_IMD_FLOOR * I:
                out["ci_imd_dB"] = out["ci_dB"]
        elif aci > CI_ACI_SPLIT * I:
            out["ci_note"] = "split"
            if aci <= I:
                out["ci_aci_dB"] = _ratio_dB(C, aci)
        else:
            out["ci_aci_dB"], out["ci_imd_dB"] = _ratio_dB(C, aci), _ratio_dB(C, imd)
    return out


def _env_labels(env, K):
    """Столбцы огибающей модели без потолка: из P1, P2, ACI, IMD словаря `ci_envelope`; при K = 1 — NaN."""
    out = dict(env_ci_dB=NAN, env_ci_aci_dB=NAN, env_ci_imd_dB=NAN)
    if K > 1:
        C, P2 = env["P1"] - env["P2"], env["P2"]
        out["env_ci_dB"] = _ratio_dB(C, P2)
        out["env_ci_aci_dB"] = _ratio_dB(C, env["ACI"])
        out["env_ci_imd_dB"] = _ratio_dB(C, env["IMD"])
    return out


@functools.lru_cache(maxsize=1)
def platform_info():
    """Платформа расчёта: модель процессора, архитектура, ОС, версии Python, numpy, scipy (кэш на процесс).

    Числа на x86 и ARM расходятся в последних знаках (FFT, BLAS), поэтому платформа пишется в каждую строку.
    Ошибка определения модели процессора даёт пустую строку.
    """
    cpu = ""
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo") as f:
                cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "")
        elif system == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5, check=True).stdout.strip()
        else:
            cpu = platform.processor()
    except (OSError, subprocess.SubprocessError, IndexError):
        cpu = ""
    return dict(cpu=cpu, machine=platform.machine(), system=system, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__)


def make_record(sc):
    """Запись сценария: сигналы и спектры (по веткам) и таблица меток (по строке на ветку).

    Один прогон `run_all` на все ветки. Возвращает dict: scenario_id, labels (список dict), x, y_pre, y_sym, y_idx,
    symbols, psd_wide, psd_band (numpy; сигналы complex64, спектры float32). Содержимое массивов детерминировано.
    """
    t0, c0 = time.time(), time.process_time()
    cfg = build_config(sc)
    plan, sim, imp, comps = cfg.plan, cfg.sim, cfg.imp, cfg.comps
    N, K = plan.N, plan.K
    sps = int(sim.SpS)
    fs = sps * sim.Rs * 1e9
    srec = rec_sps(plan, sim)
    fs_rec = srec * sim.Rs * 1e9
    tx = make_multicarrier_baseband(plan, sim, sps)
    results = run_all(plan, sim, imp, comps, baseband=tx, keep_fields=False)
    x_rec = rec_x(plan, sim, results[0].meta["x"])
    a = carrier_weights(plan.carriers)
    betas = list(sim.beta_m * a)
    fcs = [c.f_GHz for c in plan.carriers]
    ns = len(tx.carriers[0].symbols)
    idx = np.arange(TRIM, ns - TRIM, dtype=np.int32)
    symbols = np.stack([c.symbols for c in tx.carriers]).astype(np.complex64)
    y_pre, y_sym, p_wide, p_band, rows = [], [], [], [], []
    for i, res in enumerate(results):
        I = res.I
        k = plan.routes[i].carrier
        f_out, sb = plan.line_info(i)
        y, f_cen = rec_y(plan, sim, i, I)
        pw, nper, pool = _psd_wide(I, fs)
        Ib = apply_bpf(I, fs, plan, sim, comps.bpf, i)
        rx, _ = receive_line(Ib, fs, f_out, sb, sim, tx, trim=TRIM, carrier=k)
        m = measure(Ib, fs, f_out, sb, sim, tx, carrier=k)
        env = ci_envelope(plan, sim, tx, i, comps=comps)
        nc_zeroed = abs(imp.bias2_err) <= BIAS2_NC_MAX and imp.bias2_err != 0
        nc_cfg = replace(cfg, imp=replace(imp, bias2_err=0.0)) if nc_zeroed else cfg
        nc = noise_contributions(nc_cfg, i, wdm=True, input_bw=True)
        if abs(imp.bias2_err) > BIAS2_NC_MAX:    # поведение меток v1 сохранено; формулы при уходе МЦМ2 — версия после 1.1.0
            nc = {n: (v if n == "input C/N + NF" else None) for n, v in nc.items()}
        if nc[LO_SYNTH] is not None:             # S_phi линейна по профилю: сдвиг профиля на L дБ меняет SNR на -L дБ
            nc[LO_SYNTH] -= sc["params"]["lo_offset_dB"]
        lines, approx = lines_multitone(sim.beta1, betas, k, fcs, plan.f_lo_GHz[i], plan.routes[i].sideband,
                                        imp.bias1_of(i), imp.bias2_err, comps=comps)
        y_pre.append(y)
        y_sym.append(rx.astype(np.complex64))
        p_wide.append(pw)
        p_band.append(_psd_band(y, fs_rec))
        P = sc["params"]
        act = list(sc["branch_active"][i])
        plan_out = bool(sc["plan"]["out_lines"][i])
        main = max(act, key=lambda s: sc["severity"].get(s, 0.0)) if act else ("plan_out" if plan_out else "healthy")
        row = dict(
            scenario_id=sc["scenario_id"], plan_id=sc["plan_id"], branch=i, family=sc["family"], layer=sc["layer"],
            drive_index=sc["drive_index"], realization=sc["realization"], control=sc["control"],
            distinct_source=(sc["distinct"] or {}).get("source", ""), distinct_point=(sc["distinct"] or {}).get("point", ""),
            K=K, N=N, Rs_GBd=sim.Rs, alpha=sim.alpha, route_mode=sc["plan"]["route_mode"],
            carriers_GHz=list(fcs), carrier=k, carrier_mod=sc["plan"]["carriers"][k]["mod"],
            carrier_M=int(sc["plan"]["carriers"][k]["M"]), carrier_level_dB=float(plan.carriers[k].level_dB),
            f_mid_GHz=plan.f_mid(), f_lo_GHz=plan.f_lo_GHz[i], f_out_GHz=f_out, f_cen_out_GHz=f_cen,
            sideband=plan.routes[i].sideband, inverted=bool(sb == "-"), fs_Hz=fs, sps=sps, sps_rec=srec,
            psd_wide_nperseg=nper, psd_wide_pool=pool, n_sym=sim.n_sym, n_rec=len(y),
            beta_m=sim.beta_m, beta1=sim.beta1, seed=sim.seed,
            bias1_err=imp.bias1_of(i), bias2_err=imp.bias2_err, laser_dP_dB=imp.dP_of(i), rin_dBHz=imp.rin_dBHz,
            linewidth_Hz=imp.linewidth_Hz, er_dB=imp.er_dB, loss_dB=list(imp.loss_dB), edfa_G_dB=imp.edfa_G_dB,
            edfa_NF_dB=imp.edfa_NF_dB, pd_responsivity=sim.R, amp_nf_dB=imp.amp_nf_dB, input_cn_dB=imp.input_cn_dB,
            lo_offset_dB=P["lo_offset_dB"], oip3_dBm=imp.oip3_dBm, mzm_f3dB_GHz=P["mzm_f3dB_GHz"],
            pd_f3dB_GHz=P["pd_f3dB_GHz"], wdm_isolation_dB=P["wdm_isolation_dB"], bpf_order=int(P["bpf_order"]),
            bpf_detune_GHz=P["bpf_detune_GHz"][i],
            active=",".join(act), main_cause=main, n_active=len(act), plan_out=plan_out,
            plan_out_lines=",".join(sc["plan"]["out_lines"][i]),
            **{f"sev_{s}": float(sc["severity"].get(s, 0.0)) if s in act else 0.0 for s in SOURCES},
            nc_bias2_zeroed=bool(nc_zeroed), scenario_json=json.dumps(sc, sort_keys=True),
            dc_A=float(np.mean(I)), evm_pct=_f(m["evm_pct"]), snr_evm_dB=_f(m["snr_evm_dB"]),
            evm_eq_pct=_f(m["evm_eq_pct"]), snr_eq_dB=_f(m["snr_eq_dB"]), ser=_f(m.get("ser")), ber_mc=_f(m["ber_mc"]),
            **_env_labels(env, K), nc_approx=",".join(slug(n) for n in noise_approx(nc_cfg, i, wdm=True, input_bw=True)),
            lines_approx=bool(approx), sim_version=__version__, platform=json.dumps(platform_info(), sort_keys=True),
            spec_hash=sc["spec_hash"])
        for nm in LINE_NAMES:
            row[line_col(nm)] = float(lines[nm][1])
        for nm in NC_NAMES:
            row[f"nc_{slug(nm)}"] = _f(nc[nm])
        rows.append(row)
        res.I = None
    # метка C/I — прогонами у всех сценариев; бюджет шумов и C/(I+N) — только у контрольных
    for i, row in enumerate(rows):
        row.update(ci_labels(ci_runs(cfg, i, imp=static_imp(imp), split=True), K, sim.beta_m))
        nb, nb_evm, cni = {}, {}, NAN
        if sc["control"]:
            cni = ci_runs(cfg, i, split=False)["ci_dB"]
            nb, nb_evm = _nb_labels(noise_budget(cfg, i, sources=NB_SOURCES))
        row["ctl_cni_dB"] = _f(cni)
        for nm in NB_NAMES:
            row[f"nb_{slug(nm)}"] = _f(nb.get(nm))
            if nm != "distortion floor":
                row[f"nb_evm_{slug(nm)}"] = _f(nb_evm.get(nm))
    dt, dc = time.time() - t0, time.process_time() - c0
    for row in rows:
        row["t_sec"], row["t_cpu_sec"] = dt, dc
    return dict(scenario_id=sc["scenario_id"], labels=rows, x=x_rec, y_pre=np.stack(y_pre), y_sym=np.stack(y_sym),
                y_idx=idx, symbols=symbols, psd_wide=np.stack(p_wide), psd_band=np.stack(p_band))


def estimate(spec, scs):
    """Оценка стоимости списка сценариев: (ядро-часы, пик памяти одного сценария, ГБ) по `[estimate]` спецификации.

    Стоимость пропорциональна числу веток × отсчётов; у контрольных сценариев — умножается на `control_factor`.
    Пик памяти — `peak_base_GB` (необязателен, по умолчанию 0) + отсчёты × `peak_B_per_sample`.
    """
    e = spec["estimate"]
    core_s, peak = 0.0, 0.0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Оценка памяти")      # предупреждение resolve_sps о памяти
        for sc in scs:
            cfg = build_config(sc)
            ns = cfg.plan.N * cfg.sim.n_sym * int(cfg.sim.SpS)
            core_s += ns / 1e6 * e["core_s_per_Msample"] * (e["control_factor"] if sc["control"] else 1)
            peak = max(peak, e.get("peak_base_GB", 0.0) * 1e9 + ns * e["peak_B_per_sample"])
    return core_s / 3600, peak / 1e9


def make_record_safe(sc):
    """`make_record` с идентификатором сценария в тексте ошибки (для процессов-исполнителей)."""
    try:
        return make_record(sc)
    except Exception as e:
        raise RuntimeError(f"сценарий {sc['scenario_id']}: {type(e).__name__}: {e}") from None
