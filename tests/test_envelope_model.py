"""Огибающая модель ветки (2 J1(2 beta |x|) exp(j arg x)) против полного прогона `run_channel`."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import jv
from scipy.signal import butter, sosfiltfilt

from mwp_converter.analytic import ci_envelope, envelope_model
from mwp_converter.interference import ci_runs
from mwp_converter.model import run_channel
from mwp_converter.params import Impairments, load_config, quick, resolve_sps
from mwp_converter.response import Response
from mwp_converter.signals import make_multicarrier_baseband

# допуски на остаток, дБ: измеренное (router.toml, идеальные компоненты, 512 символов) -81,1 / -81,3 / -74,0
# при beta_m = 0,2 / 0,5 / 0,9 (запас 3 дБ); router_realistic без шумов, beta_m = 0,5: -21,8 дБ как есть и
# -35,3 дБ с АЧХ МЦМ2 (запас 3 дБ)
TOL_IDEAL_DB = {0.2: -78.0, 0.5: -78.0, 0.9: -71.0}
TOL_REALISTIC_DB = -32.0
TOL_REALISTIC_RAW_DB = -19.0


def residual_dB(cfg, beta_m, i=0, n_sym=512, linear=False, compensate=False):
    """Остаток огибающей модели относительно фототока ветки (линии гетеродина вычтены прогоном zero="all").

    Фототок за вычетом безсигнального прогона переносится на ноль с перенесённой середины полосы и
    фильтруется Баттервортом 6-го порядка (±1,2 ГГц); модель фильтруется так же, комплексный коэффициент
    подбирается по МНК, остаток — мощность разности относительно мощности модели. compensate — перед
    моделью огибающая пропускается через АЧХ МЦМ2 (наклон полосы).
    """
    sim = replace(cfg.sim, beta_m=beta_m, n_sym=n_sym)
    plan, comps = cfg.plan, cfg.comps
    sps = resolve_sps(plan, sim)
    tx = make_multicarrier_baseband(plan, sim, sps)
    tx0 = make_multicarrier_baseband(plan, sim, sps, zero="all")
    imp = Impairments()
    y = run_channel(i, plan, sim, imp, comps, baseband=tx).I - run_channel(i, plan, sim, imp, comps, baseband=tx0).I
    fs = run_channel(i, plan, sim, imp, comps, baseband=tx0).fs
    t = np.arange(len(y)) / fs
    f0 = abs(2 * plan.f_lo_GHz[i] - plan.f_mid())
    sos = butter(6, 1.2e9 / (fs / 2), output="sos")
    r = sosfiltfilt(sos, y * np.exp(-2j * np.pi * f0 * 1e9 * t))
    x = tx.x
    if compensate:
        fb = np.fft.fftfreq(len(x), 1 / fs)
        x = np.fft.ifft(np.fft.fft(x) * comps.mzm2_rf.H(plan.f_mid() * 1e9 + fb))
    env = 2 * beta_m * x if linear else envelope_model(x, beta_m)
    if plan.line_info(i)[1] == "-":
        env = np.conj(env)
    env = sosfiltfilt(sos, env)
    sl = slice(2 * sps, -2 * sps)
    c = np.vdot(env[sl], r[sl]) / np.vdot(env[sl], env[sl])
    e = r[sl] - c * env[sl]
    return float(10 * np.log10(np.sum(abs(e) ** 2) / np.sum(abs(c * env[sl]) ** 2)))


def test_envelope_model_formula():
    x = np.array([0.0, 0.3 + 0.4j, -1.0, 2j])
    got = envelope_model(x, 0.5)
    assert got[0] == 0
    np.testing.assert_allclose(np.angle(got[1:]), np.angle(x[1:]), atol=1e-12)      # фаза сохраняется
    np.testing.assert_allclose(np.abs(got[1:]), 2 * jv(1, np.abs(x[1:])), rtol=1e-12)
    assert envelope_model(1e-4 + 0j, 0.5) == pytest.approx(2 * 0.5 * 1e-4, rel=1e-6)    # малый сигнал — линейно


@pytest.mark.parametrize("beta_m", [0.2, 0.5, 0.9])
def test_envelope_model_ideal_router(beta_m):
    """router.toml (идеальные компоненты): остаток модели ниже допуска, линейной — заметно хуже."""
    cfg = load_config("configs/router.toml")
    assert residual_dB(cfg, beta_m) < TOL_IDEAL_DB[beta_m]
    if beta_m >= 0.5:
        assert residual_dB(cfg, beta_m, linear=True) > -20.0


@pytest.mark.slow
def test_envelope_model_router_realistic():
    """router_realistic без шумов: остаток -21,8 дБ как есть и -35,3 дБ с учётом АЧХ МЦМ2 (остальное — другие полосы)."""
    cfg = load_config("configs/router_realistic.toml")
    cfg = replace(cfg, imp=Impairments())
    assert residual_dB(cfg, 0.5) < TOL_REALISTIC_RAW_DB
    assert residual_dB(cfg, 0.5, compensate=True) < TOL_REALISTIC_DB


# ---------- C/I по огибающей модели против ci_runs (router.toml, режим quick) ----------
# измерено на ветке 3 (router.toml quick): C/I и C/IMD расходятся до 0,05 дБ при beta_m = 0,5 и 0,9; допуск 0,15 дБ.
# C/ACI у ci_runs упирается в числовой пол слота (расхождение 1,3-6,8 дБ, огибающая модель выше), поэтому
# проверяется только неравенство, а не значение.
TOL_CI_DB = 0.15


@pytest.mark.parametrize("beta_m", [0.5, 0.9])
def test_ci_envelope_vs_ci_runs(beta_m):
    cfg0 = quick(load_config("configs/router.toml"))
    cfg = replace(cfg0, sim=replace(cfg0.sim, beta_m=beta_m))
    i = 3
    r = ci_runs(cfg, i)
    tx = make_multicarrier_baseband(cfg.plan, cfg.sim, resolve_sps(cfg.plan, cfg.sim))
    e = ci_envelope(cfg.plan, cfg.sim, tx, i)
    assert e["carrier"] == cfg.plan.routes[i].carrier
    assert e["ci_dB"] == pytest.approx(r["ci_dB"], abs=TOL_CI_DB)
    assert e["ci_imd_dB"] == pytest.approx(r["ci_imd_dB"], abs=TOL_CI_DB)
    assert e["ci_aci_dB"] >= r["ci_aci_dB"] - TOL_CI_DB


# ---------- ci_envelope с АЧХ МЦМ2 (comps) против ci_runs на сценариях configs/dataset_pilot.toml ----------
# Эталон — ci_runs с идеальным WDM и без шумов. Измерено (огибающая с comps минус симулятор, дБ; ci_dB / ci_imd_dB):
#   P0013-d4-r0/0 (beta_m 1,1):  -0,63 / -0,64;   P0013-d2-r1/0 (0,33): -0,29 / -0,68;
#   P0007-d2-r1/1 (0,33): ci_dB +1,98 (помеха у численного пола: P2/P0 ~ 1,3, разбиение ACI неустойчиво — не проверяется) / ci_imd_dB +0,85.
# Допуск — ×2 от максимума проверяемых величин (0,85), не больше 2,0 дБ.
TOL_CI_COMPS_DB = 1.7
# (сценарий, ветка, проверять ли ci_dB)
CI_COMPS_BRANCHES = [("P0013-d4-r0", 0, True), ("P0013-d2-r1", 0, True), ("P0007-d2-r1", 1, False)]
# остаток при WDM из сценария (огибающая с comps минус симулятор, ci_imd_dB, дБ): P0013-d4-r0/0 -1,14; P0007-d2-r1/1 -0,71;
# P0013-d2-r1/0 -1,09; P0014-d4-r0/1 -2,12 (WDM ослабляет и C, и I; формулы нет). Проверяется только неравенство.
TOL_WDM_RESIDUAL_DB = 1.0


def _pilot_scenarios():
    from mwp_converter.dataset.spec import load_spec, scenarios
    return {s["scenario_id"]: s for s in scenarios(load_spec("configs/dataset_pilot.toml"))}


def _envelope_and_runs(sc, i, ideal_wdm):
    from mwp_converter.dataset.record import build_config
    from mwp_converter.response import Response
    cfg = build_config(sc)
    ref = replace(cfg, comps=replace(cfg.comps, wdm=Response())) if ideal_wdm else cfg
    tx = make_multicarrier_baseband(cfg.plan, cfg.sim, resolve_sps(cfg.plan, cfg.sim))
    return ci_envelope(cfg.plan, cfg.sim, tx, i, comps=cfg.comps), ci_runs(ref, i, imp=Impairments())


def test_ci_envelope_comps_default_and_ideal():
    """comps=None — прежний вызов; идеальные Response() в comps дают те же числа (до 1e-12)."""
    cfg = quick(load_config("configs/router.toml"))
    ideal = replace(cfg.comps, mzm1_rf=Response(), mzm2_rf=Response(), pd=Response(), wdm=Response())
    tx = make_multicarrier_baseband(cfg.plan, cfg.sim, resolve_sps(cfg.plan, cfg.sim))
    for i in (0, 3):
        a = ci_envelope(cfg.plan, cfg.sim, tx, i)
        b = ci_envelope(cfg.plan, cfg.sim, tx, i, comps=None)
        c = ci_envelope(cfg.plan, cfg.sim, tx, i, comps=ideal)
        assert a == b
        for key in ("P1", "P2", "ACI", "IMD"):
            assert c[key] == pytest.approx(a[key], rel=1e-12, abs=0)


def test_ci_envelope_comps_vs_ci_runs_ideal_wdm():
    """Огибающая с АЧХ МЦМ2 против симулятора с идеальным WDM: расхождение в пределах допуска."""
    scs = _pilot_scenarios()
    for sid, i, check_ci in CI_COMPS_BRANCHES:
        e, r = _envelope_and_runs(scs[sid], i, ideal_wdm=True)
        assert e["ci_imd_dB"] == pytest.approx(r["ci_imd_dB"], abs=TOL_CI_COMPS_DB), (sid, i)
        if check_ci:
            assert e["ci_dB"] == pytest.approx(r["ci_dB"], abs=TOL_CI_COMPS_DB), (sid, i)


def test_ci_envelope_comps_wdm_residual():
    """С WDM из сценария остаток не нормируется (формулы WDM нет): симулятор не ниже огибающей минус 1 дБ."""
    scs = _pilot_scenarios()
    for sid, i, check_ci in (("P0013-d4-r0", 0, True), ("P0007-d2-r1", 1, False), ("P0013-d2-r1", 0, True),
                             ("P0014-d4-r0", 1, True)):
        e, r = _envelope_and_runs(scs[sid], i, ideal_wdm=False)
        assert r["ci_imd_dB"] >= e["ci_imd_dB"] - TOL_WDM_RESIDUAL_DB, (sid, i)
        if check_ci:                       # на P0007-d2-r1/1 ci_dB с WDM +1,16 дБ (помеха у численного пола) — не проверяется
            assert r["ci_dB"] >= e["ci_dB"] - TOL_WDM_RESIDUAL_DB, (sid, i)
