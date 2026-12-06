"""Предыскажитель: сквозной параметр pre, evaluate_predistorter и observe (router.toml, quick)."""
from dataclasses import replace

import numpy as np
import pytest

from mwp_converter.dataset.record import build_config, make_record
from mwp_converter.dataset.spec import load_spec, scenarios
from mwp_converter.evaluate import evaluate_predistorter, observe
from mwp_converter.interference import ci_runs, npr
from mwp_converter.params import load_config, quick, resolve_sps
from mwp_converter.signals import make_multicarrier_baseband
from helpers import CFG

BRANCH = 1
BETA = 0.5
HALF = lambda x, fs: 0.5 * x          # noqa: E731
IDENT = lambda x, fs: x               # noqa: E731

# допуски: измеренные расхождения (β_m = 0,5, ветка 1): линии P1, P2 и SNR — 0 (побитово: 0,5 — степень двойки),
# C/IMD — 0,355 дБ (прогон 3 при β₃ = 0,05 с pre = ×0,5 идёт на драйве 0,025 вместо 0,05: слот у числового пола)
TOL_P = 1e-9                           # отн., запас над машинной точностью
TOL_SNR_DB = 1e-6
TOL_IMD_DB = 1.0                       # ×2,8 от измеренного
# drive_rms: отклонение от 1 (и от 0,5 при pre ×0,5) — 4,8·10⁻⁵ (2,4·10⁻⁵): mean|x|² композита не в точности 1; допуск ×3
TOL_DRIVE = 1.5e-4
TOL_DRIVE_HALF = 7.5e-5
# observe: x(pre ×0,5) против 0,5·x — 0 (побитово); допуск — порядок eps float32 при |x| ≲ 2,5
TOL_OBSERVE = 1e-6


def router(beta_m=BETA):
    cfg = quick(load_config(CFG / "router.toml"))
    return replace(cfg, sim=replace(cfg.sim, beta_m=beta_m))


@pytest.fixture(scope="module")
def base():
    return ci_runs(router(), BRANCH)


def test_pre_none_and_identity_match_ci_runs(base):
    ident = ci_runs(router(), BRANCH, pre=IDENT)
    for k in ("P0", "P1", "P2", "P3", "ci_dB", "ci_aci_dB", "ci_imd_dB", "evm_pct", "evm_eq_pct", "snr_evm_dB"):
        assert ident[k] == pytest.approx(base[k], rel=1e-12, abs=1e-30), k
    assert base["drive_rms"] == pytest.approx(1.0, abs=TOL_DRIVE)
    assert ident["drive_rms"] == base["drive_rms"]


def test_pre_half_equals_half_beta():
    """pre = ×0,5 при β_m эквивалентна конфигу с β_m/2 (линии слота и SNR; C/IMD — в допуске)."""
    half_cfg = ci_runs(router(BETA / 2), BRANCH)
    half_pre = ci_runs(router(), BRANCH, pre=HALF)
    for k in ("P1", "P2"):
        assert half_pre[k] == pytest.approx(half_cfg[k], rel=TOL_P), k
        assert np.sqrt(half_pre[k] / half_cfg[k]) - 1 == pytest.approx(0, abs=TOL_P)     # амплитуда линии
    assert abs(half_pre["snr_evm_dB"] - half_cfg["snr_evm_dB"]) < TOL_SNR_DB
    assert abs(half_pre["ci_dB"] - half_cfg["ci_dB"]) < TOL_SNR_DB
    assert abs(half_pre["ci_imd_dB"] - half_cfg["ci_imd_dB"]) < TOL_IMD_DB
    assert half_pre["drive_rms"] == pytest.approx(0.5, abs=TOL_DRIVE_HALF)


def test_evaluate_predistorter_row_and_npr(base):
    rows = evaluate_predistorter(router(), pre=None, branches=[BRANCH], with_npr=True)
    assert len(rows) == 1
    r = rows[0]
    assert r["branch"] == BRANCH and r["carrier"] == base["carrier"] and r["f_out"] == base["f_out"]
    for k in ("evm_pct", "evm_eq_pct", "ci_dB", "ci_imd_dB", "ci_aci_dB", "drive_rms"):
        assert r[k] == pytest.approx(base[k], rel=1e-12), k
    assert r["npr_dB"] == pytest.approx(npr(router(), BRANCH), rel=1e-12)


def test_npr_pre_half_equals_half_beta():
    assert npr(router(), BRANCH, pre=HALF) == pytest.approx(npr(router(BETA / 2), BRANCH), abs=TOL_SNR_DB)


def test_pre_keeps_reference_clean_and_skips_zero_all():
    cfg = router()
    sps = resolve_sps(cfg.plan, cfg.sim)
    seen = []

    def pre(x, fs):
        seen.append(fs)
        return 0.5 * x

    clean = make_multicarrier_baseband(cfg.plan, cfg.sim, sps)
    mb = make_multicarrier_baseband(cfg.plan, cfg.sim, sps, pre=pre)
    assert seen == [sps * cfg.sim.Rs * 1e9]
    assert np.allclose(mb.x, 0.5 * clean.x)
    for k in range(cfg.plan.K):
        assert np.array_equal(mb.ref(k).x, clean.ref(k).x) and np.array_equal(mb.ref(k).symbols, clean.ref(k).symbols)
    make_multicarrier_baseband(cfg.plan, cfg.sim, sps, zero="all", pre=pre)
    assert len(seen) == 1                                 # композит без сигнала не предыскажается
    with pytest.raises(ValueError, match="форму"):
        make_multicarrier_baseband(cfg.plan, cfg.sim, sps, pre=lambda x, fs: x[:-1])


def test_observe_consistent_lengths():
    cfg = router()
    x, y = observe(cfg, BRANCH)
    assert x.shape == y.shape and x.ndim == 1 and x.dtype == y.dtype == np.complex64
    xh, yh = observe(cfg, BRANCH, pre=HALF)
    assert xh.shape == x.shape == yh.shape
    assert np.allclose(xh, 0.5 * x, atol=TOL_OBSERVE)


def test_observe_matches_make_record_with_wdm_isolation():
    """observe даёт x и y_pre, совпадающие с записью генератора (сценарий smoke с изоляцией WDM 24 дБ): расхождение 0."""
    sc = scenarios(load_spec(CFG / "dataset_smoke.toml"))[0]
    cfg = build_config(sc)
    assert cfg.comps.wdm_isolation_dB is not None and not cfg.comps.wdm.is_ideal
    rec = make_record(sc)
    for i in (0, cfg.plan.N - 1):
        x, y = observe(cfg, i)
        assert np.abs(x - rec["x"]).max() <= 1e-12 and np.abs(y - rec["y_pre"][i]).max() <= 1e-12    # измерено: 0


def test_npr_pre_wrong_shape():
    with pytest.raises(ValueError, match="форму"):
        npr(router(), BRANCH, pre=lambda x, fs: x[:-1])
