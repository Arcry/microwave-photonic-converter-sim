"""Многотоновая аналитика против CW-прогонов (МЦМ1 в нуле)."""
import numpy as np
import pytest

from mwp_converter.analytic import ci_multitone, lines_multitone, lines_null, multitone_products
from mwp_converter.model import run_channel
from mwp_converter.params import Carrier, Components, Impairments, Plan, Route, SimParams, resolve_sps
from mwp_converter.spectra import coherent_length, line_amplitudes

SIM = SimParams(Rs=0.15, n_sym=2 ** 10)


def measure(fcs, fi, freqs):
    plan = Plan(carriers=tuple(Carrier(f) for f in fcs), routes=(Route(fi, 0),))
    fs = resolve_sps(plan, SIM) * SIM.Rs * 1e9
    n = coherent_length(fs, list(freqs) + [0.0], 2 ** 16)
    res = run_channel(0, plan, SIM, Impairments(), Components(), n=n)
    a = line_amplitudes(res.I, fs, freqs) / (SIM.R * 1e-2 / 4)
    return a, plan


def betas_of(K):
    return [SIM.beta_m / np.sqrt(K)] * K


def test_two_tones_lines_and_im3():
    fcs, fi = [29.8, 30.0], 5.5
    L = lines_multitone(SIM.beta1, betas_of(2), 0, fcs, fi)
    names = ["out", "im3(2c1-c2)", "im3(2c2-c1)", "fc"]
    a, _ = measure(fcs, fi, [L[n][0] for n in names])
    for v, n in zip(a, names):
        assert v == pytest.approx(L[n][1], rel=2e-3), n


def test_three_tones_triple_product():
    fcs, fi = [29.8, 30.0, 30.3], 5.5
    L = lines_multitone(SIM.beta1, betas_of(3), 0, fcs, fi)
    names = ["out", "im3(c1+c2-c3)", "im3(2c1-c2)"]
    a, _ = measure(fcs, fi, [L[n][0] for n in names])
    for v, n in zip(a, names):
        assert v == pytest.approx(L[n][1], rel=5e-3), n


def test_single_tone_equals_lines_null():
    L = lines_multitone(1.0, [0.5], 0, [30.0], 9.0)
    R = lines_null(1.0, 0.5)
    assert L["out"][1] == pytest.approx(R["2fi+fc"], rel=1e-12)
    assert L["fc"][1] == pytest.approx(R["fc"], rel=1e-12)
    assert L["2fi"][1] == pytest.approx(R["2fi"], rel=1e-12)
    assert L["DC"][1] == pytest.approx(R["DC"], rel=1e-12)
    assert L["out"][0] == pytest.approx(12.0)
    U = lines_multitone(1.0, [0.5], 0, [30.0], 9.0, "upper")
    assert U["out"][0] == pytest.approx(48.0)


def test_ci_multitone_example():
    fcs = [29.6, 29.8, 30.0, 30.2]
    betas = [0.25] * 4
    r = ci_multitone(1.0, betas, 1, fcs, 5.0)
    assert 15 < r["ci_dB"] < 30 and r["n"] >= 2
    assert len(multitone_products(1.0, betas, fcs)) == 4 + 12 + 12


def test_ci_multitone_uses_carrier_levels():
    from mwp_converter.params import Carrier
    from mwp_converter.signals import carrier_weights

    cs = [Carrier(29.6), Carrier(29.8, level_dB=-6.0), Carrier(30.0), Carrier(30.2)]
    a_eq = carrier_weights([Carrier(c.f_GHz) for c in cs])
    a_ne = carrier_weights(cs)
    assert float(np.sum(a_ne ** 2)) == pytest.approx(1.0) and a_ne[1] < a_eq[1]
    fcs = [c.f_GHz for c in cs]
    eq = ci_multitone(1.0, list(0.5 * a_eq), 0, fcs, 5.0)["ci_dB"]
    ne = ci_multitone(1.0, list(0.5 * a_ne), 0, fcs, 5.0)["ci_dB"]
    assert abs(ne - eq) > 0.5
    plan = Plan(carriers=tuple(cs), routes=(Route(5.0, 0),))
    from mwp_converter.signals import make_multicarrier_baseband
    mb = make_multicarrier_baseband(plan, SIM, resolve_sps(plan, SIM))
    np.testing.assert_allclose(mb.a, a_ne)


# ---------- все ветки планов, уход смещения, полосы компонентов ----------
# допуски: измеренное расхождение (K = 4: до 2e-6 из-за разрешения линий; машинная точность ~1e-12 -> 1e-10); WDM не ideal —
# аналитика приближённая (approx=True), измерено 0,22
TOL_BRANCH = 5e-6
TOL_BANDS_IDEAL = 1e-10
TOL_BANDS_WDM = 0.6
TOL_BIAS1 = 1e-10
TOL_BIAS2 = 1e-6
FCS_BY_K = {2: [29.74, 30.31], 3: [29.62, 30.09, 30.53], 4: [29.62, 29.87, 30.16, 30.53]}
F_OUT = [19.8, 19.1, 20.6, 18.4]


def plan_of(K, N):
    """План из K несущих (несоизмеримые частоты) и N веток: ветка i — несущая i % K, выходная частота F_OUT[i]."""
    cs = tuple(Carrier(f) for f in FCS_BY_K[K])
    routes = tuple(Route.from_output(cs, i % K, F_OUT[i]) for i in range(N))
    return Plan(carriers=cs, routes=routes)


def run_cw(plan, i, freqs, imp=None, comps=None, sim=SIM):
    """Линии тока ветки i при CW-тонах на несущих, ед. R*E0^2/4."""
    fs = resolve_sps(plan, sim) * sim.Rs * 1e9
    n = coherent_length(fs, list(freqs) + [0.0], 2 ** 16)
    res = run_channel(i, plan, sim, imp or Impairments(), comps or Components(), n=n)
    return line_amplitudes(res.I, fs, freqs) / (sim.R * 1e-2 / 4)


def branch_errors(plan, i, names, **kw):
    """Относительные расхождения аналитики и CW-прогона по линиям names ветки i."""
    p = plan.routes[i]
    a = SIM.beta_m * np.ones(plan.K) / np.sqrt(plan.K)
    L = lines_multitone(SIM.beta1, list(a), p.carrier, [c.f_GHz for c in plan.carriers], p.f_lo_GHz, p.sideband, **kw)
    got = run_cw(plan, i, [L[n][0] for n in names])
    return {n: v / L[n][1] - 1 for v, n in zip(got, names)}


@pytest.mark.parametrize("K,N", [(2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (4, 4)])
def test_multitone_all_branches(K, N):
    """Полезная линия, прямая несущая и первый IM3 — на каждой ветке плана."""
    plan = plan_of(K, N)
    for i in range(N):
        for n, e in branch_errors(plan, i, ["out", "fc", "im3(2c1-c2)"]).items():
            assert abs(e) < TOL_BRANCH, (K, N, i, n, e)


@pytest.mark.parametrize("e1", [0.01, 0.03, 0.1])
def test_bias1_error_two_tones(e1):
    """Уход МЦМ1: линии f_i +- f_ck и 2f_i +- f_ck при K = 2."""
    plan = plan_of(2, 3)
    p = plan.routes[0]
    a = SIM.beta_m * np.ones(2) / np.sqrt(2)
    L = lines_multitone(SIM.beta1, list(a), p.carrier, [c.f_GHz for c in plan.carriers], p.f_lo_GHz, p.sideband,
                        bias1_err=e1)
    names = ["fi+fc", "fi-fc", "2fi+fc", "2fi-fc", "out", "fc"]
    got = run_cw(plan, 0, [L[n][0] for n in names], imp=Impairments(bias_err=e1))
    for v, n in zip(got, names):
        assert v == pytest.approx(L[n][1], rel=TOL_BIAS1), n


def test_bias2_zero_equals_previous():
    """При bias2_err = 0 результат прежний (замкнутые выражения без ухода МЦМ2), до 1e-12."""
    from scipy.special import jv

    b1, bk, fcs, fi = 1.0, [0.3, 0.2], [29.8, 30.3], 5.5
    L = lines_multitone(b1, bk, 0, fcs, fi, bias1_err=0.02, bias2_err=0.0)
    prev = jv(1, 2 * bk[0]) * jv(0, 2 * bk[1])                     # тон k = 1 (J1 * J0 других)
    assert L["out"][1] == pytest.approx(2 * jv(2, 2 * b1) * np.cos(np.pi * 0.02) * prev, rel=1e-12)
    assert L["fi+fc"][1] == pytest.approx(2 * jv(1, 2 * b1) * np.sin(np.pi * 0.02) * prev, rel=1e-12)
    assert L["DC"][1] == pytest.approx(1 - np.cos(np.pi * 0.02) * jv(0, 2 * b1), rel=1e-12)
    assert not any(n.startswith(("h2", "sum", "diff")) for n in L)
    L0 = lines_multitone(b1, bk, 0, fcs, fi, bias1_err=0.02)                # без параметра (прежний путь)
    assert L.keys() == L0.keys()
    for n in L:
        assert L[n][0] == pytest.approx(L0[n][0], rel=1e-12, abs=1e-12), n
        assert L[n][1] == pytest.approx(L0[n][1], rel=1e-12, abs=1e-12), n


@pytest.mark.parametrize("e1,e2", [(0.0, 0.01), (0.0, 0.1), (0.0, -0.1), (0.03, 0.03), (0.05, -0.1)])
def test_bias2_formula_vs_mzm_field(e1, e2):
    """Формулы ухода МЦМ2 (δ2 = pi*bias2_err/2) против `mzm_field` с bias_err на двухтоновом драйве."""
    from mwp_converter.model import beta_to_drive, mzm_field

    fcs, fi, fs, b1, bm, vpi = [29.8, 30.3], 5.5, 400e9, 1.0, 0.5, 2.0
    betas = [bm / np.sqrt(2)] * 2
    L = lines_multitone(b1, betas, 0, fcs, fi, "lower", e1, e2)
    names = ["out", "fc", "h2(2c1)", "h2(2c2)", "sum(c1+c2)", "diff(c1-c2)", "DC", "2fi", "fi", "im3(2c1-c2)"]
    fl = [L[n][0] for n in names]
    n = coherent_length(fs, fl + [0.0], 2 ** 16)
    t = np.arange(n) / fs
    u1 = beta_to_drive(b1, vpi) * np.sin(2 * np.pi * fi * 1e9 * t)
    u2 = sum(beta_to_drive(b, vpi) * np.sin(2 * np.pi * f * 1e9 * t) for b, f in zip(betas, fcs))
    E0 = np.ones(n, complex)
    I = np.abs(mzm_field(E0, u1, "null", vpi, None, None, fs, e1) * mzm_field(E0, u2, "quad", vpi, None, None, fs, e2)) ** 2
    a = line_amplitudes(I, fs, fl) / (1 / 4)
    for v, nm in zip(a, names):
        assert v == pytest.approx(L[nm][1], rel=TOL_BIAS2, abs=1e-14), nm


@pytest.mark.parametrize("ideal_wdm,tol", [(True, TOL_BANDS_IDEAL), (False, TOL_BANDS_WDM)])
def test_bands_realistic_two_tones(ideal_wdm, tol):
    """Полосы компонентов из realistic.toml при K = 2. Идеальный WDM — точно; реальный — approx=True, грубо."""
    from dataclasses import replace

    from mwp_converter.params import load_config
    from mwp_converter.response import Response

    cfg = load_config("configs/realistic.toml")
    comps = replace(cfg.comps, wdm=Response()) if ideal_wdm else cfg.comps
    plan = plan_of(2, 3)
    p = plan.routes[0]
    a = SIM.beta_m * np.ones(2) / np.sqrt(2)
    L, approx = lines_multitone(SIM.beta1, list(a), p.carrier, [c.f_GHz for c in plan.carriers], p.f_lo_GHz, p.sideband,
                                comps=comps)
    assert approx == (not ideal_wdm)
    names = ["out", "fc", "im3(2c1-c2)"]
    got = run_cw(plan, 0, [L[n][0] for n in names], comps=comps)
    for v, n in zip(got, names):
        assert v == pytest.approx(L[n][1], rel=tol), n
