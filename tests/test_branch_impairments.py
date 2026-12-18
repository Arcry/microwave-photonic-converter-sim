"""Неидеальности по веткам: уход смещения МЦМ1 по веткам, уход смещения МЦМ2, мощность лазера по веткам."""
from dataclasses import replace

import numpy as np
import pytest

from mwp_converter.analytic import lines_multitone, noise_contributions
from mwp_converter.params import Impairments, load_config
from test_lines_multitone import SIM, plan_of, run_cw

from helpers import CFG

N_BR = 3
# допуски: измеренное расхождение x3 (на уровне машинной точности, <= 1e-12, — 1e-10)
TOL_BIAS2 = 1.2e-11    # уход МЦМ2 против lines_multitone: измерено до 3,8e-12 (отн.; линия out / out(0) против cos: 2e-15)
TOL_BIAS1_VEC = 1e-10  # вектор bias_err против lines_multitone(bias1_err): измерено до 9,6e-13 (отн.)
TOL_DP = 1e-10         # сдвиг линий при laser_dP_dB: измерено до 5e-16 (отн.; линия fi+fc ~1e-15 — по абс. порогу)
TOL_RX = 1e-10         # заданный rx_power_dBm: измерено до 2e-16 (отн.), на линии fi+fc ~1e-15 — абс. 4e-19
NAMES = ["out", "fc", "im3(2c1-c2)", "fi+fc", "2fi", "DC"]


def _lines(plan, i, names, imp=None, **kw):
    """Аналитика ветки i (lines_multitone) и CW-прогон тех же линий."""
    p = plan.routes[i]
    a = SIM.beta_m * np.ones(plan.K) / np.sqrt(plan.K)
    L = lines_multitone(SIM.beta1, list(a), p.carrier, [c.f_GHz for c in plan.carriers], p.f_lo_GHz, p.sideband, **kw)
    return L, run_cw(plan, i, [L[n][0] for n in names], imp=imp)


def test_scalar_gives_previous_result():
    """Скаляр bias_err, одинаковый кортеж и нулевые новые поля дают тот же результат (побитно)."""
    plan = plan_of(2, N_BR)
    for e in (0.0, 0.03):
        ref = [_lines(plan, i, NAMES, Impairments(bias_err=e))[1] for i in range(N_BR)]
        imp = Impairments(bias_err=(e,) * N_BR, bias2_err=0.0, laser_dP_dB=(0.0,) * N_BR)
        for i in range(N_BR):
            np.testing.assert_array_equal(_lines(plan, i, NAMES, imp)[1], ref[i])
        np.testing.assert_array_equal(
            [_lines(plan, i, NAMES, Impairments(bias_err=e, laser_dP_dB=()))[1] for i in range(N_BR)], ref)


def test_bias1_vector_changes_only_own_branch():
    """Кортеж bias_err = (0; 0,05; 0): линии f_i ± f_c появляются только на ветке 1, остальные — как без ухода."""
    plan = plan_of(2, N_BR)
    imp = Impairments(bias_err=(0.0, 0.05, 0.0))
    for i in range(N_BR):
        e = 0.05 if i == 1 else 0.0
        L, got = _lines(plan, i, NAMES, imp, bias1_err=e)
        for v, n in zip(got, NAMES):
            assert v == pytest.approx(L[n][1], rel=TOL_BIAS1_VEC, abs=1e-14), (i, n)
        if i != 1:
            np.testing.assert_array_equal(got, _lines(plan, i, NAMES)[1])
    assert Impairments(bias_err=(0.0, 0.05, 0.0)).bias1_of(1) == 0.05
    assert Impairments(bias_err=0.02).bias1_of(2) == 0.02


@pytest.mark.parametrize("e2", [0.01, 0.03, 0.1])
def test_bias2_vs_lines_multitone(e2):
    """Уход МЦМ2: модель против `lines_multitone` (см. таблицу в docs/model_ru.md; δ2 = pi*bias2_err/2) на всех ветках; нечётные × cos 2δ2, чётные есть."""
    plan = plan_of(2, N_BR)
    names = ["out", "fc", "im3(2c1-c2)", "im3(2c2-c1)", "h2(2c1)", "h2(2c2)", "sum(c1+c2)", "diff(c1-c2)", "DC", "2fi"]
    for i in range(N_BR):
        L, got = _lines(plan, i, names, Impairments(bias2_err=e2), bias2_err=e2)
        for v, n in zip(got, names):
            assert v == pytest.approx(L[n][1], rel=TOL_BIAS2, abs=1e-14), (i, n)
        got0 = run_cw(plan, i, [L[n][0] for n in names])                                 # те же линии без ухода
        assert got[0] / got0[0] == pytest.approx(np.cos(np.pi * e2), rel=TOL_BIAS2)     # нечётная линия out
        assert got0[4] < 1e-12 < got[4]                                                  # чётная линия 2c1 появилась


def test_laser_dP_shifts_own_branch_lines():
    """Падение мощности лазера на ветке на x дБ сдвигает линии фототока этой ветки на x дБ, остальные не меняются."""
    plan = plan_of(2, N_BR)
    dp = (0.0, -3.0, 2.0)
    imp = Impairments(laser_dP_dB=dp)
    for i in range(N_BR):
        ref = _lines(plan, i, NAMES)[1]
        got = _lines(plan, i, NAMES, imp)[1]
        np.testing.assert_allclose(got, ref * 10 ** (dp[i] / 10), rtol=TOL_DP, atol=1e-14)
        assert imp.dP_of(i) == dp[i]
    assert Impairments().dP_of(5) == 0.0


def test_laser_dP_with_fixed_rx_power():
    """При заданной мощности на ФД (rx_power_dBm) мощность подстраивается: отклонение лазера на линии не влияет."""
    plan = plan_of(2, N_BR)
    base = _lines(plan, 1, NAMES, Impairments(rx_power_dBm=-5.0))[1]
    got = _lines(plan, 1, NAMES, Impairments(rx_power_dBm=-5.0, laser_dP_dB=(0.0, -3.0, 2.0)))[1]
    np.testing.assert_allclose(got, base, rtol=TOL_RX, atol=1e-12)   # fi+fc — числовой пол ~1e-15


def test_wrong_length_errors():
    """Неверная длина списка по веткам — понятная ошибка (в прогоне и при разборе конфига)."""
    plan = plan_of(2, N_BR)
    for imp in (Impairments(bias_err=(0.0, 0.1)), Impairments(laser_dP_dB=(1.0, 2.0, 3.0, 4.0))):
        with pytest.raises(ValueError, match="веток"):
            run_cw(plan, 0, [1.0], imp=imp)
    text = (CFG / "router.toml").read_text()                       # 4 ветки
    ok = text.replace("bias_err = 0.0", "bias_err = [0.0, 0.01, 0.0, -0.02]").replace(
        "dP_dB = []", "dP_dB = [0.0, -1.0, 0.5, 0.0]").replace("bias2_err = 0.0", "bias2_err = 0.02")
    imp = load_config(text=ok).imp
    assert imp.bias_err == (0.0, 0.01, 0.0, -0.02) and imp.laser_dP_dB == (0.0, -1.0, 0.5, 0.0) and imp.bias2_err == 0.02
    for old, new in (("bias_err = 0.0", "bias_err = [0.0, 0.01]"), ("dP_dB = []", "dP_dB = [1.0, 2.0]")):
        with pytest.raises(ValueError, match="веток"):
            load_config(text=text.replace(old, new))


def test_config_parse_errors_name_key():
    """Число вместо списка у dP_dB и нечисловые элементы — ValueError с именем ключа, а не TypeError."""
    text = (CFG / "router.toml").read_text()
    for old, new, key in (("dP_dB = []", "dP_dB = 1.5", "dP_dB"),
                          ("dP_dB = []", 'dP_dB = [0.0, "a", 0.0, 0.0]', "dP_dB"),
                          ("bias_err = 0.0", 'bias_err = [0.0, "x", 0.0, 0.0]', "bias_err"),
                          ("bias_err = 0.0", 'bias_err = "x"', "bias_err"),
                          ("bias2_err = 0.0", 'bias2_err = "x"', "bias2_err")):
        with pytest.raises(ValueError, match=key):
            load_config(text=text.replace(old, new))


def test_noise_contributions_bias2_finite_and_check():
    """При bias2_err = 0,02 строка входного C/N равна базовой, None только у drivers и bias drift; короткий список — ValueError."""
    cfg = load_config(CFG / "router_realistic.toml")
    base = noise_contributions(cfg, 0)
    got = noise_contributions(replace(cfg, imp=replace(cfg.imp, bias2_err=0.02)), 0)
    assert got["input C/N + NF"] == base["input C/N + NF"]
    nones = ("drivers (OIP3, HD2)", "bias drift (1 draw)")
    assert all(got[n] is None for n in nones)
    # сдвиг строк идёт через ⟨A₂⟩ = 1 − κ·sin(πe₂)·ΠJ₀(2b_k): замер до 0,38 дБ (RIN), допуск 0,5 дБ
    for n, v in got.items():
        if n not in nones:
            assert np.isfinite(v) and abs(v - base[n]) <= 0.5, n
    for imp in (replace(cfg.imp, bias_err=(0.0, 0.01)), replace(cfg.imp, laser_dP_dB=(1.0,))):
        with pytest.raises(ValueError, match="веток"):
            noise_contributions(replace(cfg, imp=imp), 0)
