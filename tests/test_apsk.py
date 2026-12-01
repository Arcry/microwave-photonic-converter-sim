"""Созвездия APSK: кольца, радиусы, средняя мощность; прогон без шумов; смешанные созвездия в плане."""
import numpy as np
import pytest

from mwp_converter.constellations import APSK_PHASES, APSK_RADII, APSK_RINGS, constellation
from mwp_converter.model import simulate
from mwp_converter.params import Carrier, Impairments, Plan, Route, SimParams, load_config, quick
from mwp_converter.signals import make_multicarrier_baseband, make_psk_baseband, measure, metrics, receive_line
from helpers import CFG, cfg_quick, replace


# Допуски геометрии созвездия: измеренные расхождения ≲ 10⁻¹⁵ (машинная точность), допуск 10⁻¹⁰.
def _rings(pts, n):
    """Модули точек, разбитые на кольца по числу точек n (точки идут подряд)."""
    r = np.abs(pts)
    return np.split(r, np.cumsum(n)[:-1])


@pytest.mark.parametrize("M", [16, 32])
def test_apsk_rings_radii_power(M):
    pts = constellation("apsk", M)
    assert len(pts) == M
    rings = _rings(pts, APSK_RINGS[M])
    assert [len(r) for r in rings] == list(APSK_RINGS[M])
    for r in rings:
        assert np.ptp(r) < 1e-10            # на кольце радиус постоянен
    ratios = [r[0] / rings[0][0] for r in rings]
    assert ratios == pytest.approx(list(APSK_RADII[M]), abs=1e-10)
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0, abs=1e-10)
    # фазы: первая точка каждого кольца и шаг 2π/n
    i0 = 0
    for n, ph in zip(APSK_RINGS[M], APSK_PHASES[M]):
        ring = pts[i0:i0 + n]
        assert ring / np.abs(ring) * np.exp(-1j * ph) == pytest.approx(np.exp(2j * np.pi * np.arange(n) / n), abs=1e-10)
        i0 += n


def test_psk_constellation_unit_power():
    pts = constellation("psk", 16)
    assert len(pts) == 16
    # модуль точек: отклонение до 1,9·10⁻⁸ (OptiCommPy считает в complex64), допуск ×3 — 6·10⁻⁸
    assert np.abs(pts) == pytest.approx(1.0, abs=6e-8)
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0, abs=1e-10)   # измерено 4·10⁻¹⁶


def test_constellation_errors():
    with pytest.raises(ValueError, match="APSK"):
        constellation("apsk", 8)
    with pytest.raises(ValueError, match="mod"):
        constellation("qam", 16)


def test_psk_baseband_unchanged_by_mod_default():
    a = make_psk_baseband(4, 256, 8, 0.35, 3)
    b = make_psk_baseband(4, 256, 8, 0.35, 3, "rrc", "psk")
    assert np.array_equal(a.bits, b.bits) and np.array_equal(a.x, b.x)


def test_apsk_baseband():
    bb = make_psk_baseband(32, 512, 8, 0.35, 3, mod="apsk")
    assert bb.bits is None
    assert np.mean(np.abs(bb.x) ** 2) == pytest.approx(1.0, abs=1e-12)
    pts = constellation("apsk", 32)
    assert np.min(np.abs(bb.symbols[:, None] - pts[None, :]), axis=1).max() < 1e-12
    # тот же seed — те же символы
    assert np.array_equal(bb.symbols, make_psk_baseband(32, 512, 8, 0.35, 3, mod="apsk").symbols)


def _run(mod, M, i=0):
    cfg = cfg_quick()
    sim = replace(cfg.sim, M=M, mod=mod)
    r, tx, fs = simulate(cfg.plan, sim, Impairments(), cfg.comps, i)
    f, sb = cfg.plan.line_info(i)[:2]
    return cfg, sim, r, tx, fs, f, sb


def test_apsk_noiseless_default_vs_qpsk():
    """Без шумов на default.toml (comps из конфига): ser = 0, EVM 16/32APSK того же порядка, что у QPSK."""
    evm = {}
    for mod, M in (("psk", 4), ("apsk", 16), ("apsk", 32)):
        cfg, sim, r, tx, fs, f, sb = _run(mod, M)
        m = measure(r.I, fs, f, sb, sim, tx)
        evm[(mod, M)] = m["evm_pct"]
        if mod == "apsk":
            assert m["ser"] == 0
            assert m["ber_mc"] is None and m["ber_evm"] is None and m["ber_eq"] is None
            assert m["n_err"] is None and m["n_bits"] is None
            assert set(m) >= {"evm_pct", "snr_evm_dB", "ber_mc", "n_err", "n_bits", "ber_evm", "rx_norm",
                              "evm_eq_pct", "snr_eq_dB", "ber_eq"}
    q = evm[("psk", 4)]
    # измерено: EVM QPSK 2,49 %, 16APSK 3,92 % (1,58 от QPSK), 32APSK 6,38 % (2,57 от QPSK);
    # допуск на отношение ×3 от худшего (2,57) — 7,7; допуск на абсолютный EVM ×3 от измеренного
    assert evm[("psk", 4)] < 7.5 and evm[("apsk", 16)] < 11.8 and evm[("apsk", 32)] < 19.1, evm
    for M in (16, 32):
        assert evm[("apsk", M)] >= q, (M, evm)      # плотное созвездие не точнее QPSK
        assert evm[("apsk", M)] < 7.7 * q, (M, evm)


def test_apsk_x3_not_supported():
    cfg, sim, r, tx, fs, f, sb = _run("apsk", 16)
    with pytest.raises(ValueError, match="x3"):
        receive_line(r.I, fs, f, "x3", sim, tx)


def test_apsk_ser_detects_errors():
    pts = constellation("apsk", 16)
    s = np.tile(pts, 8)
    rx = s.copy()
    rx[0] = pts[5]          # подмена символа на другую точку
    m = metrics(rx, s, 16, mod="apsk")
    assert m["ser"] == pytest.approx(1 / len(s))


def test_mixed_constellations_in_plan():
    cfg = cfg_quick()
    plan = Plan(carriers=(Carrier(29.8, mod="apsk", M=16), Carrier(30.2, M=4, seed_offset=1),
                          Carrier(30.6, mod="apsk", M=32, seed_offset=2)),
                routes=(Route(5.5, 0), Route(9.0, 1), Route(17.0, 2)), wdm_spacing_GHz=100.0)
    sim = replace(cfg.sim, mod="psk", M=4)
    mb = make_multicarrier_baseband(plan, sim, 8)
    assert mb.mods == ["apsk", "psk", "apsk"] and mb.M == [16, 4, 32]
    assert mb.carriers[0].bits is None and mb.carriers[1].bits is not None and mb.carriers[2].bits is None
    for k, M in enumerate((16, 4, 32)):
        assert len(np.unique(np.round(mb.carriers[k].symbols, 9))) <= M


def test_mixed_constellations_simulate_measure():
    """router.toml без шумов: несущие 16APSK/QPSK/32APSK/QPSK, simulate -> measure по каждой несущей."""
    cfg = quick(load_config(CFG / "router.toml"))
    spec = ((16, "apsk"), (4, "psk"), (32, "apsk"), (4, "psk"))
    carriers = tuple(replace(c, M=M, mod=mod) for c, (M, mod) in zip(cfg.plan.carriers, spec))
    # разные выходные частоты: несущие не накладываются друг на друга на выходе
    routes = tuple(Route.from_output(carriers, k, f_out) for k, f_out in enumerate((19.8, 12.0, 24.0, 15.0)))
    plan = replace(cfg.plan, carriers=carriers, routes=routes)
    # при β = 1, β_m = 0,5 четыре несущие дают EVM 9-11 % (нелинейность МЦМ) и у 32APSK бывают ошибки;
    # при β_m = 0,25 EVM 2,4-2,8 %, ser = 0
    sim = replace(cfg.sim, beta1=0.5, beta_m=0.25)
    for k, (M, mod) in enumerate(spec):
        f, sb = plan.line_info(k)[:2]
        r, tx, fs = simulate(plan, sim, Impairments(), cfg.comps, k)
        m = measure(r.I, fs, f, sb, sim, tx, carrier=k)
        if mod == "apsk":
            assert m["ser"] == 0 and m["ber_mc"] is None, (k, m["ser"], m["evm_pct"])
        else:
            assert isinstance(m["ber_mc"], float) and "ser" not in m


def test_mod_validation():
    with pytest.raises(ValueError, match="mod"):
        SimParams(mod="qam")
    with pytest.raises(ValueError, match="APSK"):
        SimParams(mod="apsk", M=8)
    with pytest.raises(ValueError, match="mod"):
        Carrier(30.0, mod="qam")
    with pytest.raises(ValueError, match="APSK"):
        Carrier(30.0, M=8, mod="apsk")
    assert Carrier(30.0, mod=None).mod is None and Carrier(30.0, M=16, mod="psk").M == 16
    src = (CFG / "default.toml").read_text()
    with pytest.raises(ValueError, match=r"\[signal\] mod"):
        load_config(text=src.replace('mod = "psk"', 'mod = "qam"'))
    with pytest.raises(ValueError, match=r"\[signal\] mod"):
        load_config(text=src.replace('mod = "psk"', 'mod = "apsk"'))      # M = 4 для APSK недопустим
    router = (CFG / "router.toml").read_text()
    with pytest.raises(ValueError, match="carriers"):
        load_config(text=router.replace("{f_GHz = 29.6}", '{f_GHz = 29.6, mod = "qam"}', 1))


def test_config_mod_fields(tmp_path):
    src = (CFG / "default.toml").read_text()
    src = src.replace('mod = "psk"', 'mod = "apsk"').replace("M = 4\n", "M = 16\n", 1)
    p = tmp_path / "c.toml"
    p.write_text(src)
    cfg = load_config(p)
    assert cfg.sim.mod == "apsk" and cfg.sim.M == 16
    assert load_config(CFG / "default.toml").sim.mod == "psk"
    assert Carrier(30.0).mod is None


def test_config_carrier_mod():
    router = (CFG / "router.toml").read_text()
    src = router.replace("{f_GHz = 29.6}", '{f_GHz = 29.6, M = 16, mod = "apsk"}', 1)
    cfg = load_config(text=src)
    assert [c.mod for c in cfg.plan.carriers] == ["apsk", None, None, None]
    assert cfg.plan.carriers[0].M == 16
