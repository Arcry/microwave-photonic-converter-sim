"""Рисунки и страница для созвездий APSK: SER вместо BER, таблица с прочерками, mod у несущей на странице."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import conftest
from helpers import CFG
from mwp_converter import params, plots
from mwp_converter.params import load_config, quick

APP = str(conftest.ROOT / "app.py")


def _apsk_text():
    """Текст default.toml с одной несущей 16APSK."""
    return (CFG / "default.toml").read_text().replace('mod = "psk"', 'mod = "apsk"', 1).replace("M = 4\n", "M = 16\n", 1)


def _router_text():
    """Текст router.toml: несущая 1 — 16APSK, остальные PSK."""
    return (CFG / "router.toml").read_text().replace("{f_GHz = 29.6}", '{f_GHz = 29.6, M = 16, mod = "apsk"}', 1)


def apsk_cfg():
    return quick(load_config(text=_apsk_text()))


def _fig(n, cfg):
    out = plots.FIGURES[n](cfg, True)
    plots.plt.close("all")
    return out


def _page(monkeypatch, text, cfg_name):
    orig = params.load_config
    monkeypatch.setattr(params, "load_config", lambda *a, **k: orig(text=text))
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    at.selectbox(key="cfg_choice").select(cfg_name).run()
    assert not at.exception
    return at


def test_fig9_apsk_ser():
    rows = _fig(9, apsk_cfg())[1]
    assert len(rows) == 2
    for r in rows:
        assert 0.0 <= r[7] <= 1.0
        assert r[4] is None and r[5] is None and r[6] is None


def test_fig9_psk_ber():
    rows = _fig(9, quick(load_config(CFG / "default.toml")))[1]
    for r in rows:
        assert isinstance(r[4], float) and r[7] is None


def test_fig1_passes_mod(monkeypatch):
    calls = []
    orig = plots.make_psk_baseband

    def spy(*a, **k):
        calls.append((a, k))
        return orig(*a, **k)

    monkeypatch.setattr(plots, "make_psk_baseband", spy)
    _fig(1, apsk_cfg())
    a, k = calls[0]
    assert a[0] == 16 and (a[6] if len(a) > 6 else k["mod"]) == "apsk"


def test_fig3_apsk_skips_3fc():
    figs, rows = _fig(3, apsk_cfg())
    assert [n for n, _ in figs] == ["fig3_constellations", "fig3b_triple_phase"]
    assert sum(r[0] == "fig3" for r in rows) == 3
    b = [r for r in rows if r[0] == "fig3b"]
    assert len(b) == 3
    assert all(isinstance(r[4], float) and r[7] is None for r in b)


def test_fig6_apsk_ser_label():
    figs, _ = plots.FIGURES[6](apsk_cfg(), True)
    try:
        assert figs[0][1].axes[1].get_ylabel() == "SER"
    finally:
        plots.plt.close("all")


def test_fig12_apsk_header():
    lines = _fig(12, apsk_cfg())[2]
    assert "SER" in lines[0] and "BER" in lines[0]


def test_table_lines():
    rows = _fig(9, apsk_cfg())[1] + _fig(9, quick(load_config(CFG / "default.toml")))[1]
    lines = plots.table_lines(rows)
    assert len(lines) == len(rows) + 1 and "SER" in lines[0]
    w = lines[1].split()
    assert w[-2] == "-" and w[-4] == "-" and w[-1] != "-"                  # APSK: прочерк в обеих колонках BER, SER — число
    assert lines[-1].split()[-1] == "-" and "e" in lines[-1].split()[-4]    # PSK: BER в формате e, SER — прочерк
    assert plots.table_lines([("figX", "empty", 1.0, None, None, None, None, None)])


def test_err_stats():
    assert plots.err_stats({"ser": 0.25, "rx_norm": np.zeros(8)}) == ("SER", 0.25, 2, 8)
    assert plots.err_stats({"ber_mc": 0.5, "n_err": 4, "n_bits": 8}) == ("BER", 0.5, 4, 8)


def test_page_apsk(monkeypatch):
    at = _page(monkeypatch, _apsk_text(), "default")
    for p in ("k", "BPF", "m(t)"):
        at.radio(key="ptype").set_value(p).run()
        assert not at.exception, p
        if p == "BPF":
            assert any("SER =" in m.value for m in at.markdown)
    assert any("SER" in getattr(d.value, "columns", []) for d in at.dataframe)


def test_page_mixed_plan(monkeypatch):
    at = _page(monkeypatch, _router_text(), "router")
    assert not at.exception
    assert list(at.session_state["_carriers_base"]["mod"]) == ["apsk", "psk", "psk", "psk"]
    tbl = next(d.value for d in at.dataframe if "SER" in getattr(d.value, "columns", []))
    assert not pd.isna(tbl["SER"][0]) and pd.isna(tbl["BER"][0])
    for i in (1, 2, 3):
        assert not pd.isna(tbl["BER"][i]) and pd.isna(tbl["SER"][i])


def test_page_invalid_pair(monkeypatch):
    at = _page(monkeypatch, _apsk_text(), "default")
    at.session_state["carriers_ed"] = {"edited_rows": {0: {"M": 8}}, "added_rows": [], "deleted_rows": []}
    at.run()
    assert not at.exception
    assert at.error and "Invalid" in at.error[0].value


@pytest.mark.slow
def test_all_figures_apsk():
    cfg = apsk_cfg()
    rows = []
    for n in plots.FIGURES:
        rows += _fig(n, cfg)[1]
    assert plots.table_lines(rows)
