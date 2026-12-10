"""Бюджет шумов: сумма 1/SNR против всех источников сразу."""

import numpy as np
import pytest

from mwp_converter.budget import noise_budget
from mwp_converter.params import load_config, quick
import conftest


def test_sum_vs_all():
    cfg = quick(load_config(conftest.ROOT / "configs" / "realistic.toml"))
    rows = {r["name"]: r for r in noise_budget(cfg, 0, 20.0)}
    assert set(rows) >= {"distortion floor", "input C/N + NF", "EDFA ASE", "all sources", "sum of 1/SNR",
                         "LO phase noise (synth)", "LO phase noise (DVB-S2, ref.)", "drivers (OIP3, HD2)",
                         "bias drift (1 draw)"}
    assert rows["LO phase noise (DVB-S2, ref.)"]["snr_dB"] < rows["LO phase noise (synth)"]["snr_dB"]
    assert abs(rows["sum of 1/SNR"]["snr_dB"] - rows["all sources"]["snr_dB"]) < 1.5
    assert rows["input C/N + NF"]["snr_dB"] < rows["distortion floor"]["snr_dB"]
    assert all(r["snr_dB"] <= rows["distortion floor"]["snr_dB"] + 0.5 for r in rows.values()
               if r["name"] != "distortion floor")


def test_delta_inv_wave_and_sources():
    """Эталон `delta_inv_wave` (мощность разности отсчётов приёмника) и параметр `sources` (realistic, quick).

    Измерено: у входного C/N −10·lg(delta_inv_wave) и −10·lg(delta_inv) расходятся на 0,02 дБ (у слабых источников
    — до 0,3 дБ, у драйверов — на порядки: в разности EVM остаётся перекрёстный член).
    """
    cfg = quick(load_config(conftest.ROOT / "configs" / "realistic.toml"))
    two = ("input C/N + NF", "RIN + linewidth")
    rows = noise_budget(cfg, 0, 20.0, sources=two)
    assert [r["name"] for r in rows] == ["distortion floor", *two, "all sources", "sum of 1/SNR"]
    assert all("delta_inv_wave" in r for r in rows)
    assert rows[0]["delta_inv_wave"] == 0.0
    cn = rows[1]
    assert -10 * np.log10(cn["delta_inv_wave"]) == pytest.approx(-10 * np.log10(cn["delta_inv"]), abs=0.06)
    assert rows[-1]["delta_inv_wave"] == pytest.approx(rows[1]["delta_inv_wave"] + rows[2]["delta_inv_wave"], rel=1e-12)
    full = noise_budget(cfg, 0, 20.0)
    assert all("delta_inv_wave" in r for r in full)
    assert [r["name"] for r in full][:2] == ["distortion floor", "input C/N + NF"]   # прежний состав и порядок
    with pytest.raises(ValueError):
        noise_budget(cfg, 0, 20.0, sources=("нет такого",))
