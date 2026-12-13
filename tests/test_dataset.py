"""Генератор размеченных наборов данных: развёртка спецификации, запись сценария, куски на диске, CLI.

Генерация — только на configs/dataset_smoke.toml (в tmp_path).
"""
import json
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

import conftest
from mwp_converter.analytic import envelope_model
from mwp_converter.dataset import cli, record
from mwp_converter.dataset.record import (LINE_NAMES, NB_NAMES, NC_NAMES, build_config, ci_labels, line_col,
                                          make_record, slug)
from mwp_converter.interference import ci_runs, static_imp
from mwp_converter.dataset.spec import build_plan, load_spec, scenarios
from mwp_converter.dataset.writer import _run, generate, shard_paths

CFG = conftest.ROOT / "configs"
# допуски: ×2,5 от измеренной максимальной |nc − nb| на контрольных строках smoke (nb — по мощности разности отсчётов
# приёмника), дБ: 0,90; 1,06; 1,04; 0,92; 1,03; 2,14 (docs/model_ru.md). Запись smoke — 128 символов, поэтому разности
# заметные; тест ловит грубые ошибки (знак, единицы, сдвиг профиля)
TOL_NBNC = {"input C/N + NF": 2.3, "RIN + linewidth": 2.7, "PD shot + thermal": 2.6, "amplifier after PD": 2.3,
            "EDFA ASE": 2.6, "LO phase noise (synth)": 5.3}

# ветка с замеренными P0…P3, ACI: (K, β_m, P0, P1, P2, P3, ACI, ожидаемая ci_note,
# ожидаемые ci_dB / ci_aci_dB / ci_imd_dB, None — NaN)
CI_CASES = [
    (4, 1.1, 2.195e-23, 3.839e-15, 1.477e-17, 6.894e-22, 6.674e-20, "", (24.1, 47.6, 24.2)),
    (4, 1.1, 1.652e-15, 6.461e-15, 1.493e-15, 1.650e-15, 0.0, "p0", (None, None, None)),
    (3, 0.1, 4.846e-23, 3.988e-17, 8.932e-23, 5.673e-23, 3.309e-23, "p0", (None, None, None)),
    (2, 0.3317, 1.684e-23, 1.060e-16, 1.142e-21, 2.138e-23, 1.999e-22, "aci_floor", (49.7, None, None)),
    (2, 0.3317, 4.050e-24, 5.437e-16, 6.962e-21, 2.238e-22, 9.669e-21, "split", (48.9, None, None)),
]


@pytest.fixture(scope="module")
def smoke():
    return load_spec(CFG / "dataset_smoke.toml")


@pytest.fixture(scope="module")
def smoke_dir(tmp_path_factory, smoke):
    out = tmp_path_factory.mktemp("smoke")
    res = generate(smoke, out, workers=1, log=lambda *_: None)
    assert res["computed"] == res["shards"] == 3                # 11 сценариев по 5 в куске
    return out


def _read_shard(out, n):
    import h5py
    import pandas as pd

    p_sig, p_lite = shard_paths(out, n)
    df = pd.read_parquet(p_lite)
    sig = {}
    with h5py.File(p_sig) as f:
        for sid in f:
            sig[sid] = {k: f[sid][k][()] for k in f[sid]}
    return df, sig


def test_scenarios_deterministic(smoke):
    a, b = scenarios(smoke), scenarios(smoke)
    assert a == b
    assert json.loads(json.dumps(a)) == a                      # сценарий — чистый JSON
    assert scenarios(smoke, limit=5) == a[:5]                  # префикс не зависит от limit
    assert len({s["scenario_id"] for s in a}) == len(a)
    assert {s["layer"] for s in a} >= {"distinct"}              # блок «различимость» присутствует


def test_v1_shares_and_band_fit():
    spec = load_spec(CFG / "dataset_v1.toml")
    scs = scenarios(spec, limit=2000)
    assert len(scs) == 2000
    fam = Counter(s["family"] for s in scs)
    want = {f["name"]: f["share"] for f in spec["family"]}
    for k, v in want.items():
        assert abs(fam[k] / 2000 - v) < 0.03, (k, fam[k] / 2000)
    lay = Counter(s["layer"] for s in scs)
    for k, v in {"healthy": 0.40, "single": 0.45, "multi": 0.15}.items():
        assert abs(lay[k] / 2000 - v) < 0.03, (k, lay[k] / 2000)
    # сочетания, не помещающиеся в диапазон несущих семейства, отбракованы; шаг не меньше 1,33 R_s
    rng_ = {f["name"]: f["carriers_GHz"] for f in spec["family"]}
    for s in scs:
        p = s["plan"]
        fc = [c["f_GHz"] for c in p["carriers"]]
        lo, hi = rng_[p["family"]]
        assert min(fc) - (1 + p["alpha"]) * p["Rs"] / 2 >= lo - 1e-9
        assert max(fc) + (1 + p["alpha"]) * p["Rs"] / 2 <= hi + 1e-9
        if p["K"] > 1:
            assert min(np.diff(fc)) >= 1.33 * p["Rs"] - 1e-3


def test_v1_plan_check_flag_matches_out_lines():
    spec = load_spec(CFG / "dataset_v1.toml")
    for s in scenarios(spec, limit=300):
        p = s["plan"]
        out = {r["channel"] - 1 for r in build_plan(p).check(p["Rs"], p["alpha"]) if r["level"] == "out"}
        assert out == {i for i, v in enumerate(p["out_lines"]) if v}


def test_record_fields(smoke_dir, smoke):
    scs = scenarios(smoke)
    df, sig = _read_shard(smoke_dir, 0)
    s0 = scs[0]
    N = s0["plan"]["N"]
    assert len(df) == sum(s["plan"]["N"] for s in scs[:5])
    row = df.iloc[0]
    assert row.scenario_id == s0["scenario_id"] and row.sps % 64 == 0 and row.sps % row.sps_rec == 0
    assert 16 <= row.sps_rec <= 64 and (row.sps_rec & (row.sps_rec - 1)) == 0
    for col in ("evm_pct", "snr_evm_dB", "env_ci_dB", "env_ci_imd_dB", "dc_A", "fs_Hz", "spec_hash", "sim_version",
                "main_cause", "active", "inverted", "plan_out", "carriers_GHz", "t_sec"):
        assert col in df.columns, col
    for nm in NC_NAMES:
        assert f"nc_{slug(nm)}" in df.columns
    for nm in NB_NAMES:
        assert f"nb_{slug(nm)}" in df.columns
        assert nm == "distortion floor" or f"nb_evm_{slug(nm)}" in df.columns
    for col in ("ci_dB", "ci_aci_dB", "ci_imd_dB", "ci_lo_dB", "ci_note", "nc_approx", "ctl_cni_dB", "env_ci_aci_dB"):
        assert col in df.columns, col
    for nm in LINE_NAMES:
        assert line_col(nm) in df.columns, nm
    assert len({line_col(nm) for nm in LINE_NAMES}) == len(LINE_NAMES)
    assert json.loads(row.scenario_json) == s0                 # все истинные параметры плана и сценария
    assert len(np.asarray(row.psd_wide)) == 4096 and len(np.asarray(row.psd_band)) == 1024
    n_sym = s0["n_sym"]
    assert len(row.symbols_re) == len(row.symbols_im) == s0["plan"]["K"] * n_sym
    g = sig[s0["scenario_id"]]
    n_rec = n_sym * int(row.sps_rec)
    assert g["x"].shape == (n_rec,) and g["x"].dtype == np.complex64
    assert g["y_pre"].shape == (N, n_rec) and g["y_pre"].dtype == np.complex64
    assert g["y_sym"].shape == (N, n_sym - 64) and g["y_sym"].dtype == np.complex64
    assert g["y_idx"].tolist() == list(range(32, n_sym - 32))
    # инверсия: ветка со вторым гетеродином выше — признак в метках, y_pre не сопряжён
    assert set(df.inverted) <= {True, False}
    assert np.asarray(row.psd_wide).dtype == np.float32 and np.asarray(row.psd_band).dtype == np.float32
    import h5py

    with h5py.File(shard_paths(smoke_dir, 0)[0]) as f:
        assert json.loads(f[s0["scenario_id"]].attrs["scenario_json"]) == s0
    # контрольные сценарии: разностные метки заполнены, остальные — NaN
    ctl = df[df.control]
    assert len(ctl) and ctl.ctl_cni_dB.notna().all() and ctl.nb_distortion_floor.notna().all()
    assert df[~df.control].ctl_cni_dB.isna().all()
    # bias2_err: при |bias2_err| <= 1 % формулы шума считаются при bias2_err = 0 (признак в метке), при большем — NaN
    small = df[(df.bias2_err.abs() <= 0.01) & (df.bias2_err != 0)]
    assert len(small) and small.nc_bias2_zeroed.all() and small.nc_rin_linewidth.notna().all()
    large = df[df.bias2_err.abs() > 0.01]
    assert not large.nc_bias2_zeroed.any() and large.nc_rin_linewidth.isna().all()
    # слои и значения main_cause согласованы
    assert (df[df.layer == "healthy"].main_cause.isin(["healthy", "plan_out"])).all()


def test_two_runs_bitwise_identical(smoke_dir, smoke, tmp_path):
    res = generate(smoke, tmp_path, workers=2, limit=5, log=lambda *_: None)
    assert res["computed"] == 1
    d0, s0 = _read_shard(smoke_dir, 0)
    d1, s1 = _read_shard(tmp_path, 0)
    import pandas as pd

    arr = ("psd_wide", "psd_band", "symbols_re", "symbols_im", "carriers_GHz", "loss_dB")
    cols = [c for c in d0.columns if c not in ("t_sec", "t_cpu_sec")]
    pd.testing.assert_frame_equal(d0[[c for c in cols if c not in arr]], d1[[c for c in cols if c not in arr]])
    for c in arr:
        assert all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(d0[c], d1[c])), c
    assert s0.keys() == s1.keys()
    for sid in s0:
        for k in s0[sid]:
            assert np.array_equal(s0[sid][k], s1[sid][k]), (sid, k)


def test_resume_skips_done_shards(smoke_dir, smoke):
    res = generate(smoke, smoke_dir, workers=1, log=lambda *_: None)
    assert (res["computed"], res["skipped"]) == (0, 3)
    p_sig, p_lite = shard_paths(smoke_dir, 2)
    keep = shard_paths(smoke_dir, 0)[1].stat().st_mtime_ns
    p_lite.unlink()                                             # кусок без lite считается неготовым
    res = generate(smoke, smoke_dir, workers=1, log=lambda *_: None)
    assert (res["computed"], res["skipped"]) == (1, 2)
    assert p_lite.exists() and shard_paths(smoke_dir, 0)[1].stat().st_mtime_ns == keep
    assert not list(smoke_dir.rglob("*.tmp"))


def test_resume_limit_and_spec_change(smoke, tmp_path):
    log = []
    res = generate(smoke, tmp_path, workers=1, limit=7, log=log.append)     # неполный хвост куска не пишется
    assert (res["shards"], res["computed"]) == (1, 1) and any("целые куски" in m for m in log)
    assert not shard_paths(tmp_path, 1)[1].exists()
    res = generate(smoke, tmp_path, workers=1, log=lambda *_: None)           # дорасчёт: кусок 0 пропущен, 1 и 2 посчитаны
    assert (res["computed"], res["skipped"]) == (2, 1)
    # другая спецификация (другой хэш) в том же каталоге — ошибка, а не тихий пропуск
    other = json.loads(json.dumps(smoke))
    other["dataset"]["note"] = "x"
    with pytest.raises(ValueError, match="другой спецификации"):
        generate(other, tmp_path, workers=1, log=lambda *_: None)
    # кусок другого состава — ошибка
    with pytest.raises(ValueError, match="другого состава"):
        generate(smoke, tmp_path, workers=1, scenarios=scenarios(smoke)[1:], log=lambda *_: None)


def test_nb_nc_comparable(smoke_dir):
    """`nb_*` — вклад источника (−10 lg Δ(1/SNR) к полу), как `nc_*`; на контрольных строках smoke разность измерена."""
    import pandas as pd

    df = pd.concat([_read_shard(smoke_dir, n)[0] for n in range(3)])
    c = df[df.control]
    worst = {}
    for n in NC_NAMES:
        d = (c[f"nc_{slug(n)}"] - c[f"nb_{slug(n)}"]).abs().dropna()
        assert len(d) > 0, n
        worst[n] = float(d.max())
    for n, v in worst.items():
        assert v < TOL_NBNC[n], (n, v)


@pytest.mark.parametrize("case", CI_CASES)
def test_ci_labels_rules(case):
    """Правила NaN и `ci_note` на замеренных ветках (чистая функция, симулятор не нужен)."""
    K, beta_m, P0, P1, P2, P3, aci, note, want = case
    r = ci_labels(dict(P0=P0, P1=P1, P2=P2, P3=P3, ACI=aci, ci_lo_dB=80.0), K, beta_m)
    assert r["ci_note"] == note and r["ci_lo_dB"] == 80.0
    for key, w in zip(("ci_dB", "ci_aci_dB", "ci_imd_dB"), want):
        assert np.isnan(r[key]) if w is None else abs(r[key] - w) < 0.06, (key, r[key], w)


def test_ci_labels_k1_and_c0():
    r = dict(P0=1e-23, P1=1e-15, P2=1e-17, P3=1e-21, ACI=1e-19, ci_lo_dB=80.0)
    k1 = ci_labels(r, 1, 0.33)
    assert k1["ci_note"] == "k1" and np.isnan([k1["ci_dB"], k1["ci_aci_dB"], k1["ci_imd_dB"]]).all()
    c0 = ci_labels(dict(r, P1=1e-17), 4, 0.33)
    assert c0["ci_note"] == "c0" and np.isnan(c0["ci_dB"])


def test_ci_label_matches_ci_runs_and_nan_has_reason(smoke_dir, smoke):
    """`ci_dB` записи — результат `ci_runs(static_imp)` в пределах правил NaN; без метки всегда есть причина."""
    import pandas as pd

    df = pd.concat([_read_shard(smoke_dir, n)[0] for n in range(3)])
    assert (df.ci_dB.notna() | (df.ci_note != "")).all()
    assert (df.ci_note.isin(["k1", "c0", "p0"]) <= df.ci_dB.isna()).all()      # при k1, c0, p0 метки C/I нет
    row = df[df.ci_dB.notna()].iloc[0]
    sc = next(s for s in scenarios(smoke) if s["scenario_id"] == row.scenario_id)
    cfg = build_config(sc)
    r = ci_runs(cfg, int(row.branch), imp=static_imp(cfg.imp), split=True)
    want = ci_labels(r, cfg.plan.K, cfg.sim.beta_m)
    assert want["ci_note"] == row.ci_note and abs(want["ci_dB"] - row.ci_dB) < 1e-9
    assert abs(r["ci_dB"] - row.ci_dB) < 1e-6 or r["ci_dB"] >= 99.9           # потолок 100 дБ у `ci_runs`


def test_explicit_scenarios_file(smoke, tmp_path):
    scs = scenarios(smoke, limit=3)
    f = tmp_path / "list.json"
    f.write_text(json.dumps(scs[1:3]))
    out = tmp_path / "out"
    cli.main(["generate", "--spec", str(CFG / "dataset_smoke.toml"), "--out", str(out), "--workers", "1",
              "--scenarios", str(f)])
    df, sig = _read_shard(out, 0)
    assert set(df.scenario_id) == {s["scenario_id"] for s in scs[1:3]}
    assert set(sig) == set(df.scenario_id)


def test_cli_list_and_report(smoke_dir, capsys):
    cli.main(["list", "--spec", str(CFG / "dataset_smoke.toml")])
    out = capsys.readouterr().out
    assert "сценариев 11" in out and "семейства:" in out
    cli.main(["report", "--out", str(smoke_dir), "--spec", str(CFG / "dataset_smoke.toml")])
    out = capsys.readouterr().out
    assert "процессорное время на сценарий" in out and "оценка полной генерации по замеру" in out and "различимость источников" in out and "laser_power" in out


def _synthetic_labels(n_control, approx):
    """Синтетическая таблица для `_report_labels` без симулятора: n_control контрольных строк, nc_approx = approx."""
    import pandas as pd

    rows = []
    for i in range(n_control):
        r = {"control": True, "family": "S1", "nc_approx": approx}
        for n in NC_NAMES:
            r[f"nc_{slug(n)}"] = 10.0
            r[f"nb_{slug(n)}"] = 10.0
        rows.append(r)
    cols = ["control", "family", "nc_approx"] + [f"{k}_{slug(n)}" for k in ("nc", "nb") for n in NC_NAMES]
    return pd.DataFrame(rows, columns=cols)


@pytest.mark.parametrize("n_control, approx", [(0, "")])
def test_report_labels_no_data(n_control, approx, capsys):
    """Нет контрольных строк: отчёт не падает, «нет данных», итог не «выполнено»."""
    cli._report_labels(_synthetic_labels(n_control, approx))
    out = capsys.readouterr().out
    assert out.count("нет данных") >= len(NC_NAMES)
    last = [ln for ln in out.splitlines() if "согласие формул и разностных меток" in ln][0]
    assert "нет данных" in last and "выполнено" not in last.replace("не выполнено", "")


def test_report_labels_all_approx(capsys):
    """Все контрольные строки исключены по nc_approx: ошибка печатается вне вердикта, итог — «нет данных» и список приближений."""
    cli._report_labels(_synthetic_labels(3, ",".join(slug(n) for n in NC_NAMES)))
    out = capsys.readouterr().out
    assert out.count("приближение, вне вердикта") == len(NC_NAMES)
    last = [ln for ln in out.splitlines() if "согласие формул и разностных меток" in ln][0]
    assert "нет данных" in last and "вне вердикта (приближение)" in last
    assert "выполнено" not in last.replace("не выполнено", "")


def test_report_labels_lo_approx(capsys):
    """Все контрольные строки помечены приближением только по ФШ гетеродина: он вне вердикта, остальные оценены."""
    lo = "LO phase noise (synth)"
    cli._report_labels(_synthetic_labels(3, slug(lo)))
    out = capsys.readouterr().out
    last = [ln for ln in out.splitlines() if "согласие формул и разностных меток" in ln][0]
    assert last.endswith("выполнено; вне вердикта (приближение): " + lo)
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith(f"  {lo}:"))
    assert "приближение, вне вердикта" in lines[k + 1] and "доля |d| ≤ 1 дБ 100 %" in lines[k + 1]


def test_report_labels_ok(capsys):
    """Контроль: при данных по всем источникам и нулевых разностях итог — «выполнено»."""
    cli._report_labels(_synthetic_labels(3, ""))
    last = [ln for ln in capsys.readouterr().out.splitlines() if "согласие формул и разностных меток" in ln][0]
    assert last.endswith("выполнено") and "нет данных" not in last


def _ideal(cfg):
    """Идеальный вариант конфига (без шумов и неидеальностей, идеальные компоненты) — для сверки с огибающей моделью."""
    from dataclasses import replace

    from mwp_converter.params import Components, Impairments

    return replace(cfg, imp=Impairments(), comps=Components(bpf=cfg.comps.bpf))


@pytest.mark.parametrize("fam", ["S1", "S2"])
def test_y_pre_matches_envelope_model(smoke, monkeypatch, fam):
    # остаток y_pre по МНК: коэффициент · огибающая модель (+ сопряжение при инверсии) + линии гетеродина в полосе записи
    monkeypatch.setattr(record, "build_config", lambda sc: _ideal(build_config(sc)))
    sc = next(s for s in scenarios(smoke) if s["family"] == fam and s["layer"] != "distinct")
    sc = dict(sc, control=False)
    rec = make_record(sc)
    plan = build_plan(sc["plan"])
    row = rec["labels"][0]
    fs_rec = row["sps_rec"] * row["Rs_GBd"] * 1e9
    x = rec["x"].astype(complex)
    y = rec["y_pre"][0].astype(complex)
    env = envelope_model(x, sc["params"]["beta_m"])
    inv = row["inverted"]
    ref = np.conj(env) if inv else env
    t = np.arange(len(y)) / fs_rec
    fi, f_cen = plan.f_lo_GHz[0], row["f_cen_out_GHz"]
    cols = [ref]
    for n in range(13):                                         # линии гетеродина n·f_i, попавшие в полосу записи
        d = (n * fi - f_cen) * 1e9
        if abs(d) < fs_rec / 2:
            cols.append(np.exp(2j * np.pi * d * t))
    A = np.stack(cols, 1)[len(y) // 20:-len(y) // 20]
    b = y[len(y) // 20:-len(y) // 20]
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    res_dB = 10 * np.log10(np.sum(np.abs(b - A @ w) ** 2) / np.sum(np.abs(w[0] * A[:, 0]) ** 2))
    assert res_dB < -40


def test_core_does_not_import_h5py():
    code = ("import sys, mwp_converter, mwp_converter.dataset.spec, mwp_converter.dataset.record, "
            "mwp_converter.dataset.cli; print('h5py' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=conftest.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def _die_in_worker(_):
    """Функция для теста: исполнитель аварийно завершается (как при OOM-killer)."""
    import os

    os._exit(1)


def test_run_broken_worker_raises():
    with pytest.raises(RuntimeError, match="аварийно"):
        list(_run(_die_in_worker, [1, 2], workers=2))


def test_machine_memory(monkeypatch):
    from mwp_converter.dataset import writer

    m = writer.machine_memory_GB()
    assert m is None or m > 0

    def _bad_sysconf(_):
        raise ValueError("нет данных")

    def _bad_read(self, *a, **k):
        raise OSError("нет файла")

    monkeypatch.setattr(writer.os, "sysconf", _bad_sysconf)
    monkeypatch.setattr(writer.Path, "read_text", _bad_read)
    assert writer.machine_memory_GB() is None                  # ни один источник не прочитался — не падает


def test_mem_limit_source(smoke, monkeypatch):
    from mwp_converter.dataset import writer

    class _Stop(Exception):
        pass

    def _stop(*_):
        raise _Stop

    monkeypatch.setattr(writer, "_run", _stop)                  # расчёт сценариев не нужен: проверяем только лог оценки
    scs = scenarios(smoke)[:5]
    log = []
    with pytest.raises(_Stop):
        generate(smoke, "unused", workers=1, scenarios=scs, log=log.append)
    assert any("[estimate] mem_limit_GB" in m and "порог памяти 24 ГБ" in m for m in log)
    other = json.loads(json.dumps(smoke))
    del other["estimate"]["mem_limit_GB"]
    monkeypatch.setattr(writer, "machine_memory_GB", lambda: 1.0)
    log = []
    with pytest.raises(_Stop):
        generate(other, "unused", workers=1, scenarios=scs, log=log.append)
    assert any("ВНИМАНИЕ" in m and "память машины" in m for m in log)


def test_record_platform(smoke_dir):
    df, _ = _read_shard(smoke_dir, 0)
    info = json.loads(df["platform"].iloc[0])
    assert set(info) == {"cpu", "machine", "system", "python", "numpy", "scipy"}
    assert info["numpy"] == np.__version__


def test_v1_pilot_matches_v1():
    v1, pilot = load_spec(CFG / "dataset_v1.toml"), load_spec(CFG / "dataset_v1_pilot.toml")
    for sec in set(v1) | set(pilot):
        if sec in ("dataset", "distinguish"):
            continue
        assert v1.get(sec) == pilot.get(sec), sec
    skip = ("n_plans", "control_fraction", "shard_size")
    assert {k: v for k, v in v1["dataset"].items() if k not in skip} == \
           {k: v for k, v in pilot["dataset"].items() if k not in skip}
    assert len(scenarios(pilot)) == 294
