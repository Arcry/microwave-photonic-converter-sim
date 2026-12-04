"""CLI генератора: mwp-dataset list | generate | report."""
import argparse
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

from .record import NB_NAMES, NC_NAMES, build_config, estimate, slug
from .spec import SOURCES, load_spec, scenarios as expand, spec_hash


def _shares(counter, total):
    return ", ".join(f"{k}: {v} ({100 * v / total:.1f} %)" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])))


def cmd_list(a):
    """Число сценариев и сводка по семействам и слоям; ничего не считает."""
    spec = load_spec(a.spec)
    scs = expand(spec)
    main = [s for s in scs if s["layer"] != "distinct"]
    plans = {s["plan_id"]: s["plan"] for s in main}
    print(f"спецификация {a.spec}, хэш {spec_hash(spec)}")
    print(f"сценариев {len(scs)} (основных {len(main)}, различимость {len(scs) - len(main)}), планов {len(plans)}")
    print("семейства:", _shares(Counter(s["family"] for s in main), len(main)))
    print("слои:", _shares(Counter(s["layer"] for s in main), len(main)))
    print("K (по сценариям):", _shares(Counter(s["plan"]["K"] for s in main), len(main)))
    print("N (по сценариям):", _shares(Counter(s["plan"]["N"] for s in main), len(main)))
    print("R_s, ГБод (по сценариям):", _shares(Counter(s["plan"]["Rs"] for s in main), len(main)))
    n_out = sum(1 for p in plans.values() if any(p["out_lines"]))
    print(f"планов с флагом out: {n_out} ({100 * n_out / len(plans):.1f} %)")
    print(f"контрольных сценариев: {sum(s['control'] for s in main)} ({100 * sum(s['control'] for s in main) / len(main):.1f} %)")
    core_h, peak = estimate(spec, scs)
    print(f"оценка: {core_h:.1f} ядро-часов, пик памяти сценария {peak:.1f} ГБ")


def cmd_generate(a):
    """Генерация кусков (с возобновлением)."""
    from .writer import generate

    spec = load_spec(a.spec)
    scs = None
    if a.scenarios:
        scs = json.loads(Path(a.scenarios).read_text())
    res = generate(spec, a.out, workers=a.workers, limit=a.limit, scenarios=scs)
    print(f"готово: кусков {res['shards']}, посчитано {res['computed']}, пропущено {res['skipped']}")


def _pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(q / 100 * len(v))) - 1)] if v else float("nan")


def _measured_estimate(df, spec):
    """Оценка полной генерации по замеру: ядро-секунды на миллион отсчётов (ветки × длина записи), раздельно для
    контрольных и остальных сценариев, и пересчёт на сценарии спецификации. Память — по `[estimate]` спецификации."""
    sc = df.drop_duplicates("scenario_id")
    ns = sc.N * sc.n_sym * sc.sps / 1e6
    rate = {}
    for ctl in (False, True):
        m = sc.control == ctl
        if m.any() and ns[m].sum() > 0:
            rate[ctl] = float(sc.t_cpu_sec[m].sum() / ns[m].sum())
    if False not in rate:
        return None
    rate.setdefault(True, rate[False] * spec["estimate"]["control_factor"])
    print("\nзамер: ядро-секунд на миллион отсчётов (ветки × длина записи): "
          + ", ".join(f"{'контрольные' if k else 'остальные'} {v:.2f}" for k, v in sorted(rate.items())))
    scs = expand(spec)
    tot = 0.0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Оценка памяти")
        for s_ in scs:
            c = build_config(s_)
            tot += c.plan.N * c.sim.n_sym * int(c.sim.SpS) / 1e6 * rate[bool(s_["control"])]
    _, peak = estimate(spec, scs)
    print(f"оценка полной генерации по замеру: {tot / 3600:.1f} ядро-часов (сценариев {len(scs)}); "
          f"пик памяти сценария по формуле спецификации {peak:.1f} ГБ (память в прогоне не измерялась)")


def cmd_report(a):
    """Сводка по записанному набору: время, объём, расхождение меток, различимость источников, оценка полной генерации."""
    import numpy as np
    import pandas as pd

    out = Path(a.out)
    files = sorted((out / "lite").glob("shard_*.parquet"))
    if not files:
        print("кусков нет")
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    sc = df.drop_duplicates("scenario_id")
    print(f"кусков {len(files)}, сценариев {len(sc)}, строк (ветка) {len(df)}, объём на диске {size / 1e9:.3f} ГБ")
    print("\nпроцессорное время на сценарий, с (среднее / медиана / макс; включает потоки библиотек):")
    for (fam, ctl), g in sc.groupby(["family", "control"]):
        print(f"  {fam}{' контрольные' if ctl else ''}: {g.t_cpu_sec.mean():.1f} / {g.t_cpu_sec.median():.1f} / "
              f"{g.t_cpu_sec.max():.1f} (n = {len(g)}); стенное время в среднем {g.t_sec.mean():.1f}")
    print(f"  всего ядро-часов: {sc.t_cpu_sec.sum() / 3600:.2f}")
    if a.spec:
        _measured_estimate(df, load_spec(a.spec))
    c = df[df.control]
    print("\nрасхождение аналитических и разностных меток, дБ (|разность|; контрольные строки):")
    pairs = [("C/IMD (огибающая / ci_runs)", "env_ci_imd_dB", "ctl_ci_imd_dB")]
    pairs += [(f"вклад в SNR: {n}", f"nc_{slug(n)}", f"nb_{slug(n)}") for n in NC_NAMES if n in NB_NAMES]
    for name, ca, cb in pairs:
        d = (c[ca] - c[cb]).abs().dropna().tolist()
        if d:
            print(f"  {name}: p50 {_pct(d, 50):.2f}, p95 {_pct(d, 95):.2f}, доля ≤ 0,5 дБ {100 * np.mean([v <= 0.5 for v in d]):.0f} % (n = {len(d)})")
        else:
            print(f"  {name}: нет данных")
    print("\nразличимость источников: изменение наблюдаемого на краю диапазона относительно номинала, дБ (худшая ветка):")
    z = df[df.layer == "distinct"]
    if z.empty:
        print("  блока различимости нет")
        return
    nom_all = z[z.distinct_point == "nominal"]      # номинал общий для всех источников
    print(f"  {'источник':12} {'EVM':>7} {'пост.сост.':>11} {'полка':>7} {'линии':>7}")
    for src in SOURCES:
        edge_all = z[(z.distinct_source == src) & (z.distinct_point == "edge")]
        if edge_all.empty or nom_all.empty:
            continue
        worst = [0.0, 0.0, 0.0, 0.0]
        for b, edge in edge_all.groupby("branch"):
            nom = nom_all[nom_all.branch == b]
            if nom.empty:
                continue
            wn, we = np.mean(np.stack(nom.psd_wide), 0), np.mean(np.stack(edge.psd_wide), 0)
            top = np.argsort(wn)[-20:]                      # 20 сильнейших линий номинала
            bn, be = np.stack(nom.psd_band), np.stack(edge.psd_band)
            obs = [20 * np.log10(edge.evm_pct.mean() / nom.evm_pct.mean()),
                   20 * np.log10(edge.dc_A.abs().mean() / nom.dc_A.abs().mean()),
                   float(np.median(be) - np.median(bn)),
                   float(np.max(np.abs(we[top] - wn[top])))]
            worst = [o if abs(o) > abs(w) else w for o, w in zip(obs, worst)]
        print(f"  {src:12} " + " ".join(f"{w:7.2f}" if i != 1 else f"{w:11.2f}" for i, w in enumerate(worst))
              + ("  < 1 дБ" if all(abs(w) < 1 for w in worst) else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mwp-dataset", description="Генератор размеченных наборов данных")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="число сценариев и сводка; ничего не считает")
    p.add_argument("--spec", required=True)
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("generate", help="сгенерировать куски (готовые пропускаются)")
    p.add_argument("--spec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--scenarios", help="JSON со списком сценариев вместо развёртки спецификации")
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("report", help="сводка по записанному набору")
    p.add_argument("--out", required=True)
    p.add_argument("--spec", help="спецификация полной генерации: пересчитать её оценку по замеру")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
