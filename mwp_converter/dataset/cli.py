"""CLI генератора: mwp-dataset list | generate | report."""
import argparse
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

from .record import NC_NAMES, build_config, estimate, slug
from .spec import SOURCES, load_spec, scenarios as expand, spec_hash


NC_TOL_dB = 1.0        # |формула − эталон| не больше этого у NC_SHARE_MIN % контрольных строк источника
NC_SHARE_MIN = 95      # доля строк (%), укладывающихся в NC_TOL_dB
NC_MEDIAN_dB = 0.5     # |медиана (формула − эталон)| по паре «источник × семейство» не больше этого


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


def _stat_line(v):
    """n, медиана, p5, p95 списка значений (строка отчёта)."""
    v = [x for x in v if x == x]
    if not v:
        return "нет данных"
    return f"n = {len(v)}, медиана {_pct(v, 50):.2f}, p5 {_pct(v, 5):.2f}, p95 {_pct(v, 95):.2f}"


def _report_labels(df):
    """Проверка согласия формул и разностных меток: C/I (огибающая и прогоны) и вклады шумов (формулы и бюджет)."""
    import numpy as np

    print("\nC/I: разность огибающей модели и прогонов env_ci_dB − ci_dB, дБ (строки с меткой ci_dB):")
    if not {"ci_dB", "env_ci_dB", "ci_note"} <= set(df.columns):
        print("  нет данных")
    else:
        m = df[df.ci_dB.notna()]
        print(f"  всего: {_stat_line((m.env_ci_dB - m.ci_dB).tolist())}")
        for fam, g in m.groupby("family"):
            print(f"  семейство {fam}: {_stat_line((g.env_ci_dB - g.ci_dB).tolist())}")
        for b, g in m.groupby("beta_m"):
            print(f"  β_m {b:g}: {_stat_line((g.env_ci_dB - g.ci_dB).tolist())}")
        note = Counter(df.ci_note.map(lambda x: x or "метка есть"))
        print("  доли ci_note (% строк):", _shares(note, len(df)))
        if "ctl_cni_dB" in df.columns:
            c = df[df.control & df.ci_dB.notna() & df.ctl_cni_dB.notna()]
            print(f"  у контрольных ci_dB − ctl_cni_dB: {_stat_line((c.ci_dB - c.ctl_cni_dB).tolist())}")
    print("\nвклады шумов: формула − эталон (nb_), дБ, контрольные строки; строки с источником в nc_approx исключены:")
    need = {"nc_approx"} | {f"nb_{slug(n)}" for n in NC_NAMES}
    if not need <= set(df.columns):
        print("  нет данных")
        return
    c = df[df.control]
    bad, empty, approx = [], [], []
    for n in NC_NAMES:
        sl = slug(n)
        if c.empty:
            print(f"  {n}: контрольных строк нет\n    нет данных")
            empty.append(n)
            continue
        keep = ~c.nc_approx.map(lambda x: sl in x.split(","))
        g = c[keep]
        d = (g[f"nc_{sl}"] - g[f"nb_{sl}"]).dropna()
        out = len(c) - int(keep.sum())
        print(f"  {n}: n = {len(d)}, исключено приближением {out} ({100 * out / max(len(c), 1):.0f} %)")
        if not keep.any():                      # все контрольные строки — приближение: ошибка печатается вне вердикта
            approx.append(n)
            da = (c[f"nc_{sl}"] - c[f"nb_{sl}"]).dropna()
            if da.empty:
                print("    приближение, вне вердикта: нет данных")
                continue
            aa = da.abs().tolist()
            print(f"    приближение, вне вердикта: n = {len(da)}, |d| p50 {_pct(aa, 50):.2f}, p95 {_pct(aa, 95):.2f}; "
                  f"доля |d| ≤ {NC_TOL_dB:g} дБ {100 * np.mean([v <= NC_TOL_dB for v in aa]):.0f} %")
            for fam, gf in c.loc[da.index].groupby("family"):
                print(f"    семейство {fam}: n = {len(gf)}, медиана d {float((gf[f'nc_{sl}'] - gf[f'nb_{sl}']).median()):+.2f} дБ")
            continue
        if d.empty:
            print("    нет данных")
            empty.append(n)
            continue
        ad = d.abs().tolist()
        share = 100 * np.mean([v <= NC_TOL_dB for v in ad])
        ok = share >= NC_SHARE_MIN
        ev = f"nb_evm_{sl}"
        ref = ""
        if ev in g.columns:
            de = (g[f"nc_{sl}"] - g[ev]).abs().dropna()
            ref = f"; по прежнему эталону (EVM) {100 * np.mean(de <= NC_TOL_dB):.0f} % (n = {len(de)})" if len(de) else ""
        print(f"    |d|: p50 {_pct(ad, 50):.2f}, p95 {_pct(ad, 95):.2f}; доля |d| ≤ {NC_TOL_dB:g} дБ {share:.0f} % "
              f"(норма ≥ {NC_SHARE_MIN} %): {'норма' if ok else 'не норма'}{ref}")
        if not ok:
            bad.append(f"{n} (по источнику)")
        for fam, gf in g.loc[d.index].groupby("family"):
            dm = float((gf[f"nc_{sl}"] - gf[f"nb_{sl}"]).median())
            fok = abs(dm) <= NC_MEDIAN_dB
            print(f"    семейство {fam}: n = {len(gf)}, медиана d {dm:+.2f} дБ (норма |медиана| ≤ {NC_MEDIAN_dB:g}): "
                  f"{'норма' if fok else 'не норма'}")
            if not fok:
                bad.append(f"{n} × {fam}")
    if len(empty) + len(approx) == len(NC_NAMES):
        verdict = "нет данных"
    elif empty:
        verdict = "нет данных по источникам: " + "; ".join(empty) + ("; не выполнено: " + "; ".join(bad) if bad else "")
    else:
        verdict = "выполнено" if not bad else "не выполнено: " + "; ".join(bad)
    if approx:
        verdict += "; вне вердикта (приближение): " + "; ".join(approx)
    print("  согласие формул и разностных меток: " + verdict)
    dcol = f"nb_{slug('drivers (OIP3, HD2)')}"
    if dcol in c.columns and c[dcol].notna().any():
        print(f"  drivers (OIP3, HD2), вклад относительно пола без вердикта: n = {int(c[dcol].notna().sum())}, "
              f"медиана {c[dcol].median():.2f} дБ")
    else:
        print("  drivers (OIP3, HD2): нет данных")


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
    _report_labels(df)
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
