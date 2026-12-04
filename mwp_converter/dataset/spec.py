"""Спецификация генератора: TOML -> детерминированный список сценариев «план -> драйв -> реализация».

Один и тот же файл и корневой сид дают один и тот же список на любой машине: все случайные величины берутся
из `numpy.random.default_rng(SeedSequence([сид, ...ключи]))`, где ключи — номера плана, драйва, реализации.
Сценарий — словарь из чисел, строк и списков (сериализуется в JSON): его одного достаточно для `record.build_config`.
"""
import hashlib
import json
import tomllib

import numpy as np

from ..params import Carrier, Plan, Route

# источники деградации (значения `main_cause`; плюс "healthy" и "plan_out"); bias1, laser_power и bpf_detune
# затрагивают одну ветку, остальные — все
SOURCES = ("bias1", "bias2", "laser_power", "rin", "edfa", "bpf_detune", "lo_pn", "driver")
MAX_ATTEMPTS = 300    # попыток подобрать план с нужным флагом `out` и помещающимися несущими


def load_spec(path):
    """Читает спецификацию из TOML (путь) либо принимает готовый словарь."""
    if isinstance(path, dict):
        return path
    with open(path, "rb") as f:
        return tomllib.load(f)


def spec_hash(spec):
    """Хэш спецификации (первые 16 hex-символов SHA-256 канонического JSON)."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _rng(spec, *keys):
    return np.random.default_rng(np.random.SeedSequence([int(spec["dataset"]["seed"]), *[int(k) for k in keys]]))


def _uni(rng, r):
    return float(rng.uniform(r[0], r[1]))


def drive_levels(spec):
    """Уровни драйва β_m: явный список `levels` либо `n` значений в геометрической прогрессии от `min` до `max`."""
    d = spec["drive"]
    if "levels" in d:
        return [float(v) for v in d["levels"]]
    return [float(v) for v in np.geomspace(d["min"], d["max"], int(d["n"]))]


def build_plan(pd_):
    """Plan по словарю плана сценария (carriers: f_GHz, level_dB, M, mod; routes: carrier, f_lo_GHz, sideband)."""
    carriers = tuple(Carrier(float(c["f_GHz"]), float(c["level_dB"]), int(c["M"]), k, c["mod"])
                     for k, c in enumerate(pd_["carriers"]))
    routes = tuple(Route(float(r["f_lo_GHz"]), int(r["carrier"]), r["sideband"]) for r in pd_["routes"])
    # direction нужен явно: при K = 1 конструктор иначе перезапишет боковую маршрутов значением по умолчанию
    return Plan(carriers=carriers, routes=routes, direction=routes[0].sideband,
                wdm_spacing_GHz=float(pd_["wdm_spacing_GHz"]))


def _f_out(rng, fam):
    r = fam["outputs_GHz"][int(rng.integers(len(fam["outputs_GHz"])))]
    return round(_uni(rng, r), 3)


def _make_routes(rng, spec, fam, K, N):
    """Пары (номер несущей, f_out) по режиму маршрутизации; одинаковые пары не допускаются."""
    modes = spec["route_modes"]
    names = list(modes)
    mode = names[int(rng.choice(len(names), p=np.array([modes[n] for n in names]) / sum(modes.values())))]
    if K == 1 and mode == "same_output":
        mode = "multicast"
    pool = [_f_out(rng, fam) for _ in range(min(2, N))]
    k0 = int(rng.integers(K))
    f_common = _f_out(rng, fam)
    pairs, seen = [], set()
    for b in range(N):
        for attempt in range(30):
            if mode == "independent":
                k, f = b % K, _f_out(rng, fam)
            elif mode == "same_output":
                k, f = b % K, (f_common if attempt == 0 and b < K else _f_out(rng, fam))
            elif mode == "multicast":
                k, f = k0, _f_out(rng, fam)
            else:   # subband
                k, f = int(rng.integers(K)), (pool[int(rng.integers(len(pool)))] if attempt < 10 else _f_out(rng, fam))
            if (k, f) not in seen:
                break
        seen.add((k, f))
        pairs.append((k, f))
    return mode, pairs


def _sample_plan(spec, pi, fam, want_out):
    """План с номером pi из семейства fam; `out` в `Plan.check` должен совпасть с want_out (отбраковка)."""
    d, p = spec["dataset"], spec["plan"]
    rng = _rng(spec, 1, pi)
    alpha = float(d["alpha"])
    lo, hi = fam["carriers_GHz"]
    N = int(rng.choice(p["n_values"], p=np.array(p["n_weights"]) / sum(p["n_weights"])))
    for _ in range(MAX_ATTEMPTS):
        K = int(rng.choice(p["k_values"], p=np.array(p["k_weights"]) / sum(p["k_weights"])))
        rs = float(rng.choice(p["rs_GBd"]))
        step = round(_uni(rng, p["step_rs"]) * rs, 4)
        span, bw = (K - 1) * step, (1 + alpha) * rs
        if span + bw > hi - lo:      # не помещается в диапазон несущих семейства: пересэмплировать (K, R_s, шаг)
            continue
        f0 = round(_uni(rng, (lo + bw / 2, hi - bw / 2 - span)), 4)
        spread = rng.random() < p["level_spread_fraction"]
        levels = [round(_uni(rng, (-p["level_spread_dB"], p["level_spread_dB"])), 1) if spread else 0.0
                  for _ in range(K)]
        mods = p["mods"]
        if rng.random() < p["mixed_mod_fraction"]:
            idx = [int(rng.integers(len(mods))) for _ in range(K)]
        else:
            idx = [int(rng.integers(len(mods)))] * K
        carriers = [dict(f_GHz=round(f0 + step * k, 4), level_dB=levels[k], M=int(mods[idx[k]]["M"]),
                         mod=mods[idx[k]]["mod"]) for k in range(K)]
        cobj = tuple(Carrier(c["f_GHz"], c["level_dB"], c["M"], k, c["mod"]) for k, c in enumerate(carriers))
        mode, pairs = _make_routes(rng, spec, fam, K, N)
        routes = []
        for k, f in pairs:
            r = Route.from_output(cobj, k, f, fam["sideband"], fam["lo"])
            routes.append(dict(carrier=k, f_lo_GHz=float(r.f_lo_GHz), f_out_GHz=f, sideband=fam["sideband"]))
        plan_d = dict(plan_id=f"P{pi:04d}", family=fam["name"], K=K, N=N, Rs=rs, alpha=alpha, route_mode=mode,
                      carriers=carriers, routes=routes, wdm_spacing_GHz=float(p["wdm_spacing_GHz"]))
        out = [[] for _ in range(N)]
        for r in build_plan(plan_d).check(rs, alpha):
            if r["level"] == "out":
                out[r["channel"] - 1].append(r["line"])
        if any(out) == want_out:
            plan_d["out_lines"] = out
            return plan_d
    raise ValueError(f"семейство {fam['name']}: за {MAX_ATTEMPTS} попыток не подобран план (N = {N}, "
                     f"флаг out = {want_out}); измените диапазоны или долю планов с флагом")


def _nominal_params(spec, N):
    """Номинальные значения (без случайности): словарь параметров сценария."""
    P = dict(spec["nominal"])
    P.update(bias1=[0.0] * N, bias2=0.0, dP=[0.0] * N, bpf_detune_GHz=[0.0] * N, loss_dB=list(P["loss_dB"]))
    return P


def _healthy_params(spec, rng, N):
    """Параметры исправного слоя: диапазоны из `[healthy]` вокруг номинала."""
    h, P = spec["healthy"], _nominal_params(spec, N)
    P.update(beta1=_uni(rng, h["beta1"]), er_dB=_uni(rng, h["er_dB"]),
             bias1=[float(v) for v in rng.normal(0, h["bias_sigma"], N)], bias2=float(rng.normal(0, h["bias_sigma"])),
             dP=[_uni(rng, (-h["laser_dP_dB"], h["laser_dP_dB"])) for _ in range(N)],
             rin_dBHz=_uni(rng, h["rin_dBHz"]), linewidth_Hz=_uni(rng, h["linewidth_Hz"]),
             loss_dB=[v + _uni(rng, (-h["loss_dB_pm"], h["loss_dB_pm"])) for v in P["loss_dB"]],
             edfa_G_dB=_uni(rng, h["edfa_G_dB"]), edfa_NF_dB=_uni(rng, h["edfa_NF_dB"]), R=_uni(rng, h["R"]),
             amp_nf_dB=_uni(rng, h["amp_nf_dB"]), input_cn_dB=_uni(rng, h["input_cn_dB"]),
             lo_offset_dB=_uni(rng, h["lo_offset_dB"]), oip3_dBm=_uni(rng, h["oip3_dBm"]),
             mzm_f3dB_GHz=_uni(rng, h["mzm_f3dB_GHz"]), pd_f3dB_GHz=_uni(rng, h["pd_f3dB_GHz"]),
             wdm_isolation_dB=_uni(rng, h["wdm_isolation_dB"]),
             bpf_order=int(rng.integers(h["bpf_order"][0], h["bpf_order"][1] + 1)))
    return P


def _degrade(spec, P, src, sev, rng, bw_GHz):
    """Сдвигает параметр источника src к краю деградированного диапазона на долю sev; возвращает затронутые ветки (None — все)."""
    d, N = spec["degraded"], len(P["bias1"])
    sign = 1.0 if rng.random() < 0.5 else -1.0
    toward = lambda v, edge: v + sev * (edge - v)   # noqa: E731
    if src == "bias1":
        b = int(rng.integers(N))
        P["bias1"][b] = sign * sev * d["bias_err_max"]
        return [b]
    if src == "laser_power":
        b = int(rng.integers(N))
        P["dP"][b] = -sev * d["laser_drop_dB_max"]
        return [b]
    if src == "bpf_detune":
        b = int(rng.integers(N))
        P["bpf_detune_GHz"][b] = sign * sev * d["bpf_detune_frac_max"] * bw_GHz
        return [b]
    if src == "bias2":
        P["bias2"] = sign * sev * d["bias_err_max"]
    elif src == "rin":
        P["rin_dBHz"] = toward(P["rin_dBHz"], d["rin_dBHz"])
    elif src == "edfa":
        if rng.random() < 0.5:
            P["edfa_G_dB"] = toward(P["edfa_G_dB"], d["edfa_G_dB"])
        else:
            P["edfa_NF_dB"] = toward(P["edfa_NF_dB"], d["edfa_NF_dB"])
    elif src == "lo_pn":
        P["lo_offset_dB"] = toward(P["lo_offset_dB"], d["lo_offset_dB"])
    elif src == "driver":
        P["oip3_dBm"] = toward(P["oip3_dBm"], d["oip3_dBm"])
    return None


def _assemble(spec, plan_d, sc_id, layer, di, ri, beta_m, P, severity, branch_act, control, distinct):
    """Словарь сценария."""
    N = plan_d["N"]
    P = dict(P, beta_m=float(beta_m))
    act = sorted(severity)
    return dict(scenario_id=sc_id, plan_id=plan_d["plan_id"], family=plan_d["family"], layer=layer,
                drive_index=di, realization=ri, control=bool(control), distinct=distinct,
                spec_hash=spec_hash(spec), n_sym=int(spec["dataset"]["n_sym"]),
                rx_block=int(spec["dataset"]["rx_block"]), plan=plan_d, params=P, active=act,
                severity={k: float(v) for k, v in severity.items()},
                branch_active=[sorted(branch_act.get(b, [])) for b in range(N)])


def _distinct_scenarios(spec, plan_d):
    """Блок «различимость»: n_per_point сценариев на номинале (общие для всех источников) и на краю диапазона каждого источника при прочих равных."""
    ds = spec["distinguish"]
    levels = drive_levels(spec)
    di = len(levels) // 2
    N = plan_d["N"]
    bw = float(spec["nominal"]["bpf_bw_factor"]) * (1 + plan_d["alpha"]) * plan_d["Rs"]
    out = []
    for j in range(int(ds["n_per_point"])):       # номинал общий для всех источников: считается один раз
        P = _nominal_params(spec, N)
        P["seed"] = int(spec["dataset"]["seed"]) % 2 ** 20 + 1 + j
        out.append(_assemble(spec, plan_d, f"Z-nominal-{j}", "distinct", di, j, levels[di], P, {}, {}, False,
                             dict(source="", point="nominal")))
    for s_i, src in enumerate(ds.get("sources", SOURCES)):
        for j in range(int(ds["n_per_point"])):
            P = _nominal_params(spec, N)
            aff = _degrade(spec, P, src, 1.0, _rng(spec, 4, s_i), bw)
            bact = {b: [src] for b in range(N) if aff is None or b in aff}
            P["seed"] = int(spec["dataset"]["seed"]) % 2 ** 20 + 1 + j     # те же зёрна, что на номинале
            out.append(_assemble(spec, plan_d, f"Z-{src}-edge-{j}", "distinct", di, j, levels[di], P, {src: 1.0}, bact,
                                 False, dict(source=src, point="edge")))
    return out


def _plan_families(spec):
    """Семейство каждого плана (индексы в spec["family"]): квоты по доле, на любом префиксе точны с точностью до плана."""
    shares = np.array([f["share"] for f in spec["family"]], float)
    shares = shares / shares.sum()
    counts, out = np.zeros(len(shares)), []
    for pi in range(int(spec["dataset"]["n_plans"])):
        fi = int(np.argmax(shares * (pi + 1) - counts))
        counts[fi] += 1
        out.append(fi)
    return out


def _out_plans(spec, fam_idx):
    """Номера планов с флагом `out`: квота `out_fraction` от всех планов, равномерно среди планов семейств с `out_capable`."""
    d = spec["dataset"]
    cap = [pi for pi, fi in enumerate(fam_idx) if spec["family"][fi].get("out_capable", True)]
    n_out = 0 if d["out_fraction"] <= 0 else min(max(1, int(d["out_fraction"] * len(fam_idx) + 0.5)), len(cap))
    return {pi for j, pi in enumerate(cap) if (j + 1) * n_out // len(cap) > j * n_out // len(cap)}


def scenarios(spec, limit=None):
    """Список сценариев спецификации (при заданном limit — первые limit; префикс не зависит от limit).

    Порядок: планы (семейства распределяются квотами по доле: на каждом префиксе доли точны с точностью до плана),
    для каждого плана — уровни драйва, для каждого уровня — реализации; затем блок «различимость» (если есть).
    Планы с флагом `out` назначаются квотой среди планов семейств с `out_capable` (по умолчанию да): всего
    `out_fraction` от числа планов (при ненулевой доле — не меньше одного плана).
    Слой реализации — по вероятностям `[dataset.layers]`; контрольные сценарии — равномерная решётка по номеру
    сценария с долей `control_fraction`.
    """
    d = spec["dataset"]
    fams = spec["family"]
    levels = drive_levels(spec)
    fam_idx = _plan_families(spec)
    flagged = _out_plans(spec, fam_idx)
    phase = float(_rng(spec, 9).random())
    cf = float(d["control_fraction"])
    lay = d["layers"]
    out, first = [], None
    full = lambda: limit is not None and len(out) >= limit   # noqa: E731
    for pi, fi in enumerate(fam_idx):
        plan_d = _sample_plan(spec, pi, fams[fi], pi in flagged)
        first = first or plan_d
        N = plan_d["N"]
        bw = float(spec["nominal"]["bpf_bw_factor"]) * (1 + plan_d["alpha"]) * plan_d["Rs"]
        for di, beta in enumerate(levels):
            for ri in range(int(d["realizations"])):
                rng = _rng(spec, 2, pi, di, ri)
                u = rng.random()
                n_act = 0 if u < lay["healthy"] else 1 if u < lay["healthy"] + lay["single"] else int(rng.integers(2, 4))
                P = _healthy_params(spec, rng, N)
                P["seed"] = int(rng.integers(1, 2 ** 30))
                srcs = [SOURCES[j] for j in rng.permutation(len(SOURCES))[:n_act]]
                sev, bact = {}, {}
                for src in srcs:
                    s = _uni(rng, d["severity"])
                    aff = _degrade(spec, P, src, s, rng, bw)
                    sev[src] = s
                    for b in range(N):
                        if aff is None or b in aff:
                            bact.setdefault(b, []).append(src)
                g = len(out)
                ctl = int(np.floor((g + 1) * cf + phase)) > int(np.floor(g * cf + phase))
                layer = "healthy" if n_act == 0 else "single" if n_act == 1 else "multi"
                out.append(_assemble(spec, plan_d, f"{plan_d['plan_id']}-d{di}-r{ri}", layer, di, ri, beta, P, sev, bact,
                                     ctl, None))
                if full():
                    return out
    if "distinguish" in spec and first is not None:
        for sc in _distinct_scenarios(spec, first):
            out.append(sc)
            if full():
                break
    return out
