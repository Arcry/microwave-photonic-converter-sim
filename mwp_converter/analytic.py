"""Аналитические амплитуды линий фототока: (13') (МЦМ1 в нуле) и (16) (МЦМ1 в квадратуре).

Амплитуды — в единицах R*E0^2/4; DC — значение постоянной составляющей.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import jv

from .response import effective_betas

# усечение линий оптического поля (`field_lines`)
FIELD_N_MAX = 6           # |n| — порядок по гетеродину
FIELD_ORDER_MAX = 3       # суммарный порядок продукта МЦМ2: sum |m_k|
FIELD_REL_MIN = 1e-4      # линии с амплитудой c_n d_p меньше этой доли наибольшей отбрасываются

# флаги `noise_approx`: формула — приближение
WDM_APPROX_dB = 0.5       # ослабление WDM на f_out или 2 f_i больше этого — RIN и ASE без поправки WDM — приближение
WDM_ACCEPTED = {"RIN + linewidth": True, "EDFA ASE": True}   # поправка WDM принята (измерение в docs/model_ru.md)
INPUT_BW_ACCEPTED = True  # поправка входного BPF принята
INPUT_BETA_MAX = 0.7      # входной C/N: при beta_m выше формула не учитывает компрессию МЦМ2 — приближение
INPUT_EDGE_K = 4          # входной C/N: крайняя несущая при K не меньше этого без поправки BPF — приближение
LO_PN_APPROX = True       # формула ФШ гетеродина (synth) — приближение на всех ветках (замер в docs/model_ru.md)

# имя линии -> (k_i, k_c): частота |k_i*f_i + k_c*f_c|
LINE_COEFFS = {
    "DC": (0, 0), "fi": (1, 0), "2fi": (2, 0), "3fi": (3, 0), "fc": (0, 1), "3fc": (0, 3),
    "fi+fc": (1, 1), "fi-fc": (1, -1), "2fi+fc": (2, 1), "2fi-fc": (2, -1),
    "3fi+fc": (3, 1), "3fi-fc": (3, -1), "2fi+3fc": (2, 3), "2fi-3fc": (2, -3),
    "4fi+fc": (4, 1), "4fi-fc": (4, -1),
}


def line_freq_GHz(name, fi_GHz, fc_GHz):
    """Частота линии по её имени (положительная)."""
    ki, kc = LINE_COEFFS[name]
    return abs(ki * fi_GHz + kc * fc_GHz)


def lines_null(beta1, beta_m):
    """Амплитуды по (13'), МЦМ1 в нуле."""
    a, b = 2 * beta1, 2 * beta_m
    d0 = 1 - jv(0, a)
    j2, j4 = jv(2, a), jv(4, a)
    m1, m3 = jv(1, b), jv(3, b)
    return {
        "DC": d0, "2fi": 2 * j2, "fc": 2 * d0 * m1,
        "2fi+fc": 2 * j2 * m1, "2fi-fc": 2 * j2 * m1,
        "3fc": 2 * d0 * m3,
        "2fi+3fc": 2 * j2 * m3, "2fi-3fc": 2 * j2 * m3,
        "4fi+fc": 2 * jv(4, a) * m1, "4fi-fc": 2 * j4 * m1,
    }


def lines_quad(beta1, beta_m):
    """Амплитуды по (16), МЦМ1 в квадратуре."""
    a, b = 2 * beta1, 2 * beta_m
    j1, j3 = jv(1, a), jv(3, a)
    m1 = jv(1, b)
    return {
        "DC": 1.0, "fi": 2 * j1, "fc": 2 * m1, "3fi": 2 * j3, "3fc": 2 * jv(3, b),
        "fi+fc": 2 * j1 * m1, "fi-fc": 2 * j1 * m1,
        "3fi+fc": 2 * j3 * m1, "3fi-fc": 2 * j3 * m1,
    }


def beta1_opt():
    """beta1, максимизирующий J2(2 beta1): ~1.527."""
    r = minimize_scalar(lambda b: -jv(2, 2 * b), bounds=(0.5, 2.5), method="bounded",
                        options=dict(xatol=1e-10))
    return float(r.x)


def expected_lines(i, plan, sim, comps, bias="null"):
    """Ожидаемые амплитуды линий канала i с учётом полос.

    beta_эфф = beta*|H_мцм| (effective_betas), линия умножается на |H_pd(f_line)|.
    Возвращает (dict имя -> (f_GHz, амплитуда), approx), approx=True, если WDM не ideal.
    """
    b1, bm = effective_betas(plan, comps, sim.beta1, sim.beta_m)[i]
    amps = (lines_null if bias == "null" else lines_quad)(b1, bm)
    fi, fc = plan.f_lo_GHz[i], plan.fc_of(i)
    out = {}
    for name, a in amps.items():
        f = 0.0 if name == "DC" else line_freq_GHz(name, fi, fc)
        h = np.abs(comps.pd.H(np.array([f * 1e9])))[0]
        out[name] = (f, float(a * h))
    return out, not comps.wdm.is_ideal


def bias_error_ratio(beta1, bias_err):
    """Отношение линии f_i±f_c к 2f_i±f_c при уходе смещения MZM1 (bias_err — доля Vpi).

    В конвенции OptiCommPy фаза смещается на delta = pi*bias_err/2, T1 = sin^2(x + delta):
    f_i±f_c = 2|sin 2delta| J1(2 beta1) J1(2 beta_m), 2f_i±f_c = 2 cos 2delta J2(2 beta1) J1(2 beta_m),
    отношение = |tan(pi*bias_err)| J1(2 beta1)/J2(2 beta1).
    """
    return abs(np.tan(np.pi * bias_err)) * jv(1, 2 * beta1) / jv(2, 2 * beta1)


# ---------- многотоновая аналитика (МЦМ1 около нуля, K тонов на МЦМ2) ----------
def multitone_products(beta_i, betas, fcs, bias1_err=0.0, bias2_err=0.0):
    """Продукты МЦМ2 на K тонах и их амплитуды линий на выходе (ед. R*E0^2/4).

    Интенсивность ветки = (R E0^2/4) A1 A2, A1 = 1 - cos 2d1 cos(2 b_i sin th_i) + sin 2d1 sin(2 b_i sin th_i),
    A2 = 1 - sin(Phi + 2 d2), Phi = 2 sum b_k sin th_k; d = pi*bias_err/2 (bias_err — доля Vpi, как в
    `model.mzm_field`). Разложение Якоби-Ангера по каждому тону. Продукт A2 нечётного суммарного
    порядка (тон, IM3, тройной) входит с множителем cos 2d2, чётного (2f_ck, f_ca +- f_cb; только при
    bias2_err != 0) — с sin 2d2. Продукт p даёт на выходе линии 2f_i +- p (множитель 2 J2(2 b_i) cos 2d1)
    и f_i +- p (множитель 2 J1(2 b_i) sin 2d1); при bias1_err = bias2_err = 0 — прежний результат:
    амплитуда линии на выходе = J2(2 beta_i) * A, где A = 2 prod_k J_{n_k}(2 beta_k):
      - тон f_ck:               2 J1(2b_k) prod_{j!=k} J0 (линия на 2f_i±f_ck и сам тон: [1-J0(2b_i)]*A);
      - IM3 2f_ca - f_cb:       2 J2(2b_a) J1(2b_b) prod_{others} J0;
      - тройной f_ca+f_cb-f_cc: 2 J1(2b_a) J1(2b_b) J1(2b_c) prod_{others} J0;
      - 2f_ck (чётный):         2 J2(2b_k) prod_{others} J0;
      - f_ca +- f_cb (чётные):  2 J1(2b_a) J1(2b_b) prod_{others} J0.
    Возвращает list dict(name, kind, p_GHz, amp, amp_fi, amp_dir, prod): p — частота продукта во входной
    полосе, prod — произведение функций Бесселя продукта с множителем cos/sin 2d2 (линия порядка n
    по гетеродину имеет амплитуду 2 J_n(2 b_i) cos|sin 2d1 * prod), amp — амплитуда каждой из линий 2f_i±p, amp_fi — каждой из линий f_i±p, amp_dir — линии
    самого продукта p (прямое просачивание: [1 - cos 2d1 J0(2b_i)]*A) (kind: 'tone' | 'im3' | 'tri' и
    при bias2_err != 0 — 'h2' | 'sum' | 'diff').
    """
    K = len(betas)
    d1, d2 = np.pi * bias1_err / 2, np.pi * bias2_err / 2
    c1, s1, c2, s2 = np.cos(2 * d1), np.sin(2 * d1), np.cos(2 * d2), np.sin(2 * d2)
    b2 = [2 * b for b in betas]
    j0 = [jv(0, x) for x in b2]
    j1 = [jv(1, x) for x in b2]
    j2 = [jv(2, x) for x in b2]
    g = 2 * jv(2, 2 * beta_i) * c1          # множитель линий 2f_i +- p
    h = 2 * jv(1, 2 * beta_i) * s1          # множитель линий f_i +- p
    d0 = 1 - c1 * jv(0, 2 * beta_i)         # множитель прямых линий p

    def others(excl):
        return float(np.prod([j0[m] for m in range(K) if m not in excl]))

    out = []

    def add(name, kind, p, prod, par):
        prod = abs(c2 if par == "odd" else s2) * prod
        out.append(dict(name=name, kind=kind, p_GHz=p, amp=abs(g * prod), amp_fi=abs(h * prod),
                        amp_dir=abs(d0 * 2 * prod), prod=prod))

    for k in range(K):
        add(f"tone(c{k + 1})", "tone", fcs[k], j1[k] * others({k}), "odd")
    for a in range(K):
        for b in range(K):
            if a != b:
                add(f"im3(2c{a + 1}-c{b + 1})", "im3", 2 * fcs[a] - fcs[b], j2[a] * j1[b] * others({a, b}), "odd")
    for a in range(K):
        for b in range(a + 1, K):
            for c in range(K):
                if c not in (a, b):
                    add(f"im3(c{a + 1}+c{b + 1}-c{c + 1})", "tri", fcs[a] + fcs[b] - fcs[c],
                        j1[a] * j1[b] * j1[c] * others({a, b, c}), "odd")
    if bias2_err != 0:
        for k in range(K):
            add(f"h2(2c{k + 1})", "h2", 2 * fcs[k], j2[k] * others({k}), "even")
        for a in range(K):
            for b in range(a + 1, K):
                prod = j1[a] * j1[b] * others({a, b})
                add(f"sum(c{a + 1}+c{b + 1})", "sum", fcs[a] + fcs[b], prod, "even")
                add(f"diff(c{a + 1}-c{b + 1})", "diff", abs(fcs[a] - fcs[b]), prod, "even")
    return out


def lines_multitone(beta_i, betas, k, fcs, f_i, sideband="lower", bias1_err=0.0, bias2_err=0.0, comps=None):
    """Амплитуды линий ветки для несущей k: имя -> (f_ГГц, амплитуда), ед. R*E0^2/4.

    Ключи: 'DC', 'fi', '2fi', 'fc' (прямое просачивание несущей k), 'out' (полезная линия по боковой
    маршрута), 'fi+fc' и 'fi-fc' (линии f_i ± f_ck, ненулевые при bias1_err != 0), '2fi+fc' и '2fi-fc'
    (обе боковые) и по одной записи на каждый продукт IM3/тройной/чётный (частота — после переноса:
    для боковой маршрута, как у 'out'). При K = 1 'out' совпадает с lines_null['2fi±fc'], 'fc' — с
    lines_null['fc']. Уходы смещения МЦМ1 и МЦМ2 (bias1_err, bias2_err — доли Vpi) — см.
    `multitone_products`; множитель sin 2d2 при ненулевом bias2_err меняет и среднее A2:
    D2 = 1 - sin 2d2 prod_k J0(2 beta_k) (на 'DC', 'fi', '2fi').
    comps — полосы компонентов: beta_i -> beta_i |H_мцм1(f_i)|, beta_k -> beta_k |H_мцм2(f_ck)|, линия
    умножается на |H_фд(f_линии)|; тогда возвращается (lines, approx), approx=True, если WDM не ideal
    (как у `expected_lines`). Без comps возвращается один словарь.
    """
    if comps is not None:
        beta_i = beta_i * np.abs(comps.mzm1_rf.H(np.array([f_i * 1e9])))[0]
        betas = [b * np.abs(comps.mzm2_rf.H(np.array([f * 1e9])))[0] for b, f in zip(betas, fcs)]
    prods = multitone_products(beta_i, betas, fcs, bias1_err, bias2_err)
    tone = next(p for p in prods if p["name"] == f"tone(c{k + 1})")

    def xfer(p):
        return abs(2 * f_i - p) if sideband == "lower" else 2 * f_i + p

    c1, s1 = np.cos(np.pi * bias1_err), np.sin(np.pi * bias1_err)
    s2 = np.sin(np.pi * bias2_err)
    D2 = 1 - s2 * float(np.prod([jv(0, 2 * b) for b in betas]))
    d0 = 1 - c1 * jv(0, 2 * beta_i)
    fck = fcs[k]
    lines = {"DC": (0.0, d0 * D2), "fi": (f_i, abs(2 * jv(1, 2 * beta_i) * s1) * D2),
             "2fi": (2 * f_i, 2 * jv(2, 2 * beta_i) * c1 * D2),
             "fc": (fck, tone["amp_dir"]),
             "out": (xfer(fck), tone["amp"]),
             "fi+fc": (f_i + fck, tone["amp_fi"]), "fi-fc": (abs(f_i - fck), tone["amp_fi"]),
             "2fi+fc": (2 * f_i + fck, tone["amp"]), "2fi-fc": (abs(2 * f_i - fck), tone["amp"])}
    for p in prods:
        if p["kind"] != "tone":
            lines[p["name"]] = (xfer(p["p_GHz"]), p["amp"])
    if comps is None:
        return lines
    out = {n: (f, float(a * np.abs(comps.pd.H(np.array([f * 1e9])))[0])) for n, (f, a) in lines.items()}
    return out, not comps.wdm.is_ideal


def ci_multitone(beta_i, betas, k, fcs, f_i, sideband="lower", tol_GHz=1e-6):
    """C/I по многотоновой аналитике: полезная линия k против IM3/тройных продуктов в её слоте.

    Продукты складываются по мощности (фазы не учитываются). Возвращает dict(ci_dB, C, I, n).
    """
    lines = lines_multitone(beta_i, betas, k, fcs, f_i, sideband)
    fo, C = lines["out"]
    I2 = [a ** 2 for n, (f, a) in lines.items() if n.startswith("im3(") and abs(f - fo) < tol_GHz]
    I = float(np.sqrt(sum(I2)))
    return dict(ci_dB=float(20 * np.log10(C / I)) if I > 0 else float("inf"), C=float(C), I=I, n=len(I2))


# ---------- огибающая модель и шумовые вклады ----------
def envelope_model(x, beta_m):
    """Огибающая линии на выходе ветки по огибающей x входной полосы: 2 J1(2 beta_m |x|) exp(j arg x).

    x — композитная огибающая с mean|x|^2 = 1 (как в `signals.make_multicarrier_baseband`), beta_m —
    индекс по RMS. Множитель ветки (2 J2(2 beta_1) и т. п.) не входит.
    """
    return 2 * jv(1, 2 * beta_m * np.abs(x)) * np.exp(1j * np.angle(x))


def _envelope_slot_power(x, fs, sps, f0_GHz, bw_GHz):
    """Мощность комплексной огибающей в окне f0 ± bw/2 (Welch, окно 16 символов, как `interference._psd`)."""
    from scipy import signal

    from .spectra import band_power

    f, p = signal.welch(x, fs=fs, nperseg=min(16 * sps, len(x)), return_onesided=False)
    return band_power(f / 1e9, p, f0_GHz, bw_GHz)


def ci_envelope(plan, sim, tx, i, comps=None):
    """C/I ветки i по огибающей модели: определения `interference.ci_runs` на огибающих.

    P1 — мощность огибающей модели в слоте несущей (окно (1+alpha)*Rs) при всех несущих; P2 — то же
    при обнулённой несущей k (без перенормировки остальных); C = P1 - P2. ACI — мощность в слоте у
    линейной модели 2 beta_m x (несущая k обнулена), IMD = max(P2 - ACI, 0). Линий гетеродина нет
    (P0 = 0). tx — MultiBaseband без обнулённых несущих. Возвращает dict: carrier, P1, P2, ACI, IMD,
    ci_dB (C/P2), ci_aci_dB, ci_imd_dB (дБ; все три ограничены 100 дБ, как `cap` в `ci_runs(split=True)`).
    comps — полосы компонентов: вес несущей j умножается на h_j = |H_мцм2(f_cj)| (АЧХ МЦМ2 ослабляет драйвер
    на частоте несущей; у `skin` фаза нулевая, учитывается только модуль), эффективный композит
    x_eff = x + sum_j (h_j - 1) a_j x_j exp(j2pi (f_cj - f_mid) t). С comps аргумент tx должен быть без
    предыскажителя (pre=None). comps=None — прежние числа. АЧХ WDM, ФД и МЦМ1 в C/I огибающей не входят:
    ФД и МЦМ1 масштабируют C и I одинаково, а WDM — приближение (остаток измерен, см. docs/model_ru.md).
    """
    from .params import resolve_sps

    k = plan.routes[i].carrier
    sps = resolve_sps(plan, sim)
    fs = sps * sim.Rs * 1e9
    bw = (1 + sim.alpha_eff) * sim.Rs
    f0 = plan.carriers[k].f_GHz - plan.f_mid()           # слот несущей в композите (центр — f_mid)
    t = np.arange(len(tx.x)) / fs
    ck = tx.a[k] * tx.carriers[k].x * np.exp(2j * np.pi * f0 * 1e9 * t)
    x = tx.x
    if comps is not None:
        h = [float(np.abs(comps.mzm2_rf.H(np.array([c.f_GHz * 1e9])))[0]) for c in plan.carriers]
        f_mid = plan.f_mid()
        for j, c in enumerate(plan.carriers):
            x = x + (h[j] - 1) * tx.a[j] * tx.carriers[j].x * np.exp(2j * np.pi * (c.f_GHz - f_mid) * 1e9 * t)
        ck = h[k] * ck
    x2 = x - ck
    P1 = _envelope_slot_power(envelope_model(x, sim.beta_m), fs, sps, f0, bw)
    P2 = _envelope_slot_power(envelope_model(x2, sim.beta_m), fs, sps, f0, bw)
    aci = _envelope_slot_power(2 * sim.beta_m * x2, fs, sps, f0, bw)
    C = max(P1 - P2, 1e-300)
    imd = max(P2 - aci, 0.0)
    cap = lambda v: float(10 * np.log10(C / max(v, C * 1e-10)))   # noqa: E731  (потолок 100 дБ)
    return dict(carrier=k, P1=P1, P2=P2, ACI=aci, IMD=imd, ci_dB=cap(P2),
                ci_aci_dB=cap(aci), ci_imd_dB=cap(imd))


def _m_vectors(K, order):
    """Все целочисленные векторы длины K с суммой модулей не больше order: массив (V, K), нулевой — первый."""
    out = [np.zeros(K, int)]

    def rec(prefix, left):
        if len(prefix) == K:
            if any(prefix):
                out.append(np.array(prefix))
            return
        for m in range(-left, left + 1):
            rec(prefix + [m], left - abs(m))

    if K:
        rec([], order)
    return np.array(out)


def field_lines(cfg, i, n_max=FIELD_N_MAX, order=FIELD_ORDER_MAX, rel_min=FIELD_REL_MIN):
    """Линии оптического поля на ФД ветки i (модель `model._branch`, CW-вход, без шумов и драйверов).

    Цепь: лазер -> МЦМ1 -> MUX (АЧХ WDM по полю) -> T2 (МЦМ2) -> DEMUX (та же АЧХ) -> ФД. Поле МЦМ при
    смещении theta_b и ER: T = A e^{j(theta_b + x)} + B e^{-j(theta_b + x)}, A = sqrt(1+g)/2, B = sqrt(1-g)/2,
    g = 2 sqrt(e)/(e+1), e = 10^(ER/10); разложение Якоби-Ангера по x = b sin(phi): линия n —
    J_n(b)[A e^{j theta_b} + B (-1)^n e^{-j theta_b}]. МЦМ1: theta_b = pi/2 (1 + bias1), b = beta1 |H_мцм1(f_i)|;
    T2: theta_b = pi/4 + pi/2 bias2, x = sum_k b_k sin(phi_k), b_k = beta_m a_k |H_мцм2(f_ck)|, линия
    m = (m_1..m_K) — prod_k J_{m_k}(b_k) [A e^{j theta_b} + B (-1)^{sum m} e^{-j theta_b}]. Нормировка: амплитуды
    умножены на sqrt(2), поэтому |sum_a S_a e^{j nu_a t}|^2 = A1 A2 (множители интенсивности `noise_contributions`),
    а ток ФД равен U |sum S_a e^{j nu_a t}|^2 с U = R P0 L / 4. Фазы тонов нулевые (CW).
    Усечение: |n| <= n_max, sum |m_k| <= order, линии с |c_n d_p| меньше rel_min от наибольшей отбрасываются.
    Возвращает dict массивов по линиям: n, m (число линий x K), nfi (n f_i, Гц — отстройка поля после МЦМ1),
    nu (n f_i + sum m_k f_ck, Гц — отстройка от оптической несущей), amp0 (c_n d_p, комплексная, без АЧХ WDM),
    S (amp0 H_w(n f_i) H_w(nu) — амплитуда на ФД). Знак частоты в АЧХ не важен (`Response.H` берёт модуль частоты).
    """
    from .model import ER_IDEAL
    from .signals import carrier_weights

    plan, sim, imp, comps = cfg.plan, cfg.sim, cfg.imp, cfg.comps
    fi, fcs = plan.f_lo_GHz[i] * 1e9, np.array([c.f_GHz for c in plan.carriers]) * 1e9
    a = carrier_weights(plan.carriers)
    eps = 10 ** ((ER_IDEAL if imp.er_dB is None else imp.er_dB) / 10)
    g = 2 * np.sqrt(eps) / (eps + 1)
    A, B = np.sqrt(1 + g) / 2, np.sqrt(1 - g) / 2
    b1 = sim.beta1 * float(np.abs(comps.mzm1_rf.H(np.array([fi])))[0])
    bk = sim.beta_m * a * np.abs(comps.mzm2_rf.H(fcs))
    th1, th2 = np.pi / 2 * (1 + imp.bias1_of(i)), np.pi / 4 + np.pi / 2 * imp.bias2_err
    ns = np.arange(-n_max, n_max + 1)
    cn = np.sqrt(2) * jv(ns, b1) * (A * np.exp(1j * th1) + B * (-1.0) ** ns * np.exp(-1j * th1))
    ms = _m_vectors(len(bk), order)
    jm = np.prod([jv(ms[:, k], bk[k]) for k in range(len(bk))], axis=0)
    dm = np.sqrt(2) * jm * (A * np.exp(1j * th2) + B * (-1.0) ** ms.sum(1) * np.exp(-1j * th2))
    amp = cn[:, None] * dm[None, :]
    keep = np.abs(amp) >= rel_min * np.abs(amp).max()
    ia, im = np.nonzero(keep)
    n, m, amp0 = ns[ia], ms[im], amp[ia, im]
    nfi = n * fi
    nu = nfi + m @ fcs
    S = amp0 * comps.wdm.H(nfi) * comps.wdm.H(nu)
    return dict(n=n, m=m, nfi=nfi, nu=nu, amp0=amp0, S=S)


def _hash_weights(width):
    """Веса линейного 64-битного хеша вектора длины `width` (общие для `_line_hash` и `_out_wdm_factor`)."""
    return np.random.default_rng(12345).integers(1, 2 ** 63, size=width, dtype=np.uint64) | np.uint64(1)


def _line_hash(fl):
    """Линейный 64-битный хеш целочисленного вектора линии (n, m_1..m_K): хеш разности векторов — разность хешей."""
    v = np.concatenate([fl["n"][:, None], fl["m"]], axis=1).astype(np.uint64)
    return (v * _hash_weights(v.shape[1])).sum(1)


def _rin_wdm_sum(fl, wdm, F):
    """Sum_D |G(D, F)|^2 — множитель шума RIN с АЧХ WDM (F, Гц; амплитуды `field_lines`).

    Малый шум интенсивности eps(t) даёт шум поля (eps/2) E на лазере; он проходит МЦМ1, MUX, T2 и DEMUX. Шум тока на F:
    sum_D eps(F - D) G(D, F), D = nu_b - nu_a, f = F - D, q_b(f) = c_b d_b H(n_b f_i + f) H(nu_b + f),
    G = 1/2 sum_(пары с данной D и одинаковой разностью векторов линий) [S_a* q_b(f) + S_b q_a*(-f)] (второе слагаемое —
    сопряжённая часть фототока). Пары с одинаковым вектором разности имеют одну фазу и складываются по амплитуде, прочие
    — по мощности. При идеальной АЧХ сумма равна <(A1 A2)^2> = A1sq A2sq (`noise_contributions`).
    """
    nu, nfi, a0, S = fl["nu"], fl["nfi"], fl["amp0"], fl["S"]
    H = wdm.H
    f = F - (nu[None, :] - nu[:, None])                         # строка a, столбец b
    t1 = 0.5 * np.conj(S)[:, None] * a0[None, :] * H(nfi[None, :] + f) * H(F + nu)[:, None]
    t2 = 0.5 * S[None, :] * np.conj(a0[:, None] * H(nfi[:, None] - f) * H(nu - F)[None, :])
    key = _line_hash(fl)
    key = (key[None, :] - key[:, None]).ravel()
    _, inv = np.unique(key, return_inverse=True)
    g = (t1 + t2).ravel()
    gr, gi = np.bincount(inv, g.real), np.bincount(inv, g.imag)
    return float(np.sum(gr ** 2 + gi ** 2))


def _out_wdm_factor(fl, k, sideband):
    """Множитель АЧХ WDM к амплитуде линии out: |sum S_a* S_b| с WDM / без, по парам с разностью векторов (2, -+e_k)."""
    key = _line_hash(fl)
    target = np.zeros(1 + fl["m"].shape[1], np.int64)
    target[0], target[1 + k] = 2, -1 if sideband == "lower" else 1
    dkey = (target.astype(np.uint64) * _hash_weights(len(target))).sum()
    order = np.argsort(key)
    pos = np.searchsorted(key[order], key + dkey)
    pos = np.minimum(pos, len(key) - 1)
    b = order[pos]
    ok = key[b] == key + dkey
    a = np.nonzero(ok)[0]
    b = b[ok]
    num = np.sum(np.conj(fl["S"][a]) * fl["S"][b])
    den = np.sum(np.conj(fl["amp0"][a]) * fl["amp0"][b])
    if len(a) == 0 or abs(den) == 0:
        raise ValueError(f"_out_wdm_factor: нет пар линий с разностью векторов (2, {'-' if sideband == 'lower' else '+'}e_{k}) "
                         "или их сумма S_a* S_b равна нулю — множитель WDM к амплитуде линии out не определён")
    return float(abs(num) / abs(den))


def _ase_wdm(fl, wdm, F, fs, n_grid=4096):
    """(w_ss, f_ss) — множители АЧХ WDM для ASE: w_ss = sum |S_a|^2 1/2 [|H(nu_a + F)|^2 + |H(nu_a - F)|^2] / sum |c_n d_p|^2
    (сигнал-спонтанное, частоты сворачиваются в полосу модели +-fs/2), f_ss = integral |H(nu)|^2 |H(nu + F)|^2 dnu по
    сетке модели (вместо f_s; сворачивание — биение на дискретной сетке)."""
    def fold(x):
        return (x + fs / 2) % fs - fs / 2

    p = np.abs(fl["S"]) ** 2
    h2 = lambda x: np.abs(wdm.H(fold(x))) ** 2   # noqa: E731
    w_ss = float(np.sum(p * 0.5 * (h2(fl["nu"] + F) + h2(fl["nu"] - F))) / np.sum(np.abs(fl["amp0"]) ** 2))
    nu = np.arange(n_grid) / n_grid * fs - fs / 2
    f_ss = float(fs * np.mean(h2(nu) * h2(nu + F)))
    return w_ss, f_ss


def _input_bw(plan, sim, imp, k, fs, n_rs=512):
    """Поправка входного BPF (`noise.input_noise`) к входному C/N несущей k: (w, D), SNR^-1 = w 10^(-C/N_eff/10) + D.

    Фазово-нулевой Баттерворт 4-го порядка (`sosfiltfilt`) даёт амплитудную АЧХ H(f) = 1/(1 + (tan(pi f/fs)/tan(pi c/fs))^8)
    на отстройке f от середины входной полосы, c — срез. Фильтр действует и на шум, и на сигнал: у крайних несущих
    край спектра сигнала ослаблен, и это искажение (ISI после согласованного фильтра) приёмник учитывает как ошибку.
    С RC(v) = |RRC(v)|^2 и R_f(v) = sum_m H(f_k + v + m Rs) RC(v + m Rs) (свёртка по Найквисту; mean R_f = g — усиление
    сигнала, var R_f — энергия ISI): w = (sum H^2 RC / sum RC)/|g|^2 — доля шума в слоте с нормировкой на усиление,
    D = mean|R_f - g|^2/|g|^2. Только для импульса rrc; n_rs — число узлов сетки на Rs.
    """
    rs = sim.Rs * 1e9
    span = (max(c.f_GHz for c in plan.carriers) - min(c.f_GHz for c in plan.carriers)) * 1e9
    cut = imp.input_bw_factor * (1 + sim.alpha_eff) * rs / 2 + span / 2
    fk = (plan.carriers[k].f_GHz - plan.f_mid()) * 1e9
    nu = (np.arange(3 * n_rs) - 3 * n_rs // 2) * (rs / n_rs)
    al = max(sim.alpha, 1e-9)                              # alpha = 0 — прямоугольный RC
    x = np.abs(nu) / rs
    rc = np.where(x <= (1 - al) / 2, 1.0, np.where(x <= (1 + al) / 2, 0.5 * (1 + np.cos(np.pi / al * (x - (1 - al) / 2))), 0.0))
    H = 1 / (1 + (np.tan(np.pi * (fk + nu) / fs) / np.tan(np.pi * cut / fs)) ** 8)
    rf = (H * rc).reshape(3, n_rs).sum(0)
    g = rf.mean()
    return float(np.sum(H ** 2 * rc) / np.sum(rc) / abs(g) ** 2), float(np.mean(np.abs(rf - g) ** 2) / abs(g) ** 2)


def _mzm_kappa(er_dB):
    """Множитель гармоник интенсивности МЦМ при конечном ER: |T|^2 = 1/2 [1 - kappa cos(...)], kappa = (e-1)/(e+1)."""
    if er_dB is None:
        return 1.0
    e = 10 ** (er_dB / 10)
    return float((e - 1) / (e + 1))


def _lo_pn_noise(table, lines, f_out, rs, f_cut, block=None, h1=None, f_i=None):
    """Мощность фазового шума гетеродина в слоте f_out ± Rs/2 (А^2, без множителя U), Гц.

    Линия порядка n по гетеродину и амплитуды A на частоте f_l несёт n*phi(t): шум тока —
    (n A)^2/4 * [S_phi(|f - f_l|) + S_phi(f + f_l)] (односторонняя СПМ тока; второй член — от зеркальной
    линии -f_l, при белой полке он равен первому), S_phi = 2 * 10^(L/10) (L — таблица гетеродина,
    за краями — крайние значения). Мощность в слоте — интеграл по слоту; отстройки |f - f_l| < f_cut
    (разрешение записи) не считаются, а при заданном block (подстройка фазы блоками) спектр шума взвешивается
    1 - sinc^2(d block / Rs). h1 — функция |H_мцм1|(f, Гц) (с f_i, ГГц): шум фазы гетеродина лежит на боковых
    драйвера f_i +- d, поэтому спектр умножается на [|H(f_i + d)|^2 + |H(f_i - d)|^2] / (2 |H(f_i)|^2).
    lines — список (f_l ГГц, n, A). Белая полка таблицы действует на все линии гетеродина, в том
    числе на удалённые от слота (2f_i, 4f_i и их продукты).
    """
    from scipy.integrate import trapezoid

    from .noise import interp_L

    def s_int(a, b):                       # интеграл S_phi(|d|) по d из [a, b] с вырезом |d| < f_cut
        tot = 0.0
        for lo, hi in ((max(a, f_cut), b), (max(-b, f_cut), -a)):
            if hi > lo:
                d = np.geomspace(lo, hi, 400)
                w = 1.0 if block is None else 1 - np.sinc(d * block / rs) ** 2
                if h1 is not None:
                    w = w * (h1(f_i * 1e9 + d) ** 2 + h1(f_i * 1e9 - d) ** 2) / (2 * h1(f_i * 1e9) ** 2)
                tot += trapezoid(2 * 10 ** (interp_L(table, d) / 10) * w, d)
        return tot

    pw = 0.0
    for fl, n, A in lines:
        d, d_img = (f_out - fl) * 1e9, (f_out + fl) * 1e9      # положительная и зеркальная (-f_l) линии
        pw += (n * A) ** 2 / 4 * (s_int(d - rs / 2, d + rs / 2) + s_int(d_img - rs / 2, d_img + rs / 2))
    return pw


def noise_contributions(cfg, i, wdm=False, input_bw=False):
    """Вклад каждого источника шума в SNR ветки i (дБ) по замкнутым формулам; имена — как у `budget.noise_budget`.

    SNR = (A^2/2)/(N1 Rs): A — амплитуда полезной линии (`lines_multitone['out']`, с учётом полос, ER
    и ухода смещения МЦМ1), N1 — односторонняя СПМ тока шума на частоте линии (А^2/Гц), Rs — шумовая
    полоса согласованного фильтра. Источники (параметры не заданы в cfg.imp — как в `noise_budget`):
      - 'input C/N + NF': C/N_eff = C/N - NF(Фрис) в полосе Rs по самой сильной несущей,
        SNR = C/N_eff * (a_k/a_max)^2 (линейно по малому шуму);
      - 'RIN + linewidth': ток умножается на 1 + eps, N1 = 10^(RIN/10) <I^2> (ширина линии в прямом
        детектировании шума не даёт);
      - 'PD shot + thermal': N1 = 2q(<I> + I_d) + 4kT/R_L (I_d = 5 нА, как в OptiCommPy);
      - 'amplifier after PD': N1 = (F-1) 4kT/R_L, после полосы ФД;
      - 'EDFA ASE': биения сигнал-спонтанное N1 = 4 R^2 P_s S_ASE и спонтанное-спонтанное (две
        поляризации) N1 = 4 R^2 S_ASE^2 fs;
      - 'LO phase noise (synth)', '... (DVB-S2, ref.)': линия порядка n по гетеродину несёт n*phi (линия
        2f_i — 2 phi, то есть +6 дБ), `_lo_pn_noise`: сумма по всем линиям тока (n = 1…4, продукты и
        сами 2f_i, 4f_i) шума (n A)^2/4 * [S_phi(|f - f_l|) + S_phi(f + f_l)] в слоте; подстройка фазы блоками
        (вес 1 - sinc^2(d block/Rs), если block_symbols задана, иначе вырез отстроек ниже разрешения Rs/n_sym). Включает белую полку таблицы от всех
        линий гетеродина, а не только фазовый шум самой полезной линии; спектр шума взвешен АЧХ МЦМ1 на боковых
        драйвера f_i +- d (множитель [|H(f_i+d)|^2 + |H(f_i-d)|^2]/(2|H(f_i)|^2));
      - 'drivers (OIP3, HD2)', 'bias drift (1 draw)': замкнутой формулы нет, значение None.
    При bias2_err != 0 формул нет и для всех строк, где нужна амплитуда линии out (учёта cos 2d2 в
    шумовых формулах нет): значение None; остаётся только 'input C/N + NF'.
    Среднее <I> и <I^2> — по независимым фазам гетеродина и тонов (многотоновое приближение). Входной
    шум считается без учёта нелинейности МЦМ2 для шума; выходного BPF в формулах нет (как в бюджете).
    wdm=True — АЧХ WDM в формулах RIN и ASE по линиям оптического поля (`field_lines`): шум RIN —
    N1 = 10^(RIN/10) U^2 sum_D |G(D, F)|^2 (`_rin_wdm_sum`); ASE — сигнал-спонтанное с весом
    sum_a |S_a|^2 1/2 [|H(nu_a + F)|^2 + |H(nu_a - F)|^2] / sum_a |S_a|^2 и спонтанное-спонтанное с
    интегралом |H(nu)|^2 |H(nu + F)|^2 вместо f_s (`_ase_wdm`); амплитуда линии out у RIN, ASE и усилителя умножается
    на отношение |sum S_a* S_b| с АЧХ WDM и без неё по парам линий поля (`_out_wdm_factor`; нет подходящих пар —
    ValueError); у ФД и фазового шума — нет (у ФД среднее I_dc остаётся без АЧХ WDM, и множитель ухудшает согласие с
    эталоном: F4 +0,06 -> -0,40 дБ; у фазового шума его шум WDM тоже ослабляет, формулы нет). Только при bias2_err = 0.
    wdm=False — прежние числа.
    input_bw=True — поправка входного BPF к 'input C/N + NF' (`_input_bw`): фильтр ослабляет край спектра крайней несущей, и
    искажение сигнала (ISI) становится ошибкой; SNR^-1 = w 10^(-C/N_eff/10) + D. Только для импульса rrc. input_bw=False
    — прежние числа.
    """
    from dataclasses import replace

    from .noise import K_B, LO_PRESETS, n_ase, nf_cascade
    from .params import resolve_sps
    from .response import Response
    from .signals import carrier_weights

    plan, sim, imp, comps = cfg.plan, cfg.sim, cfg.imp, cfg.comps
    imp.check(plan.N)
    k = plan.routes[i].carrier
    a = carrier_weights(plan.carriers)
    betas = list(sim.beta_m * a)
    fcs = [c.f_GHz for c in plan.carriers]
    fi, side = plan.f_lo_GHz[i], plan.routes[i].sideband
    e1 = imp.bias1_of(i)                                       # уход МЦМ2 в формулах шума не учитывается
    kap = _mzm_kappa(imp.er_dB)
    rs = sim.Rs * 1e9
    Q = 1.602176634e-19
    T = sim.Tc + 273.15
    loss = [10 ** (-d / 10) for d in imp.loss_dB]           # по мощности: МЦМ1, MUX, МЦМ2, DEMUX
    P0 = 1e-3 * 10 ** ((sim.P_dBm + imp.dP_of(i)) / 10)   # мощность лазера ветки

    # эффективные индексы (полосы МЦМ), множители интенсивности A1, A2 и их моменты по фазам
    b1 = sim.beta1 * np.abs(comps.mzm1_rf.H(np.array([fi * 1e9])))[0]
    bk = [b * np.abs(comps.mzm2_rf.H(np.array([f * 1e9])))[0] for b, f in zip(betas, fcs)]
    c1 = np.cos(np.pi * e1)
    pj04 = float(np.prod([jv(0, 4 * b) for b in bk]))
    A1m = 1 - kap * c1 * jv(0, 2 * b1)
    A2m = 1.0                                              # среднее A2 равно 1 только при bias2_err = 0 (иначе строки — None)
    A1sq = 1 - 2 * kap * c1 * jv(0, 2 * b1) + kap ** 2 / 2 * (1 + np.cos(2 * np.pi * e1) * jv(0, 4 * b1))
    A2sq = 1 + kap ** 2 / 2 * (1 - pj04)
    comps_nopd = replace(comps, pd=Response())
    amp, _ = lines_multitone(sim.beta1, betas, k, fcs, fi, side, e1, comps=comps_nopd)
    amp_out = amp["out"][1] * kap * kap                    # ER: гармоники обеих МЦМ умножаются на kappa
    f_out = plan.line_info(i)[0]
    h_pd = float(np.abs(comps.pd.H(np.array([f_out * 1e9])))[0])

    def ctx(edfa):
        """(U, P_mean, ks): U = R P0 L_gain ks/4 (ед. тока), P_mean — средняя мощность на ФД с учётом ks, Вт;
        ks — множитель подстройки мощности на ФД до rx_power_dBm (1, если мощность не задана)."""
        g = 10 ** (imp.edfa_G_dB / 10) if edfa else 1.0
        lg = np.prod(loss) * g
        pm = P0 * lg * A1m * A2m / 4
        ks = 1.0 if imp.rx_power_dBm is None else 1e-3 * 10 ** (imp.rx_power_dBm / 10) / pm
        return sim.R * P0 * lg * ks / 4, ks * pm, ks

    fl = field_lines(cfg, i) if wdm and imp.bias2_err == 0 else None
    # АЧХ WDM в амплитуде линии out (RIN, ASE, усилитель); у ФД (I_dc без WDM) и фазового шума не применяется
    w_out = _out_wdm_factor(fl, k, side) if fl is not None else 1.0

    def snr(N1, U, post_pd=False, wdm_amp=True):
        A = U * amp_out * (w_out if wdm_amp else 1.0) * (h_pd if post_pd else 1.0)
        return float(10 * np.log10(A ** 2 / 2 / (N1 * rs)))

    U, Pm, ks = ctx(imp.edfa)
    cn_in = imp.input_cn_dB if imp.input_cn_dB is not None else 20.0
    nf = nf_cascade(imp.nf_lna_dB, imp.g_lna_dB, imp.nf_driver_dB)
    rin = imp.rin_dBHz if imp.rin_dBHz is not None else -150.0
    amp_nf = imp.amp_nf_dB if imp.amp_nf_dB is not None else 3.0
    cn_k = cn_in - nf + 20 * np.log10(a[k] / a.max())
    if input_bw and sim.pulse == "rrc":
        w_bw, d_bw = _input_bw(plan, sim, imp, k, resolve_sps(plan, sim) * rs)
        cn_k = -10 * np.log10(w_bw * 10 ** (-cn_k / 10) + d_bw)
    out = {"input C/N + NF": float(cn_k)}
    if imp.bias2_err != 0:                                 # формул с cos 2d2 нет: строки, зависящие от амплитуды линии, — None
        out.update({n: None for n in ("RIN + linewidth", "PD shot + thermal", "amplifier after PD", "EDFA ASE",
                                      "LO phase noise (synth)", "LO phase noise (DVB-S2, ref.)",
                                      "drivers (OIP3, HD2)", "bias drift (1 draw)")})
        return out
    f_out_Hz = f_out * 1e9
    rin_mult = A1sq * A2sq if not wdm else _rin_wdm_sum(fl, comps.wdm, f_out_Hz)
    out["RIN + linewidth"] = snr(10 ** (rin / 10) * U ** 2 * rin_mult, U)
    I_dc = sim.R * Pm
    out["PD shot + thermal"] = snr(2 * Q * (I_dc + 5e-9) + 4 * K_B * T / sim.RL, U, wdm_amp=False)
    out["amplifier after PD"] = snr((10 ** (amp_nf / 10) - 1) * 4 * K_B * T / sim.RL, U, post_pd=True)
    Ue, Pme, kse = ctx(True)
    n_a = n_ase(imp.edfa_G_dB, imp.edfa_NF_dB, imp.edfa_lambda_nm) * loss[3]
    fs = resolve_sps(plan, sim) * rs
    w_ss, f_ss = (1.0, fs) if not wdm else _ase_wdm(fl, comps.wdm, f_out_Hz, fs)
    out["EDFA ASE"] = snr(4 * sim.R ** 2 * (Pme * kse * n_a * w_ss + n_a ** 2 * f_ss * kse ** 2), Ue)
    f_cut = rs / sim.n_sym
    prods = multitone_products(b1, bk, fcs, e1)
    lo_lines = []
    for n in (1, 2, 3, 4):
        c_lo = 2 * abs(jv(n, 2 * b1)) * kap * (abs(np.sin(np.pi * e1)) if n % 2 else abs(c1))
        lo_lines.append((n * fi, n, c_lo * A2m))
        for p in prods:
            for sg in (1, -1):
                lo_lines.append((abs(n * fi + sg * p["p_GHz"]), n, c_lo * kap * p["prod"]))
    for name, prof in (("LO phase noise (synth)", "synth_typical"), ("LO phase noise (DVB-S2, ref.)", "dvbs2_mask")):
        out[name] = float(10 * np.log10(amp_out ** 2 / 2 / _lo_pn_noise(LO_PRESETS[prof], lo_lines, f_out, rs, f_cut, sim.rx_block,
                                                                       lambda f: np.abs(comps.mzm1_rf.H(np.atleast_1d(f))), fi)))
    out["drivers (OIP3, HD2)"] = None
    out["bias drift (1 draw)"] = None
    return out


def noise_approx(cfg, i, wdm=False, input_bw=False):
    """Имена источников, формула которых для ветки i — приближение (кортеж, порядок как у `noise_contributions`).

    Параметры wdm и input_bw — те же, что у `noise_contributions`. Правила:
      - 'RIN + linewidth', 'EDFA ASE': поправка WDM не включена или не принята (`WDM_ACCEPTED`) и ослабление WDM
        -20 lg|H_w(f)| больше WDM_APPROX_dB на частоте f_out или на 2 f_i ветки;
      - 'input C/N + NF': beta_m > INPUT_BETA_MAX (компрессия МЦМ2 в формуле не учтена) или крайняя несущая (по частоте) при
        K >= INPUT_EDGE_K, если поправка входного BPF не включена, не принята или неприменима (импульс не rrc);
      - 'LO phase noise (synth)': помечается на всех ветках, если LO_PN_APPROX;
      - остальные источники не помечаются.
    """
    plan, sim, comps = cfg.plan, cfg.sim, cfg.comps
    f_out, fi = plan.line_info(i)[0], plan.f_lo_GHz[i]
    att = max(-20 * np.log10(max(float(np.abs(comps.wdm.H(np.array([f * 1e9])))[0]), 1e-12)) for f in (f_out, 2 * fi))
    out = []
    if input_bw and INPUT_BW_ACCEPTED and sim.pulse == "rrc":
        edge = False
    else:
        k = plan.routes[i].carrier
        fcs = [c.f_GHz for c in plan.carriers]
        edge = plan.K >= INPUT_EDGE_K and fcs[k] in (min(fcs), max(fcs))
    if sim.beta_m > INPUT_BETA_MAX or edge:
        out.append("input C/N + NF")
    for name in ("RIN + linewidth", "EDFA ASE"):
        if att > WDM_APPROX_dB and not (wdm and WDM_ACCEPTED[name]):
            out.append(name)
    if LO_PN_APPROX:
        out.append("LO phase noise (synth)")
    order = ("input C/N + NF", "RIN + linewidth", "EDFA ASE", "LO phase noise (synth)")
    return tuple(n for n in order if n in out)
