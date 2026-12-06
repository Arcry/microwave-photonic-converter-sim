"""Оценка предыскажителя: метрики по веткам и наблюдаемые сигналы для обучения по обратной связи.

Предыскажитель — функция pre(x, fs) -> x' над композитной входной огибающей на частоте модели
(fs — частота дискретизации, Гц; x — комплексный массив mean|x|^2 = 1). Он применяется к композиту
после сложения несущих; эталоны приёмника остаются чистыми.

Нормировка и `drive_rms` — в docstring `signals.make_multicarrier_baseband`.
"""
from .dataset.record import align_sps, rec_x, rec_y
from .interference import ci_runs, npr
from .model import run_all
from .signals import make_multicarrier_baseband


def evaluate_predistorter(cfg, pre=None, branches=None, with_npr=False):
    """Метрики предыскажителя по веткам: список словарей (по одному на ветку из `branches`, по умолчанию все).

    Ключи: branch, carrier, f_out (ГГц), evm_pct (без эквалайзера), evm_eq_pct (с эквалайзером; None, если
    `sim.equalizer = "none"`), ci_dB (C/I по I_mod), ci_imd_dB (C/IMD), ci_aci_dB (C/ACI), npr_dB (None, если
    `with_npr = False`), drive_rms (RMS огибающей после предыскажения при RMS 1 до него; реальный драйв —
    beta_m·drive_rms, см. `signals.make_multicarrier_baseband`).
    C/I, C/IMD, C/ACI считает `interference.ci_runs` (прогоны 0-3), предыскажитель применяется во всех
    прогонах, в прогоне 2 — к композиту без несущей ветки. pre=None — метрики прежнего пути.
    """
    idx = range(cfg.plan.N) if branches is None else list(branches)
    rows = []
    for i in idx:
        r = ci_runs(cfg, i, split=True, pre=pre)
        rows.append(dict(branch=i, carrier=r["carrier"], f_out=r["f_out"], evm_pct=r["evm_pct"],
                         evm_eq_pct=r["evm_eq_pct"], ci_dB=r["ci_dB"], ci_imd_dB=r["ci_imd_dB"],
                         ci_aci_dB=r["ci_aci_dB"], npr_dB=npr(cfg, i, pre=pre) if with_npr else None,
                         drive_rms=r["drive_rms"]))
    return rows


def observe(cfg, i, pre=None):
    """Сигнал обратной связи ветки i: пара (x, y_pre) на частоте записи генератора наборов данных.

    x — композитная огибающая на входе преобразователя (после предыскажения, если pre задан; до входного
    шума), центр полосы — `plan.f_mid()`; y_pre — фототок ветки до BPF, перенесённый на нуль с перенесённой
    середины входной полосы, ФНЧ и прореживание. Оба — complex64 одной длины. Модель считается тем же вызовом
    (`run_all`) и теми же функциями записи (`rec_x`, `rec_y`), что в `dataset.record.make_record`, поэтому
    пара совпадает с записью генератора.

    SpS модели округляется вверх до кратного 64 (как в генераторе: прореживание до частоты записи целое), так что
    частота модели fs может отличаться от частоты `evaluate_predistorter` при `SpS = "auto"`. Поэтому `pre`
    должен использовать переданный ему fs, а не частоту, вычисленную самостоятельно. Шумы — по `cfg.imp`.
    """
    plan = cfg.plan
    sim = align_sps(plan, cfg.sim)
    sps = int(sim.SpS)
    tx = make_multicarrier_baseband(plan, sim, sps, pre=pre)
    res = run_all(plan, sim, cfg.imp, cfg.comps, baseband=tx, keep_fields=False, indices=[i])[0]
    return rec_x(plan, sim, res.meta["x"]), rec_y(plan, sim, i, res.I)[0]
