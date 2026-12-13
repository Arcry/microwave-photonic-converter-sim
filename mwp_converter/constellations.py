"""Созвездия: PSK (OptiCommPy) и APSK (кольца 4+12 и 4+12+16) с единичной средней мощностью."""
import numpy as np
from optic.comm.modulation import grayMapping

# Значения — ETSI EN 302 307-1 V1.4.1, п. 5.4.3–5.4.4 (Table 9, Table 10, Figure 11, Figure 12): γ для
# скорости кода 3/4, оптимум для линейного канала.
# Число точек на кольцах (от внутреннего к внешнему).
APSK_RINGS = {16: (4, 12), 32: (4, 12, 16)}
# Радиусы колец относительно внутреннего: 1, γ1 = R2/R1, γ2 = R3/R1.
APSK_RADII = {16: (1.0, 2.85), 32: (1.0, 2.84, 5.27)}
# Фаза первой точки каждого кольца, рад; точки кольца — phase + k·2π/n.
APSK_PHASES = {16: (np.pi / 4, np.pi / 12), 32: (np.pi / 4, np.pi / 12, 0.0)}


def check_mod(mod, M=None, key="mod"):
    """Проверка типа созвездия ("psk" | "apsk") и, для APSK при заданном M, допустимого M (16 или 32); иначе ValueError."""
    if mod not in ("psk", "apsk"):
        raise ValueError(f"{key}: ожидалось 'psk' или 'apsk', получено {mod!r}")
    if mod == "apsk" and M is not None and M not in APSK_RINGS:
        raise ValueError(f"{key}: APSK поддерживается для M = 16 и 32, получено M = {M}")


def constellation(mod, M):
    """Точки созвездия (комплексный массив длины M) с единичной средней мощностью.

    mod = "psk" — M-PSK из OptiCommPy (как в make_psk_baseband); mod = "apsk" — M = 16 (4+12)
    или 32 (4+12+16), точки колец идут подряд от внутреннего кольца к внешнему.
    """
    if mod == "psk":
        pts = np.asarray(grayMapping(M, "psk"), dtype=complex)    # OptiCommPy отдаёт complex64
        return pts / np.sqrt(np.mean(np.abs(pts) ** 2))
    check_mod(mod, M)
    pts = np.concatenate([r * np.exp(1j * (ph + 2 * np.pi * np.arange(n) / n))
                          for n, r, ph in zip(APSK_RINGS[M], APSK_RADII[M], APSK_PHASES[M])])
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))
