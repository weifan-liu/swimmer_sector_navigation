"""Uncapped Bogacki–Shampine RK3(2) integration for one held action."""
from typing import NamedTuple

import numpy as np

from filament_mechanics import filament_forces, preferred_curvature

try:
    from numba import njit
    from numba.extending import register_jitable
except ImportError:
    HAS_NUMBA = False

    def njit(**kwargs):
        return lambda fn: fn
else:
    HAS_NUMBA = True
    register_jitable(preferred_curvature)

SOLVER = "uncapped_bs23_v1"
POSITION_TOL = 2e-7
LENGTH_TOL = 2e-7
DT_MIN = 1e-9
DT_MAX = 3.5e-4
forces = njit(cache=True, error_model="numpy")(filament_forces)


class Dynamics(NamedTuple):
    s: np.ndarray
    ds: float
    delta: float
    lam: float
    stretch: float
    bend: float
    amplitude: float
    sigma: float
    direction: int
    alpha: float
    eta: float


@njit(cache=True)
def rhs(x, t, p, log_power):
    force = forces(x[0], x[1], p.s, p.ds, t, p.stretch, p.bend,
                   p.lam, p.amplitude, p.sigma, p.direction, p.alpha)
    eps2 = p.delta**2
    const = 1.0 / (8 * np.pi * p.eta)
    v = np.zeros_like(x)
    for i in range(x.shape[1]):
        fx, fy = force[0, i], force[1, i]
        for j in range(x.shape[1]):
            dx, dy = x[0, j] - x[0, i], x[1, j] - x[1, i]
            r2 = dx * dx + dy * dy
            dot = fx * dx + fy * dy
            weight = const / (r2 + eps2)**1.5
            v[0, j] += weight * (fx * (r2 + 2 * eps2) + dot * dx)
            v[1, j] += weight * (fy * (r2 + 2 * eps2) + dot * dy)
    return v, np.sum(force * v) if log_power else 0.0


@njit(cache=True)
def arc_length(x):
    length = 0.0
    for j in range(x.shape[1] - 1):
        dx = x[0, j + 1] - x[0, j]
        dy = x[1, j + 1] - x[1, j]
        length += np.sqrt(dx * dx + dy * dy)
    return length


@njit(cache=True)
def integrate(x, start, end, h0, hmin, hmax, position_tol, length_tol, p, log_power):
    """Reject and retry from the same state when either error estimate exceeds tolerance."""
    t = start
    h = min(h0, hmax)
    lengths, samples = [], []
    rejected = 0
    min_used, max_used = np.inf, 0.0
    k1, p1 = rhs(x, t, p, log_power)
    evaluations = 1
    nominal_length = p.ds * (p.s.size - 1)
    while t < end:
        remaining = end - t
        h = min(h, remaining)
        t_next = end if h == remaining else t + h
        k2, p2 = rhs(x + (0.5 * h) * k1, t + 0.5 * h, p, log_power)
        k3, p3 = rhs(x + (0.75 * h) * k2, t + 0.75 * h, p, log_power)
        high = x + h * ((2/9) * k1 + (1/3) * k2 + (4/9) * k3)
        k4, p4 = rhs(high, t_next, p, log_power)
        evaluations += 3
        low = x + h * ((7/24) * k1 + (1/4) * k2 + (1/3) * k3 + (1/8) * k4)
        high_length = arc_length(high)
        low_length = arc_length(low)
        error = np.inf
        if (np.isfinite(high_length) and np.isfinite(low_length)
                and np.all(np.isfinite(k4)) and t_next > t
                and (not log_power or np.isfinite(p1 + p2 + p3 + p4))):
            position_error = np.max(np.abs(high - low)) / (nominal_length * position_tol)
            length_error = abs(high_length - low_length) / (nominal_length * length_tol)
            error = max(position_error, length_error)

        if error <= 1.0:
            x, t = high, t_next
            lengths.append(high_length)
            min_used, max_used = min(min_used, h), max(max_used, h)
            if log_power:
                samples.append((x, t, (2/9) * p1 + (1/3) * p2 + (4/9) * p3))
            k1, p1 = k4, p4
            factor = 4.0 if error == 0 else min(4.0, 0.9 * error**(-1/3))
            h = max(hmin, min(hmax, h * factor))
        else:
            rejected += 1
            if h <= hmin or t_next <= t:
                break
            factor = max(0.1, min(0.5, 0.9 * error**(-1/3)))
            h = max(hmin, h * factor)
    return x, t, lengths, samples, rejected, evaluations, min_used, max_used
