"""Initial filament geometry and discrete elastic forces."""
"""The following code is adapted from the Regularized Stokeslet Code from https://github.com/muddin21/RegularizedStokeslet"""

import numpy as np


def initial_axial_derivative(s, _x, wavenumber, amplitude):
    """Axial derivative of the prescribed initial centerline."""
    return np.sqrt(1 - amplitude ** 2 * wavenumber ** 2 * np.cos(wavenumber * s) ** 2)


def preferred_curvature(s, t, wavenumber, amplitude, sigma, alpha):
    """Two-harmonic preferred curvature with zero phase offsets."""
    theta = wavenumber * s - sigma * t
    numerator = (amplitude * wavenumber ** 2 * np.sin(theta)
                 + 4 * alpha * wavenumber ** 2 * np.sin(2 * theta))
    denominator = np.sqrt(1 - (amplitude * wavenumber * np.cos(theta)
                               + 2 * alpha * wavenumber * np.cos(2 * theta)) ** 2)
    return numerator / denominator


def filament_forces(x, y, s, ds, t0, S_T, S_C, lam, Amp, sigma, s_sign,alpha=0.0):
    """Assemble stretching and bending forces at the filament nodes."""
    N = len(s)
    F = np.zeros((2, N), dtype=float)

    for i in range(N - 1):
        dx = x[i + 1] - x[i]
        dy = y[i + 1] - y[i]
        mag2 = dx * dx + dy * dy
        mag = np.sqrt(mag2)
        if mag > 1e-12:
            Ft = -S_T * ((mag / ds) - 1.0) * (np.array([dx, dy]) / mag)
        else:
            Ft = np.zeros(2, dtype=float)

        F[0, i]     -= Ft[0]
        F[0, i + 1] += Ft[0]
        F[1, i]     -= Ft[1]
        F[1, i + 1] += Ft[1]


    for i in range(1, N - 1):
        k1 = preferred_curvature(s_sign * s[i], t0, lam, Amp, sigma, alpha)

        D2_x = (x[i + 1] - 2.0 * x[i] + x[i - 1]) / (ds ** 2)
        D0_x = (x[i + 1] - x[i - 1]) / (2.0 * ds)
        D2_y = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (ds ** 2)
        D0_y = (y[i + 1] - y[i - 1]) / (2.0 * ds)

        curvature_term = (D2_x * D0_y - D0_x * D2_y) - k1

        F1 =  S_C * curvature_term * (D0_y / ds)
        F2 = -S_C * curvature_term * (D0_x / ds)

        Q1 = -S_C * 0.5 * curvature_term * D2_y
        Q2 =  S_C * 0.5 * curvature_term * D2_x

        F[0, i + 1] += -F1 - Q1
        F[0, i]     +=  2.0 * F1
        F[0, i - 1] += -F1 + Q1

        F[1, i + 1] += -F2 - Q2
        F[1, i]     +=  2.0 * F2
        F[1, i - 1] += -F2 + Q2

    return F
