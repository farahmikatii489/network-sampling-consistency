"""Mean-field approximation for the triangle ERGM, P(y) ∝ exp(θ T(y)), θ ≥ 0.

Given every other edge, edge (i, j) is present with probability σ(θ c_ij),
where c_ij is the number of common neighbours of i and j. Treating the other
edges as independent with density p gives E[c_ij] = (N - 2) p², and the
density must satisfy

    p = σ(a p²),   a = θ (N - 2).

For every a ≥ 0 this has exactly one solution p*(a) in [1/2, 1), increasing
in a, with 1 - p*(a) ≈ e^{-a} for large a. Under the same approximation the
3-vertex sample has Binomial(3, p*) edges, which gives a prediction for the
selection gap that depends on θ and N.
"""
from math import comb, exp, log

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .mcmc import three_vertex_probs, tv_from_classes


def meanfield_tail(a):
    """1 - p*(a), where p* solves p = σ(a p²), for a ≥ 0.

    Solved on a log scale, s = ln(1 - p), so it stays accurate when p* is
    extremely close to 1:  ln(1 - e^s) - s = a (1 - e^s)².
    The root lies in [-a - 50, ln(1/2)].
    """
    if a < 0:
        raise ValueError("mean-field density is only derived here for a = θ(N - 2) ≥ 0")
    if a == 0:
        return 0.5
    f = lambda s: np.log1p(-exp(s)) - s - a * (1 - exp(s)) ** 2
    return exp(brentq(f, -a - 50, log(0.5), xtol=1e-14, rtol=1e-15))


def meanfield_density(a):
    """The solution p* of p = σ(a p²) for a ≥ 0."""
    return 1.0 - meanfield_tail(a)


def meanfield_class_probs(theta, N):
    """Mean-field P_N(k), k = 0..3: Binomial(3, p*) with a = θ(N - 2)."""
    q = meanfield_tail(theta * (N - 2))
    p = 1.0 - q
    return np.array([comb(3, k) * p**k * q ** (3 - k) for k in range(4)])


def meanfield_gap(theta, N):
    """Mean-field prediction of the selection gap TV(S_{3,N} Y_N, Y_3)."""
    return tv_from_classes(meanfield_class_probs(theta, N), three_vertex_probs(theta))


def meanfield_peak_theta(N, theta_max=5.0):
    """θ that maximises the mean-field gap at fixed N."""
    r = minimize_scalar(lambda t: -meanfield_gap(t, N), bounds=(1e-6, theta_max),
                        method="bounded", options={"xatol": 1e-8})
    return r.x


def asymptotic_peak_a(N):
    """Large-N peak location: θ_peak (N - 2) ≈ ln(N - 2) + ln(192 / 7).

    From equating d/dθ (p*)³ ≈ 3 (N - 2) e^{-θ(N - 2)} with
    d/dθ e^θ / (7 + e^θ) ≈ 7 / 64 near θ = 0.
    """
    return log(N - 2) + log(192 / 7)
