"""Exact distributions of small random graph models, by enumeration."""
import numpy as np

from .graphs import all_graphs, triangle_counts, selection_index


def _normalise(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def erdos_renyi(n, p):
    """P(Y_n = y) for the Erdős–Rényi–Gilbert model: each edge independently w.p. p."""
    g = all_graphs(n)
    edges = g.sum(axis=1)
    return _normalise(edges * np.log(p) + (g.shape[1] - edges) * np.log1p(-p))


def ergm(n, theta_edges=0.0, theta_triangles=0.0):
    """P(Y_n = y) ∝ exp(θ_E · #edges + θ_T · #triangles).

    theta_triangles = 0 reduces to Erdős–Rényi with p = e^θ_E / (1 + e^θ_E).
    """
    g = all_graphs(n)
    logw = theta_edges * g.sum(axis=1) + theta_triangles * triangle_counts(g, n)
    return _normalise(logw)


def select(prob_N, N, n):
    """Distribution of S_{n,N} Y_N: the induced subgraph on the first n vertices."""
    return np.bincount(selection_index(N, n), weights=prob_N, minlength=2 ** (n * (n - 1) // 2))


def tv_distance(p, q):
    """Total variation distance between two distributions on the same space."""
    return 0.5 * np.abs(p - q).sum()


def consistency_gap(model, N, n, **params):
    """TV distance between S_{n,N} Y_N and Y_n, both drawn from `model`.

    Zero (up to rounding) iff the model is consistent under selection at (N, n).
    """
    return tv_distance(select(model(N, **params), N, n), model(n, **params))
