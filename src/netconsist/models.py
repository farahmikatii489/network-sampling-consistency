"""Exact distributions of small random graph models, by enumeration."""
from itertools import combinations

import numpy as np
from scipy.special import logsumexp, xlog1py, xlogy

from .graphs import (
    all_digraphs,
    all_edge_counts,
    all_triangle_counts,
    ordered_pairs,
    selection_index,
)


def _normalise(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def erdos_renyi(n, p):
    """P(Y_n = y) for the Erdős–Rényi–Gilbert model: each edge independently w.p. p."""
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    edges = all_edge_counts(n)
    # xlogy(0, 0) = 0, so p = 0 and p = 1 give the empty and the complete graph.
    return _normalise(xlogy(edges, p) + xlog1py(n * (n - 1) // 2 - edges, -p))


def ergm(n, theta_edges=0.0, theta_triangles=0.0):
    """P(Y_n = y) ∝ exp(θ_E · #edges + θ_T · #triangles).

    theta_triangles = 0 reduces to Erdős–Rényi with p = e^θ_E / (1 + e^θ_E).
    """
    logw = theta_edges * all_edge_counts(n) + theta_triangles * all_triangle_counts(n)
    return _normalise(logw)


# --- p1 model (Holland & Leinhardt 1981) -----------------------------------
#
# P(Y = y) ∝ exp(ρ Σ_{i<j} y_ij y_ji + θ y.. + Σ_i α_i y_i. + Σ_j β_j y.j)
#
# α and β are per-vertex parameters. They are passed as arrays of length
# at least n and only the first n entries are used, so the same parameter
# vectors can be given to the N-vertex and n-vertex models.


def p1_sufficient_stats(digraphs, n):
    """Mutual dyads, out-degrees and in-degrees of each directed graph.

    Returns (mutual, out_deg, in_deg) with shapes (G,), (G, n), (G, n).
    """
    op = ordered_pairs(n)
    idx = {p: c for c, p in enumerate(op)}
    mutual = sum(digraphs[:, idx[(i, j)]] & digraphs[:, idx[(j, i)]]
                 for i, j in combinations(range(n), 2))
    senders = np.array([i for i, _ in op])
    receivers = np.array([j for _, j in op])
    g = digraphs.astype(np.int64)
    out_deg = np.stack([g[:, senders == v].sum(axis=1) for v in range(n)], axis=1)
    in_deg = np.stack([g[:, receivers == v].sum(axis=1) for v in range(n)], axis=1)
    return np.asarray(mutual, dtype=np.int64), out_deg, in_deg


def p1(n, rho, theta, alpha, beta):
    """P(Y_n = y) for the p1 model, by enumerating every directed graph on n vertices."""
    alpha, beta = np.asarray(alpha, float)[:n], np.asarray(beta, float)[:n]
    g = all_digraphs(n)
    mutual, out_deg, in_deg = p1_sufficient_stats(g, n)
    logw = rho * mutual + theta * g.sum(axis=1) + out_deg @ alpha + in_deg @ beta
    return _normalise(logw)


def _p1_dyad_logp(rho, theta, alpha_i, beta_i, alpha_j, beta_j):
    logw = np.array([
        [0.0, theta + alpha_j + beta_i],
        [theta + alpha_i + beta_j, 2 * theta + alpha_i + beta_j + alpha_j + beta_i + rho],
    ])
    return logw - logsumexp(logw)


def p1_dyad(rho, theta, alpha_i, beta_i, alpha_j, beta_j):
    """Distribution of the dyad (y_ij, y_ji) under p1, as a 2x2 array.

    Entry [a, b] is P(y_ij = a, y_ji = b) = exp(φ_ij(a, b)) / n_ij, where
    φ_ij(a, b) = a(θ + α_i + β_j) + b(θ + α_j + β_i) + ρab.
    """
    return np.exp(_p1_dyad_logp(rho, theta, alpha_i, beta_i, alpha_j, beta_j))


def p1_product_form(n, rho, theta, alpha, beta):
    """P(Y_n = y) for every directed graph, computed as the product of
    independent dyad probabilities instead of by normalising over all graphs."""
    op = ordered_pairs(n)
    idx = {p: c for c, p in enumerate(op)}
    g = all_digraphs(n)
    logp = np.zeros(g.shape[0])
    for i, j in combinations(range(n), 2):
        d = _p1_dyad_logp(rho, theta, alpha[i], beta[i], alpha[j], beta[j])
        logp += d[g[:, idx[(i, j)]], g[:, idx[(j, i)]]]
    return np.exp(logp)


# --- consistency under selection ------------------------------------------

def select(prob_N, N, n, directed=False):
    """Distribution of S_{n,N} Y_N: the induced subgraph on the first n vertices."""
    m = n * (n - 1) if directed else n * (n - 1) // 2
    return np.bincount(selection_index(N, n, directed), weights=prob_N, minlength=2**m)


def tv_distance(p, q):
    """Total variation distance between two distributions on the same space."""
    return 0.5 * np.abs(p - q).sum()


def consistency_gap(model, N, n, directed=False, **params):
    """TV distance between S_{n,N} Y_N and Y_n, both drawn from `model`.

    Zero (up to rounding) iff the model is consistent under selection at (N, n).
    """
    return tv_distance(select(model(N, **params), N, n, directed), model(n, **params))
