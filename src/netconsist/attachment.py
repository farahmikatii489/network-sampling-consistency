"""Preferential attachment with an offset δ.

Start from a complete graph on m + 1 vertices. Each new vertex joins m distinct
existing vertices, each chosen with probability proportional to deg(v) + δ,
where δ > -m. The degree distribution has a power-law tail with exponent
3 + δ/m (van der Hofstad, Random Graphs and Complex Networks, Vol. 1, Ch. 8).
"""
from itertools import permutations

import numpy as np
from scipy.special import gammaln

from .graphs import pairs


def _check(n, m, delta):
    if m < 1:
        raise ValueError("m must be at least 1")
    if delta <= -m:
        raise ValueError("delta must be greater than -m")
    if n <= m:
        raise ValueError("n must be greater than m")


def preferential_attachment(n, m, delta):
    """P(Y_n = y) for every undirected graph on n vertices, in `all_graphs` order, with
    vertices labelled in order of arrival. Exact, so only for small n (n ≤ 7)."""
    _check(n, m, delta)
    bit = {pair: 1 << c for c, pair in enumerate(pairs(n))}
    start = sum(bit[pair] for pair in pairs(m + 1))
    dist = {start: 1.0}
    for t in range(m + 1, n):  # vertex t joins m of the vertices 0, ..., t - 1
        grown = {}
        for y, prob in dist.items():
            weight = np.full(t, float(delta))
            for i, j in pairs(t):
                if y & bit[i, j]:
                    weight[i] += 1
                    weight[j] += 1
            # m draws without replacement, summed over the order of the draws
            for targets in permutations(range(t), m):
                p, left = prob, weight.sum()
                for v in targets:
                    p *= weight[v] / left
                    left -= weight[v]
                new = y + sum(bit[v, t] for v in targets)
                grown[new] = grown.get(new, 0.0) + p
        dist = grown
    out = np.zeros(2 ** len(bit))
    out[list(dist)] = list(dist.values())
    return out


def simulate_degrees(n, m, delta, seed=0):
    """Degrees of all n vertices after growing the network to n vertices.

    Every vertex starts with degree m (its own m edges), so
    deg(v) + δ = in(v) + (m + δ), where in(v) is the number of edges v has
    received. A target is drawn from a list holding each vertex once per edge
    it has received with probability A / (A + B), and uniformly from all
    existing vertices otherwise, where A is the length of the list and
    B = (m + δ) * (number of existing vertices). A repeated target within one
    step is redrawn.
    """
    _check(n, m, delta)

    rng = np.random.default_rng(seed)
    deg = np.full(n, m, dtype=np.int64)
    received = np.empty(m * n, dtype=np.int64)
    n_received = 0

    for t in range(m + 1, n):  # vertices 0, ..., t - 1 already exist
        A = n_received
        B = (m + delta) * t
        targets = set()
        while len(targets) < m:
            if rng.random() * (A + B) < A:
                targets.add(int(received[int(rng.random() * A)]))
            else:
                targets.add(int(rng.random() * t))
        for v in targets:
            deg[v] += 1
            received[n_received] = v
            n_received += 1
    return deg


def limiting_degree_pmf(k, m, delta):
    """Long-run fraction of vertices with degree k (0 for k < m):

        p_k = (2 + δ/m) Γ(k + δ) Γ(m + 2 + δ + δ/m) / (Γ(m + δ) Γ(k + 3 + δ + δ/m)).
    """
    k = np.asarray(k, dtype=float)
    a = delta / m
    with np.errstate(invalid="ignore"):
        log_p = (np.log(2 + a) + gammaln(k + delta) + gammaln(m + 2 + delta + a)
                 - gammaln(m + delta) - gammaln(k + 3 + delta + a))
    return np.where(k >= m, np.exp(log_p), 0.0)


def fit_tail_exponent(degrees, k_min):
    """Estimate the power-law exponent from the degrees ≥ k_min.

    Uses the discrete approximation of Clauset, Shalizi and Newman (2009):
    τ = 1 + n_tail / Σ ln(k_i / (k_min - 1/2)), with standard error (τ - 1) / √n_tail.
    """
    tail = np.asarray(degrees, dtype=float)
    tail = tail[tail >= k_min]
    if tail.size == 0:
        raise ValueError("no degrees at or above k_min")
    tau = 1 + tail.size / np.log(tail / (k_min - 0.5)).sum()
    return tau, (tau - 1) / np.sqrt(tail.size)
