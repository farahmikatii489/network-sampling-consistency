"""Preferential attachment with an offset δ.

Start from a complete graph on m + 1 vertices. Each new vertex joins m distinct
existing vertices, each chosen with probability proportional to deg(v) + δ,
where δ > -m. The degree distribution has a power-law tail with exponent
3 + δ/m (van der Hofstad, Random Graphs and Complex Networks, Vol. 1, Ch. 8).
"""
import numpy as np
from scipy.special import gammaln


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
    if m < 1:
        raise ValueError("m must be at least 1")
    if delta <= -m:
        raise ValueError("delta must be greater than -m")
    if n <= m:
        raise ValueError("n must be greater than m")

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