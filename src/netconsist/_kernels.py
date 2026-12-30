"""Compiled loops shared by the exact and the MCMC calculations.

The formulas for each sampling scheme are written once, in `_scheme_probs`, and used
both for enumerated graphs (sampling.py) and inside the Metropolis chain (mcmc.py).
They sit in one file because numba's on-disk cache does not notice changes to a
compiled function that lives in another file.
"""
import numpy as np
from numba import njit

SCHEMES = ("vertex", "edge", "path", "snowball")


@njit(cache=True)
def _triple_counts(N, E, T, deg):
    W = 0
    for v in range(N):
        W += deg[v] * (deg[v] - 1) // 2
    t3 = T
    t2 = W - 3 * t3
    t1 = E * (N - 2) - 2 * t2 - 3 * t3
    t0 = N * (N - 1) * (N - 2) // 6 - t1 - t2 - t3
    return t0, t1, t2, t3


@njit(cache=True)
def _scheme_probs(N, E, T, deg, tv, out):
    """Fill out[scheme, k] with P(3-vertex sample has k edges | current graph) for the
    vertex, edge, path and snowball schemes (rows 0-3, the order of SCHEMES; NaN if no
    sample exists)."""
    t0, t1, t2, t3 = _triple_counts(N, E, T, deg)
    c3 = N * (N - 1) * (N - 2) / 6
    out[0, 0], out[0, 1], out[0, 2], out[0, 3] = t0 / c3, t1 / c3, t2 / c3, t3 / c3
    W = 0
    for v in range(N):
        W += deg[v] * (deg[v] - 1) // 2
    out[1:, :] = 0.0
    if E > 0:
        d = E * (N - 2)
        out[1, 3] = 3 * T / d
        out[1, 2] = (2 * W - 6 * T) / d
        out[1, 1] = 1 - out[1, 2] - out[1, 3]
    else:
        out[1, :] = np.nan
    if W > 0:
        out[2, 3] = 3 * T / W
        out[2, 2] = 1 - out[2, 3]
        s, m = 0.0, 0
        for v in range(N):
            if deg[v] >= 2:
                s += tv[v] / (deg[v] * (deg[v] - 1) / 2)
                m += 1
        out[3, 3] = s / m
        out[3, 2] = 1 - out[3, 3]
    else:
        out[2:, :] = np.nan


@njit(cache=True)
def _run_chain(adj, theta, theta_edges, burn_in, n_samples, thin, seed):
    """Metropolis chain for P(y) ∝ exp(θ_E E(y) + θ T(y)), started from adj (modified
    in place). Returns triple counts (n_samples, 4), scheme probabilities
    (n_samples, 4, 4), the acceptance rate, and the final E, T and per-vertex
    triangle counts."""
    np.random.seed(seed)
    N = adj.shape[0]
    deg = adj.sum(axis=1).astype(np.int64)
    E = deg.sum() // 2
    tv = np.zeros(N, dtype=np.int64)
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j]:
                for k in range(j + 1, N):
                    if adj[i, k] & adj[j, k]:
                        tv[i] += 1
                        tv[j] += 1
                        tv[k] += 1
    T = tv.sum() // 3

    out = np.empty((n_samples, 4), dtype=np.int64)
    schemes = np.empty((n_samples, 4, 4))
    accepted = 0
    total = burn_in + n_samples * thin
    for step in range(total):
        i = np.random.randint(N)
        j = np.random.randint(N - 1)
        if j >= i:
            j += 1
        c = 0
        for k in range(N):
            c += adj[i, k] & adj[j, k]
        sign = 1 if adj[i, j] == 0 else -1
        log_ratio = sign * (theta_edges + theta * c)
        if log_ratio >= 0 or np.log(np.random.random()) < log_ratio:
            adj[i, j] = adj[j, i] = 1 - adj[i, j]
            E += sign
            T += sign * c
            deg[i] += sign
            deg[j] += sign
            tv[i] += sign * c
            tv[j] += sign * c
            for k in range(N):
                if adj[i, k] & adj[j, k]:
                    tv[k] += sign
            accepted += 1
        if step >= burn_in and (step - burn_in + 1) % thin == 0:
            s = (step - burn_in + 1) // thin - 1
            out[s, 0], out[s, 1], out[s, 2], out[s, 3] = _triple_counts(N, E, T, deg)
            _scheme_probs(N, E, T, deg, tv, schemes[s])
    return out, schemes, accepted / total, E, T, tv


@njit(cache=True)
def _scheme_probs_rows(N, E, T, deg, tv, scheme):
    """Row `scheme` of `_scheme_probs` for many graphs at once: E and T have one entry
    per graph, deg and tv one row per graph. Returns a (graphs, 4) array."""
    out = np.empty((E.size, 4))
    buf = np.empty((4, 4))
    for g in range(E.size):
        _scheme_probs(N, E[g], T[g], deg[g], tv[g], buf)
        out[g] = buf[scheme]
    return out
