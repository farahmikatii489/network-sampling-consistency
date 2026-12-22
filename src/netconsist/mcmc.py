"""Metropolis sampler for the triangle ERGM, P(y) ∝ exp(θ T(y)), on N vertices.

Each step picks a vertex pair (i, j) uniformly and proposes flipping it.
Flipping changes the triangle count by ± c_ij, the number of common
neighbours of i and j, so the move is accepted with probability
min(1, exp(± θ c_ij)): + when adding the edge, - when removing it.

The edge count E, triangle count T and degrees are updated incrementally,
so each step costs O(N). At every recorded sample the number of vertex
triples with k = 0, 1, 2, 3 edges is computed from E, T and the wedge
count W = Σ_v C(d_v, 2):

    t3 = T,  t2 = W - 3 t3,  t1 = E (N - 2) - 2 t2 - 3 t3,
    t0 = C(N, 3) - t1 - t2 - t3.

By exchangeability, t_k / C(N, 3) is an unbiased estimate of P_N(k), the
probability that a fixed triple (for instance the first three vertices)
has k edges.
"""
from math import comb

import numpy as np
from numba import njit

from .graphs import all_edge_counts, all_triangle_counts, selection_index
from .models import ergm, select

EDGE_COUNT_SIZES = np.array([1, 3, 3, 1])  # graphs on 3 vertices with k edges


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
def _run_chain(adj, theta, burn_in, n_samples, thin, seed):
    np.random.seed(seed)
    N = adj.shape[0]
    deg = adj.sum(axis=1).astype(np.int64)
    E = deg.sum() // 2
    T = 0
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j]:
                for k in range(j + 1, N):
                    T += adj[i, k] & adj[j, k]

    out = np.empty((n_samples, 4), dtype=np.int64)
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
        log_ratio = sign * theta * c
        if log_ratio >= 0 or np.log(np.random.random()) < log_ratio:
            adj[i, j] = adj[j, i] = 1 - adj[i, j]
            E += sign
            T += sign * c
            deg[i] += sign
            deg[j] += sign
            accepted += 1
        if step >= burn_in and (step - burn_in + 1) % thin == 0:
            s = (step - burn_in + 1) // thin - 1
            out[s, 0], out[s, 1], out[s, 2], out[s, 3] = _triple_counts(N, E, T, deg)
    return out, accepted / total, E, T


def initial_graph(N, init):
    """Starting graph for a chain: 'empty' or 'complete'."""
    if init == "empty":
        return np.zeros((N, N), dtype=np.int64)
    if init == "complete":
        return (1 - np.eye(N)).astype(np.int64)
    raise ValueError(f"init must be 'empty' or 'complete', got {init!r}")


def sample_triple_fractions(N, theta, n_samples, burn_in=10_000, thin=None,
                            init="empty", seed=0):
    """Run one chain and return an (n_samples, 4) array of t_k / C(N, 3).

    thin defaults to C(N, 2), one proposed flip per vertex pair on average
    between recorded samples.
    """
    if thin is None:
        thin = comb(N, 2)
    adj = initial_graph(N, init)
    counts, acc, _, _ = _run_chain(adj, float(theta), burn_in, n_samples, thin, seed)
    return counts / comb(N, 3)


def three_vertex_probs(theta):
    """Exact P_3(k), k = 0..3, for the 3-vertex triangle ERGM: (1, 3, 3, e^θ) / (7 + e^θ)."""
    w = EDGE_COUNT_SIZES * np.array([1.0, 1.0, 1.0, np.exp(theta)])
    return w / w.sum()


def exact_selected_probs(N, theta):
    """Exact P_N(k), k = 0..3: edge-count distribution of S_{3,N} Y_N, by enumeration (N ≤ 7)."""
    p = select(ergm(N, theta_triangles=theta), N, 3)
    k = np.array([bin(g).count("1") for g in range(8)])
    return np.bincount(k, weights=p, minlength=4)


def tv_from_classes(p, q):
    """TV distance between two exchangeable distributions on 3-vertex graphs,
    given their edge-count probabilities: ½ Σ_k |p_k - q_k|."""
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()


def estimate_gap(N, theta, n_samples=2_000, n_chains=4, burn_in=10_000, thin=None, seed=0):
    """Estimate the selection gap TV(S_{3,N} Y_N, Y_3) by MCMC.

    Half the chains start from the empty graph and half from the complete
    graph. If they disagree, the sampler has not mixed and the estimate
    should not be trusted.

    Returns a dict with the pooled estimate of P_N(k), the gap, a standard
    error from the spread of per-chain gaps, and the per-chain values.
    """
    p3 = three_vertex_probs(theta)
    per_chain = []
    for c in range(n_chains):
        init = "empty" if c % 2 == 0 else "complete"
        frac = sample_triple_fractions(N, theta, n_samples, burn_in, thin, init, seed + c)
        per_chain.append(frac.mean(axis=0))
    per_chain = np.array(per_chain)
    chain_gaps = np.array([tv_from_classes(p, p3) for p in per_chain])
    p_hat = per_chain.mean(axis=0)
    return {
        "p_hat": p_hat,
        "gap": tv_from_classes(p_hat, p3),
        "se": chain_gaps.std(ddof=1) / np.sqrt(n_chains),
        "chain_gaps": chain_gaps,
        "chain_inits": ["empty" if c % 2 == 0 else "complete" for c in range(n_chains)],
    }
