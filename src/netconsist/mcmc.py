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
import warnings
from math import comb

import numpy as np
from scipy.stats import t as student_t

from ._kernels import SCHEMES, _run_chain, _triple_counts
from .models import ergm, select
from .sampling import class_probs, through_scheme

EDGE_COUNT_SIZES = np.array([1, 3, 3, 1])  # graphs on 3 vertices with k edges
AGREEMENT_TOL = 0.05


class ConvergenceWarning(UserWarning):
    """The chains disagree, so the estimate should not be trusted."""


def _check_run(N, n_samples, n_chains=2):
    if N < 3:
        raise ValueError(f"N must be at least 3 to select 3 vertices, got {N}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    if n_chains < 2:
        raise ValueError(f"n_chains must be at least 2 to compare chains, got {n_chains}")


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
    _check_run(N, n_samples)
    if thin is None:
        thin = comb(N, 2)
    adj = initial_graph(N, init)
    counts = _run_chain(adj, float(theta), 0.0, burn_in, n_samples, thin, seed)[0]
    return counts / comb(N, 3)


def three_vertex_probs(theta, theta_edges=0.0):
    """Exact P_3(k), k = 0..3, for the 3-vertex ERGM P(y) ∝ exp(θ_E E + θ T):
    weights C(3, k) e^{θ_E k} e^{θ [k = 3]}. With θ_E = 0 this is (1, 3, 3, e^θ) / (7 + e^θ)."""
    logw = theta_edges * np.arange(4) + theta * np.array([0.0, 0.0, 0.0, 1.0])
    w = EDGE_COUNT_SIZES * np.exp(logw - logw.max())
    return w / w.sum()


def exact_selected_probs(N, theta):
    """Exact P_N(k), k = 0..3: edge-count distribution of S_{3,N} Y_N, by enumeration (N ≤ 7)."""
    return class_probs(select(ergm(N, theta_triangles=theta), N, 3))


def tv_from_classes(p, q):
    """TV distance between two exchangeable distributions on 3-vertex graphs,
    given their edge-count probabilities: ½ Σ_k |p_k - q_k|."""
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()


def ci95_half_width(values):
    """Half-width of a 95% t interval for the mean of a few independent values.

    With four chains the multiplier is 3.18, not 2, because the standard error is
    itself estimated from only four numbers.
    """
    values = np.asarray(values)
    se = values.std(ddof=1) / np.sqrt(values.size)
    return student_t.ppf(0.975, values.size - 1) * se


def _summarise(per_chain, p3, label):
    """Pool per-chain estimates of P(k), measure the gap to p3 and check that the
    chains agree. Issues a ConvergenceWarning if they do not."""
    chain_gaps = np.array([tv_from_classes(p, p3) for p in per_chain])
    p_hat = per_chain.mean(axis=0)
    spread = max(tv_from_classes(p, q) for p in per_chain for q in per_chain)
    agree = bool(spread < AGREEMENT_TOL)
    if not agree:
        warnings.warn(f"{label}: chains disagree (largest TV distance between two chains "
                      f"{spread:.3f}, tolerance {AGREEMENT_TOL}); increase burn_in or n_samples",
                      ConvergenceWarning, stacklevel=3)
    return {
        "p_hat": p_hat,
        "gap": tv_from_classes(p_hat, p3),
        "se": chain_gaps.std(ddof=1) / np.sqrt(len(chain_gaps)),
        "ci95": ci95_half_width(chain_gaps),
        "chain_gaps": chain_gaps,
        "chain_spread": spread,
        "chains_agree": agree,
    }


def _chain_init(c):
    return "empty" if c % 2 == 0 else "complete"


def estimate_gap(N, theta, n_samples=2_000, n_chains=4, burn_in=10_000, thin=None, seed=0):
    """Estimate the selection gap TV(S_{3,N} Y_N, Y_3) by MCMC.

    Half the chains start from the empty graph and half from the complete
    graph. If two chains differ by AGREEMENT_TOL or more in TV distance, the
    sampler has not mixed and a ConvergenceWarning is issued.

    Returns a dict with the pooled estimate of P_N(k) ("p_hat"), the gap, its
    standard error and 95% interval half-width from the spread of the per-chain
    gaps ("se", "ci95"), and the per-chain values.
    """
    _check_run(N, n_samples, n_chains)
    per_chain = np.array([
        sample_triple_fractions(N, theta, n_samples, burn_in, thin, _chain_init(c),
                                seed + c).mean(axis=0)
        for c in range(n_chains)])
    result = _summarise(per_chain, three_vertex_probs(theta), f"N={N}, theta={theta}")
    result["chain_inits"] = [_chain_init(c) for c in range(n_chains)]
    return result


def estimate_scheme_probs(N, theta, theta_edges=0.0, n_samples=2_000, n_chains=4,
                          burn_in=10_000, thin=None, seed=0):
    """Estimate, for each sampling scheme, the edge-count distribution of the
    3-vertex sample and its TV distance from Y_3, by MCMC.

    Samples where a scheme cannot produce a 3-vertex sample are left out, which
    conditions on the sample existing. Chains alternate between starting from the
    empty and the complete graph, and a ConvergenceWarning is issued if they disagree.

    Returns {scheme: dict} with the keys of `estimate_gap`, plus "gap_same_scheme"
    and "ci95_same_scheme": the TV distance from Y_3 sampled by the same scheme.
    """
    _check_run(N, n_samples, n_chains)
    if thin is None:
        thin = comb(N, 2)
    p3 = three_vertex_probs(theta, theta_edges)
    per_chain = []
    for c in range(n_chains):
        schemes = _run_chain(initial_graph(N, _chain_init(c)), float(theta), float(theta_edges),
                             burn_in, n_samples, thin, seed + c)[1]
        never = np.isnan(schemes[:, :, 0]).all(axis=0)
        if never.any():
            names = ", ".join(s for s, bad in zip(SCHEMES, never) if bad)
            raise ValueError(f"no recorded graph allows a 3-vertex sample under: {names}")
        per_chain.append(np.nanmean(schemes, axis=0))
    per_chain = np.array(per_chain)  # (chains, scheme, k)
    result = {}
    for s, name in enumerate(SCHEMES):
        result[name] = _summarise(per_chain[:, s], p3, f"N={N}, theta={theta}, {name} sampling")
        q = through_scheme(p3, name)
        result[name]["gap_same_scheme"] = tv_from_classes(result[name]["p_hat"], q)
        result[name]["ci95_same_scheme"] = ci95_half_width(
            [tv_from_classes(p, q) for p in per_chain[:, s]])
    return result
