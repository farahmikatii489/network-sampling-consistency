"""Checks of the triangle-ERGM sampler against exact enumeration."""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from netconsist.mcmc import (
    ConvergenceWarning,
    _run_chain,
    _triple_counts,
    ci95_half_width,
    estimate_gap,
    estimate_scheme_probs,
    exact_selected_probs,
    initial_graph,
    sample_triple_fractions,
    three_vertex_probs,
    tv_from_classes,
)
from netconsist import consistency_gap, ergm


def brute_force_triples(adj):
    N = adj.shape[0]
    t = np.zeros(4, dtype=int)
    for a, b, c in combinations(range(N), 3):
        t[adj[a, b] + adj[a, c] + adj[b, c]] += 1
    return t


def random_graph(N, p, seed):
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((N, N)) < p, k=1)
    return (upper | upper.T).astype(np.int64)


# --- counting -------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_triple_count_formulas_match_brute_force(seed):
    adj = random_graph(9, 0.4, seed)
    deg = adj.sum(axis=1)
    E = deg.sum() // 2
    T = sum(adj[a, b] & adj[a, c] & adj[b, c] for a, b, c in combinations(range(9), 3))
    assert np.array_equal(_triple_counts(9, E, T, deg), brute_force_triples(adj))


def test_triple_counts_on_k4():
    assert np.array_equal(_triple_counts(4, 6, 4, np.array([3, 3, 3, 3])), [0, 0, 0, 4])


def test_incremental_counts_stay_correct():
    adj = random_graph(12, 0.3, 0)
    counts, _, _, E, T, tv = _run_chain(adj, 0.3, -0.2, 5_000, 1, 1, 0)
    assert E == adj.sum() // 2
    assert T == sum(adj[a, b] & adj[a, c] & adj[b, c] for a, b, c in combinations(range(12), 3))
    tv_brute = [sum(adj[v, b] & adj[v, c] & adj[b, c] for b, c in combinations(range(12), 2)
                    if v not in (b, c)) for v in range(12)]
    assert np.array_equal(tv, tv_brute)
    assert np.array_equal(counts[0], brute_force_triples(adj))


# --- exact pieces ---------------------------------------------------------

@pytest.mark.parametrize("theta", [0.0, 1.0, 2.0])
def test_three_vertex_probs_match_enumeration(theta):
    assert np.allclose(three_vertex_probs(theta), exact_selected_probs(3, theta))


@pytest.mark.parametrize("theta", [0.5, 2.0])
def test_class_tv_equals_full_tv(theta):
    # Exchangeability: TV over the 4 edge-count classes = TV over all 8 graphs.
    tv = tv_from_classes(exact_selected_probs(6, theta), three_vertex_probs(theta))
    assert np.isclose(tv, consistency_gap(ergm, 6, 3, theta_triangles=theta))


# --- sampler against exact results ----------------------------------------

@pytest.mark.parametrize("N,theta", [(5, -1.0), (5, 1.0), (6, 0.5), (7, 1.0)])
def test_mcmc_matches_exact(N, theta):
    est = estimate_gap(N, theta, n_samples=4_000, n_chains=4, seed=1)
    assert np.allclose(est["p_hat"], exact_selected_probs(N, theta), atol=0.02)
    assert abs(est["gap"] - consistency_gap(ergm, N, 3, theta_triangles=theta)) < 0.02


def test_theta_zero_gives_zero_gap():
    # θ = 0 is Erdős–Rényi with p = 1/2, which is consistent.
    est = estimate_gap(15, 0.0, n_samples=2_000, n_chains=2, seed=2)
    assert est["gap"] < 0.01


def test_same_seed_same_result():
    a = sample_triple_fractions(8, 0.7, 200, burn_in=1_000, seed=5)
    b = sample_triple_fractions(8, 0.7, 200, burn_in=1_000, seed=5)
    assert np.array_equal(a, b)


def test_unknown_init_raises():
    with pytest.raises(ValueError):
        initial_graph(5, "half")


# --- bad input and convergence --------------------------------------------

@pytest.mark.parametrize("estimate", [estimate_gap, estimate_scheme_probs])
@pytest.mark.parametrize("bad", [dict(N=2), dict(n_chains=1), dict(n_samples=0)])
def test_invalid_runs_raise(estimate, bad):
    with pytest.raises(ValueError):
        estimate(**{"N": 5, "theta": 0.5, **bad})


@pytest.mark.parametrize("theta,expected", [(800.0, [0, 0, 0, 1]), (-800.0, [1 / 7, 3 / 7, 3 / 7, 0])])
def test_three_vertex_probs_do_not_overflow(theta, expected):
    assert np.allclose(three_vertex_probs(theta), expected)


@pytest.mark.parametrize("estimate", [estimate_gap, estimate_scheme_probs])
def test_chains_that_have_not_mixed_give_a_warning(estimate):
    # No burn-in: some chains are still near the complete graph.
    with pytest.warns(ConvergenceWarning):
        estimate(20, 0.05, n_samples=100, burn_in=100, thin=1)


def test_chains_that_have_mixed_agree(recwarn):
    est = estimate_gap(10, 0.25, burn_in=20_000, seed=1)
    assert est["chains_agree"]
    assert not [w for w in recwarn if issubclass(w.category, ConvergenceWarning)]


def test_interval_uses_the_t_distribution():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(ci95_half_width(x), 3.182 * x.std(ddof=1) / 2, rtol=1e-3)
