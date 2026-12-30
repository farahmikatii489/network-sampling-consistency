"""Checks of the sampling-scheme formulas against literal enumeration."""
from itertools import combinations

import numpy as np
import pytest

from netconsist import consistency_gap, erdos_renyi, ergm, select
from netconsist.graphs import all_graphs, pairs
from netconsist.sampling import (
    SCHEMES,
    class_probs,
    graph_stats,
    sampled_class_probs,
    scheme_gap,
    scheme_probs_given_graph,
    through_scheme,
)
from fractions import Fraction

def adjacency(row, N):
    a = np.zeros((N, N), dtype=int)
    for (i, j), v in zip(pairs(N), row):
        a[i, j] = a[j, i] = v
    return a


def literal_scheme(a, scheme):
    """Enumerate every way the scheme can pick 3 vertices, each with its probability,
    and return the distribution of the number of edges among them (None if no sample)."""
    N = a.shape[0]
    out = np.zeros(4)
    k = lambda u, v, w: a[u, v] + a[u, w] + a[v, w]
    if scheme == "vertex":
        triples = list(combinations(range(N), 3))
        for t in triples:
            out[k(*t)] += 1 / len(triples)
    elif scheme == "edge":
        edges = [(i, j) for i, j in combinations(range(N), 2) if a[i, j]]
        if not edges:
            return None
        for i, j in edges:
            for m in set(range(N)) - {i, j}:
                out[k(i, j, m)] += 1 / (len(edges) * (N - 2))
    elif scheme == "path":
        wedges = [(i, j, m) for j in range(N) for i, m in combinations(range(N), 2)
                  if j not in (i, m) and a[i, j] and a[j, m]]
        if not wedges:
            return None
        for w in wedges:
            out[k(*w)] += 1 / len(wedges)
    elif scheme == "snowball":
        seeds = [v for v in range(N) if a[v].sum() >= 2]
        if not seeds:
            return None
        for v in seeds:
            nbr_pairs = list(combinations(np.flatnonzero(a[v]), 2))
            for i, m in nbr_pairs:
                out[k(v, i, m)] += 1 / (len(seeds) * len(nbr_pairs))
    return out


def graph_index(N, edges):
    """Row of `all_graphs(N)` for the graph with the given edges (vertices 0..N-1)."""
    order = pairs(N)
    return sum(1 << order.index(tuple(sorted(e))) for e in edges)

# A triangle 1-2-3 with an extra edge 3-4 (vertices numbered from 0 here).
# E = 4, T = 1, W = 1 + 1 + 3 + 0 = 5, local clustering C = (1, 1, 1/3).
EXAMPLE = graph_index(4, [(0, 1), (0, 2), (1, 2), (2, 3)])

@pytest.mark.parametrize("scheme,p_triangle", [
    ("vertex", Fraction(1, 4)),    # 1 triangle among 4 triples
    ("edge", Fraction(3, 8)),      # 3T / (E (N - 2)) = 3 / 8
    ("path", Fraction(3, 5)),      # 3T / W = 3 / 5
    ("snowball", Fraction(7, 9)),  # (1 + 1 + 1/3) / 3
])
def test_four_vertex_example(scheme, p_triangle):
    probs, defined = scheme_probs_given_graph(4, scheme)
    assert defined[EXAMPLE]
    assert np.isclose(probs[EXAMPLE, 3], float(p_triangle))


def test_four_vertex_example_edge_scheme_in_full():
    # Of the 8 (edge, third vertex) choices: 1 has one edge, 4 have two, 3 are triangles.
    probs, _ = scheme_probs_given_graph(4, "edge")
    assert np.allclose(probs[EXAMPLE], [0, 1 / 8, 4 / 8, 3 / 8])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_formulas_match_literal_enumeration(scheme):
    N = 5
    probs, defined = scheme_probs_given_graph(N, scheme)
    rng = np.random.default_rng(0)
    rows = all_graphs(N)
    for r in np.concatenate([[0, len(rows) - 1], rng.choice(len(rows), 60, replace=False)]):
        lit = literal_scheme(adjacency(rows[r], N), scheme)
        assert defined[r] == (lit is not None)
        if lit is not None:
            assert np.allclose(probs[r], lit)


def test_graph_stats_on_complete_graph():
    s = graph_stats(5)
    assert s["E"][-1] == 10 and s["T"][-1] == 10 and s["W"][-1] == 30
    assert np.all(s["deg"][-1] == 4) and np.all(s["tv"][-1] == 6)


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        scheme_probs_given_graph(4, "hyperedge")


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.5])
def test_vertex_sampling_equals_selection_for_exchangeable_models(theta):
    N = 6
    pN = ergm(N, theta_triangles=theta)
    assert np.allclose(sampled_class_probs(pN, N, "vertex"), class_probs(select(pN, N, 3)))
    assert np.isclose(scheme_gap(ergm, N, "vertex", theta_triangles=theta),
                      consistency_gap(ergm, N, 3, theta_triangles=theta))


@pytest.mark.parametrize("p", [0.3, 0.5, 0.8])
def test_erdos_renyi_consistent_only_under_vertex_sampling(p):
    gaps = {s: scheme_gap(erdos_renyi, 6, s, p=p) for s in SCHEMES}
    assert gaps["vertex"] < 1e-12
    assert min(gaps["edge"], gaps["path"], gaps["snowball"]) > 0.1


def test_sampled_distributions_are_distributions():
    pN = ergm(6, theta_triangles=0.5)
    for s in SCHEMES:
        p = sampled_class_probs(pN, 6, s)
        assert np.isclose(p.sum(), 1) and np.all(p >= 0)


def test_edge_path_snowball_never_give_empty_samples():
    pN = erdos_renyi(6, p=0.5)
    assert sampled_class_probs(pN, 6, "edge")[0] == 0
    for s in ("path", "snowball"):
        assert np.all(sampled_class_probs(pN, 6, s)[:2] == 0)


# --- MCMC against exact, and large-N limits ----------------------------------

from netconsist.mcmc import estimate_scheme_probs


@pytest.mark.parametrize("N,theta,theta_edges", [(6, 0.5, 0.0), (7, 0.0, 0.0), (6, 0.3, -0.5)])
def test_mcmc_scheme_probs_match_exact(N, theta, theta_edges):
    est = estimate_scheme_probs(N, theta, theta_edges, n_samples=4_000, seed=1)
    pN = ergm(N, theta_triangles=theta, theta_edges=theta_edges)
    for s in SCHEMES:
        assert np.allclose(est[s]["p_hat"], sampled_class_probs(pN, N, s), atol=0.02)


def test_erdos_renyi_large_N_limits():
    # p = 1/2: edge sampling -> (0, 1/4, 1/2, 1/4); path and snowball -> (0, 0, 1/2, 1/2).
    est = estimate_scheme_probs(40, 0.0, n_samples=1_000, n_chains=2, seed=2)
    assert np.allclose(est["vertex"]["p_hat"], [1 / 8, 3 / 8, 3 / 8, 1 / 8], atol=0.01)
    assert np.allclose(est["edge"]["p_hat"], [0, 1 / 4, 1 / 2, 1 / 4], atol=0.01)
    for s in ("path", "snowball"):
        assert np.allclose(est[s]["p_hat"], [0, 0, 1 / 2, 1 / 2], atol=0.01)


# --- Y_3 sampled by the same scheme ------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("theta", [-1.0, 0.0, 0.7])
def test_through_scheme_matches_sampling_from_three_vertices(scheme, theta):
    p3 = ergm(3, theta_triangles=theta)
    assert np.allclose(through_scheme(class_probs(p3), scheme), sampled_class_probs(p3, 3, scheme))


def test_same_scheme_gap_for_path_sampling():
    gaps = [scheme_gap(erdos_renyi, N, "path", same_scheme=True, p=0.5) for N in (4, 5, 6, 7)]
    assert np.allclose(gaps, [0.059, 0.117, 0.162, 0.190], atol=1e-3)


def test_same_scheme_gap_from_mcmc_matches_exact():
    est = estimate_scheme_probs(6, 0.3, seed=1)
    for s in SCHEMES:
        exact = scheme_gap(ergm, 6, s, same_scheme=True, theta_triangles=0.3)
        assert abs(est[s]["gap_same_scheme"] - exact) < 0.02


@pytest.mark.parametrize("scheme", ["edge", "path", "snowball"])
def test_impossible_samples_raise(scheme):
    with pytest.raises(ValueError):
        scheme_gap(erdos_renyi, 5, scheme, p=0.0)
