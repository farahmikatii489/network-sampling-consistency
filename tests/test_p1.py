"""Numerical checks of Exercise 3.1: the p1 model is consistent under selection."""
from itertools import permutations

import numpy as np
import pytest

from netconsist import consistency_gap, p1, p1_dyad, p1_product_form
from netconsist.graphs import all_digraphs, ordered_pairs
from netconsist.models import _normalise, p1_sufficient_stats

N = 5


def random_params(seed, rho):
    rng = np.random.default_rng(seed)
    return dict(rho=rho, theta=rng.normal(-0.5, 0.5),
                alpha=rng.normal(0, 1, N), beta=rng.normal(0, 1, N))


# --- the dyad table -------------------------------------------------------

@pytest.mark.parametrize("rho", [-2.0, 0.0, 1.5])
def test_dyad_sums_to_one(rho):
    assert np.isclose(p1_dyad(rho, -0.3, 0.4, -1.0, 0.2, 0.7).sum(), 1.0)


def test_rho_zero_gives_independent_edges():
    theta, ai, bi, aj, bj = -0.3, 0.4, -1.0, 0.2, 0.7
    d = p1_dyad(0.0, theta, ai, bi, aj, bj)
    logistic = lambda x: 1 / (1 + np.exp(-x))
    p_ij, p_ji = logistic(theta + ai + bj), logistic(theta + aj + bi)
    assert np.allclose(d, np.outer([1 - p_ij, p_ij], [1 - p_ji, p_ji]))


@pytest.mark.parametrize("rho", [-2.0, 0.5, 3.0])
def test_odds_ratio_is_exp_rho(rho):
    d = p1_dyad(rho, -0.3, 0.4, -1.0, 0.2, 0.7)
    assert np.isclose(d[1, 1] * d[0, 0] / (d[1, 0] * d[0, 1]), np.exp(rho))


# --- enumeration agrees with the product of dyads --------------------------

@pytest.mark.parametrize("seed", range(3))
def test_enumeration_matches_product_form(seed):
    prm = random_params(seed, rho=1.0)
    assert np.allclose(p1(4, **prm), p1_product_form(4, **prm))


def test_product_form_sums_to_one():
    assert np.isclose(p1_product_form(4, **random_params(0, rho=1.0)).sum(), 1.0)


# --- consistency under selection ------------------------------------------

@pytest.mark.parametrize("rho", [-2.0, 0.0, 1.0, 3.0])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_p1_is_consistent_under_selection(rho, n):
    gap = consistency_gap(p1, N, n, directed=True, **random_params(n, rho))
    assert gap < 1e-12


# --- negative control: a term that couples dyads breaks consistency --------

def p1_with_transitivity(n, rho, theta, alpha, beta, tau):
    """p1 plus τ · #transitive triads (i→j, j→k, i→k). Not dyad-independent."""
    g = all_digraphs(n)
    idx = {p: c for c, p in enumerate(ordered_pairs(n))}
    triads = sum(g[:, idx[(i, j)]] & g[:, idx[(j, k)]] & g[:, idx[(i, k)]]
                 for i, j, k in permutations(range(n), 3)).astype(np.int64)
    mutual, out_deg, in_deg = p1_sufficient_stats(g, n)
    alpha, beta = np.asarray(alpha)[:n], np.asarray(beta)[:n]
    logw = (rho * mutual + theta * g.sum(axis=1) + out_deg @ alpha
            + in_deg @ beta + tau * triads)
    return _normalise(logw)


def test_tau_zero_reduces_to_p1():
    prm = random_params(0, rho=1.0)
    assert np.allclose(p1_with_transitivity(3, tau=0.0, **prm), p1(3, **prm))


def test_transitivity_term_breaks_consistency():
    zero = dict(rho=0.0, theta=0.0, alpha=np.zeros(4), beta=np.zeros(4))
    gap = consistency_gap(p1_with_transitivity, 4, 3, directed=True, tau=0.5, **zero)
    assert np.isclose(gap, 0.490, atol=1e-3)


def test_size_of_transitivity_gap_depends_on_the_other_parameters():
    gaps = [consistency_gap(p1_with_transitivity, 4, 3, directed=True,
                            tau=0.5, **random_params(seed, rho=1.0)) for seed in range(12)]
    assert np.isclose(min(gaps), 0.042, atol=1e-3) and np.isclose(max(gaps), 0.672, atol=1e-3)


@pytest.mark.parametrize("rho,expected", [(800.0, [[0, 0], [0, 1]]), (-800.0, [[1, 1], [1, 0]])])
def test_dyad_does_not_overflow(rho, expected):
    expected = np.array(expected) / np.sum(expected)
    assert np.allclose(p1_dyad(rho, 0, 0, 0, 0, 0), expected)
