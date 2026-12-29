"""Checks of the preferential attachment simulation against the exact limit."""
import numpy as np
import pytest

from netconsist.attachment import fit_tail_exponent, limiting_degree_pmf, simulate_degrees


# the simulation 

@pytest.mark.parametrize("n,m,delta", [(0, 0, 0.0), (10, 2, -2.0), (10, 2, -3.0), (2, 2, 0.0)])
def test_invalid_parameters_raise(n, m, delta):
    with pytest.raises(ValueError):
        simulate_degrees(n, m, delta)


@pytest.mark.parametrize("m,delta", [(1, 0.0), (2, -1.5), (3, 2.0)])
def test_degrees_add_up(m, delta):
    # The starting complete graph on m + 1 vertices has m(m + 1)/2 edges and every
    # later vertex adds m, so the degrees sum to 2mn - m(m + 1).
    n = 2_000
    deg = simulate_degrees(n, m, delta, seed=0)
    assert deg.size == n
    assert deg.sum() == 2 * m * n - m * (m + 1)
    assert deg.min() == m


def test_same_seed_same_network():
    a = simulate_degrees(5_000, 2, 0.5, seed=3)
    b = simulate_degrees(5_000, 2, 0.5, seed=3)
    c = simulate_degrees(5_000, 2, 0.5, seed=4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# the exact limit 

def test_pmf_is_barabasi_albert_for_m_one_delta_zero():
    k = np.arange(1, 50)
    assert np.allclose(limiting_degree_pmf(k, 1, 0.0), 4 / (k * (k + 1) * (k + 2)))


@pytest.mark.parametrize("m,delta", [(1, 0.0), (2, -1.8), (2, 0.0), (2, 4.0), (3, -2.5)])
def test_pmf_sums_to_one(m, delta):
    assert np.isclose(limiting_degree_pmf(np.arange(0, 10**6), m, delta).sum(), 1, atol=1e-4)


@pytest.mark.parametrize("m,delta", [(2, -1.0), (2, 0.0), (3, 1.5)])
def test_pmf_satisfies_the_recursion(m, delta):
    # p_k / p_{k-1} = (k - 1 + δ) / (k + 2 + δ + δ/m) for k > m, and p_k = 0 below m.
    k = np.arange(m + 1, 60)
    ratio = limiting_degree_pmf(k, m, delta) / limiting_degree_pmf(k - 1, m, delta)
    assert np.allclose(ratio, (k - 1 + delta) / (k + 2 + delta + delta / m))
    assert np.all(limiting_degree_pmf(np.arange(m), m, delta) == 0)


def test_most_vertices_keep_degree_m_as_delta_approaches_minus_m():
    # p_m = (2m + δ) / (m² + 2m + mδ + δ), which tends to 1 as δ → -m.
    m = 2
    p_m = [limiting_degree_pmf(m, m, d) for d in (1.0, 0.0, -1.0, -1.9, -1.999)]
    assert all(a < b for a, b in zip(p_m, p_m[1:]))
    assert p_m[-1] > 0.99


# simulation against the limit 

@pytest.mark.parametrize("m,delta", [(1, 0.0), (2, -1.0), (2, 0.0), (2, 2.0)])
def test_small_degrees_match_the_limit(m, delta):
    deg = simulate_degrees(200_000, m, delta, seed=1)
    k = np.arange(m, m + 6)
    observed = np.array([(deg == x).mean() for x in k])
    assert np.allclose(observed, limiting_degree_pmf(k, m, delta), atol=0.003)


@pytest.mark.parametrize("delta,k_min", [(-1.0, 20), (0.0, 40)])
def test_tail_exponent_is_three_plus_delta_over_m(delta, k_min):
    m = 2
    tau, se = fit_tail_exponent(simulate_degrees(200_000, m, delta, seed=1), k_min)
    assert abs(tau - (3 + delta / m)) < max(3 * se, 0.1)


def test_fit_needs_a_tail():
    with pytest.raises(ValueError):
        fit_tail_exponent([1, 2, 3], k_min=10)