import numpy as np
import pytest

from netconsist import erdos_renyi, ergm, select, consistency_gap
from netconsist.graphs import all_graphs, triangle_counts


def test_triangle_counts():
    g = all_graphs(4)
    t = triangle_counts(g, 4)
    assert t[0] == 0 and t[-1] == 4  # empty graph, K4


@pytest.mark.parametrize("p", [0.1, 0.5, 0.8])
def test_erdos_renyi_is_consistent(p):
    assert consistency_gap(erdos_renyi, 5, 3, p=p) < 1e-12


def test_edge_only_ergm_is_consistent():
    assert consistency_gap(ergm, 5, 3, theta_edges=0.7) < 1e-12


@pytest.mark.parametrize("theta", [0.5, 1.0, 2.0])
def test_triangle_ergm_is_not_consistent(theta):
    assert consistency_gap(ergm, 4, 3, theta_triangles=theta) > 1e-3


def test_matches_hand_calculation():
    # Course notes, p. 4: for n = 3, P(Y_3 = triangle) = e^θ / (7 + e^θ)
    theta = 1.0
    assert np.isclose(ergm(3, theta_triangles=theta)[-1], np.e / (7 + np.e))
    # 3 nodes selected from the 4-node model: no longer matches
    assert not np.isclose(select(ergm(4, theta_triangles=theta), 4, 3)[-1], np.e / (7 + np.e))


def test_cached_enumerations_are_read_only():
    from netconsist.graphs import all_triangle_counts, selection_index
    for a in (all_graphs(4), all_triangle_counts(4), selection_index(5, 3)):
        with pytest.raises(ValueError):
            a[0] = 1


def test_gap_grows_with_N():
    # Triangle ERGM at θ = 1: the selection gap increases from N = 4 to N = 7.
    gaps = [consistency_gap(ergm, N, 3, theta_triangles=1.0) for N in (4, 5, 6, 7)]
    assert all(a < b for a, b in zip(gaps, gaps[1:]))
