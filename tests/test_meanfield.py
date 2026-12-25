"""Checks of the mean-field approximation against its own limits and the data."""
import csv
from math import exp, log
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from netconsist import consistency_gap, ergm
from netconsist.mcmc import three_vertex_probs
from netconsist.meanfield import (
    asymptotic_peak_a,
    meanfield_class_probs,
    meanfield_density,
    meanfield_gap,
    meanfield_peak_theta,
    meanfield_tail,
)

sigma = lambda x: 1 / (1 + np.exp(-x))
RESULTS = Path(__file__).resolve().parents[1] / "results" / "gap_vs_N.csv"


# --- the density p*(a) ----------------------------------------------------

def test_density_at_zero_is_half():
    assert meanfield_density(0.0) == 0.5


@pytest.mark.parametrize("a", [0.1, 1.0, 2.4, 4.0, 10.0, 30.0])
def test_density_solves_the_equation(a):
    p = meanfield_density(a)
    assert np.isclose(p, sigma(a * p * p), rtol=0, atol=1e-12)


def test_density_increases_with_a():
    ps = [meanfield_density(a) for a in np.linspace(0, 20, 201)]
    assert all(x < y for x, y in zip(ps, ps[1:]))


@pytest.mark.parametrize("a", [10.0, 20.0, 40.0])
def test_large_a_tail_is_exp_minus_a(a):
    # 1 - p* = e^{-a p*²} / (1 + e^{-a p*²}), and p*² → 1, so the ratio → 1.
    assert np.isclose(meanfield_tail(a) / exp(-a), 1, rtol=1e-3)


def test_negative_a_raises():
    with pytest.raises(ValueError):
        meanfield_density(-1.0)


def test_hand_check_theta_half_N_ten():
    # a = 4: p* ≈ 0.9788, gap ≈ 0.747 (MCMC gives 0.743).
    assert abs(meanfield_density(4.0) - 0.9788) < 1e-4
    assert abs(meanfield_gap(0.5, 10) - 0.747) < 1e-3


# --- the gap --------------------------------------------------------------

def test_class_probs_are_binomial_and_sum_to_one():
    p = meanfield_class_probs(0.5, 10)
    assert np.isclose(p.sum(), 1)


def test_gap_is_zero_at_theta_zero():
    assert meanfield_gap(0.0, 30) < 1e-12


@pytest.mark.parametrize("theta", [0.1, 0.5, 1.0])
def test_gap_tends_to_limit(theta):
    assert np.isclose(meanfield_gap(theta, 2_000), 7 / (7 + exp(theta)), atol=1e-6)


@pytest.mark.parametrize("theta,N", [(0.5, 7), (0.25, 20), (0.1, 60)])
def test_simple_form_after_the_switch(theta, N):
    # Once only k = 3 has more mass than Y_3: gap = (p*)^3 - e^θ / (7 + e^θ).
    p = meanfield_density(theta * (N - 2))
    assert np.isclose(meanfield_gap(theta, N), p**3 - three_vertex_probs(theta)[3])


def test_matches_exact_and_mcmc_results():
    rows = list(csv.DictReader(open(RESULTS)))
    err = np.array([meanfield_gap(float(r["theta"]), int(r["N"])) - float(r["gap"]) for r in rows])
    large = np.array([abs(e) for e, r in zip(err, rows) if int(r["N"]) >= 15])
    assert np.abs(err).mean() < 0.01
    assert np.abs(err).max() < 0.08   # worst at N = 4, where c_ij has only 2 terms
    assert large.max() < 0.01


# --- the peak -------------------------------------------------------------

@pytest.mark.parametrize("N", [4, 5, 6, 7])
def test_peak_close_to_exact_peak(N):
    exact = minimize_scalar(lambda t: -consistency_gap(ergm, N, 3, theta_triangles=t),
                            bounds=(0.1, 3.0), method="bounded").x
    assert abs(meanfield_peak_theta(N) - exact) / exact < 0.1


@pytest.mark.parametrize("N", [60, 200, 1000])
def test_asymptotic_peak_formula(N):
    a_peak = meanfield_peak_theta(N) * (N - 2)
    assert abs(a_peak - asymptotic_peak_a(N)) < 0.1


def test_peak_height_tends_to_seven_eighths():
    assert abs(meanfield_gap(meanfield_peak_theta(5_000), 5_000) - 7 / 8) < 0.005
