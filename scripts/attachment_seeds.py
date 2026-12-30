"""How much the preferential attachment results depend on the seed and on n (m = 2).

For each δ and n, simulates several seeds and records the fitted tail exponent
(degrees ≥ 40), the same estimator on the exact limit p_k, the fraction of
vertices that keep degree m, and the largest degree as a fraction of n.

Usage: python scripts/attachment_seeds.py   (writes results/attachment_seeds.csv)
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from netconsist.attachment import fit_tail_exponent, limiting_degree_pmf, simulate_degrees

ROOT = Path(__file__).resolve().parents[1]
M = 2
K_MIN = 40
RUNS = [  # (δ, n, number of seeds)
    (-1.8, 10**4, 40), (-1.8, 10**5, 40), (-1.8, 10**6, 16), (-1.8, 10**7, 8),
    (-1.5, 10**6, 16), (-1.0, 10**6, 16), (0.0, 10**6, 16),
]


def one_run(delta, n, seed):
    deg = simulate_degrees(n, M, delta, seed=seed)
    return fit_tail_exponent(deg, K_MIN)[0], (deg == M).mean(), deg.max() / n


def estimator_on_exact_limit(delta, k_max=10**6):
    k = np.arange(K_MIN, k_max)
    p = limiting_degree_pmf(k, M, delta)
    return 1 + p.sum() / np.sum(p * np.log(k / (K_MIN - 0.5)))


def main():
    rows = []
    with ProcessPoolExecutor() as pool:
        for delta, n, seeds in RUNS:
            runs = pool.map(one_run, [delta] * seeds, [n] * seeds, range(1, seeds + 1))
            tau, frac_m, hub = np.array(list(runs)).T
            rows.append(dict(
                delta=delta, n=n, seeds=seeds, target=3 + delta / M,
                tau_exact_limit=round(estimator_on_exact_limit(delta), 4),
                tau_mean=round(tau.mean(), 4), tau_sd=round(tau.std(ddof=1), 4),
                tau_min=round(tau.min(), 4), tau_max=round(tau.max(), 4),
                frac_degree_m=round(frac_m.mean(), 4),
                hub_min=round(hub.min(), 5), hub_max=round(hub.max(), 5)))
            print(rows[-1])
    out = ROOT / "results" / "attachment_seeds.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
