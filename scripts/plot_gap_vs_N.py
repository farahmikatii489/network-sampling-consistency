"""Figure 2: selection gap of the triangle ERGM as N grows, at fixed θ.

Exact values by enumeration for N ≤ 7, MCMC estimates beyond that.
Writes results/gap_vs_N.csv (gap, 95% interval half-width and the estimated P_N(k),
columns p0-p3) and figures/triangle_ergm_gap_vs_N.png. Stops if any chains disagree.

Usage: python scripts/plot_gap_vs_N.py
"""
import csv
import warnings
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from netconsist import consistency_gap, ergm
from netconsist.mcmc import ConvergenceWarning, estimate_gap, exact_selected_probs

warnings.simplefilter("error", ConvergenceWarning)
plt.style.use(Path(__file__).with_name("figures.mplstyle"))

ROOT = Path(__file__).resolve().parents[1]
THETAS = [0.1, 0.25, 0.5, 1.0]
EXACT_N = [4, 5, 6, 7]
MCMC_N = [8, 10, 12, 15, 20, 25, 30, 40, 50, 60]

rows = []
for theta in THETAS:
    for N in EXACT_N:
        gap = consistency_gap(ergm, N, 3, theta_triangles=theta)
        probs = exact_selected_probs(N, theta)
        rows.append(dict(theta=theta, N=N, method="exact", gap=gap, se=0.0, ci95=0.0, chains_agree="",
                         **{f"p{k}": probs[k] for k in range(4)}))
    for N in MCMC_N:
        est = estimate_gap(N, theta, n_samples=2_000, n_chains=4,
                           burn_in=500 * comb(N, 2), seed=N)
        rows.append(dict(theta=theta, N=N, method="mcmc", gap=est["gap"], se=est["se"],
                         ci95=est["ci95"], chains_agree=est["chains_agree"],
                         **{f"p{k}": est["p_hat"][k] for k in range(4)}))
        print(f"θ={theta:<5} N={N:<3} gap={est['gap']:.4f} ± {est['ci95']:.4f}")

(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results" / "gap_vs_N.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for color, theta in zip(plt.rcParams["axes.prop_cycle"].by_key()["color"], THETAS):
    ex = [r for r in rows if r["theta"] == theta and r["method"] == "exact"]
    mc = [r for r in rows if r["theta"] == theta and r["method"] == "mcmc"]
    ax.plot([r["N"] for r in ex + mc], [r["gap"] for r in ex + mc], color=color, lw=1)
    ax.plot([r["N"] for r in ex], [r["gap"] for r in ex], "o", color=color, ms=4)
    ax.errorbar([r["N"] for r in mc], [r["gap"] for r in mc], yerr=[r["ci95"] for r in mc],
                fmt="o", mfc="white", color=color, ms=4, capsize=2, label=f"θ = {theta}")
    ax.axhline(7 / (7 + np.exp(theta)), color=color, ls="--", lw=0.8)
ax.set_xlabel("population size N")
ax.set_ylabel(r"TV distance, $S_{3,N}Y_N$ vs $Y_3$")
ax.set_title(r"Selection gap grows to $7/(7 + e^{\theta})$ as N increases")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
out = ROOT / "figures" / "triangle_ergm_gap_vs_N.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
