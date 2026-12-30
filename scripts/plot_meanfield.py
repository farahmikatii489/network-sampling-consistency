"""Figure 3: the mean-field approximation against the exact and MCMC results.

(a) P_N(3), the probability that a 3-vertex sample is a triangle, against
    a = θ(N - 2). Mean-field predicts one curve, (p*(a))³, for every θ and N;
    the exact and MCMC values follow it only approximately.
(b) The selection gap against N, with the mean-field prediction for each θ.

Reads results/gap_vs_N.csv (written by plot_gap_vs_N.py) and writes
figures/meanfield_collapse.png.

Usage: python scripts/plot_meanfield.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from netconsist.meanfield import meanfield_density, meanfield_gap

plt.style.use(Path(__file__).with_name("figures.mplstyle"))

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results" / "gap_vs_N.csv")))
thetas = sorted({float(r["theta"]) for r in rows})
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

a_grid = np.linspace(0, 12, 400)
ax1.plot(a_grid, [meanfield_density(a) ** 3 for a in a_grid], color="black", lw=1,
         label=r"mean-field $(p^*)^3$")
for color, theta in zip(colors, thetas):
    rs = [r for r in rows if float(r["theta"]) == theta]
    a = [theta * (int(r["N"]) - 2) for r in rs]
    p3 = [float(r["p3"]) for r in rs]
    exact = [r["method"] == "exact" for r in rs]
    ax1.plot([x for x, e in zip(a, exact) if e], [y for y, e in zip(p3, exact) if e],
             "o", color=color, ms=4)
    ax1.plot([x for x, e in zip(a, exact) if not e], [y for y, e in zip(p3, exact) if not e],
             "o", mfc="white", color=color, ms=4, label=f"θ = {theta}")
ax1.set_xlabel(r"$a = \theta\,(N - 2)$")
ax1.set_ylabel(r"$P_N(3)$: sample is a triangle")
ax1.set_title("(a) Values nearly collapse onto one curve")
ax1.set_xlim(0, 12)
ax1.legend(frameon=False, loc="lower right")

N_grid = np.arange(4, 61)
for color, theta in zip(colors, thetas):
    rs = [r for r in rows if float(r["theta"]) == theta]
    ax2.plot(N_grid, [meanfield_gap(theta, N) for N in N_grid], color=color, lw=1)
    ex = [r for r in rs if r["method"] == "exact"]
    mc = [r for r in rs if r["method"] == "mcmc"]
    ax2.plot([int(r["N"]) for r in ex], [float(r["gap"]) for r in ex], "o", color=color, ms=4)
    ax2.plot([int(r["N"]) for r in mc], [float(r["gap"]) for r in mc], "o", mfc="white",
             color=color, ms=4, label=f"θ = {theta}")
ax2.set_xlabel("population size N")
ax2.set_ylabel(r"TV distance, $S_{3,N}Y_N$ vs $Y_3$")
ax2.set_title("(b) Mean-field prediction of the gap")
ax2.legend(frameon=False, loc="lower right")

fig.tight_layout()
out = ROOT / "figures" / "meanfield_collapse.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
