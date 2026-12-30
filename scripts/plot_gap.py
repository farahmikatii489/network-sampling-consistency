"""Figure 1: consistency gap of the triangle ERGM as a function of θ and N.

Solid lines: exact, by enumeration. Dotted lines: mean-field prediction (θ ≥ 0 only).
Markers: the peak of each curve (circle exact, cross mean-field).

Usage: python scripts/plot_gap.py   (writes figures/triangle_ergm_gap.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import minimize_scalar

from netconsist import consistency_gap, ergm
from netconsist.meanfield import meanfield_gap, meanfield_peak_theta

plt.style.use(Path(__file__).with_name("figures.mplstyle"))

thetas = np.linspace(-3, 3, 121)
fine = np.linspace(0, 3, 301)
n = 3
fig, ax = plt.subplots(figsize=(7.2, 4))
for color, N in zip(plt.rcParams["axes.prop_cycle"].by_key()["color"], (4, 5, 6, 7)):
    gap = lambda t: consistency_gap(ergm, N, n, theta_triangles=t)
    ax.plot(thetas, [gap(t) for t in thetas], color=color, label=f"N = {N}")
    ax.plot(fine, [meanfield_gap(t, N) for t in fine], color=color, ls=":", lw=1.2)
    peak = minimize_scalar(lambda t: -gap(t), bounds=(0.1, 3.0), method="bounded").x
    mf_peak = meanfield_peak_theta(N)
    ax.plot(peak, gap(peak), "o", color=color, ms=5)
    ax.plot(mf_peak, meanfield_gap(mf_peak, N), "x", color=color, ms=6)
ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("triangle parameter θ")
ax.set_ylabel(rf"TV distance, $S_{{{n},N}}Y_N$ vs $Y_{n}$")
ax.set_title("Triangle ERGM is not consistent under selection")
handles, _ = ax.get_legend_handles_labels()
handles += [Line2D([], [], color="gray", label="exact"),
            Line2D([], [], color="gray", ls=":", label="mean-field")]
ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "triangle_ergm_gap.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
