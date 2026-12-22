"""Figure 1: consistency gap of the triangle ERGM as a function of θ and N.

Usage: python scripts/plot_gap.py   (writes figures/triangle_ergm_gap.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from netconsist import consistency_gap, ergm

thetas = np.linspace(0, 3, 31)
n = 3
fig, ax = plt.subplots(figsize=(6, 4))
for N in (4, 5, 6, 7):
    gaps = [consistency_gap(ergm, N, n, theta_triangles=t) for t in thetas]
    ax.plot(thetas, gaps, label=f"N = {N}")
ax.set_xlabel("triangle parameter θ")
ax.set_ylabel(rf"TV distance, $S_{{{n},N}}Y_N$ vs $Y_{n}$")
ax.set_title("Triangle ERGM is not consistent under selection")
ax.legend(frameon=False)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "triangle_ergm_gap.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
