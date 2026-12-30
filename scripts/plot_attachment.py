"""Figure 5: degree distribution of preferential attachment with offset δ.

(a) Degree distribution for m = 2 and δ = -1.8, 0, 4 (n = 10^6 vertices),
    with the exact limit p_k. Simulated points are averaged over
    logarithmic bins.
(b) Fitted tail exponent (degrees ≥ 40) against δ/m, with the line 3 + δ/m
    and the same estimator applied to the exact limit.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from netconsist.attachment import fit_tail_exponent, limiting_degree_pmf, simulate_degrees

plt.style.use(Path(__file__).with_name("figures.mplstyle"))

ROOT = Path(__file__).resolve().parents[1]
N = 1_000_000
M = 2
K_MIN = 40


def log_binned(deg, n_bins=30):
    edges = np.unique(np.geomspace(deg.min(), deg.max() + 1, n_bins).astype(int))
    counts, _ = np.histogram(deg, bins=edges)
    width = np.diff(edges)
    centre = np.sqrt(edges[:-1] * (edges[1:] - 1))
    keep = counts > 0
    return centre[keep], counts[keep] / (deg.size * width[keep])


def estimator_on_exact_limit(m, delta, k_min, k_max=N):
    k = np.arange(k_min, k_max)
    p = limiting_degree_pmf(k, m, delta)
    p /= p.sum()
    return 1 + 1 / np.sum(p * np.log(k / (k_min - 0.5)))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for color, delta in zip(colors, [-1.8, 0.0, 4.0]):
    deg = simulate_degrees(N, M, delta, seed=1)
    k, p = log_binned(deg)
    ax1.loglog(k, p, "o", mfc="white", color=color, ms=4,
               label=f"δ = {delta:g}  (τ = {3 + delta / M:g})")
    kk = np.arange(M, deg.max() + 1)
    ax1.loglog(kk, limiting_degree_pmf(kk, M, delta), color=color, lw=1)
ax1.set_xlabel("degree k")
ax1.set_ylabel("fraction of vertices with degree k")
ax1.set_title(f"(a) Degree distribution, m = {M}, n = $10^6$")
ax1.set_ylim(1e-10, 1)
ax1.legend(frameon=False)

rows = []
for a in [-0.9, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5]:
    delta = a * M
    tau, se = fit_tail_exponent(simulate_degrees(N, M, delta, seed=1), K_MIN)
    rows.append(dict(delta_over_m=a, delta=delta, target=3 + a, tau_hat=tau, se=se,
                     tau_exact_limit=estimator_on_exact_limit(M, delta, K_MIN)))
    print(f"δ/m = {a:5}  τ̂ = {tau:.3f} ± {se:.3f}  (3 + δ/m = {3 + a})")

(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results" / "attachment.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

a = np.array([r["delta_over_m"] for r in rows])
grid = np.linspace(-0.95, 1.6, 100)
ax2.plot(grid, 3 + grid, "k--", lw=0.8, label=r"$3 + \delta/m$")
ax2.plot(a, [r["tau_exact_limit"] for r in rows], ":", color="gray",
         label=f"estimator on exact $p_k$, $k \\geq {K_MIN}$")
ax2.errorbar(a, [r["tau_hat"] for r in rows], yerr=[2 * r["se"] for r in rows],
             fmt="o", mfc="white", color=colors[0], ms=4, capsize=2,
             label=f"fitted on simulation, $k \\geq {K_MIN}$")
ax2.set_xlabel(r"$\delta / m$")
ax2.set_ylabel(r"tail exponent $\tau$")
ax2.set_title("(b) Tail exponent")
ax2.legend(frameon=False)

fig.tight_layout()
out = ROOT / "figures" / "preferential_attachment.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
