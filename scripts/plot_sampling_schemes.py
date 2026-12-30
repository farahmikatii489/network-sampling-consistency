"""Figure 4: the selection gap under four sampling schemes.

Left: TV distance from Y_3. Middle: TV distance from Y_3 sampled by the same scheme.
Right: probability that the sample is a triangle. Writes results/sampling_schemes.csv
and figures/sampling_schemes.png. Stops if any chains disagree.

Usage: python scripts/plot_sampling_schemes.py
"""
import csv
import warnings
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from netconsist import ergm
from netconsist.mcmc import (
    ConvergenceWarning,
    estimate_scheme_probs,
    three_vertex_probs,
    tv_from_classes,
)
from netconsist.sampling import SCHEMES, sampled_class_probs, through_scheme

warnings.simplefilter("error", ConvergenceWarning)
plt.style.use(Path(__file__).with_name("figures.mplstyle"))

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("Erdős–Rényi, p = 1/2", 0.0), ("triangle ERGM, θ = 0.1", 0.1)]
EXACT_N = [4, 5, 6, 7]
MCMC_N = [8, 10, 15, 20, 25, 30, 40, 50, 60]

rows = []
for label, theta in MODELS:
    p3 = three_vertex_probs(theta)
    for N in EXACT_N:
        pN = ergm(N, theta_triangles=theta)
        for s in SCHEMES:
            p = sampled_class_probs(pN, N, s)
            rows.append(dict(model=label, theta=theta, N=N, method="exact", scheme=s,
                             gap=tv_from_classes(p, p3), ci95=0.0,
                             gap_same_scheme=tv_from_classes(p, through_scheme(p3, s)),
                             ci95_same_scheme=0.0,
                             **{f"p{k}": p[k] for k in range(4)}))
    for N in MCMC_N:
        est = estimate_scheme_probs(N, theta, n_samples=2_000, n_chains=4,
                                    burn_in=500 * comb(N, 2), seed=N)
        for s in SCHEMES:
            e = est[s]
            rows.append(dict(model=label, theta=theta, N=N, method="mcmc", scheme=s,
                             gap=e["gap"], ci95=e["ci95"],
                             gap_same_scheme=e["gap_same_scheme"],
                             ci95_same_scheme=e["ci95_same_scheme"],
                             **{f"p{k}": e["p_hat"][k] for k in range(4)}))
        print(f"{label:<24} N={N:<3}", "  ".join(f"{s}={est[s]['gap']:.3f}" for s in SCHEMES))

(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results" / "sampling_schemes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

colors = dict(zip(SCHEMES, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for row, (label, theta) in enumerate(MODELS):
    ax_gap, ax_same, ax_tri = axes[row]
    for s in SCHEMES:
        rs = [r for r in rows if r["model"] == label and r["scheme"] == s]
        ex = [r for r in rs if r["method"] == "exact"]
        mc = [r for r in rs if r["method"] == "mcmc"]
        for ax, key in ((ax_gap, "gap"), (ax_same, "gap_same_scheme"), (ax_tri, "p3")):
            ax.plot([r["N"] for r in rs], [r[key] for r in rs], color=colors[s], lw=1)
            ax.plot([r["N"] for r in ex], [r[key] for r in ex], "o", color=colors[s], ms=4)
            ax.plot([r["N"] for r in mc], [r[key] for r in mc], "o", mfc="white",
                    color=colors[s], ms=4)
    p3_model = three_vertex_probs(theta)
    ax_tri.axhline(p3_model[3], color="black", ls="--", lw=0.8)
    if theta > 0:  # limits when the sample is almost surely a triangle
        ax_gap.axhline(1 - p3_model[3], color="gray", ls=":", lw=0.8)
    ax_gap.set_ylabel(r"TV distance from $Y_3$")
    ax_same.set_ylabel(r"TV distance from $Y_3$, same scheme")
    ax_tri.set_ylabel("P(sample is a triangle)")
    ax_gap.set_title(f"{label}: gap", fontsize=11)
    ax_same.set_title(f"{label}: same-scheme gap", fontsize=11)
    ax_tri.set_title(f"{label}: triangle frequency", fontsize=11)
    ax_gap.set_ylim(-0.03, 1)
    ax_same.set_ylim(-0.03, 1)
    ax_tri.set_ylim(-0.03, 1.03)
for ax in axes[1]:
    ax.set_xlabel("population size N")
handles = [Line2D([], [], color=colors[s], marker="o", ms=4, label=f"{s} sampling") for s in SCHEMES]
handles.append(Line2D([], [], color="black", ls="--", lw=0.8, label=r"$Y_3$"))
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = ROOT / "figures" / "sampling_schemes.png"
fig.savefig(out, dpi=150)
print(f"saved {out}")
