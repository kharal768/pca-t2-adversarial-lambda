"""Real SECOM: clean and attacked bootstrap ARL0 of the reduced, fixed-ridge and Ledoit-Wolf charts.

Inputs:  results/secom_real_results.json, results/secom_real_shrinkage_results.json.
Outputs: figures/fig_real_secom_shrinkage_compare.pdf/.png.
Paper:   Fig. 6.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, PALETTE, log_axis, ARL0
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "secom_real_results.json") as f:
    naive = json.load(f)
with open(RESULTS_DIR / "secom_real_shrinkage_results.json") as f:
    shrunk = json.load(f)

g = naive["ablation_grid"]
s = shrunk["arl0_sweep_with_ci"]
q90 = naive["q_90"]
conds = [
    (f"Reduced PCA\n($q$={q90}, 90% var.)", g["reduced_pca"]["clean"], g["reduced_pca"]["standard"]),
    ("Full-dim.,\nfixed ridge ($10^{-6}$)", g["full_dim"]["clean"], g["full_dim"]["standard"]),
    ("Full-dim.,\nLedoit-Wolf shrinkage", s["eps=0.0"]["standard"], s["eps=0.3"]["standard"]),
]

fig, ax = plt.subplots(figsize=(7.0, 4.4))
x = np.arange(len(conds))
for dx, idx, label, color, marker in [(-0.1, 1, r"Clean ($\epsilon=0$)", "#8A8A8A", "o"),
                                      (0.1, 2, r"Attacked ($\epsilon=0.30$)", PALETTE["standard"], "s")]:
    m = np.array([c[idx]["arl0_mean"] for c in conds])
    lo = np.maximum(np.array([c[idx]["arl0_ci95_lo"] for c in conds]), 0.6)
    hi = np.array([c[idx]["arl0_ci95_hi"] for c in conds])
    ax.errorbar(x + dx, m, yerr=[m - lo, hi - m], fmt=marker, color=color, markersize=8, capsize=5,
                elinewidth=1.6, markeredgecolor="white", markeredgewidth=1.1, label=label)
    for xi, mi in zip(x + dx, m):
        ax.annotate(f"{mi:.1f}", (xi, mi), xytext=(9 if dx > 0 else -9, 0), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=8.5, color=color)

ax.axhline(1 / 0.0027, color="#4D4D4D", ls=":", lw=1)
ax.annotate(r"nominal 1/$\alpha$ = 370", xy=(2.45, 1 / 0.0027), xytext=(0, -3), textcoords="offset points",
            va="top", ha="right", fontsize=8, color="#4D4D4D")
log_axis(ax)
ax.set_ylim(0.7, 600)
ax.set_xticks(x)
ax.set_xticklabels([c[0] for c in conds], fontsize=9)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Bootstrap " + ARL0 + " (samples, 95% CI)")
ax.legend(loc="lower left", fontsize=8.5)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_real_secom_shrinkage_compare.pdf")
plt.savefig(FIGURES_DIR / "fig_real_secom_shrinkage_compare.png")
print("Saved fig_real_secom_shrinkage_compare")
