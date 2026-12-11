"""Real SECOM: bootstrap ARL0 by chart and training regime, and ARL0 across eps.

Inputs:  results/secom_real_results.json.
Outputs: figures/fig_real_secom.pdf/.png.
Paper:   Supplementary Fig. S3.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, PALETTE, log_axis, ARL0
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "secom_real_results.json") as f:
    R = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))

# Left: ablation on real data (log scale point+CI, matching synthetic style)
ax = axes[0]
grid = R["ablation_grid"]
x_positions = [0, 1]
x_labels = [f"Reduced PCA\n(q={R['q_90']}, 90% var.)", f"Full-dimensional\n(q={R['q_full']})"]
for key, label, color, dx in [("standard", "Standard-trained", PALETTE["standard"], -0.04),
                                ("fgsm", "Adversarially-trained", PALETTE["adversarial"], 0.04)]:
    means = [grid["reduced_pca"][key]["arl0_mean"], grid["full_dim"][key]["arl0_mean"]]
    los = [grid["reduced_pca"][key]["arl0_ci95_lo"], grid["full_dim"][key]["arl0_ci95_lo"]]
    his = [grid["reduced_pca"][key]["arl0_ci95_hi"], grid["full_dim"][key]["arl0_ci95_hi"]]
    xs = [x_positions[0] + dx, x_positions[1] + dx]
    yerr = [np.array(means) - np.array(los), np.array(his) - np.array(means)]
    ax.errorbar(xs, means, yerr=yerr, fmt="o", color=color, markersize=8, capsize=5,
                elinewidth=1.6, markeredgecolor="white", markeredgewidth=1.1, label=label)
log_axis(ax)
ax.set_ylim(0.7, None)
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels)
ax.set_xlim(-0.4, 1.4)
ax.set_ylabel("Bootstrap " + ARL0 + r" (samples), $\epsilon=0.30$")
ax.set_title("(a) Reduced vs. full-dim. chart")

# Right: ARL0 vs epsilon sweep on real data
ax = axes[1]
sweep = R["arl0_sweep_with_ci"]
eps_vals = [0.0, 0.3, 0.5]
for key, label, color, dx in [("standard", "Standard-trained", PALETTE["standard"], -0.012),
                                ("fgsm", "Adversarially-trained", PALETTE["adversarial"], 0.012)]:
    means = np.array([sweep[f"eps={e}"][key]["arl0_mean"] for e in eps_vals])
    los = np.array([sweep[f"eps={e}"][key]["arl0_ci95_lo"] for e in eps_vals])
    his = np.array([sweep[f"eps={e}"][key]["arl0_ci95_hi"] for e in eps_vals])
    x = np.array(eps_vals) + dx
    ax.plot(x, means, "-", color=color, lw=1.8)
    ax.scatter(x, means, s=42, color=color, edgecolor="white", linewidth=1, zorder=4, label=label)
    ax.errorbar(x, means, yerr=[means - los, his - means], fmt="none", ecolor=color,
                elinewidth=1.3, capsize=4, alpha=0.8, zorder=3)
ax.set_xlabel(r"Perturbation budget $\epsilon$")
ax.set_ylabel("Bootstrap " + ARL0 + " (samples)")
ax.set_title("(b) Reduced chart vs. budget")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), frameon=False)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_real_secom.pdf")
plt.savefig(FIGURES_DIR / "fig_real_secom.png")
print("Saved fig_real_secom")
