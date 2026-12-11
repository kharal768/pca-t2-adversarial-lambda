"""Multi-realization ablation: reduced vs full chart, standard vs FGSM classifier.

Inputs:  results/multiseed_doseresponse_results.json.
Outputs: figures/fig_ablation_multiseed.pdf/.png.
Paper:   Fig. 2.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, PALETTE, log_axis, ARL0
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "multiseed_doseresponse_results.json") as f:
    M = json.load(f)

# --- Figure: multi-seed ablation (n=200 per condition, 8 independent L draws) ---
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
x_positions = [0, 1]
x_labels = ["Reduced PCA\n(q = true k)", "Full-dimensional\n(q = p)"]

for ax, bench in zip(axes, ["SECOM-scale", "TEP-scale"]):
    ex = M[bench]["multi_seed_extremes"]
    for key, label, color, dx in [("standard", "Standard-trained", PALETTE["standard"], -0.04),
                                    ("fgsm", "Adversarially-trained", PALETTE["adversarial"], 0.04)]:
        means = [ex["reduced_pca_q_eq_k"][key]["mean"], ex["full_dim_q_eq_p"][key]["mean"]]
        los = [ex["reduced_pca_q_eq_k"][key]["ci95_lo"], ex["full_dim_q_eq_p"][key]["ci95_lo"]]
        his = [ex["reduced_pca_q_eq_k"][key]["ci95_hi"], ex["full_dim_q_eq_p"][key]["ci95_hi"]]
        xs = [x_positions[0] + dx, x_positions[1] + dx]
        ax.errorbar(xs, means, yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
                    fmt="o", color=color, markersize=8, capsize=5, elinewidth=1.6,
                    markeredgecolor="white", markeredgewidth=1.1, label=label)
    p_reduced = ex["reduced_pca_q_eq_k"]["welch_t_standard_vs_fgsm"]["p"]
    p_full = ex["full_dim_q_eq_p"]["welch_t_standard_vs_fgsm"]["p"]
    ax.annotate((f"p={p_reduced:.3f}" if p_reduced < 0.1 else f"p={p_reduced:.2f}"), (0, ex["reduced_pca_q_eq_k"]["fgsm"]["ci95_hi"]),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#4D4D4D")
    ax.annotate((f"p={p_full:.3f}" if p_full < 0.1 else f"p={p_full:.2f}"), (1, ex["full_dim_q_eq_p"]["fgsm"]["ci95_hi"]),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#4D4D4D")
    log_axis(ax)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.4, 1.4)
    ax.set_title(bench)
    ax.grid(True, which="both", axis="y", alpha=0.4)

axes[0].set_ylabel("Attacked " + ARL0 + r" (samples), $\epsilon=0.30$")
axes[0].legend(loc="center left", fontsize=8.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_ablation_multiseed.pdf")
plt.savefig(FIGURES_DIR / "fig_ablation_multiseed.png")
print("Saved fig_ablation_multiseed")
