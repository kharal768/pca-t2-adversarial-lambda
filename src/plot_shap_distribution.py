"""Top-5 SHAP concentration of faults versus attacked samples, with the AUC.

Inputs:  results/shap_stats_results.json.
Outputs: figures/fig_shap_distribution.pdf/.png.
Paper:   Fig. 7.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from plot_style import apply_style, PALETTE, fmt_p
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "shap_stats_results.json") as f:
    D = json.load(f)

fault = np.array(D["fault_concs"])
adv = np.array(D["adv_concs"])
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(6.6, 4.6))

# jittered strip plot (not a bar/histogram) with mean +/- CI overlay
y_fault, y_adv = 1, 0
jitter_f = rng.normal(0, 0.06, size=len(fault))
jitter_a = rng.normal(0, 0.06, size=len(adv))

ax.scatter(fault, y_fault + jitter_f, s=26, color=PALETTE["fault"], alpha=0.55, edgecolor="none", zorder=2)
ax.scatter(adv, y_adv + jitter_a, s=26, color=PALETTE["attack"], alpha=0.55, edgecolor="none", zorder=2)

for y, vals, color, label in [(y_fault, fault, PALETTE["fault"], "Genuine fault"),
                                (y_adv, adv, PALETTE["attack"], "Adversarial perturbation")]:
    m = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    ax.plot([m - 1.96 * se, m + 1.96 * se], [y, y], color=color, lw=3.2, zorder=4,
            solid_capstyle="round")
    ax.scatter([m], [y], s=110, color=color, edgecolor="white", linewidth=1.6, zorder=5)
    ax.annotate(f"mean={m:.3f}", (m, y), xytext=(0, 16 if y == y_fault else -20),
                textcoords="offset points", ha="center", fontsize=9.2, fontweight="bold", color=color)

ax.set_yticks([y_adv, y_fault])
ax.set_yticklabels(["Adversarial\nperturbation", "Genuine\nfault"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("Top-5 SHAP attribution concentration")
p_val = D["paired_p"]
auc = roc_auc_score(np.r_[np.ones(len(fault)), np.zeros(len(adv))], np.r_[fault, adv])
print(f"AUC = {auc:.3f}")
ax.set_title(f"$n={D['n_pairs']}$ pairs; paired $t$-test {fmt_p(p_val)}; AUC $={auc:.2f}$", fontsize=10)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_shap_distribution.pdf")
plt.savefig(FIGURES_DIR / "fig_shap_distribution.png")
print("Saved fig_shap_distribution")
