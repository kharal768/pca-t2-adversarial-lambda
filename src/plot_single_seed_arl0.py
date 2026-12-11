"""Single-seed ARL0 sweep over eps with 95% CIs for the three training regimes.

Inputs:  results/ablation_results.json.
Outputs: figures/fig_arl0_ci.pdf/.png.
Paper:   Supplementary Fig. S1.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, PALETTE, fmt_p, ARL0
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "ablation_results.json") as f:
    A = json.load(f)

EPS = [0.0, 0.3, 0.5]
BENCH_LABELS = {"SECOM-scale": "SECOM-scale process", "TEP-scale": "TEP-scale process"}

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
for ax, bench in zip(axes, ["SECOM-scale", "TEP-scale"]):
    sweep = A["results"][bench]["arl0_sweep_with_ci"]
    for key, label, color, dx in [
        ("standard", "Standard-trained", PALETTE["standard"], -0.012),
        ("fgsm", "Adversarially-trained", PALETTE["adversarial"], 0.012),
    ]:
        mean = np.array([sweep[f"eps={e}"][key]["arl0_mean"] for e in EPS])
        lo = np.array([sweep[f"eps={e}"][key]["arl0_ci95_lo"] for e in EPS])
        hi = np.array([sweep[f"eps={e}"][key]["arl0_ci95_hi"] for e in EPS])
        x = np.array(EPS) + dx
        ax.plot(x, mean, "-", color=color, lw=1.8, zorder=3)
        ax.scatter(x, mean, s=42, color=color, edgecolor="white", linewidth=1.0,
                   zorder=4, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, zorder=1)
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none",
                    ecolor=color, elinewidth=1.1, capsize=3, alpha=0.6, zorder=2)

    # Welch p-value (standard vs. adversarial) at eps = 0.5, placed above both CIs
    p_val = sweep["eps=0.5"]["welch_t_standard_vs_fgsm"]["p"]
    top = max(sweep["eps=0.5"][k]["arl0_ci95_hi"] for k in ("standard", "fgsm"))
    ax.annotate(fmt_p(p_val) + " (n.s.)", xy=(0.5, top), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, color="#4D4D4D")

    ax.set_title(BENCH_LABELS[bench])
    ax.set_xlabel(r"Perturbation budget $\epsilon$")
    ax.set_ylabel(ARL0 + " (samples, 95% CI)")
    ax.set_xlim(-0.05, 0.6)
    ax.margins(y=0.12)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), frameon=False)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_arl0_ci.pdf")
plt.savefig(FIGURES_DIR / "fig_arl0_ci.png")
print("Saved fig_arl0_ci")
