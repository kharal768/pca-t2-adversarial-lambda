"""ARL0/ARL1 design trade-off and multi-realization Lambda versus simulated ARL0 across q.

Inputs:  results/multiseed_full_doseresponse.json.
Outputs: figures/fig_arl0_arl1_tradeoff.pdf/.png, figures/fig_analytical_multiseed.pdf/.png.
Paper:   Fig. 3 (fig_analytical_multiseed) and Fig. 4 (fig_arl0_arl1_tradeoff).
"""
import json
import matplotlib.pyplot as plt
from plot_style import apply_style, PALETTE, log_axis, arl0_lambda_column, ARL0, ARL1
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "multiseed_full_doseresponse.json") as f:
    D = json.load(f)

# --- Figure: ARL0/ARL1 tradeoff vs q (the actionable design curve) ---
fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), sharex="col")
for col, bench in enumerate(["SECOM-scale", "TEP-scale"]):
    d = D[bench]
    q_values = d["q_values"]
    arl0 = [d["arl0_means"][str(q)] for q in q_values]
    arl1 = [d["arl1_means"][str(q)] for q in q_values]
    k = {"SECOM-scale": 8, "TEP-scale": 5}[bench]

    ax0 = axes[0, col]
    ax0.plot(q_values, arl0, "-o", color=PALETTE["adversarial"], lw=2, markersize=7,
             markeredgecolor="white", markeredgewidth=1)
    ax0.axvline(k, color="#999999", linestyle=":", lw=1)
    ax0.set_title(f"{bench}")
    ax0.set_ylabel("Attacked " + ARL0 + " (samples)")
    log_axis(ax0)
    ax0.text(k, 0.04, f" true $k={k}$", transform=ax0.get_xaxis_transform(), fontsize=8, color="#666666", va="bottom")

    ax1 = axes[1, col]
    ax1.plot(q_values, arl1, "-s", color=PALETTE["standard"], lw=2, markersize=7,
              markeredgecolor="white", markeredgewidth=1)
    ax1.axvline(k, color="#999999", linestyle=":", lw=1)
    ax1.set_ylabel("Attacked " + ARL1 + " (samples)")
    ax1.set_xlabel(r"Retained components $q$")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_arl0_arl1_tradeoff.pdf")
plt.savefig(FIGURES_DIR / "fig_arl0_arl1_tradeoff.png")
print("Saved fig_arl0_arl1_tradeoff")

# --- Figure: multi-seed Lambda validation ---
fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.8), sharex="col")
for col, bench in enumerate(["SECOM-scale", "TEP-scale"]):
    d = D[bench]
    q_values = d["q_values"]
    arl0 = [d["arl0_means"][str(q)] for q in q_values]
    lam = [d["lambda_means"][str(q)] for q in q_values]
    rho = d["spearman_rho_arl0"]
    p = d["spearman_p_arl0"]
    arl0_lambda_column(axes[0, col], axes[1, col], q_values, arl0, lam, r"$\Lambda(0.30,q)$",
                       f"{bench}\nSpearman $\\rho={rho:.2f}$ ($p={p:.3f}$)",
                       arl0_label="Simulated " + ARL0 + "\n(multi-seed, samples)")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_analytical_multiseed.pdf")
plt.savefig(FIGURES_DIR / "fig_analytical_multiseed.png")
print("Saved fig_analytical_multiseed")
