"""Simulated ARL0 and Lambda_MLP across q for the MLP classifier.

Inputs:  results/mlp_analytical_validation.json.
Outputs: figures/fig_analytical_mlp.pdf/.png.
Paper:   Fig. 5.
"""
import json
import matplotlib.pyplot as plt
from plot_style import apply_style, arl0_lambda_column, ARL0
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "mlp_analytical_validation.json") as f:
    V = json.load(f)

q_values = V["q_values"]
lam = [V["analytical"][str(q)] for q in q_values]
arl0 = [V["empirical_arl0"][str(q)] for q in q_values]
rho = V["spearman_rho"]

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.6, 5.8), sharex=True)
arl0_lambda_column(ax_top, ax_bot, q_values, arl0, lam, r"$\Lambda_{\mathrm{MLP}}(0.30,q)$",
                   f"TEP-scale, MLP classifier\nSpearman $\\rho={rho:.2f}$",
                   arl0_label="Simulated " + ARL0 + "\n(MLP, samples)")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_analytical_mlp.pdf")
plt.savefig(FIGURES_DIR / "fig_analytical_mlp.png")
print("Saved fig_analytical_mlp")
