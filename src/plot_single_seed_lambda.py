"""Single-realization q-sweep: simulated ARL0 and Lambda(0.30, q).

Inputs:  results/analytical_model_validation.json.
Outputs: figures/fig_analytical_model.pdf/.png.
Paper:   Supplementary Fig. S2.
"""
import json
import matplotlib.pyplot as plt
from plot_style import apply_style, arl0_lambda_column
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()

with open(RESULTS_DIR / "analytical_model_validation.json") as f:
    V = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.8), sharex="col")
for col, bench in enumerate(["SECOM-scale", "TEP-scale"]):
    d = V[bench]
    q_values = d["q_values"]
    lam = [d["analytical"][str(q)]["lambda"] for q in q_values]
    arl0 = d["empirical_arl0"]
    rho = d["spearman_rho"]
    arl0_lambda_column(axes[0, col], axes[1, col], q_values, arl0, lam, r"$\Lambda(0.30,q)$",
                       f"{bench}\nSpearman $\\rho={rho:.2f}$",
                       true_k={"SECOM-scale": 8, "TEP-scale": 5}[bench])

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_analytical_model.pdf", bbox_inches="tight")
plt.savefig(FIGURES_DIR / "fig_analytical_model.png", bbox_inches="tight")
print("Saved fig_analytical_model")
