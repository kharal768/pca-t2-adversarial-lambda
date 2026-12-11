"""Factorial validation: Lambda/h versus the ARL0 ratio, and distribution-based versus simulated ARL0.

Inputs:  results/factorial_validation.json.
Outputs: figures/fig_factorial.pdf/.png.
Paper:   Fig. 8.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_style, log_axis
from paths import RESULTS_DIR, FIGURES_DIR

apply_style()
d = json.load(open(RESULTS_DIR / "factorial_validation.json"))
COL = {"gaussian": "#3E6C9E", "t5": "#C4574B"}
LAB = {"gaussian": "Gaussian data", "t5": r"heavy-tailed ($t_5$) data"}

fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.6))
for nz in ["gaussian", "t5"]:
    lh, rs, rd_x, rd_y = [], [], [], []
    for c in d["configs"]:
        if c["noise"] != nz:
            continue
        for r in c["rows"]:
            if r["eps"] == 0:
                continue
            lh.append(max(r["Lambda"] / r["h"], 1e-5)); rs.append(r["ratio_sim"])
            if r["ratio_dist"] is not None:
                rd_x.append(r["ratio_sim"]); rd_y.append(r["ratio_dist"])
    ax[0].scatter(lh, rs, s=12, alpha=0.55, color=COL[nz], label=LAB[nz], edgecolor="none")
    ax[1].scatter(rd_x, np.clip(rd_y, 1e-4, None), s=12, alpha=0.55, color=COL[nz], label=LAB[nz], edgecolor="none")

ax[0].axhline(0.9, color="#4D4D4D", lw=0.8, ls="--")
ax[0].text(1.3e-5, 0.86, "10% loss", fontsize=8.5, color="#4D4D4D", va="top")
log_axis(ax[0], "x", subs=(1.0,))
log_axis(ax[0], "y")
ax[0].set_xlabel(r"$\Lambda/h$")
ax[0].set_ylabel(r"simulated ARL$_0(\epsilon)$ / ARL$_0(0)$")
ax[0].set_title(r"(a) ARL$_0$ loss vs. $\Lambda/h$")

lim = [1e-4, 1.6]
ax[1].plot(lim, lim, color="#4D4D4D", lw=0.8)
log_axis(ax[1], "x", subs=(1.0,)); log_axis(ax[1], "y", subs=(1.0,))
ax[1].set_xlim(3e-3, 1.6); ax[1].set_ylim(1e-4, 1.6)
ax[1].set_xlabel(r"simulated ARL$_0(\epsilon)$ / ARL$_0(0)$")
ax[1].set_ylabel(r"distribution-based ARL$_0^{\rm dist}(\epsilon)$ / ARL$_0^{\rm dist}(0)$")
ax[1].set_title("(b) Distribution-based vs. simulated")
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), frameon=False,
           markerscale=2.2)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig_factorial.pdf")
fig.savefig(FIGURES_DIR / "fig_factorial.png")
print("saved")
