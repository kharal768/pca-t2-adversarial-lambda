"""End-to-end pipeline flowchart.

Inputs:  none.
Outputs: figures/fig_pipeline_flowchart.pdf/.png.
Paper:   Fig. 1.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from plot_style import apply_style

apply_style()

COLORS = {
    "data": "#5B7DB1",
    "model": "#4F9D8E",
    "attack": "#C4574B",
    "analytic": "#2F5D8A",
    "eval": "#8D6DAE",
    "output": "#D89A3E",
}
TEXT = "#232323"
SUB = "#4A4A4A"


def box(ax, x, y, w, h, title, color, sub=None, fs=10.2, lw=1.4, alpha=0.13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0, facecolor=color, alpha=alpha))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=lw, edgecolor=color, facecolor="none"))
    if sub:
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
                fontsize=fs, color=TEXT, fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.45) / 2, sub, ha="center", va="center",
                fontsize=fs - 1.3, color=SUB, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, color=TEXT, fontweight="bold")


def arrow(ax, p0, p1, rad=0.0, color="#6A6A6A", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color=color,
                                 lw=1.3, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=1))


import plot_style
from paths import FIGURES_DIR
fig = plot_style._orig_figure(figsize=(10.0, 8.6))  # fixed-coordinate layout: not canvas-scaled
ax = fig.add_subplot(111)
ax.set_xlim(0, 12)
ax.set_ylim(-0.45, 14.2)
ax.axis("off")

H = 1.35  # standard box height
# Row 1: data sources
box(ax, 1.0, 12.5, 4.6, H, "Synthetic benchmarks", COLORS["data"],
    sub="SECOM-scale ($p$=100, $k$=8)\nTEP-scale ($p$=52, $k$=5)")
box(ax, 6.4, 12.5, 4.6, H, "Real UCI SECOM", COLORS["data"],
    sub="$n$=1567, $p$=446 after cleaning\nstandardized on Phase I statistics")

# Row 2: Phase I
box(ax, 3.5, 10.45, 5.0, 1.2, "Phase I reference sample", COLORS["data"],
    sub="calibration ($\\alpha$=0.0027) and classifier training")
arrow(ax, (3.3, 12.5), (4.8, 11.65))
arrow(ax, (8.7, 12.5), (7.2, 11.65))

# Row 3: chart fitting / classifier training
box(ax, 0.3, 8.2, 5.2, 1.5, "PCA-projected Hotelling $T^2$ chart", COLORS["model"],
    sub="loadings $U_q$, score covariance $\\Sigma_s$, empirical UCL\n"
        "$q$ swept; full-dim. baseline (ridge / Ledoit-Wolf)")
box(ax, 6.5, 8.2, 5.2, 1.5, "Interpretation classifier", COLORS["model"],
    sub="logistic or 16-unit MLP; STD / FGSM / PGD\n"
        "masked training attack, $\\pi$=0.5 (Algorithm 1)")
arrow(ax, (4.6, 10.45), (2.9, 9.7), rad=0.1)
arrow(ax, (7.4, 10.45), (9.1, 9.7), rad=-0.1)

# Row 4: attack | analytical model | SHAP
box(ax, 0.1, 5.75, 3.75, 1.65, "Bounded attack", COLORS["attack"],
    sub="$x' = x + \\epsilon\\,\\mathrm{sign}(v)\\odot m$\n"
        "$v$: classifier or chart-optimal")
box(ax, 4.1, 5.75, 3.8, 1.65, "Analytical model $\\Lambda(\\epsilon,q,\\pi)$", COLORS["analytic"],
    sub="$\\Lambda = \\epsilon^2[\\pi^2 A(q) + \\pi(1-\\pi) B(q)]$\nclosed form, no simulation",
    lw=2.4, alpha=0.20, fs=10.4)
box(ax, 8.15, 5.75, 3.75, 1.65, "SHAP attribution", COLORS["eval"],
    sub="top-5 concentration\n40 fault / attack pairs")

# Chart and classifier both feed the attack and the analytical model: drawn as a shared
# connector (bus) so that no two connections cross.
BUS_Y, LINE = 7.82, dict(color="#6A6A6A", lw=1.3, solid_capstyle="butt", zorder=1)
ax.plot([2.9, 2.9], [8.2 - 0.02, BUS_Y], **LINE)                 # chart -> bus
ax.plot([7.6, 7.6], [8.2 - 0.02, BUS_Y], **LINE)                 # classifier -> bus
ax.plot([1.97, 7.6], [BUS_Y, BUS_Y], **LINE)                     # bus
for xj in (2.9, 7.6):
    ax.plot(xj, BUS_Y, "o", ms=3.6, color="#6A6A6A", zorder=2)
arrow(ax, (1.97, BUS_Y), (1.97, 7.4))                   # -> attack (v: classifier or chart-optimal)
arrow(ax, (6.0, BUS_Y), (6.0, 7.4))                     # -> Lambda (U_q, Sigma_s, w)
arrow(ax, (10.3, 8.2), (10.3, 7.4))                     # classifier -> SHAP

# Row 5: Monte Carlo | rank validation | SHAP statistics
box(ax, 0.1, 3.35, 3.75, 1.6, "Monte Carlo ARL", COLORS["eval"],
    sub="ARL$_0$ / ARL$_1$, multi-seed\n(bootstrap for real data)")
box(ax, 4.1, 3.35, 3.8, 1.6, "Rank validation", COLORS["eval"],
    sub="Spearman $\\rho$ between $\\Lambda$ and\nsimulated ARL$_0$; 40-config. factorial")
box(ax, 8.15, 3.35, 3.75, 1.6, "Separability test", COLORS["eval"],
    sub="paired $t$-test, AUC")
arrow(ax, (1.97, 5.75), (1.97, 4.95))
arrow(ax, (6.0, 5.75), (6.0, 4.95))
arrow(ax, (3.85, 4.15), (4.1, 4.15))                    # MC -> rank validation
arrow(ax, (10.03, 5.75), (10.03, 4.95))

# Row 6: outputs
box(ax, 0.1, 0.75, 3.75, 1.9, "Empirical findings", COLORS["output"],
    sub="dimension-reduction ablation\nARL$_0$/ARL$_1$ trade-off in $q$\n"
        "training regime: Welch $t$ + TOST")
box(ax, 4.1, 0.75, 3.8, 1.9, "Rank indicator", COLORS["output"],
    sub="$\\Lambda$ ranks $(\\epsilon,q)$ settings\nby ARL$_0$ degradation\n(linear and MLP)")
box(ax, 8.15, 0.75, 3.75, 1.9, "Attribution finding", COLORS["output"],
    sub="faults vs. attacks:\nsignificant but moderate\nseparability")
arrow(ax, (1.97, 3.35), (1.97, 2.65))
arrow(ax, (6.0, 3.35), (6.0, 2.65))
arrow(ax, (10.03, 3.35), (10.03, 2.65))

legend_items = [
    mpatches.Patch(facecolor=COLORS["data"], alpha=0.45, label="Data / calibration"),
    mpatches.Patch(facecolor=COLORS["model"], alpha=0.45, label="Fitted models"),
    mpatches.Patch(facecolor=COLORS["attack"], alpha=0.45, label="Attack"),
    mpatches.Patch(facecolor=COLORS["analytic"], alpha=0.6, label="Analytical model (no simulation)"),
    mpatches.Patch(facecolor=COLORS["eval"], alpha=0.45, label="Evaluation"),
    mpatches.Patch(facecolor=COLORS["output"], alpha=0.45, label="Result"),
]
ax.legend(handles=legend_items, loc="lower center", bbox_to_anchor=(0.5, -0.01),
          ncol=3, fontsize=9.6, frameon=False)

plt.savefig(FIGURES_DIR / "fig_pipeline_flowchart.pdf")
plt.savefig(FIGURES_DIR / "fig_pipeline_flowchart.png")
print("Saved fig_pipeline_flowchart")
