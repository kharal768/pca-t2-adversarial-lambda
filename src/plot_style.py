"""Common matplotlib style, palette and axis helpers for all figure scripts.

Inputs:  none.
Outputs: none (library module).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "standard": "#C4574B",
    "adversarial": "#3E6C9E",
    "fault": "#3E6C9E",
    "attack": "#C4574B",
    "grid": "#D9D9D9",
    "text": "#2B2B2B",
}


# Figures are drawn on a canvas FIG_SHRINK times smaller than the size requested in each script, so that
# all text (including hard-coded font sizes) prints at >= 7 pt once the figure is scaled to the page width.
FIG_SHRINK = 1.45
_orig_figure = plt.figure


def _scaled(kw):
    if "figsize" in kw and kw["figsize"] is not None:
        w, h = kw["figsize"]
        kw["figsize"] = (w / FIG_SHRINK, h / FIG_SHRINK)
    return kw


def _figure(*a, **kw):
    return _orig_figure(*a, **_scaled(kw))


def apply_style():
    plt.figure = _figure  # plt.subplots calls plt.figure, so this covers both
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# --- Axis and label helpers ---------------------------------------------------
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter


def _plain(v, _pos=None):
    if v <= 0:
        return ""
    return f"{v:g}"


def log_axis(ax, axis="y", subs=(1.0, 2.0, 5.0)):
    """Log scale with plain-number labels at 1-2-5 steps, so every panel has
    several readable ticks."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=subs))
    a.set_major_formatter(FuncFormatter(_plain))
    a.set_minor_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)))
    a.set_minor_formatter(NullFormatter())


def fmt_p(p):
    if p < 1e-4:
        return r"$p<0.0001$"
    if p < 1e-3:
        return f"$p={p:.4f}$"
    return f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


ARL0 = r"ARL$_0$"
ARL1 = r"ARL$_1$"


def arl0_lambda_column(ax_top, ax_bot, q_values, arl0, lam, lam_label, title, arl0_label=None, true_k=None):
    """Simulated ARL0 (top panel) and Lambda (bottom panel) against q on a shared q axis.

    Two stacked panels are used instead of twin y-axes, so the two curves never cross each other.
    If true_k is given, the true latent rank is marked by a dotted line in both panels.
    """
    ax_top.plot(q_values, arl0, "-o", color=PALETTE["standard"], lw=2, markersize=6.5,
                markeredgecolor="white", markeredgewidth=1)
    ax_bot.plot(q_values, lam, "-s", color=PALETTE["adversarial"], lw=2, markersize=6.5,
                markeredgecolor="white", markeredgewidth=1)
    log_axis(ax_top)
    log_axis(ax_bot, subs=(1.0,))
    ax_top.set_ylabel(arl0_label or ("Simulated " + ARL0 + "\n(samples)"))
    ax_bot.set_ylabel(lam_label)
    ax_bot.set_xlabel(r"Retained components $q$")
    ax_top.set_title(title, fontsize=10)
    ax_top.tick_params(labelbottom=False)
    if true_k is not None:
        for a in (ax_top, ax_bot):
            a.axvline(true_k, color="#4D4D4D", linestyle=":", lw=1.1)
        ax_top.text(true_k, 0.04, f" true $k={true_k}$", transform=ax_top.get_xaxis_transform(),
                    fontsize=8, color="#4D4D4D", va="bottom")
