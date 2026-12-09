"""Shared look for every panel figure in the paper: black axes and reference lines,
no grey grid, and one boxed legend on top of each figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH_IN = 468.33 / 72.27

COL = {"C0": "#7B3294", "C1": "#D19A2E", "C2": "#6A8EC9", "C3": "#1F3B73", "C4": "#1B7F79"}
LABEL = {"C0": "No defence", "C1": "Plausibility checks", "C2": "Watermark only",
         "C3": "Watermark + robust fusion", "C4": "MW-Twin (full)"}
RED, NAVY, TEAL, GREY, ORANGE = "#B22222", "#1F3B73", "#1B7F79", "#000000", "#C46A00"
BLACK = "#000000"
ATTACK_LABEL = {"none": "Attack-free", "fab": "Fabrication", "replay": "Replay",
                "sybil": "Sybil", "insider_bias": "Insider bias", "insider_drift": "Insider drift"}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.2,
        "axes.edgecolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
        "axes.labelcolor": BLACK, "text.color": BLACK,
        "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
    })


def panel_label(ax, k, title=None):
    s = f"({'abcdefghijklmnopqrstuvwxyz'[k]})"
    if title:
        s += " " + title
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold", pad=5)


def top_legend(fig, handles, ncol, y=1.0, fontsize=8):
    """One common legend for the whole figure, boxed, above all panels."""
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
                     frameon=True, fancybox=False, edgecolor=BLACK, fontsize=fontsize,
                     handlelength=1.8, columnspacing=1.2, borderpad=0.5)
    leg.get_frame().set_linewidth(0.8)
    return leg


def save(fig, path):
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path + ".png", bbox_inches="tight", pad_inches=0.03, dpi=600)
    plt.close(fig)
