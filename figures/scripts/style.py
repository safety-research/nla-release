# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, MUTED, GRID, SURFACE = "#1a1a1a", "#6b6b6b", "#e6e6e6", "#ffffff"
LW, MS, BAND_ALPHA = 1.6, 3.0, 0.15
C_BASELINE, C_MULTILAYER, C_MULTISCALE, C_ATTNPOOL = "#898781", "#f2921b", "#1f9e89", "#e34948"
C_MULTIPOS, C_IMPROVED = "#3f6fb5", "#6A3FD8"
EVAL_COLORS = {"taboo": "#2a78d6", "natlang": "#eb6834", "blog": "#1baf7a", "period": "#eda100",
               "hint": "#e87ba4", "math": "#008300", "steer": "#4a3aa7"}
EVAL_LABELS = {"taboo": "Taboo", "natlang": "Native language", "blog": "Blog author age",
               "period": "Historical period", "hint": "Hint influence", "math": "MATH", "steer": "Steering"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "mathtext.default": "regular",
    "text.color": INK,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "center",
    "axes.titlepad": 5, "axes.titlecolor": INK,
    "axes.labelsize": 9, "axes.labelcolor": INK, "axes.labelpad": 3,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.alpha": 1.0, "axes.axisbelow": True,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "lines.linewidth": LW, "lines.markersize": MS,
    "lines.markeredgewidth": 0.6, "lines.markeredgecolor": SURFACE,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.fontsize": 8, "legend.frameon": False, "legend.title_fontsize": 8,
    "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4,
    "legend.borderaxespad": 0.4, "legend.labelspacing": 0.35,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 200, "figure.dpi": 100,
})

TITLE_PAD = 24  # room for a two-line subtitle between a panel title and its axes


def subtitle(ax, text):
    ax.annotate(text, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, TITLE_PAD - 2), textcoords="offset points",
                ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.15)


def run_key():
    return [Line2D([], [], color=MUTED, lw=LW, marker="o", ms=MS, label="3-seed mean"),
            Patch(facecolor=MUTED, alpha=0.25, lw=0, label="range over seeds")]


def end_labels(ax, ends):
    ylo, yhi = ax.get_ylim()
    gap = 0.062 * (yhi - ylo)
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - yhi
    if over > 0:
        ys = [y - over for y in ys]
    for (ev, y), yl in zip(ends, ys):
        ax.plot([505, 518], [y, yl], color=EVAL_COLORS[ev], lw=0.8, marker="", clip_on=False, zorder=3)
        ax.annotate(EVAL_LABELS[ev], xy=(523, yl), va="center", ha="left", fontsize=8, color=INK,
                    annotation_clip=False)
