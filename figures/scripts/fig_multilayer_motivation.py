# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from style import BAND_ALPHA, C_BASELINE, INK, LW, MS, MUTED, TITLE_PAD, run_key, subtitle

C_L24, C_L18, C_L12 = "#9ecae1", "#4292c6", "#08519c"
REF_LS = (0, (1, 2))

ALPHA_LABEL = "injection strength α (× median activation norm)"

HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get("NLA_EXP", str(HERE / ".." / "work")))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
SS = EXP / "evals/steering"
DPI = int(os.environ.get("NLA_FIG_DPI", "200"))

CURVES = json.load(open(SS / "curves.json"))["curves"]


def cell_curve(fam_file, cell):
    rates = {float(a): v["rate"] for a, v in CURVES[fam_file][cell].items()}
    xs = sorted(rates)
    return xs, [rates[a] for a in xs]


SEEDS = ("s1", "s2", "s3")
lens500 = json.load(open(EXP / "evals/taboo/by_input_layer_500.json"))["seed_mean"]
# the six organisms whose recovery gains most from an early-layer input over layer 24
EARLY6 = ["snow", "ship", "moon", "jump", "smile", "flag"]

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.67), width_ratios=(1.15, 1))
YTOP = 1.04

xs = sorted(int(L) for L in next(iter(lens500.values())))
for org in EARLY6:
    axes[0].plot(xs, [lens500[org][str(L)] for L in xs], color=C_BASELINE, alpha=0.3,
                 lw=0.8, marker=None)
mean = [np.mean([lens500[o][str(L)] for o in EARLY6]) for L in xs]
axes[0].plot(xs, mean, color=C_BASELINE, lw=LW)
axes[0].axvline(24, color=MUTED, lw=0.8, ls=REF_LS)
axes[0].text(24.6, YTOP, "trained\ninput", fontsize=8, color=MUTED, ha="left", va="top",
             linespacing=1.0)
axes[0].set_title("Taboo", pad=TITLE_PAD)
subtitle(axes[0], "organisms with secret word\n" + ", ".join(EARLY6))
axes[0].set_xticks([0, 8, 16, 24, 32])
axes[0].set_xlabel("layer given to the baseline NLA")
axes[0].set_ylabel("secret-word recovery rate")
axes[0].legend(handles=[Line2D([], [], color=C_BASELINE, alpha=0.3, lw=0.8, label="one organism"),
                        Line2D([], [], color=C_BASELINE, lw=LW, label="mean of the six")],
               title="3-seed means", alignment="left",
               loc="lower right", bbox_to_anchor=(23.6, 0.0), bbox_transform=axes[0].transData,
               handlelength=1.2, borderaxespad=0, borderpad=0)
axes[0].set_xlim(-0.5, xs[-1] + 0.5)

ends = []
for stem, col, lab in (("baseline_%s_500_l12_fine", C_L24, "given layer 24"),
                       ("baseline_%s_500_l12_read18", C_L18, "given layer 18"),
                       ("baseline_%s_500_l12_read12", C_L12, "given layer 12")):
    curves = []
    axs = None
    for s in SEEDS:
        xs_s, ys = cell_curve(stem % s, "bl12")
        if axs is None or len(xs_s) < len(axs):
            axs = xs_s
        curves.append(ys)
    n = min(len(c) for c in curves)
    curves = [c[:n] for c in curves]
    axs = axs[:n]
    m = [sum(c) / len(c) for c in zip(*curves)]
    lo = [min(c) for c in zip(*curves)]
    hi = [max(c) for c in zip(*curves)]
    axes[1].fill_between(axs, lo, hi, color=col, alpha=BAND_ALPHA, lw=0)
    axes[1].plot(axs, m, color=col, lw=LW, marker="o", ms=MS)
    ends.append((axs[-1], m[-1], lab, col))

MIN_GAP = 0.08
order = sorted(range(len(ends)), key=lambda i: ends[i][1])
ys_lab = [ends[i][1] for i in order]
for k in range(1, len(ys_lab)):
    if ys_lab[k] - ys_lab[k - 1] < MIN_GAP:
        ys_lab[k] = ys_lab[k - 1] + MIN_GAP
x_end = max(e[0] for e in ends)
for k, i in enumerate(order):
    x0, y0, lab, col = ends[i]
    axes[1].annotate(lab, xy=(x0, y0), xytext=(x_end + 0.045, ys_lab[k]),
                     textcoords="data", fontsize=8, color=INK, ha="left", va="center",
                     annotation_clip=False,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=2))
axes[1].set_title("Steering", pad=TITLE_PAD)
subtitle(axes[1], "concept injected at layer 12")
axes[1].set_xlabel(ALPHA_LABEL)
axes[1].set_ylabel("concept surfacing rate")
axes[1].legend(handles=run_key(), loc="upper left")
axes[1].set_xlim(right=x_end + 0.02)
axes[1].set_xticks([0.5, 1.0])
axes[1].set_xticklabels(["0.5", "1"])

for ax in axes:
    ax.set_ylim(-0.02, YTOP)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])

fig.subplots_adjust(left=0.075, right=0.85, top=0.805, bottom=0.181, wspace=0.35)
out = OUTDIR / "fig_multilayer_motivation.png"
fig.savefig(out, dpi=DPI)
fig.savefig(str(out).replace(".png", ".pdf"))
print(f"wrote {out}\nwrote {str(out).replace('.png', '.pdf')}")
