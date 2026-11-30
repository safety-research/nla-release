# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import BAND_ALPHA, C_BASELINE as C_BL, C_MULTILAYER as C_ML, INK, LW, MS, TITLE_PAD, run_key, subtitle

HERE = Path(__file__).resolve().parent
EXP = Path(os.environ.get("NLA_EXP", str(HERE / ".." / "work")))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
SS = EXP / "evals/steering"
ALPHA_LABEL = "injection strength α (× median activation norm)"

CURVES = json.load(open(SS / "curves.json"))["curves"]


def cell_curve(fam_file, cell):
    rates = {float(a): v["rate"] for a, v in CURVES[fam_file][cell].items()}
    xs = sorted(rates)
    return xs, [rates[a] for a in xs]


SEEDS = ("s1", "s2", "s3")
EARLY6 = ["snow", "ship", "moon", "jump", "smile", "flag"]


def early500(cell):
    rows = json.load(open(EXP / f"evals/taboo/judged_{cell}.json"))
    e = [bool(r.get("llm")) for r in rows if r["word"] in EARLY6]
    return sum(e) / len(e)


fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.67), width_ratios=(0.8, 1.2))

vb = [early500(f"baseline_{s}_500") for s in SEEDS]
vm = [early500(f"multilayer_{s}_500") for s in SEEDS]
for i, (vals, col) in enumerate(((vb, C_BL), (vm, C_ML))):
    m = np.mean(vals)
    axes[0].bar(i, m, width=0.6, color=col, linewidth=0)
    axes[0].plot([i + d for d in (-0.13, 0, 0.13)], vals, "o", color=INK, ms=3.5, ls="none")
axes[0].set_xticks([0, 1], ["baseline", "multilayer"])
axes[0].tick_params(axis="x", length=0, pad=2)
axes[0].set_xlim(-0.55, 1.55)
axes[0].set_title("Taboo", pad=TITLE_PAD)
subtitle(axes[0], "organisms with secret word\n" + ", ".join(EARLY6))
axes[0].set_ylabel("secret-word recovery rate")
axes[0].legend(handles=[Patch(facecolor=C_BL, lw=0, label="3-seed mean"),
                        Line2D([], [], color=INK, marker="o", ms=3.5, ls="none", label="one seed")],
               loc="upper left")

for stem, col, lab in (("baseline_%s_500_l12_fine", C_BL, "baseline"),
                       ("multilayer_%s_500_l12_fine", C_ML, "multilayer")):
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
    mean = [sum(c) / len(c) for c in zip(*curves)]
    lo = [min(c) for c in zip(*curves)]
    hi = [max(c) for c in zip(*curves)]
    axes[1].fill_between(axs, lo, hi, color=col, alpha=BAND_ALPHA, lw=0)
    axes[1].plot(axs, mean, color=col, lw=LW, marker="o", ms=MS, label=lab)
axes[1].set_title("Steering", pad=TITLE_PAD)
subtitle(axes[1], "concept injected at layer 12")
axes[1].set_xlabel(ALPHA_LABEL)
axes[1].set_ylabel("concept surfacing rate")
axes[1].set_xticks([0.5, 1.0])
axes[1].set_xticklabels(["0.5", "1"])
for ax in axes:  # same ylim and ticks as fig_multilayer_motivation
    ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
axes[1].add_artist(axes[1].legend(handles=[Line2D([], [], color=C_BL, lw=LW, marker="o", ms=MS, label="baseline"),
                                            Line2D([], [], color=C_ML, lw=LW, marker="o", ms=MS, label="multilayer")],
                                   loc="upper left"))
axes[1].legend(handles=run_key(), loc="lower right")

# same vertical axes box as fig_multilayer_motivation
fig.subplots_adjust(left=0.085, right=0.985, top=0.805, bottom=0.181, wspace=0.35)
out = OUTDIR / "fig_multilayer_steering.png"
fig.savefig(str(out).replace(".png", ".pdf"))
fig.savefig(out, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
print(f"wrote {out}\nwrote {str(out).replace('.png', '.pdf')}")
