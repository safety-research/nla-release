# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from style import BAND_ALPHA, C_MULTILAYER as C_ML, C_MULTISCALE as C_MS, LW, MS

HERE = Path(__file__).resolve().parent
NLA_EXP = os.environ.get("NLA_EXP", str(HERE / ".." / "work"))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
SS = Path(f"{NLA_EXP}/evals/steering")

rec = json.load(open(f"{NLA_EXP}/evals/pooling_width/width_ladder.json"))

CURVES = json.load(open(SS / "curves.json"))["curves"]

RECIPES = (("multilayer", C_ML, "multilayer"), ("multiscale", C_MS, "multiscale"))


def band(ax, xs, per_seed, color, label, scale=1.0):
    rows = [[v * scale for v in s] for s in per_seed]
    mean = [sum(c) / len(c) for c in zip(*rows)]
    lo = [min(c) for c in zip(*rows)]
    hi = [max(c) for c in zip(*rows)]
    ax.fill_between(xs, lo, hi, color=color, alpha=BAND_ALPHA, linewidth=0)
    ax.plot(xs, mean, color=color, linewidth=LW, marker="o", ms=MS, label=label)


fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)

xs = list(range(1, 9))
for fam, col, lab in RECIPES:
    tab = rec["taboo"]["per_seed"][fam]
    band(axes[0], xs, [[sd[f"w{w}"] for w in xs] for sd in tab.values()], col, lab)
axes[0].set_title("Taboo")
axes[0].set_ylabel("rate")
axes[0].set_xticks(xs)

# fabrication is stored in percent
for fam, col, lab in RECIPES:
    fab = rec["fabrication"]["per_seed"][fam]
    fxs = sorted({int(k[1:]) for sd in fab.values() for k in sd})
    band(axes[1], range(len(fxs)), [[sd[f"W{w}"] for w in fxs] for sd in fab.values()],
         col, lab, scale=0.01)
axes[1].set_title("Fabrication")
axes[1].set_xticks(range(0, len(fxs), 2), [str(w) for w in fxs[::2]])
axes[1].set_xticks(range(1, len(fxs), 2), minor=True)

# steering on a linear width axis, since a single layer-12 injection collapses by w~4
WIDTHS = [1, 2, 3, 4, 5, 6, 7, 8]
WALPHA = 2.0


def rates(fam_file):
    return [{float(a): v["rate"] for a, v in CURVES[fam_file][f"ws{w}"].items()}[WALPHA] for w in WIDTHS]

for stem, col in (("multilayer_%s_500_width", C_ML),
                  ("multiscale_%s_500_width", C_MS)):
    rows = [rates(stem % s) for s in ("s1", "s2", "s3")]
    mean = [sum(c) / len(c) for c in zip(*rows)]
    lo = [min(c) for c in zip(*rows)]
    hi = [max(c) for c in zip(*rows)]
    axes[2].fill_between(WIDTHS, lo, hi, color=col, alpha=BAND_ALPHA, linewidth=0)
    axes[2].plot(WIDTHS, mean, color=col, linewidth=LW, marker="o", ms=MS)
axes[2].set_title("Steering")
axes[2].set_xticks(WIDTHS)

for ax in axes:
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
fig.supxlabel("number of pooled activations", fontsize=9, y=0.012)

handles = [Line2D([], [], color=col, lw=LW, marker="o", ms=MS, label=lab) for _, col, lab in RECIPES]
axes[0].legend(handles=handles, loc="upper right")
fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0, 0.03, 1, 1))
out = OUTDIR / "fig_width_ladder.png"
fig.savefig(out, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(str(out).replace(".png", ".pdf"))
print(f"wrote {out}\nwrote {str(out).replace('.png', '.pdf')}")
