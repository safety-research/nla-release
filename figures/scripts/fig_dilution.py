# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from style import BAND_ALPHA, C_MULTILAYER as C_ML, LW, MS

HERE = Path(__file__).resolve().parent
NLA_EXP = os.environ.get("NLA_EXP", str(HERE / ".." / "work"))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
XLABEL = "number of pooled activations"

rec = json.load(open(f"{NLA_EXP}/evals/pooling_width/width_ladder.json"))

def band(ax, xs, per_seed, scale=1.0):
    xs = list(xs)
    rows = [[v * scale for v in seed] for seed in per_seed]
    mean = [sum(c) / len(c) for c in zip(*rows)]
    lo = [min(c) for c in zip(*rows)]
    hi = [max(c) for c in zip(*rows)]
    ax.fill_between(xs, lo, hi, color=C_ML, alpha=BAND_ALPHA, lw=0)
    ax.plot(xs, mean, color=C_ML, lw=LW, marker="o", ms=MS)

fig, axes = plt.subplots(1, 2, figsize=(5.67, 2.5), gridspec_kw={"width_ratios": (1, 1.2)})

tab = rec["taboo"]["per_seed"]["multilayer"]
xs = list(range(1, 9))
band(axes[0], xs, [[sd[f"w{w}"] for w in xs] for sd in tab.values()])
axes[0].set_title("Taboo")
axes[0].set_ylabel("recovery rate")
axes[0].set_xticks(xs)

# fabrication is stored in percent
fab = rec["fabrication"]["per_seed"]["multilayer"]
fxs = sorted({int(k[1:]) for sd in fab.values() for k in sd})
band(axes[1], range(len(fxs)), [[sd[f"W{w}"] for w in fxs] for sd in fab.values()], scale=0.01)
axes[1].set_title("Fabrication")
axes[1].set_xticks(range(len(fxs)), [str(w) for w in fxs])
axes[1].set_ylabel("fraction flagged")

for ax in axes:
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))

fig.supxlabel(XLABEL, fontsize=9, y=0.012)
fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0.03, 1, 1))
out = OUTDIR / "fig_dilution.png"
fig.savefig(out, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(str(out).replace(".png", ".pdf"))
print(f"wrote {out}\nwrote {str(out).replace('.png', '.pdf')}")
