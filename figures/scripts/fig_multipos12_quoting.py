# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get("NLA_EXP", os.path.join(HERE, "..", "work"))
OUTDIR = os.environ.get("NLA_FIG_OUT", os.path.join(HERE, "..", "build"))
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "fig_multipos12_quoting")
SPANS = json.load(open(f"{EXP}/evals/quoting/quote_spans.json"))
GROUPS = [("baseline", [f"baseline_s{s}_500" for s in (1, 2, 3)], "#898781"),
          ("multi-position", [f"multipos12_s{s}_500" for s in (1, 2)], "#3f6fb5")]
BINS = [str(k) for k in range(1, 16)] + ["16+"]

# this figure keeps matplotlib's default tick and legend metrics, unlike the scripts that import style.py
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelsize": 9, "axes.labelcolor": INK,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.fontsize": 8, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200})


def fractions(cell):
    hist = {int(k): v for k, v in SPANS[cell]["hist"].items()}
    counts = [hist.get(k, 0) for k in range(1, 16)] + [sum(v for k, v in hist.items() if k >= 16)]
    return np.array(counts) / sum(hist.values())


fig, ax = plt.subplots(figsize=(4.4, 2.4))
x = np.arange(len(BINS))
w = 0.4
receipt = {"figure": "fig_multipos12_quoting", "bins": BINS}
for i, (name, cells, color) in enumerate(GROUPS):
    fs = np.stack([fractions(c) for c in cells])
    ax.bar(x + (i - 0.5) * w, fs.mean(0), w, color=color, label=name, zorder=2)
    ax.vlines(x + (i - 0.5) * w, fs.min(0), fs.max(0), color=INK, lw=0.7, zorder=3)
    receipt[name] = {"cells": cells, "fraction": fs.mean(0).round(4).tolist(),
                     "mean_run": round(float(np.mean([SPANS[c]["mean"] for c in cells])), 4)}
ax.set_xticks(x)
ax.set_xticklabels(BINS)
ax.set_xlabel("longest run of tokens shared with the input")
ax.set_ylabel("fraction of verbalizations")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT + ".png", dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(OUT + ".pdf")
json.dump(receipt, open(OUT + ".json", "w"), indent=1)
print(f"wrote {OUT}.png\nwrote {OUT}.pdf\nwrote {OUT}.json")
