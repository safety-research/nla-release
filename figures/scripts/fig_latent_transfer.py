# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from style import INK, MUTED

HERE = Path(__file__).resolve().parent
NLA_EXP = os.environ.get("NLA_EXP", str(HERE / ".." / "work"))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
PS = Path(f"{NLA_EXP}/evals/latent/prompt_sensitivity")
C_TEXT, C_NLA, C_OPUS = "#c9c7c1", "#898781", "#3d3c39"

R = json.load(open(PS / "scatter_variant_means.json"))
OPUS = json.load(open(PS / "opus_scatter_text.json"))

LANES = [("blog", "Blog author age", 1/3), ("natlang", "Native language", 1/9),
         ("period", "Historical period", 1/3)]
BARS = [("text", C_TEXT, "Qwen, text"),
        ("nla", C_NLA, "Qwen, NLA verbalizations"),
        ("opus", C_OPUS, "Claude, text")]

W = 0.24
fig, ax = plt.subplots(figsize=(4.73, 2.8))
allv = []
for i, (pool, label, chance) in enumerate(LANES):
    vals = {"text": (R[pool]["text"]["mean"], *R[pool]["text"]["mean_ci"]),
            "nla": (R[pool]["nla"]["mean"], *R[pool]["nla"]["mean_ci"]),
            "opus": tuple(OPUS[pool]["acc"])}
    allv += [v[0] for v in vals.values()]
    for j, (key, col, name) in enumerate(BARS):
        x = i + (j - 1) * (W + 0.015)
        v, lo, hi = vals[key]
        ax.bar(x, v, width=W, color=col, zorder=2, linewidth=0)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, lw=1.0, capsize=2, zorder=3)
    ax.plot([i - 0.42, i + 0.42], [chance, chance], color=MUTED, lw=0.8, ls=(0, (1, 2)),
            zorder=3)
ax.text(len(LANES) - 1 + 0.45, LANES[-1][2], "chance", color=MUTED, fontsize=8,
        ha="left", va="center")
ax.set_xticks(range(len(LANES)), [l[1] for l in LANES])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, len(LANES) - 1 + 0.75)
ax.set_ylabel("accuracy")
ax.set_ylim(0, min(1.0, max(allv) + 0.14))
ax.legend(handles=[Patch(facecolor=col, label=name) for _, col, name in BARS],
          loc="upper left", handlelength=1.2)
fig.tight_layout()
out = OUTDIR / "fig_latent_transfer.png"
fig.savefig(str(out).replace(".png", ".pdf"))
fig.savefig(out, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
print(f"wrote {out}\nwrote {str(out).replace('.png', '.pdf')}")
