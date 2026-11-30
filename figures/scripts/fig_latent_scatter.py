# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt

from style import EVAL_COLORS, EVAL_LABELS, MUTED, SURFACE

HERE = Path(__file__).resolve().parent
NLA_EXP = os.environ.get("NLA_EXP", str(HERE / ".." / "work"))
OUTDIR = Path(os.environ.get("NLA_FIG_OUT", str(HERE / ".." / "build")))
OUTDIR.mkdir(parents=True, exist_ok=True)
PS = Path(f"{NLA_EXP}/evals/latent/prompt_sensitivity")
OUT = OUTDIR / "fig_latent_scatter.png"
REC = OUTDIR / "fig_latent_scatter.json"
CELL = "baseline_s1_500"
LANES = [(k, EVAL_LABELS[k], EVAL_COLORS[k]) for k in ("blog", "natlang", "period")]


def variant_accs(pool, side):
    grid = json.load(open(PS / f"scatter_grid_{pool}.json"))["cells"]
    out = {}
    for k, c in grid.items():
        p = k.split("|")
        if p[0] != side or p[2] != "direct":
            continue
        if side == "nla" and p[3] != CELL:
            continue
        out[p[1]] = c["acc"][0]
    return out


fig, ax = plt.subplots(figsize=(5.04, 4.9))
receipts = {"cell": CELL, "samples_per_position": 8, "pairing": "by prompt-variant id",
            "lanes": {}}
lo, hi = 1.0, 0.0
for pool, label, col in LANES:
    tx = variant_accs(pool, "text")
    nl = variant_accs(pool, "nla")
    shared = sorted(set(tx) & set(nl), key=lambda v: int(v[1:]))
    xs = [tx[v] for v in shared]
    ys = [nl[v] for v in shared]
    ax.plot(xs, ys, "o", color=col, ms=3.5, alpha=0.8, markeredgecolor=SURFACE,
            markeredgewidth=0.4, linestyle="none", label=label)
    receipts["lanes"][pool] = {
        "n_variants": len(shared),
        "nla_better": sum(y > x for x, y in zip(xs, ys)),
        "pairs": {v: {"text": round(tx[v], 4), "nla": round(nl[v], 4)} for v in shared}}
    lo = min([lo] + xs + ys)
    hi = max([hi] + xs + ys)

pad = 0.04
lo, hi = lo - pad, hi + pad
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
ax.annotate("y = x", xy=(hi - 0.045, hi - 0.045), xytext=(5, -5), textcoords="offset points",
            rotation=45, rotation_mode="anchor", ha="center", va="center",
            color=MUTED, fontsize=8)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.set_xlabel("accuracy given the text")
ax.set_ylabel("accuracy given NLA verbalizations")
ax.grid(True, axis="both")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(str(OUT).replace(".png", ".pdf"))
fig.savefig(OUT, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
plt.close(fig)
json.dump(receipts, open(REC, "w"), indent=1)
print(f"wrote {OUT}\nwrote {str(OUT).replace('.png', '.pdf')}\nwrote {REC}")
for pool, label, col in LANES:
    r = receipts["lanes"][pool]
    print(f"  {pool:9s}: {r['nla_better']}/{r['n_variants']} variants above the line")
