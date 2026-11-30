# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os

import matplotlib.pyplot as plt

import scores
from style import BAND_ALPHA, EVAL_COLORS, MUTED, end_labels

OUTDIR = os.environ.get("NLA_FIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "fig_change_curves")
CI = json.load(open(f"{scores.E}/trajectories/item_bootstrap_ci.json"))["lanes"]
CHANGE = {ev: {x: v - pts[100] for x, v in pts.items() if x >= 100} for ev, pts in scores.pooled().items()}

fig, ax = plt.subplots(figsize=(6.3, 3.6))   # native = printed width (\linewidth = 6.3 in)
ends, band = [], {}
for ev, pts in CHANGE.items():
    xs = sorted(pts)
    ci = [CI[ev]["ci"][str(x)] for x in xs]
    band[ev] = {str(x): [round(v, 5) for v in c] for x, c in zip(xs, ci)}
    ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=EVAL_COLORS[ev], alpha=BAND_ALPHA, lw=0,
                    zorder=2)
    ax.plot(xs, [pts[x] for x in xs], color=EVAL_COLORS[ev], marker="o", zorder=3)
    ends.append((ev, pts[xs[-1]]))
ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
ax.set_xlim(90, 510)
ax.set_xticks([100, 200, 300, 400, 500])
ax.set_xlabel("RL iteration")
ax.set_ylabel("change since iteration 100")
end_labels(ax, ends)
fig.subplots_adjust(left=0.11, right=0.80, top=0.97, bottom=0.14)
fig.savefig(OUT + ".png", dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(OUT + ".pdf")
json.dump({"figure": "fig_change_curves", "runs": scores.RUNS,
           "change": {ev: {str(x): round(v, 5) for x, v in pts.items()} for ev, pts in CHANGE.items()},
           "ci": band, "ci_source": "evals/trajectories/item_bootstrap_ci.json"},
          open(OUT + ".json", "w"), indent=1)
print(f"wrote {OUT}.png\nwrote {OUT}.pdf\nwrote {OUT}.json")
