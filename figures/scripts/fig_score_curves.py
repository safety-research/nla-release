# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os

import matplotlib.pyplot as plt

import scores
from style import BAND_ALPHA, EVAL_COLORS, MUTED, end_labels

OUTDIR = os.environ.get("NLA_FIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "fig_score_curves")
POOL = scores.pooled()
CI = json.load(open(f"{scores.E}/trajectories/score_ci.json"))["lanes"]

fig, ax = plt.subplots(figsize=(6.3, 3.1))   # native = printed width (\linewidth = 6.3 in)
ends, band = [], {}
for ev, pts in POOL.items():
    xs = sorted(pts)
    # the interval file must belong to these scores. Its steering point differs by about 4e-5 because the
    # bootstrap averages per-item rates while the steering scores pool the reads of each concept
    assert max(abs(pts[x] - CI[ev]["point"][str(x)]) for x in xs) < 1e-3, ev
    ci = [CI[ev]["ci"][str(x)] for x in xs]
    band[ev] = {str(x): [round(v, 5) for v in c] for x, c in zip(xs, ci)}
    ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=EVAL_COLORS[ev], alpha=BAND_ALPHA, lw=0,
                    zorder=2)
    ax.plot(xs, [pts[x] for x in xs], color=EVAL_COLORS[ev], marker="o", zorder=3)
    ends.append((ev, pts[xs[-1]]))
ax.axvline(100, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
ax.set_ylim(0, 1)
ax.set_ylabel("score")
ax.set_xlim(-15, 515)
ax.set_xticks([0, 100, 200, 300, 400, 500])
ax.set_xticklabels(["warm\nstart", "100", "200", "300", "400", "500"])
ax.set_xlabel("RL iteration")
end_labels(ax, ends)
fig.subplots_adjust(left=0.09, right=0.80, top=0.97, bottom=0.18)
fig.savefig(OUT + ".png", dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(OUT + ".pdf")
json.dump({"figure": "fig_score_curves", "runs": scores.RUNS,
           "score": {ev: {str(x): round(v, 5) for x, v in pts.items()} for ev, pts in POOL.items()},
           "ci": band, "ci_source": "evals/trajectories/score_ci.json"},
          open(OUT + ".json", "w"), indent=1)
print(f"wrote {OUT}.png\nwrote {OUT}.pdf\nwrote {OUT}.json")
