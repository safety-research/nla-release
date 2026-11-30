# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import scores
from style import BAND_ALPHA, C_ATTNPOOL, C_BASELINE, C_MULTILAYER, C_MULTIPOS, C_MULTISCALE, EVAL_LABELS, LW

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("NLA_FIG_OUT", os.path.join(HERE, "..", "build"))
os.makedirs(OUT, exist_ok=True)

# recipes: (key, runs, (sft_family, sft_iter), color, label)
FAM_BASELINE = ("baseline", ["baseline_s1", "baseline_s2", "baseline_s3"],
                ("sft_baseline", "966"), C_BASELINE, "baseline")
FAM_ATTNPOOL = ("attnpool", ["attnpool_s1", "attnpool_s2", "attnpool_s3"],
                ("sft_attnpool", "952"), C_ATTNPOOL, "attention pooling")
FAM_MULTILAYER = ("multilayer", ["multilayer_s1", "multilayer_s2", "multilayer_s3"],
                  ("sft_multilayer", "952"), C_MULTILAYER, "multilayer")
# multiscale starts from the same warm start as multilayer (sft_multilayer@952)
FAM_MULTISCALE = ("multiscale", ["multiscale_s1", "multiscale_s2", "multiscale_s3"],
                  ("sft_multilayer", "952"), C_MULTISCALE, "multiscale")
FAM_MULTIPOS = ("multipos12", ["multipos12_s1", "multipos12_s2"],
                ("sft_multipos12", "966"), C_MULTIPOS, "multi-position")

_BAND_NOTE = (
    "Band = min-max across the 3 seeds; line = mean of the seeds available at each iteration (no interpolation); "
    "iterations 100-500, the same y-span in every panel. ")
_METRIC_NOTE = (
    "Taboo = LLM-judge secret-word recovery; natlang/blog/period = latent-knowledge reader score; "
    "Hint Influence = hint-judge AUROC (NLA side); "
    "MATH pass@5 = any of 5 verbalizations judged mechanism/worked (documents with all 5 grades)."
)
VARIANTS = {
    "multilayer_vs_baseline": {
        "out": "fig_traj_multilayer_vs_baseline",
        "fams": [FAM_MULTILAYER, FAM_BASELINE],
        "caption": (
            _BAND_NOTE + "The baseline band has two seeds at 150/250/350 on natlang, blog and hint and at 350 on "
            "taboo, period and math, which have no baseline cells at 150/250 (__gaps__). " + _METRIC_NOTE),
    },
    "multiscale_vs_multilayer": {
        "out": "fig_traj_multiscale_vs_multilayer",
        "fams": [FAM_MULTISCALE, FAM_MULTILAYER],
        "caption": (
            _BAND_NOTE + "Multiscale is scored at w=1 throughout (its pooled-width behaviour is the width-ladder "
            "figure). " + _METRIC_NOTE),
    },
    "attnpool_vs_multilayer": {
        "out": "fig_traj_attnpool_vs_multilayer",
        "fams": [FAM_ATTNPOOL, FAM_MULTILAYER],
        "caption": (
            _BAND_NOTE + "Both recipes have full 50-500 checkpoint grids on every lane. " + _METRIC_NOTE),
    },
    "multipos12_vs_baseline": {
        "out": "fig_traj_multipos12_vs_baseline",
        "fams": [FAM_MULTIPOS, FAM_BASELINE],
        "taboo_suffix": "_continue",
        "caption": (
            "Band = min-max across seeds (2 multi-position, 3 baseline); line = mean of the seeds available at each "
            "iteration. Taboo verbalizations of both recipes are decoded to the closing tag. " + _METRIC_NOTE),
    },
}
USAGE = "usage: fig_trajectories.py {" + ",".join(VARIANTS) + "}"
if len(sys.argv) != 2 or sys.argv[1] not in VARIANTS:
    sys.exit(USAGE)
MODE = sys.argv[1]
VAR = VARIANTS[MODE]
FAMS = VAR["fams"]
OUTP = os.path.join(OUT, VAR["out"])
TABOO_SUFFIX = VAR.get("taboo_suffix", "")
X_MIN = 100

YLABEL = {"taboo": "recovery rate", "natlang": "accuracy", "blog": "accuracy",
          "period": "accuracy", "hint": "AUROC", "math": "pass@5"}
PANEL_ORDER = ["taboo", "natlang", "blog", "period", "hint", "math"]


def assemble(lane):
    suffix = TABOO_SUFFIX if lane == "taboo" else ""
    out = {}
    for fam, runs, (sf, si), *_ in FAMS:
        per = {r: {it: v for it, v in scores.series(lane, r + suffix).items() if it % 50 == 0} for r in runs}
        grid = sorted({it for d in per.values() for it in d})
        mean, lo, hi, nn = [], [], [], []
        for x in grid:
            vals = [d[x] for d in per.values() if x in d]
            mean.append(float(np.mean(vals)))
            lo.append(min(vals))
            hi.append(max(vals))
            nn.append(len(vals))
        out[fam] = {"runs": per, "sft": scores.series(lane, sf + suffix).get(int(si)), "grid": grid,
                    "mean": mean, "lo": lo, "hi": hi, "nseeds": nn}
    return out


DATA = {lane: assemble(lane) for lane in PANEL_ORDER}


NROWS, NCOLS = 2, 3
FIG_W, FIG_H = 6.3, 3.5   # native size = printed size (\linewidth = 6.3 in)
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(FIG_W, FIG_H), sharex=True)
axes = axes.ravel()
gaps = {}
_EXT = {}
for _pi, (ax, lane) in enumerate(zip(axes, PANEL_ORDER)):
    lane_gaps = []
    for fam, runs, _, color, label in FAMS:
        d = DATA[lane][fam]
        _keep = [i for i, x in enumerate(d["grid"]) if x >= X_MIN]
        d = {k: ([v[i] for i in _keep] if isinstance(v, list) else v) for k, v in d.items()}
        ax.fill_between(d["grid"], d["lo"], d["hi"], color=color, alpha=BAND_ALPHA, lw=0, zorder=1)
        _EXT.setdefault(lane, [min(d["lo"]), max(d["hi"])])
        _EXT[lane][0] = min(_EXT[lane][0], min(d["lo"]))
        _EXT[lane][1] = max(_EXT[lane][1], max(d["hi"]))
        ax.plot(d["grid"], d["mean"], color=color, lw=LW, zorder=3)
        thin = [(x, n) for x, n in zip(d["grid"], d["nseeds"]) if n < 3]
        if thin:
            lane_gaps.append(f"{label}: <3 seeds at " +
                             ",".join(f"{x}({n})" for x, n in thin))
    ax.set_xticks([100, 200, 300, 400, 500])
    ax.set_xlim(X_MIN - 16, 516)
    ax.yaxis.set_major_locator(plt.matplotlib.ticker.MultipleLocator(0.05))
    ax.set_title(EVAL_LABELS[lane])
    if _pi // NCOLS == NROWS - 1:
        ax.set_xlabel("RL iteration")
    ax.set_ylabel(YLABEL[lane])
    gaps[lane] = lane_gaps

_span = 0.225
assert max(hi - lo for lo, hi in _EXT.values()) <= _span, "a panel is wider than the shared y-span"
for ax, lane in zip(axes, PANEL_ORDER):
    lo, hi = _EXT[lane]
    mid = (lo + hi) / 2
    ax.set_ylim(mid - _span / 2, mid + _span / 2)

handles = [Line2D([], [], color=c, lw=LW, label=lb) for _, _, _, c, lb in FAMS]
# legend order only. The order of FAMS fixes the key order of the receipt.
ORDER = ("baseline", "multilayer", "multiscale", "attention pooling", "multi-position")
handles.sort(key=lambda h: ORDER.index(h.get_label()))
_LEG_IN = 0.18
fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), borderaxespad=0.2)
CAPTION = VAR["caption"]
fig.tight_layout(rect=(0, _LEG_IN / FIG_H, 1, 1), h_pad=1.0, w_pad=0.8)

png, js = OUTP + ".png", OUTP + ".json"
fig.savefig(png, dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(OUTP + ".pdf")

receipts = {
    "__variant__": MODE,
    "__families__": {fam: {"runs": runs, "sft": f"{sf}_{si}", "color": c, "label": lb}
                     for fam, runs, (sf, si), c, lb in FAMS},
    "__sources__": {
        "taboo": f"evals/taboo/recovery_traj.json taboo_recovery[run{TABOO_SUFFIX}][iter]",
        "natlang": "evals/latent/cell_scores.json natlang[cell].score",
        "blog": "evals/latent/cell_scores.json blog[cell].score",
        "period": "evals/latent/cell_scores.json period[cell].score",
        "hint": "evals/hint/summary.json [cell].nla",
        "math": "evals/math/grades.json; pass@5 = any of 5 signals in {mechanism, worked}, documents with all 5 grades",
    },
    "__grid_rule__": "union of seed checkpoint iters, multiples of 50 only; mean/band over seeds present at that exact iter",
    "__caption__": CAPTION,
    "__gaps__": gaps,
}
for lane in PANEL_ORDER:
    receipts[lane] = {}
    for fam, runs, (sf, si), _, label in FAMS:
        d = DATA[lane][fam]
        receipts[lane][fam] = {
            "label": label,
            "runs": {r: {str(i): round(v, 4) for i, v in sorted(d["runs"][r].items())} for r in runs},
            "sft": (f"{sf}_{si}", round(d["sft"], 4)) if d["sft"] is not None else None,
            "grid": d["grid"],
            "mean": [round(v, 4) for v in d["mean"]],
            "lo": [round(v, 4) for v in d["lo"]],
            "hi": [round(v, 4) for v in d["hi"]],
            "nseeds": d["nseeds"],
        }
    if lane == "math":
        receipts[lane]["__docs__"] = {c: {"n": v["n"], "incomplete": v["docs_incomplete"]}
                                      for c, v in sorted(scores.MATH.items())}
json.dump(receipts, open(js, "w"), indent=1, default=float)

print(f"\nwrote {png}\nwrote {OUTP}.pdf\nwrote {js}\n")
print("caption:\n" + CAPTION + "\n")
for lane in PANEL_ORDER:
    parts = []
    for fam, runs, _, _, label in FAMS:
        d = DATA[lane][fam]
        parts.append(f"{fam} {d['grid'][0]}-{d['grid'][-1]} ({len(d['grid'])} pts)")
    print(f"{lane:12s} " + " | ".join(parts))
    if gaps[lane]:
        for g in gaps[lane]:
            print(f"{'':12s}   gap: {g}")
