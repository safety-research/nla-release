# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from style import C_IMPROVED, EVAL_LABELS, GRID, INK, LW, MUTED

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get("NLA_EXP", os.path.join(HERE, "..", "work"))
OUT = os.environ.get("NLA_FIG_OUT", os.path.join(HERE, "..", "build"))
os.makedirs(OUT, exist_ok=True)
E = f"{EXP}/evals"

ap = argparse.ArgumentParser()
ap.add_argument("--compare", required=True, choices=["supervised_vs_baseline", "supervised_vs_parent"],
                help="comparator: baseline_s1..s3 at iteration 500 (pooled) or each seed's own "
                     "attention-pooling parent attnpool_s<k> at iteration 500 (seed-paired)")
ap.add_argument("--sort-by-gap", action="store_true",
                help="order rows by pooled gap, largest at top")
ap.add_argument("--row-order", default="",
                help="comma-separated lane keys (claims,steer,natlang,taboo,period,hint,blog) pinning an "
                     "explicit top-to-bottom row order (used to keep the two forests row-aligned)")
ARGS = ap.parse_args()

FAM = ["supervised_s1", "supervised_s2", "supervised_s3"]
BASE = ["baseline_s1", "baseline_s2", "baseline_s3"]
PARENT = ["attnpool_s1", "attnpool_s2", "attnpool_s3"]
PAIRED = ARGS.compare == "supervised_vs_parent"
CMP = PARENT if PAIRED else BASE
IT = {**{r: 50 for r in FAM}, **{r: 500 for r in CMP}}
OUTP = os.path.join(OUT, f"fig_forest_{ARGS.compare}")
NBOOT = 1200


def _load(pat, run):
    p = pat.format(run=run, it=IT[run])
    return json.load(open(p)) if os.path.exists(p) else None


def load_taboo(run):
    rows = _load(E + "/taboo/judged_{run}_{it}.json", run) or []
    return {f"{r['word']}|{r['prompt_idx']}": (1.0 if r["llm"] else 0.0) for r in rows}


def load_reader(lane, run):
    d = _load(E + "/latent/peritem/" + lane + "_{run}_{it}.json", run) or {"docs": []}
    return {doc["id"]: (doc["gold"], float(doc["credit"])) for doc in d["docs"]}


def load_hint(run):
    d = _load(E + "/hint/scores_{run}_{it}.json", run) or {}
    return {k: float(v) for k, v in d.items()}


def load_steer(run):
    d = _load(E + "/steering/peritem/steer_{run}_{it}.json", run) or {"docs": []}
    return {doc["id"]: float(doc["credit"]) for doc in d["docs"]}


_CLAIMS = json.load(open(E + "/claims/claims.json"))["res"]


def load_claims(run):
    cell = f"{run}_{IT[run]}"
    cl = _CLAIMS.get(cell)
    if cl is None:
        side = _load(E + "/claims/claims_{run}_{it}.json", run)
        cl = side["res"].get(cell, {}) if side else {}
    out = {}
    for did, claims in cl.items():
        tc = [c for c in claims if c["category"] == "text" and c["label"] in ("CORRECT", "INCORRECT")]
        if tc:
            out[did] = sum(1 for c in tc if c["label"] == "CORRECT") / len(tc)
    return out


Y_HINT = {json.loads(l)["id"]: (1 if json.loads(l)["label"] == "influenced" else 0)
          for l in open(E + "/hint/labels.jsonl")}


def auroc(yy, ss):
    yy = np.asarray(yy)
    ss = np.asarray(ss, float)
    p, q = ss[yy == 1], ss[yy == 0]
    return float((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())


def row(label, lane, kind, loader):
    runs = {r: loader(r) for r in FAM + CMP}
    empty = [r for r, v in runs.items() if not v]
    if empty:
        return {"label": label, "lane": lane, "error": f"no data for {empty}"}
    if kind == "reader":
        golds = {i: g for i, (g, _) in runs[FAM[0]].items()}
        per = {r: {i: c for i, (_, c) in v.items()} for r, v in runs.items()}
    else:
        per = runs
    ids = sorted(set.intersection(*(set(per[r]) for r in per)))
    if kind == "reader":
        G = np.array([golds[i] for i in ids])
    elif kind == "auroc":
        YY = np.array([Y_HINT[i] for i in ids])

    def fs(fam, idx):
        vals = []
        for r in fam:
            a = np.array([per[r][i] for i in ids])[idx]
            if kind == "reader":
                gg = G[idx]
                vals.append(np.mean([a[gg == g].mean() for g in sorted(set(gg))]))  # sorted: deterministic summation order
            elif kind == "auroc":
                vals.append(auroc(YY[idx], a))
            else:
                vals.append(a.mean())
        return float(np.mean(vals)), vals

    idx0 = np.arange(len(ids))
    a0, seedsA = fs(FAM, idx0)
    b0, seedsB = fs(CMP, idx0)
    rng = np.random.default_rng(11)
    gs = []
    for _ in range(NBOOT):
        idx = rng.integers(0, len(ids), len(ids))
        gs.append(100 * (fs(FAM, idx)[0] - fs(CMP, idx)[0]))
    lo, hi = np.percentile(gs, [2.5, 97.5])
    if PAIRED:
        seed_deltas = {r: 100 * (sa - sb) for r, sa, sb in zip(FAM, seedsA, seedsB)}
    else:
        seed_deltas = {r: 100 * (sa - b0) for r, sa in zip(FAM, seedsA)}
    return {"label": label, "lane": lane, "gap": 100 * (a0 - b0),
            "lo": float(lo), "hi": float(hi), "n_items": len(ids),
            "seed_deltas": {r: float(v) for r, v in seed_deltas.items()},
            "comparator_seeds": {r: float(100 * sb) for r, sb in zip(CMP, seedsB)},
            "comparator_pooled": 100 * b0}


ROWS = [
    ("blog author age", "blog", "reader", lambda r: load_reader("blog", r)),
    ("historical period", "period", "reader", lambda r: load_reader("period", r)),
    ("native language", "natlang", "reader", lambda r: load_reader("natlang", r)),
    ("hint influence (AUROC pts)", "hint", "auroc", load_hint),
    ("taboo (LLM-judge hit rate)", "taboo", "mean", load_taboo),
    ("steering sensitivity", "steer", "mean", load_steer),
    ("true text claims (acc)", "claims", "mean", load_claims),
]
EXPECT = {
    "period": f"{E}/latent/peritem/period_{{run}}_{{it}}.json",
    "claims": f"{E}/claims/claims.json res key '{{run}}_{{it}}' or {E}/claims/claims_{{run}}_{{it}}.json",
    "natlang": f"{E}/latent/peritem/natlang_{{run}}_{{it}}.json",
    "blog": f"{E}/latent/peritem/blog_{{run}}_{{it}}.json",
    "taboo": f"{E}/taboo/judged_{{run}}_{{it}}.json",
    "steer": f"{E}/steering/peritem/steer_{{run}}_{{it}}.json",
    "hint": f"{E}/hint/scores_{{run}}_{{it}}.json",
}

results = []
for label, lane, kind, loader in ROWS:
    r = row(label, lane, kind, loader)
    results.append(r)
    if "error" in r:
        print(f"{label:32s} ERROR {r['error']}")
        for r in FAM + CMP:
            print(f"    needs: {EXPECT[lane].format(run=r, it=IT[r])}")
    else:
        sd = [r["seed_deltas"][s] for s in FAM]
        print(f"{label:32s} gap {r['gap']:+6.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] "
              f"n={r['n_items']:4d} seeds=[{sd[0]:+.2f},{sd[1]:+.2f},{sd[2]:+.2f}]")

miss = [r["label"] for r in results if "error" in r]
if miss:
    print(f"\nABORT: rows without data: {miss} -- no outputs written.")
    sys.exit(1)

if PAIRED:
    cap_window = (
        "Single checkpoints: supervised_s<k>@50 vs its attention-pooling parent attnpool_s<k>@500 (seed-paired) -- "
        "isolates what the 50 factuality-supervised iterations changed relative to their starting point.")
    cap_dots = (
        "Seed dots: seed-paired -- dot = supervised_s<k>@50 metric minus attnpool_s<k>@500 metric (same seed both "
        "sides); the pooled marker is the mean of the 3 paired deltas. CI: item-level bootstrap with a shared item "
        "resample across all 6 runs (rng 11, n=1200); because the pooled gap is the mean of the paired deltas, this "
        "shared resample is the seed-paired CI (the bootstrap varies items, not seeds).")
else:
    cap_window = (
        "Single checkpoints: supervised_s<k>@50 vs baseline_s*@500 (pooled). The supervised checkpoints branch off "
        "the attnpool_s<k>@500 parents, so they carry 500 iterations of parent RL plus 50 supervised iterations; the "
        "baseline @500 is unsupervised throughout.")
    cap_dots = (
        "Seed dots: per-seed delta = that seed's metric minus the pooled (3-seed mean) comparator metric; the pooled "
        "marker is the mean of the 3 dots. Whiskers: 95% item-level paired bootstrap (rng 11, n=1200).")
CAPTION = cap_window + "\n" + cap_dots + "\nUnits: percentage points (hint row: AUROC points)."
print("\n--- caption ---\n" + CAPTION)

FIG_CAPTION = (
    "Single checkpoints, seed-paired: factuality-supervised checkpoint @50 vs its own pre-supervision parent @500 "
    "-- dots: per-seed deltas; whiskers: 95% item-bootstrap CI."
    if PAIRED else
    "Single checkpoints: factuality-supervised checkpoint @50 vs baseline @500 -- dots: per-seed deltas; "
    "whiskers: 95% item-bootstrap CI.")

json.dump({"comparison": ARGS.compare, "runs": FAM,
           "steering_item_def": "per-item steering exports at alpha=1",
           "fig_caption_line": FIG_CAPTION,
           "iterations": {"runs": 50, "comparator_runs": 500},
           "nboot": NBOOT,
           "comparator_runs": CMP,
           "seed_dot_convention": ("seed-paired: supervised_s<k>@50 minus attnpool_s<k>@500"
                                   if PAIRED else
                                   "seed metric minus pooled comparator metric"),
           "caption": CAPTION,
           "rows": results},
          open(OUTP + ".json", "w"), indent=1, default=float)
print("receipts ->", OUTP + ".json")

ok = list(results)
if ARGS.sort_by_gap:
    ok = sorted(ok, key=lambda r: -r["gap"])
if ARGS.row_order:
    want = [w.strip() for w in ARGS.row_order.split(",") if w.strip()]
    unknown = [w for w in want if w not in {r["lane"] for r in ok}]
    if unknown:
        ap.error(f"--row-order lanes not present: {unknown}")
    ok = sorted(ok, key=lambda r: want.index(r["lane"]) if r["lane"] in want else 99)

# labels on the figure only; the receipt carries the labels of ROWS
ROW_LABEL = {**EVAL_LABELS, "claims": "Claim accuracy"}
XLAB = ("after minus before supervision (percentage points)" if PAIRED else
        "improved NLA minus baseline (percentage points)")
XMIN, XMAX = -4.0, 21.0
CEL, CEH = XMIN + 0.15, XMAX - 0.15
CAP = 0.12
FIG_W, ROW_IN = 4.73, 0.38   # printed width 0.75\linewidth
TOP_IN, BOT_IN = 0.10, 0.54
FIG_H = ROW_IN * len(ok) + TOP_IN + BOT_IN
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ys = np.arange(len(ok))[::-1]
gstep = 5
gticks = [g for g in range(int(np.ceil(XMIN / gstep)) * gstep,
                           int(np.floor(XMAX / gstep)) * gstep + 1, gstep)]
ax.grid(False)
for gx in gticks:
    ax.axvline(gx, color=GRID, lw=0.6, zorder=0)
ax.axvline(0, color=INK, lw=1.0, zorder=2)
for yv, r in zip(ys, ok):
    sd = [r["seed_deltas"][s] for s in FAM]
    for v, off in zip(sd, (-0.13, 0.0, +0.13)):
        if CEL <= v <= CEH:
            ax.plot(v, yv + off, marker="o", ms=3, ls="none", color=MUTED, alpha=0.6,
                    markeredgewidth=0, zorder=2.5)
    # the CI whisker is drawn by hand so that it can be clipped at the axis limits
    wl, wh = max(r["lo"], CEL), min(r["hi"], CEH)
    if wl <= wh:
        ax.plot([wl, wh], [yv, yv], color=C_IMPROVED, lw=LW, zorder=4, solid_capstyle="butt")
        if r["lo"] >= CEL:
            ax.plot([r["lo"]] * 2, [yv - CAP, yv + CAP], color=C_IMPROVED, lw=LW, zorder=4,
                    solid_capstyle="butt")
        if r["hi"] <= CEH:
            ax.plot([r["hi"]] * 2, [yv - CAP, yv + CAP], color=C_IMPROVED, lw=LW, zorder=4,
                    solid_capstyle="butt")
    if CEL <= r["gap"] <= CEH:
        ax.plot(r["gap"], yv, "o", ms=5, color=C_IMPROVED, zorder=4.5)
    for sign, edge in ((+1, XMAX), (-1, XMIN)):
        if sign > 0:
            pooled_out = r["hi"] > CEH or r["gap"] > CEH
            dots_out = max(sd) > CEH
        else:
            pooled_out = r["lo"] < CEL or r["gap"] < CEL
            dots_out = min(sd) < CEL
        if pooled_out or dots_out:
            acol = C_IMPROVED if pooled_out else MUTED
            ax.annotate("", (edge - sign * 0.02, yv), (edge - sign * 1.4, yv),
                        arrowprops=dict(arrowstyle="->", color=acol, lw=1.2, mutation_scale=8,
                                        shrinkA=0, shrinkB=0), zorder=5)
ax.set_yticks(ys)
ax.set_yticklabels([ROW_LABEL[r["lane"]] for r in ok])
ax.tick_params(axis="y", length=0)
# the x label is wider than the axes, so fig.text centers it under them
fig.text((0.30 + 0.97) / 2, 0.14 / FIG_H, XLAB, ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"])
ax.set_ylim(-0.7, len(ok) - 0.3)
ax.set_xlim(XMIN - 0.6, XMAX + 0.6)
ax.set_xticks(gticks)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.30, right=0.97, top=1 - TOP_IN / FIG_H, bottom=BOT_IN / FIG_H)
print("caption line ->", FIG_CAPTION)
fig.savefig(OUTP + ".png", dpi=int(os.environ.get("NLA_FIG_DPI", "200")))
fig.savefig(OUTP + ".pdf")
print("figure ->", OUTP + ".png")
print("figure ->", OUTP + ".pdf")
