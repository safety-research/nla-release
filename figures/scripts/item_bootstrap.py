# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Item-bootstrap intervals and steering scores behind the learning-curve figures."""
import argparse
import collections
import json
import operator
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get("NLA_EXP", os.path.join(HERE, "..", "work"))
E = f"{EXP}/evals"
DRAWS, SEED = 1000, 11
RUNS = [f"{f}_s{s}" for f in ("baseline", "multilayer", "multiscale", "attnpool") for s in (1, 2, 3)]
ANCHOR = {r: "sft_baseline_966" if r.startswith("baseline") else
          "sft_attnpool_952" if r.startswith("attnpool") else "sft_multilayer_952" for r in RUNS}
GRID = [100, 200, 300, 400, 450, 500]
STEER_GRID = [100, 200, 300, 400, 500]
HIT = ("mechanism", "worked")

ITEMBOOT_DEFINITION = (
    "Per lane, score_run(t) is the run's cell metric recomputed from per-item rows (natlang/blog/period: "
    "class-balanced mean of per-document credit; hint: AUROC of the per-item hint score against the influenced "
    "label; math: pass@5 over documents with all five grades; taboo: mean per-trial judge hit; steer: mean over "
    "concepts of the on-topic rate at alpha=1). pooled(t) is the unweighted mean "
    "of score_run(t) over the 12 runs (a run missing an iteration is skipped at that iteration); the plotted value "
    "is pooled(t) - pooled(100). Bootstrap: per lane, one resample of the lane's items with replacement per draw "
    "(numpy default_rng(seed)), shared across all runs and iterations so items stay paired; items a cell lacks are "
    "skipped for that cell in that draw; pooled(t) - pooled(100) is recomputed per draw; ci = [2.5, 97.5] "
    "percentiles over `draws` draws, native units. Iteration 100 is identically 0 by construction.")
SCORE_DEFINITION = (
    "Per lane, score_run(t) is the run's cell metric recomputed from per-item rows as for the change intervals "
    "(steer: mean over concepts of the per-(concept, carrier) on-topic rate at alpha 1); t = 0 is the run's "
    "warm-start checkpoint (sft_baseline_966 for the baseline runs, sft_multilayer_952 for multilayer and "
    "multiscale, sft_attnpool_952 for attention pooling). point(t) is the unweighted mean of score_run(t) over the "
    "12 runs. Bootstrap: one resample of the lane's items with replacement per draw (numpy default_rng(seed)), "
    "shared across all cells so items stay paired; ci = [2.5, 97.5] percentiles over `draws` draws, native units.")
WARMSTART_DEFINITION = (
    "Steering score per run: mean over 57 concepts of the on-topic rate at alpha = 1.0 "
    "(layer-12 injection, all 48 FineWeb-Edu carriers, 3 reads), at iteration 100 and at the run's "
    "warm-start checkpoint (anchor_cell).")

# The item order is part of the bootstrap, since resamples index the items in that order. The functions below also
# pool over runs in different summation orders (last-bit differences). Changing either changes the shipped files.


def load_table(lane):
    t = json.load(open(f"{E}/trajectories/peritem/{lane}.json"))
    ids, labs = t["item_ids"], t.get("item_labels")
    cells = {}
    for cell, vals in t["cells"].items():
        d = {}
        for k, v in enumerate(vals):
            if v is None:
                continue
            if lane == "taboo":
                d[ids[k]] = v
            elif lane == "steer":
                h1, n1, h0, n0 = v
                if n1:
                    d[ids[k]] = [h1 / n1, labs[k]]
            else:
                d[ids[k]] = [v, labs[k]]
        cells[cell] = d
    return ids, cells


def load_math():
    g = json.load(open(f"{E}/math/grades.json"))["cells"]
    return {c: {d: int(any(s in HIT for s in sigs)) for d, sigs in v.items()
                if len(sigs) == 5 and all(s is not None for s in sigs)} for c, v in g.items()}


def auroc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    srt = np.sort(allv)
    ranks = (np.searchsorted(srt, allv, "left") + 1 + np.searchsorted(srt, allv, "right")) / 2   # midranks
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metric(lane, vals):
    if lane in ("natlang", "blog", "period", "steer"):
        by = collections.defaultdict(list)
        for v, lab in vals:
            by[lab].append(v)
        return float(np.mean([np.mean(x) for x in by.values()]))
    if lane == "hint":
        return auroc([v for v, _ in vals], [lab for _, lab in vals])
    return float(np.mean(vals))


def ci95(xs):
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]


def score_lane(lane, ids, cells, grid):
    name = {(r, t): ANCHOR[r] if t == 0 else f"{r}_{t}" for r in RUNS for t in [0] + grid}
    used = set().union(*[set(cells[c]) for c in set(name.values())])
    ids = [i for i in ids if i in used]
    N = len(ids)
    arr = {c: [cells[c].get(i) for i in ids] for c in set(name.values())}

    def pooled(sample):
        take = operator.itemgetter(*sample.tolist())
        score = {c: metric(lane, [v for v in take(a) if v is not None]) for c, a in arr.items()}
        return {t: float(np.mean([score[name[r, t]] for r in RUNS])) for t in [0] + grid}
    point = pooled(np.arange(N))
    rng = np.random.default_rng(SEED)
    draws = {t: [] for t in [0] + grid}
    for _ in range(DRAWS):
        p = pooled(rng.integers(0, N, N))
        for t in p:
            draws[t].append(p[t])
    return {"point": {str(t): v for t, v in point.items()}, "ci": {str(t): ci95(draws[t]) for t in draws},
            "n_items": N}


def traj_table_lane(lane, ids, cells):
    use = [f"{r}_{t}" for r in RUNS for t in GRID if f"{r}_{t}" in cells]
    used = set().union(*[set(cells[c]) for c in use])
    ids = [i for i in ids if i in used]
    N = len(ids)
    arr = {c: [cells[c].get(i) for i in ids] for c in use}

    def pooled(sample):
        out = {}
        for t in GRID:
            acc, n = 0.0, 0
            for r in RUNS:
                c = f"{r}_{t}"
                if c in arr:
                    acc = acc + metric(lane, [arr[c][k] for k in sample if arr[c][k] is not None])
                    n += 1
            out[t] = acc / n
        return out
    return _traj_bootstrap(pooled, N, GRID)


def traj_steer(ids, cells):
    use = {(r, t): cells[f"{r}_{t}"] for r in RUNS for t in STEER_GRID}
    used = set().union(*[set(v) for v in use.values()])
    ids = [i for i in ids if i in used]
    N = len(ids)
    idx = {i: k for k, i in enumerate(ids)}
    conc_of = np.array([i.split("|")[0] for i in ids])
    arr = {}
    for key, d in use.items():
        a = np.full(N, np.nan)
        for i, (v, _) in d.items():
            a[idx[i]] = v
        arr[key] = a

    def score(a, sample):
        vals, cs = a[sample], conc_of[sample]
        m = ~np.isnan(vals)
        by = collections.defaultdict(list)
        for v, c in zip(vals[m], cs[m]):
            by[c].append(v)
        return float(np.mean([np.mean(x) for x in by.values()]))

    def pooled(sample):
        return {t: float(np.mean([score(arr[(r, t)], sample) for r in RUNS])) for t in STEER_GRID}
    return _traj_bootstrap(pooled, N, STEER_GRID)


def traj_math():
    g = json.load(open(f"{E}/math/grades.json"))["cells"]
    cells = {c: v for c, v in g.items() if re.match(r"^(baseline|multilayer|multiscale|attnpool)_s[123]_\d+$", c)}
    docs = sorted({d for v in cells.values() for d in v}, key=lambda s: int(s.split(":")[1]))
    idx = {d: i for i, d in enumerate(docs)}
    N = len(docs)
    grid = sorted({int(c.rsplit("_", 1)[1]) for c in cells})
    grid = [t for t in grid if all(f"{r}_{t}" in cells for r in RUNS)]
    hit = {}
    for c, v in cells.items():
        h, m = np.zeros(N, bool), np.zeros(N, bool)
        for d, sigs in v.items():
            if len(sigs) == 5 and all(s is not None for s in sigs):
                m[idx[d]] = True
                h[idx[d]] = any(s in HIT for s in sigs)
        hit[c] = (h, m)

    def pooled(sample):
        out = {}
        for t in grid:
            vals = []
            for r in RUNS:
                h, m = hit[f"{r}_{t}"]
                mm = m[sample]
                if mm.sum():
                    vals.append(h[sample][mm].mean())
            out[t] = float(np.mean(vals))
        return out
    ns = [sum(1 for sigs in v.values() if len(sigs) == 5) for v in cells.values()]
    return _traj_bootstrap(pooled, N, grid), [min(ns), max(ns)]


def _traj_bootstrap(pooled, N, grid):
    point = pooled(np.arange(N))
    rng = np.random.default_rng(SEED)
    ds = {t: [] for t in grid}
    for _ in range(DRAWS):
        p = pooled(rng.integers(0, N, N))
        for t in grid:
            ds[t].append(p[t] - p[grid[0]])
    return {"ci": {str(t): ci95(ds[t]) for t in grid},
            "point_delta": {str(t): point[t] - point[grid[0]] for t in grid}, "n_items": N}


def steer_rate(t, cell):
    conc = {}
    for k, v in enumerate(t["cells"][cell]):
        if v is not None:
            a = conc.setdefault(t["item_labels"][k], [0, 0, 0, 0])
            for j in range(4):
                a[j] += v[j]
    return sum(c[0] / c[1] for c in conc.values() if c[1]) / len(conc)


def build():
    tables = {lane: load_table(lane) for lane in ("natlang", "blog", "period", "hint", "taboo", "steer")}
    math_cells = load_math()
    math_ids = sorted({d for v in math_cells.values() for d in v})

    sc = {}
    for lane in ("natlang", "blog", "period", "hint", "math", "taboo", "steer"):
        ids, cells = (math_ids, math_cells) if lane == "math" else tables[lane]
        grid = STEER_GRID if lane == "steer" else [t for t in GRID if all(f"{r}_{t}" in cells for r in RUNS)]
        sc[lane] = score_lane(lane, ids, cells, grid)
        print(f"score {lane} done", flush=True)
    score = {"meta": {"draws": DRAWS, "seed": SEED, "definition": SCORE_DEFINITION}, "lanes": sc}

    lanes = {}
    for lane in ("natlang", "blog", "period", "hint"):
        lanes[lane] = traj_table_lane(lane, *tables[lane])
        print(f"trajectory {lane} done", flush=True)
    lanes["math"], math_range = traj_math()
    print("trajectory math done", flush=True)
    lanes["taboo"] = traj_table_lane("taboo", *tables["taboo"])
    print("trajectory taboo done", flush=True)
    lanes["steer"] = traj_steer(*tables["steer"])
    print("trajectory steer done", flush=True)
    itemboot = {"meta": {"draws": DRAWS, "seed": SEED, "definition": ITEMBOOT_DEFINITION, "runs": RUNS,
                         "grid": {"default": GRID, "steer": STEER_GRID},
                         "n_items": {k: lanes[k]["n_items"] for k in
                                     ("natlang", "blog", "period", "hint", "taboo", "math", "steer")},
                         "math_n_per_cell_range": math_range},
                "lanes": lanes}

    st = json.load(open(f"{E}/trajectories/peritem/steer.json"))
    warm = {"definition": WARMSTART_DEFINITION,
            "runs": {r: {"100": round(steer_rate(st, f"{r}_100"), 6), "anchor": round(steer_rate(st, ANCHOR[r]), 6),
                         "anchor_cell": ANCHOR[r]} for r in RUNS}}
    return {"trajectories/item_bootstrap_ci.json": itemboot, "trajectories/score_ci.json": score,
            "steering/warmstart_steer.json": warm}


def max_diff(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return float("inf")
        return max([max_diff(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max([max_diff(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b)
    return 0.0 if a == b else float("inf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="compare with the existing files instead of writing them")
    a = ap.parse_args()
    out = build()
    for rel, obj in out.items():
        p = f"{E}/{rel}"
        text = json.dumps(obj, indent=1)
        if not a.check:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(text)
            print("wrote", p)
            continue
        old_text = open(p).read()
        if old_text == text:
            print(f"{rel}: identical")
            continue
        old = json.loads(old_text)
        parts = old.get("lanes", old.get("runs"))
        new_parts = obj.get("lanes", obj.get("runs"))
        print(f"{rel}: differs")
        for k in parts:
            d = max_diff(new_parts.get(k), parts[k])
            print(f"  {k:14s} " + ("identical" if d == 0 and new_parts.get(k) == parts[k] else f"max |diff| = {d:.3g}"))
        for k in obj:
            if k not in ("lanes", "runs") and obj[k] != old.get(k):
                print(f"  {k}: differs")


if __name__ == "__main__":
    main()
