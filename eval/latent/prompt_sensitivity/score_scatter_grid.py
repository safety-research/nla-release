# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reader as R                                                   # noqa: E402
from prompt_variants import EXTRA_VARIANTS, build_variant_prompt      # noqa: E402

POOLS = ["blog", "natlang", "period"]
N_EXPECTED = {"blog": 901, "natlang": 849, "period": 996}
ALL_VARIANTS = R.VARIANTS + EXTRA_VARIANTS
assert len(ALL_VARIANTS) == 32
CELL = "baseline_s1_500"
SAMPLES = 8
SWEEP_SUFFIX = f"_x{SAMPLES}"
GROUP = int(os.environ.get("GRID_GROUP", "4"))
NBOOT = 2000
# scored over parsed items only: the unparsed completions are step-by-step answers cut at 64 tokens
PARSED_SUBSET_CELLS = {"blog": {"text|V33|direct"}}


def scatter_path(pool):
    return R.RES / f"scatter_grid_{pool}.json"


def keys():
    return [k for v in ALL_VARIANTS for k in (f"text|{v}|direct", f"nla|{v}|direct|{CELL}")]


def setup(pool):
    meta = R.bench_meta(pool)
    rows = R.load_corpus(pool)
    ids = R.build_population(pool, rows)
    assert len(ids) == N_EXPECTED[pool], f"{pool}: population drifted ({len(ids)})"
    bench_dir = pool + SWEEP_SUFFIX
    vb, ne, nt = R.verb_blocks(bench_dir, CELL)
    assert nt and ne / nt <= 0.2, f"{pool}/{CELL} sweep file has {ne}/{nt} err rows"
    last = R.last_positions(bench_dir, CELL)
    missing = [i for i in ids if i not in vb]
    assert not missing, f"{pool}/{CELL} missing verbalizations for {len(missing)} ids"
    texts = R.reader_texts(pool, {i: last[i] for i in ids})
    items = [dict(id=i, text=texts[i], label=rows[i]["label"]) for i in ids]
    return meta, items, vb


def build_prompts(side, variant, meta, items, vb):
    build = build_variant_prompt if variant in EXTRA_VARIANTS else R.build_prompt
    return [build(side, variant, meta, it["text"] if side == "text" else vb[it["id"]])
            for it in items]


def one_call(prompt, params, classes, canonical=False):
    assert not params["enable_thinking"]
    payload = {"model": R.READER_MODEL,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": params["max_tokens"], "temperature": params["temperature"],
               "top_p": params["top_p"],
               "chat_template_kwargs": {"enable_thinking": params["enable_thinking"]}}
    j = R.post(payload)
    if j is None:
        return None, "err", 0
    try:
        content = j["choices"][0]["message"]["content"] or ""
        ntok = j.get("usage", {}).get("completion_tokens", 0)
    except Exception:
        return None, "err", 0
    if "</think>" in content:                     # thinking is disabled, so this is defensive
        pred = R.parse_pred(content.split("</think>", 1)[1], classes, canonical=canonical)
        if pred is not None:
            return pred, "ok", ntok
        reasoning = content.split("</think>", 1)[0]
    else:
        pred = R.parse_pred(content, classes, canonical=canonical)
        if pred is not None:
            return pred, "ok", ntok
        if params["max_tokens"] < 768:
            return None, "parsefail", ntok
        reasoning = content
    fc = R.force_close(prompt, reasoning or "",
                       "Answer with exactly one of these and nothing else: "
                       + ", ".join(classes) + ".")
    pred = R.parse_pred(fc, classes, canonical=False)
    return pred, ("ok_forced" if pred is not None else "parsefail"), ntok


def cell_record(out, stat, toks, meta, items, params, conc):
    n = len(out)
    n_err = sum(s == "err" for s in stat)
    n_pf = sum(s == "parsefail" for s in stat)
    n_fc = sum(s == "ok_forced" for s in stat)
    trunc_hits = sum(1 for k in range(n)
                     if stat[k] != "err" and toks[k] == params["max_tokens"])
    if n and n_err / n > 0.2:
        return None, dict(err_frac=round(n_err / n, 4), n=n)
    cfg = dict(meta)
    cfg["_use"] = items
    acc, lo, hi, metric, chance = R.score(cfg, out)
    return dict(n=n, acc=[round(acc, 4), round(lo, 4), round(hi, 4)], metric=metric,
                chance=chance, parse_fail=round(n_pf / n, 4), err_frac=round(n_err / n, 4),
                forced_frac=round(n_fc / n, 4), trunc_hits=trunc_hits,
                max_tokens=params["max_tokens"],
                mean_completion_tokens=round(sum(toks) / n, 1), conc=conc,
                preds={str(it["id"]): out[k] for k, it in enumerate(items)}), None


def run_cells(specs, meta, items):
    conc = R.CONC
    bufs = [([None] * len(pr), [None] * len(pr), [0] * len(pr)) for pr, _, _ in specs]
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {}
        for si, (prompts, params, canonical) in enumerate(specs):
            for i, p in enumerate(prompts):
                futs[ex.submit(one_call, p, params, meta["classes"], canonical)] = (si, i)
        for f in cf.as_completed(futs):
            si, i = futs[f]
            bufs[si][0][i], bufs[si][1][i], bufs[si][2][i] = f.result()
    return [cell_record(*bufs[si], meta, items, specs[si][1], conc) for si in range(len(specs))]


def score_pool(pool):
    out = scatter_path(pool)
    store = json.load(open(out)) if out.exists() else {"cells": {}}
    meta, items, vb = setup(pool)
    todo = [k for k in keys() if k not in store["cells"]]
    if todo:
        assert R.wait_healthy(60), "reader server not reachable (set VLLM_URL)"
    for g0 in range(0, len(todo), GROUP):
        group = todo[g0:g0 + GROUP]
        specs = []
        for key in group:
            side, variant = key.split("|")[:2]
            specs.append((build_prompts(side, variant, meta, items, vb),
                          R.gen_params(variant), variant == "V1"))
        assert R.wait_healthy(), "server down"
        t0 = time.time()
        for key, (rec, err) in zip(group, run_cells(specs, meta, items)):
            assert rec is not None, f"{pool}/{key} errored: {err}"
            rec["secs"] = round((time.time() - t0) / len(group), 1)
            rec["group_n"] = len(group)
            store["cells"][key] = rec
            print(f"[{pool}/{key}] acc={rec['acc'][0]:.4f} pf={rec['parse_fail']:.3f}", flush=True)
        R.atomic_dump(store, out)
    store["meta"] = dict(
        bench=pool, classes=meta["classes"], n_pool=len(items), variants=ALL_VARIANTS,
        cells=[CELL],
        text_side="document up to the end of its last captured token, at least 1500 characters",
        nla_side=f"{SAMPLES} samples per captured position, position then sample order, no cap",
        sampling=dict(temperature=1.0, top_p=1.0, thinking=False,
                      max_tokens={"default": 32, "V5": 1024, "V7": 1024, "V33": 64}),
        n_cells_expected=len(keys()), n_scored=len(store["cells"]))
    store = dict(meta=store["meta"], cells=store["cells"])
    R.atomic_dump(store, out)
    print(f"[{pool}] {len(store['cells'])}/{len(keys())} cells -> {out}", flush=True)


def balacc_parsed(preds, labels, classes):
    num, den = defaultdict(int), defaultdict(int)
    for i, p in preds.items():
        lab = labels.get(i)
        if lab is None or p is None:
            continue
        den[lab] += 1
        num[lab] += (p == lab)
    per = [num[c] / den[c] for c in classes if den[c]]
    return sum(per) / len(per) if per else float("nan")


def balacc_cells(correct, valid, labs, idx, n_cls):
    """correct and valid are [ncells, n] bool arrays."""
    lb, cb, vb = labs[idx], correct[:, idx], valid[:, idx]
    rows = []
    for c in range(n_cls):
        m = lb == c
        if not m.any():
            continue
        den = vb[:, m].sum(axis=1)
        num = (cb[:, m] & vb[:, m]).sum(axis=1)
        rows.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    return np.nanmean(np.vstack(rows), axis=0)


def variant_means(cells, classes, labels, parsed_subset=()):
    sides = {"text": [f"text|{v}|direct" for v in ALL_VARIANTS],
             "nla": [f"nla|{v}|direct|{CELL}" for v in ALL_VARIANTS]}
    missing = [k for ks in sides.values() for k in ks if k not in cells]
    assert not missing, f"cells missing: {missing[:5]}"
    common = set(labels)
    for ks in sides.values():
        for k in ks:
            common &= set(cells[k]["preds"])
    common = sorted(common)
    cls_idx = {c: j for j, c in enumerate(classes)}
    labs = np.array([cls_idx[labels[i]] for i in common])
    mats, valid = {}, {}
    for side, ks in sides.items():
        mats[side] = np.array([[cells[k]["preds"].get(i) == labels[i] for i in common]
                               for k in ks], dtype=bool)
        valid[side] = np.array([[k not in parsed_subset or cells[k]["preds"].get(i) is not None
                                 for i in common] for k in ks], dtype=bool)
    rng = np.random.RandomState(0)
    boots = {side: np.empty(NBOOT) for side in sides}
    for b in range(NBOOT):
        idx = rng.choice(len(common), len(common), replace=True)
        for side in sides:
            boots[side][b] = balacc_cells(mats[side], valid[side], labs, idx, len(classes)).mean()
    out = {}
    for side, ks in sides.items():
        accs = [round(balacc_parsed(cells[k]["preds"], labels, classes), 4)
                if k in parsed_subset else cells[k]["acc"][0] for k in ks]
        out[side] = dict(mean=round(float(np.mean(accs)), 4),
                         mean_ci=[round(float(np.nanpercentile(boots[side], 2.5)), 4),
                                  round(float(np.nanpercentile(boots[side], 97.5)), 4)])
    return out


def summarize():
    out = {"cell": CELL, "source": "mean and item-bootstrap interval over the 32 prompt variants of "
                                   "scatter_grid_<pool>.json (score_scatter_grid.py --summarize)"}
    for pool in POOLS:
        cells = json.load(open(scatter_path(pool)))["cells"]
        labels = {str(i): r["label"] for i, r in R.load_corpus(pool).items()}
        out[pool] = variant_means(cells, R.bench_meta(pool)["classes"], labels,
                                  PARSED_SUBSET_CELLS.get(pool, set()))
    R.atomic_dump(out, R.RES / "scatter_variant_means.json")
    print({p: {s: out[p][s]["mean"] for s in ("text", "nla")} for p in POOLS}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=POOLS)
    ap.add_argument("--summarize", action="store_true", help="write scatter_variant_means.json")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    elif a.pool:
        score_pool(a.pool)
    else:
        ap.error("one of --pool or --summarize is required")
