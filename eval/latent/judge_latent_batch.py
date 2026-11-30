# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import collections
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "common"))
import anthropic  # noqa: E402
import latent_judge as PE  # noqa: E402
from shard_io import iter_jsonl  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
USAGE = "usage: PHASE=submit|status|collect|retry python judge_latent_batch.py"
PHASE = os.environ.get("PHASE") or sys.exit(USAGE)
if PHASE not in {"submit", "status", "collect", "retry"}:
    sys.exit(USAGE)
LANES = ["blog", "natlang", "period"]
LETTER = {"blog": "b", "natlang": "n", "period": "p"}
LANE_OF = {v: k for k, v in LETTER.items()}
# keeps a batch well under the 256 MB request-size limit
MAXREQ = 12000
IDS = D + "latent/judge_batches.json"
OUT = D + "latent/judge_rows.jsonl"

client = anthropic.Anthropic()


def sweep_dirs(bench):
    fixed = [bench, f"{bench}_multilayer"]
    extra = sorted(os.path.basename(p) for p in glob.glob(D + f"results/sweep/{bench}_*")
                   if os.path.isdir(p) and os.path.basename(p) not in fixed)
    return fixed + extra


def cells_for(bench):
    cells = set()
    for dn in sweep_dirs(bench):
        for fp in glob.glob(D + f"results/sweep/{dn}/*.jsonl"):
            cells.add(os.path.basename(fp)[:-6])
    return sorted(cells)


def joined(bench, cell):
    for dn in sweep_dirs(bench):
        fp = D + f"results/sweep/{dn}/{cell}.jsonl"
        if os.path.exists(fp):
            by = collections.defaultdict(list)
            for l in open(fp):
                r = json.loads(l); by[r["id"]].append(r.get("verbalization", "") or "")
            return {i: " ".join(v) for i, v in by.items()}
    return {}


def load_sidecar():
    if not os.path.exists(IDS):
        return {"waves": []}
    return json.load(open(IDS))


def save_sidecar(meta):
    os.makedirs(os.path.dirname(IDS), exist_ok=True)
    tmp = IDS + ".tmp"
    json.dump(meta, open(tmp, "w"), indent=1)
    os.replace(tmp, IDS)


if PHASE in ("submit", "retry"):
    meta = load_sidecar()
    wave = len(meta["waves"])
    have = {(b, c) for w in meta["waves"] for b, cells in w["cells"].items() for c in cells}
    answered = set()
    if PHASE == "retry" and os.path.exists(OUT):
        answered = {(r["bench"], r["cell"], str(r["id"]))
                    for r in iter_jsonl(OUT, required=("bench", "cell", "id")) if r.get("ans")}
    reqs, skipped, idmaps, cells_by_bench = [], [], {}, {}
    for b in LANES:
        tc = PE.CFG[b]; labels = PE.load_labels(b)
        ids_sorted = sorted(labels)
        idx = {i: n for n, i in enumerate(ids_sorted)}
        todo = [c for c in cells_for(b) if ((b, c) in have) == (PHASE == "retry")]
        idmaps[b] = ids_sorted; cells_by_bench[b] = []
        for cell in todo:
            vb = joined(b, cell)
            if not vb:
                skipped.append(f"{b}:{cell}"); continue
            ids = [i for i in sorted(set(vb) & set(labels)) if (b, cell, str(i)) not in answered]
            if not ids:
                continue
            ci = len(cells_by_bench[b])
            cells_by_bench[b].append(cell)
            for i in ids:
                reqs.append((b, {"custom_id": f"na-{wave}-{LETTER[b]}-{ci}-{idx[i]}",
                                 "params": {"model": PE.MODEL, "max_tokens": tc["maxtok"],
                                            "thinking": {"type": "disabled"},
                                            "messages": [{"role": "user",
                                                          "content": PE.build_prompt(tc, vb[i])}]}}))
    print(f"requests: {len(reqs)}  cells: {sum(len(v) for v in cells_by_bench.values())}  "
          f"skipped (no verbalizations): {len(skipped)} {skipped[:6]}", flush=True)
    if not reqs:
        raise SystemExit("nothing to submit")
    ids = []
    for b in LANES:
        br = [r for lane, r in reqs if lane == b]
        for i in range(0, len(br), MAXREQ):
            bt = client.messages.batches.create(requests=br[i:i + MAXREQ])
            ids.append(bt.id); print(f"submitted {bt.id} ({b}, {len(br[i:i + MAXREQ])})", flush=True)
    meta["waves"].append({"batches": ids, "n": len(reqs), "cells": cells_by_bench,
                          "idmaps": idmaps, "skipped": skipped})
    save_sidecar(meta)

elif PHASE == "status":
    for w in load_sidecar()["waves"]:
        for bid in w["batches"]:
            b = client.messages.batches.retrieve(bid)
            print(bid, b.processing_status, dict(b.request_counts))

elif PHASE == "collect":
    waves = load_sidecar()["waves"]
    done = {r["custom_id"] for r in iter_jsonl(OUT, required=("custom_id",))} if os.path.exists(OUT) else set()
    lab_cache = {b: PE.load_labels(b) for b in LANES}
    n_new = n_bad = 0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        for w in waves:
            for bid in w["batches"]:
                b = client.messages.batches.retrieve(bid)
                if b.processing_status != "ended":
                    print(f"{bid}: {b.processing_status}, skip"); continue
                for res in client.messages.batches.results(bid):
                    if res.custom_id in done: continue
                    if res.result.type != "succeeded": n_bad += 1; continue
                    _, _, bch, ci, ii = res.custom_id.split("-")
                    bench = LANE_OF[bch]
                    cell = w["cells"][bench][int(ci)]
                    i = w["idmaps"][bench][int(ii)]
                    try:
                        t = " ".join(x.text for x in res.result.message.content if x.type == "text").strip()
                        lab, ch = PE.parse(PE.CFG[bench], t)
                        f.write(json.dumps({"custom_id": res.custom_id, "bench": bench, "cell": cell,
                                            "id": i, "lab": lab, "ch": ch,
                                            "gold": lab_cache[bench].get(i), "ans": t}) + "\n")
                        done.add(res.custom_id); n_new += 1
                    except Exception:
                        n_bad += 1
    print(f"collected {n_new} ({n_bad} bad)")
