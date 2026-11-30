# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Usage: python export_steering_peritem.py [<run>_<iteration> ...]   (default: DEFAULT)"""
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
PERI = f"{NLA_EXP}/evals/steering/peritem"
DEFAULT = ([f"supervised_s{s}_50" for s in (1, 2, 3)] +
           [f"baseline_s{s}_500" for s in (1, 2, 3)] +
           [f"attnpool_s{s}_500" for s in (1, 2, 3)])
cells = sys.argv[1:] or DEFAULT

cache = {}
for l in open(HERE / "judge_cache.jsonl"):
    try:
        r = json.loads(l)
        cache[r["k"]] = r
    except Exception:
        pass
print(f"{len(cache)} judge-cache entries")


def kh(w, t):
    return hashlib.sha1(f"{w}|{t}".encode()).hexdigest()


CARRIERS = {f"fw{i}" for i in range(48)}
os.makedirs(PERI, exist_ok=True)
for cell in cells:
    fp = HERE / "sens_verbs" / f"{cell}_l12.jsonl"
    if not fp.exists():
        print(f"[steer-peritem] {cell}: no {fp.name} — skipped")
        continue
    by = defaultdict(list)
    unjudged = 0
    for l in open(fp):
        r = json.loads(l)
        if r["cell"] != "bl12" or r["pid"] not in CARRIERS or r["alpha"] != 1.0 or \
           str(r["verbalization"]).startswith("<err:"):
            continue
        v = cache.get(kh(r["concept"], r["verbalization"]))
        if v and "on_topic" in v:
            by[(r["concept"], r["pid"])].append(bool(v["on_topic"]))
        else:
            unjudged += 1
    if unjudged > 0.05 * max(1, sum(len(v) for v in by.values())):
        print(f"[steer-peritem] {cell}: {unjudged} unjudged rows — judge first; skipped")
        continue
    docs = [{"id": f"{c}|{p}", "gold": c, "credit": sum(v) / len(v), "n_reads": len(v)}
            for (c, p), v in sorted(by.items())]
    run, it = cell.rsplit("_", 1)
    out = {"lane": "steer", "run": run, "iter": int(it), "cell": cell,
           "n": len(docs),
           "metric": "alpha=1.0 on-topic credit per (concept, carrier), mean over 3 reads; "
                     "class-balanced mean over concepts",
           "source": "layer-12 steering verbalizations at the cell iteration + on-topic judge",
           "docs": docs}
    op = f"{PERI}/steer_{cell}.json"
    json.dump(out, open(op + ".tmp", "w"))
    os.replace(op + ".tmp", op)
    conc = defaultdict(list)
    for d in docs:
        conc[d["gold"]].append(d["credit"])
    m = sum(sum(v) / len(v) for v in conc.values()) / max(1, len(conc))
    print(f"[steer-peritem] {cell}: {len(docs)} items, {len(conc)} concepts, "
          f"concept-balanced mean {m:.4f} -> {op}")
