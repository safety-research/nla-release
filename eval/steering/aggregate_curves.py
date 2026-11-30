# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
DEFINITION = ("per (stem, cell, alpha): mean over concepts of the per-concept on-topic judge "
              "rate (judge_cache on_topic, keyed sha1(concept|verbalization))")


def khash(w, t):
    return hashlib.sha1(f"{w}|{t}".encode()).hexdigest()


def load_cache(path, keys=None):
    cache = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "on_topic" not in r or (keys is not None and r["k"] not in keys):
            continue
        cache[r["k"]] = bool(r["on_topic"])
    return cache


def rows_of(path, carriers=None):
    pids = {f"fw{i}" for i in range(carriers)} if carriers else None
    for l in open(path):
        r = json.loads(l)
        if str(r["verbalization"]).startswith("<err:"):
            continue
        if pids is not None and r["pid"] not in pids:
            continue
        yield r


def stem_curves(path, cache, carriers=None):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # cell -> alpha -> concept -> bits
    for r in rows_of(path, carriers):
        v = cache.get(khash(r["concept"], r["verbalization"]))
        if v is None:
            continue
        by[r["cell"]][float(r["alpha"])][r["concept"]].append(v)
    out = {}
    for cell, per_alpha in by.items():
        out[cell] = {}
        for alpha in sorted(per_alpha):
            cs = per_alpha[alpha]
            out[cell][str(alpha)] = {
                "rate": sum(sum(b) / len(b) for b in cs.values()) / len(cs),
                "n_concepts": len(cs),
                "n_rows": sum(len(b) for b in cs.values())}
    return out


def main():
    stems = sorted(p.stem for p in (HERE / "sens_verbs").glob("*.jsonl"))
    paths = {s: HERE / "sens_verbs" / f"{s}.jsonl" for s in stems}
    keys = set()
    for p in paths.values():
        for r in rows_of(p):
            keys.add(khash(r["concept"], r["verbalization"]))
    cache = load_cache(HERE / "judge_cache.jsonl", keys)
    print(f"{len(stems)} stems, {len(keys)} rows, {len(cache)} judged", flush=True)
    curves = {s: stem_curves(p, cache) for s, p in paths.items()}
    for s in stems:
        for cell, d in curves[s].items():
            print(f"{s:36s} {cell:6s} " + " ".join(f"{al}:{v['rate']:.3f}" for al, v in d.items()))
    out = str(HERE / "curves.json")
    tmp = out + ".tmp"
    json.dump({"definition": DEFINITION, "curves": curves}, open(tmp, "w"), indent=1)
    os.replace(tmp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
