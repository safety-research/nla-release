# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_curves import HERE, khash, load_cache, rows_of, stem_curves  # noqa: E402

CARRIERS = 48
RUNS = [f"{fam}_s{s}" for fam in ("baseline", "multilayer", "multiscale", "attnpool")
        for s in (1, 2, 3)]
ITERS = list(range(100, 501, 100))
DEFINITION = ("per run: steering on-topic rate at alpha=1 minus the same at iteration 100; "
              "rate = mean over concepts of the on-topic rate at alpha=1.0 "
              "(cell bl12, all 48 FineWeb carriers)")


def main():
    paths = {(r, it): HERE / "sens_verbs" / f"{r}_{it}_l12.jsonl"
             for r in RUNS for it in ITERS}
    paths = {k: p for k, p in paths.items() if p.exists()}
    keys = set()
    for p in paths.values():
        for r in rows_of(p, CARRIERS):
            keys.add(khash(r["concept"], r["verbalization"]))
    cache = load_cache(HERE / "judge_cache.jsonl", keys)
    rate = {}
    for (run, it), p in paths.items():
        c = stem_curves(p, cache, CARRIERS).get("bl12", {})
        if "1.0" in c:
            rate[(run, it)] = c["1.0"]["rate"]
    series = {}
    for run in RUNS:
        if (run, 100) not in rate:
            print(f"{run}: no iteration-100 lane; skipped")
            continue
        series[run] = {str(it): rate[(run, it)] - rate[(run, 100)]
                       for it in ITERS if (run, it) in rate}
        print(run, {k: round(v, 4) for k, v in series[run].items()})
    out = str(HERE / "delta_vs_iter100.json")
    tmp = out + ".tmp"
    json.dump({"definition": DEFINITION, "series": {"steer": series}}, open(tmp, "w"), indent=1)
    os.replace(tmp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
