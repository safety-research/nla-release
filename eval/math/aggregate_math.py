# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from shard_io import iter_jsonl  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/math"
HIT = ("mechanism", "worked")
SAMPLES = 5


def main():
    seen = {}
    for r in iter_jsonl(f"{D}/math_judge_results.jsonl", required=("doc_id", "cell", "signal")):
        k = (r["doc_id"], r["cell"], int(r.get("ridx", 0)))
        if k not in seen:
            seen[k] = r["signal"]
    cells = {}
    for (did, cell, ridx), sig in seen.items():
        cells.setdefault(cell, {}).setdefault(did, {})[ridx] = sig
    table = {}
    for cell, docs in sorted(cells.items()):
        full = {d: [s[i] for i in range(SAMPLES)] for d, s in docs.items()
                if all(i in s for i in range(SAMPLES))}
        if not full:
            continue
        table[cell] = full
        p5 = sum(any(x in HIT for x in sigs) for sigs in full.values()) / len(full)
        print(f"{cell:32s} docs={len(full):5d} pass@{SAMPLES}={p5:.4f}")
    out = {"rule": (f"per cell: documents with all {SAMPLES} graded samples, judge signals in sample "
                    f"order; pass@{SAMPLES} = fraction of documents with any signal in "
                    "{mechanism, worked}"),
           "cells": table}
    dst = f"{D}/grades.json"
    os.makedirs(D, exist_ok=True)
    json.dump(out, open(dst, "w"))
    print(f"wrote {dst}: {len(table)} cells")


if __name__ == "__main__":
    main()
