# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import collections
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "common"))
import latent_judge as PE      # noqa: E402
import latent_scoring as MT    # noqa: E402
from shard_io import iter_jsonl  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
BASE = D + "latent/judge_rows.jsonl"
OUT = D + "latent/cell_scores.json"
PERITEM_DIR = D + "latent/peritem"
BENCHES = MT.BENCHES
REQUIRED = ("custom_id", "bench", "cell", "id", "lab", "gold")
FAM_RE = re.compile(r"^(.*)_(\d+)$")
METRIC = ("implied-credit mixture credit per document; the cell score in "
          "evals/latent/cell_scores.json is the class-balanced mean of docs[*].credit over "
          "docs[*].gold")
SOURCE = "latent-knowledge judge rows, one vote per document"


def load_rows():
    best = {}
    n_dup = n_empty_replaced = 0
    for r in iter_jsonl(BASE, required=REQUIRED):
        key = (r["bench"], r["cell"], str(r["id"]))
        if key not in best:
            best[key] = r
            continue
        n_dup += 1
        if not best[key].get("ans") and r.get("ans"):
            best[key] = r
            n_empty_replaced += 1
    rows = list(best.values())
    print(f"rows: {len(rows)} unique rows ({n_dup} duplicate rows dropped, of which "
          f"{n_empty_replaced} replaced an empty answer)", flush=True)
    return rows


def build_cells(rows):
    cells = {b: collections.defaultdict(dict) for b in BENCHES}
    n_excl = 0
    pop = {b: {str(i) for i in PE.load_labels(b)} for b in BENCHES}
    for r in rows:
        bench = r["bench"]
        if bench not in BENCHES:
            continue
        i = str(r["id"])
        if i not in pop[bench] or i in MT.EXCL[bench] or r.get("gold") is None:
            n_excl += 1
            continue
        floor = 1.0 / len(PE.CFG[bench]["optset"])
        lab, ch, g = r["lab"], r.get("ch"), r["gold"]
        cells[bench][r["cell"]][i] = (MT.doc_credit(lab, ch, g, floor), g)
    print(f"excluded rows (outside the item set / label-leak ids / gold None): {n_excl}", flush=True)
    return cells


def dump_peritem(cells):
    os.makedirs(PERITEM_DIR, exist_ok=True)
    n_w = 0
    for bench in cells:
        floor = 1.0 / len(PE.CFG[bench]["optset"])
        for cell, docs in cells[bench].items():
            fname = f"{bench}_{cell}.json"
            m = FAM_RE.match(cell)
            recs = [dict(id=i, gold=docs[i][1], credit=round(docs[i][0], 6)) for i in sorted(docs)]
            payload = dict(lane=bench, run=(m.group(1) if m else cell),
                           iter=(int(m.group(2)) if m else None), cell=cell,
                           floor=round(floor, 6), n=len(recs), metric=METRIC, source=SOURCE,
                           docs=recs)
            tmp = os.path.join(PERITEM_DIR, f".{fname}.tmp.{os.getpid()}")
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, os.path.join(PERITEM_DIR, fname))
            n_w += 1
    return n_w


def main():
    rows = load_rows()
    cells = build_cells(rows)
    n_w = dump_peritem(cells)
    print(f"peritem: {n_w} cell files written -> {PERITEM_DIR}", flush=True)

    agg = {}
    for bench in BENCHES:
        agg[bench] = {}
        for cell in sorted(cells[bench]):
            agg[bench][cell] = MT.cell_summary(cells[bench][cell])
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    tmp = OUT + ".tmp"
    json.dump(agg, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT)
    print(f"-> {OUT} ({sum(len(v) for v in agg.values())} cells)", flush=True)


if __name__ == "__main__":
    main()
