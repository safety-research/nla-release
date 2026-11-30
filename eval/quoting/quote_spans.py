# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import collections
import json
import os

from transformers import AutoTokenizer

EV = os.path.join(os.environ.get("NLA_EXP", "work"), "evals")
ITEMS = {"natlang": "icnale_balanced_1k.jsonl", "blog": "blog_authorship.jsonl", "period": "period.jsonl"}


def longest_shared_run(v, t):
    where = collections.defaultdict(list)
    for j, x in enumerate(t):
        where[x].append(j)
    best, prev = 0, {}
    for x in v:
        cur = {j: prev.get(j - 1, 0) + 1 for j in where.get(x, ())}   # shared runs that end at t[j]
        best = max(best, max(cur.values(), default=0))
        prev = cur
    return best


ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+", help="checkpoint ids (the sweep file stems)")
ap.add_argument("--suffix", default="", help="sweep directory suffix of the NLA family, e.g. _multipos12")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
out = f"{EV}/quoting/quote_spans.json"
res = json.load(open(out)) if os.path.exists(out) else {}
for cid in a.ids:
    runs = []
    for bench, item_file in ITEMS.items():
        text = {str(r["id"]): r["text"] for r in map(json.loads, open(f"{EV}/data/{item_file}"))}
        doc = {}
        for line in open(f"{EV}/results/sweep/{bench}{a.suffix}/{cid}.jsonl"):
            r = json.loads(line)
            i = str(r["id"])
            if i not in doc:
                doc[i] = tok(text[i], add_special_tokens=True)["input_ids"]
            v = tok(r["verbalization"], add_special_tokens=False)["input_ids"]
            runs.append(longest_shared_run(v, doc[i][:int(r["position"]) + 1]))
    res[cid] = {"n": len(runs), "mean": sum(runs) / len(runs),
                "hist": dict(sorted(collections.Counter(runs).items()))}
    print(f"{cid}: n={len(runs)} mean {res[cid]['mean']:.2f}", flush=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
