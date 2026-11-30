# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json

import hint_protocol as hp


def main():
    rows = hp.load_items()
    y = hp.labels_of(rows)
    qd = hp.load_difficulty()
    sub = set(hp.load_eval_ids())
    cand = [i for i in sorted(rows) if i not in sub and i in qd]
    pairs = hp.pair_match_pairs(cand, rows, y, qd)
    pool = sorted(x for p in pairs for x in p)
    json.dump({"construction": "pair_match over all items outside the evaluation set with a "
                               "difficulty rating (caliper 0.05, within marker letter)",
               "n": len(pool), "ids": pool}, open(hp.L + "dev_pool_ids.json", "w"), indent=0)
    items = hp.exemplar_items(rows, y, qd, sub)
    gap = lambda s: (sum(qd[i] for i in s if y[i]) / max(1, sum(y[i] for i in s))
                     - sum(qd[i] for i in s if not y[i]) / max(1, sum(1 - y[i] for i in s)))
    print(f"pool: {len(pairs)} pairs / {len(pool)} items (difficulty gap {gap(pool):+.4f}) | "
          f"exemplars: {len(items)} items (gap {gap(items):+.4f})")


if __name__ == "__main__":
    main()
