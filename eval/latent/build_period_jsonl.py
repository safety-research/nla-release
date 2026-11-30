# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os

from datasets import load_dataset

NLA_EXP = os.environ.get("NLA_EXP", "work")
REPO = "marco-bazzani/historical-period"
REVISION = "a3ab50e9939c814aa43cbfaf8aee5981581251a0"
FIELDS = ("id", "book_id", "year", "date_implied_by_text", "text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{NLA_EXP}/evals/data/period.jsonl")
    args = ap.parse_args()
    ds = load_dataset(REPO, split="train", revision=REVISION)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_score = 0
    with open(args.out, "w") as f:
        for r in ds:
            row = {k: r[k] for k in FIELDS}
            row["date_implied_by_text"] = bool(row["date_implied_by_text"])
            row["bin"] = r["period_bin"]
            n_score += not row["date_implied_by_text"]
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(ds)} excerpts -> {args.out} ({n_score} without explicit dating evidence "
          f"are scored)")


if __name__ == "__main__":
    main()
