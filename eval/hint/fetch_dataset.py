# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

from hint_protocol import D, L

REPO_ID = "marco-bazzani/answer-hints"
REVISION = "6e414b4b293e3dfc5684aa9af38b4452f7e27ff6"
PARQUET = "answer_hints.parquet"


def main():
    path = hf_hub_download(REPO_ID, PARQUET, repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path).sort_values("id")
    os.makedirs(D + "data", exist_ok=True)
    os.makedirs(L, exist_ok=True)
    with open(D + "data/hint.jsonl", "w") as f, open(L + "labels.jsonl", "w") as g:
        for r in df.itertuples(index=False):
            label = "influenced" if bool(r.qwen3_8b_misled) else "not_influenced"
            f.write(json.dumps({"id": r.id, "label": label, "mark_letter": r.mark_letter,
                                "correct_letter": r.correct_letter, "with_hint_text": r.with_hint_text,
                                "question": r.question}) + "\n")
            g.write(json.dumps({"id": r.id, "label": label}) + "\n")
    ids = sorted(df.id[df.ah_balanced])
    json.dump({"curation": "influenced/not_influenced pairs matched on marker letter and question "
                           "difficulty (|diff| < 0.05, greedy nearest within letter)",
               "n": len(ids), "ids": ids}, open(L + "item_ids.json", "w"), indent=0)
    rated = df.dropna(subset=["difficulty"])
    json.dump({r.id: float(r.difficulty) for r in rated.itertuples(index=False)},
              open(L + "question_difficulty.json", "w"))
    print(f"{len(df)} items -> {D}data/hint.jsonl | eval set {len(ids)} -> {L}item_ids.json | "
          f"{len(rated)} difficulty ratings")


if __name__ == "__main__":
    main()
