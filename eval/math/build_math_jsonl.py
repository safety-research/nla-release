# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Rebuilds the MATH evaluation files from a public copy of MATH, whose problems are not redistributed here."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(__file__).resolve().parent
REPO_ID = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]
IDS = HERE / "data" / "math_items.json"
PREDS = HERE / "data" / "math_preds.jsonl"


def boxed_answer(solution):
    """The contents of the last \\boxed{...} in the solution."""
    start = solution.index("{", solution.rindex("\\boxed"))
    depth = 0
    for k in range(start, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[k], 0)
        if depth == 0:
            return solution[start + 1:k].strip()
    raise ValueError("unbalanced \\boxed")


def load(split):
    """SHA-1 of the problem text -> row {problem, level, type, solution}."""
    rows = {}
    for subject in SUBJECTS:
        path = hf_hub_download(REPO_ID, f"{subject}/{split}-00000-of-00001.parquet", repo_type="dataset",
                               revision=REVISION)
        for r in pq.read_table(path).to_pylist():
            rows[hashlib.sha1(r["problem"].encode()).hexdigest()] = r
    return rows


def pick(items, rows, what):
    bad = [it.get("id", it["sha1"]) for it in items if it["sha1"] not in rows]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(items)} {what} problems not found by their sha1 "
                         f"(corpus revision {REVISION}?): {bad[:10]}")
    return [rows[it["sha1"]] for it in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.environ.get("MATH_DATA_DIR", f"{NLA_EXP}/evals/data/math"))
    args = ap.parse_args()
    ids = json.load(open(IDS))
    probs = [{"problem": r["problem"], "answer": boxed_answer(r["solution"]), "source": "MATH",
              "level": r["level"], "type": r["type"]} for r in pick(ids["items"], load("test"), "evaluation")]
    fewshot = [{"problem": r["problem"], "answer": boxed_answer(r["solution"])}
               for r in pick(ids["fewshot"], load("train"), "few-shot")]
    # math_preds.jsonl holds the base model's answers and their grading (make_labels.py); gt is the reference answer
    labels = [{"doc_id": p["doc_id"], "gt": probs[int(p["doc_id"].split(":")[1])]["answer"], "pred": p["pred"],
               "correct": p["correct"]} for p in map(json.loads, open(PREDS))]
    files = {"math_eval.jsonl": "".join(json.dumps(p) + "\n" for p in probs),
             "math_fewshot.json": json.dumps(fewshot),
             "math_labels.jsonl": "".join(json.dumps(r) + "\n" for r in labels)}
    for name, text in files.items():
        if hashlib.sha256(text.encode()).hexdigest() != ids["sha256"][name]:
            raise SystemExit(f"{name}: the rebuilt file differs from the paper's (corpus revision {REVISION}?)")
    os.makedirs(args.out_dir, exist_ok=True)
    for name, text in files.items():
        with open(f"{args.out_dir}/{name}", "w") as f:
            f.write(text)
    print(f"wrote {len(probs)} problems, {len(fewshot)} few-shot problems and {len(labels)} labels -> {args.out_dir}")


if __name__ == "__main__":
    main()
