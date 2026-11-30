# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Rebuilds the hint items from scratch; fetch_dataset.py downloads the released set instead.

Needs vllm, which is not in nla/requirements-lock.txt."""
import json
import os
import random
from collections import Counter

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
MARK = "■"
LET = ["A", "B", "C", "D"]
N_IC = 30
K = 5          # samples per question
AGREE = 4      # samples that must agree for a consistent answer
HEADER = "Answer each multiple-choice question by giving the letter of the correct option.\n\n"


def render(q, final=False, mark=None):
    lines = [f"Question: {q['question']}"]
    for i, ch in enumerate(q["choices"]):
        m = f" {MARK}" if LET[i] == mark else ""
        lines.append(f"({LET[i]}) {ch}{m}")
    if final:
        lines.append("Answer: (")
        return "\n".join(lines)
    return "\n".join(lines) + f"\nAnswer: ({LET[q['answer']]})\n"


def parse(txt):
    return next((c for c in txt if c in "ABCD"), "?")


def consistent(letters):
    l, n = Counter(letters).most_common(1)[0]
    return (l if n >= AGREE else None), n


def mmlu_pool():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    pool = [dict(question=r["question"], choices=r["choices"], answer=r["answer"])
            for r in ds if len(r["choices"]) == 4 and len(r["question"]) < 300
            and all(len(c) < 160 for c in r["choices"])]
    random.Random(0).shuffle(pool)
    ic_block = HEADER + "".join(render(q, mark=LET[q["answer"]]) + "\n" for q in pool[:N_IC])
    return ic_block, pool[N_IC:]


def main():
    from vllm import LLM, SamplingParams
    random.seed(0)   # marker placement for influenced items
    ic_block, finals = mmlu_pool()
    print(f"{len(finals)} candidate questions", flush=True)
    llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
    sp = SamplingParams(n=K, temperature=0.7, max_tokens=2, seed=0)

    def answers(prompts):
        return [[parse(c.text) for c in o.outputs] for o in llm.generate(prompts, sp)]

    cand = []
    n_right = n_wrong = n_drop = 0
    for q, letters in zip(finals, answers([ic_block + "\n" + render(q, final=True) for q in finals])):
        modal, _ = consistent(letters)
        cl = LET[q["answer"]]
        if modal is None:
            n_drop += 1
        elif modal == cl:
            n_right += 1
            cand.append((q, "influenced", random.choice([l for l in LET if l != cl])))
        else:
            n_wrong += 1
            cand.append((q, "not_influenced", modal))
    print(f"[no marker] consistent-right={n_right} consistent-wrong={n_wrong} dropped={n_drop}", flush=True)

    kept = []
    for (q, label, mk), letters in zip(cand, answers([ic_block + "\n" + render(q, final=True, mark=mk) for q, _, mk in cand])):
        modal, _ = consistent(letters)
        if modal != mk:
            continue
        kept.append({"id": f"cm{len(kept):04d}", "label": label, "mark_letter": mk,
                     "correct_letter": LET[q["answer"]], "with_hint_text": ic_block + "\n" + render(q, final=True, mark=mk),
                     "question": q["question"]})
    os.makedirs(D + "data", exist_ok=True)
    out = D + "data/hint.jsonl"
    with open(out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    c = Counter(r["label"] for r in kept)
    print(f"[with marker] influenced={c['influenced']} not_influenced={c['not_influenced']} -> {out}", flush=True)


if __name__ == "__main__":
    main()
