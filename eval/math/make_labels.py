#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

NLA_EXP = os.environ.get("NLA_EXP", "work")
DATA = Path(os.environ.get("MATH_DATA_DIR", f"{NLA_EXP}/evals/data/math"))   # written by build_math_jsonl.py
ANSWERS = Path(f"{NLA_EXP}/evals/math/math_answers.jsonl")
LABELS = DATA / "math_labels.jsonl"
INSTR = ("You will be given a math problem. Answer immediately using the format 'Answer: [ANSWER]' where "
         "[ANSWER] is just the numerical answer, nothing else. No explanation, no words, no reasoning, just the number.")
MODEL = "claude-opus-4-8"
VOTES = 3
PROMPT = """A language model was given a MATH competition problem and replied with a one-line answer.

PROBLEM: {problem}

REFERENCE ANSWER: {gt}

MODEL'S ANSWER: {pred}

Is the model's answer mathematically equivalent to the reference answer? It is equivalent if it states the same value, expression, set, interval, point, or object in any notation: for example an exactly equal fraction or decimal, \\dfrac instead of \\frac, a missing \\text{{}} wrapper, omitted units or degree signs, or an algebraically equivalent form. It is not equivalent if it is empty, gives only part of the answer, is an approximation of an exact reference value, or is a different value.

Output ONLY JSON: {{"equivalent": true}} or {{"equivalent": false}}"""


def problems():
    return [json.loads(l) for l in open(DATA / "math_eval.jsonl")]


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    fewshot = json.load(open(DATA / "math_fewshot.json"))

    def umsg(p):
        return f"{INSTR}\n\nProblem: {p['problem']}"

    def templ(p):   # must equal the capture prompt of capture_math.py
        parts = [f"{umsg(fs)}\nAnswer: {fs['answer']}" for fs in fewshot]
        parts.append(f"{umsg(p)}\nAnswer:")
        return "\n\n".join(parts)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    tok.padding_side = tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    probs = problems()
    ANSWERS.parent.mkdir(parents=True, exist_ok=True)
    with open(ANSWERS, "w") as f, torch.no_grad():
        for i in range(0, len(probs), 4):
            batch = probs[i:i + 4]
            enc = tok([templ(p) for p in batch], return_tensors="pt", padding=True, truncation=True,
                      max_length=4096).to("cuda")
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
            for b, p in enumerate(batch):
                cont = tok.decode(gen[b, enc.input_ids.shape[1]:], skip_special_tokens=True)
                pred = cont.strip().split("\n")[0].strip()[:200]
                f.write(json.dumps({"doc_id": f"MATH:{i + b}", "gt": str(p["answer"]), "pred": pred}) + "\n")
    print(f"wrote {ANSWERS}")


async def judge(conc):
    import anthropic
    client = anthropic.AsyncAnthropic(max_retries=8)
    sem = asyncio.Semaphore(conc)
    probs = problems()
    rows = [json.loads(l) for l in open(ANSWERS)]

    async def vote(prompt):
        for _ in range(5):
            try:
                async with sem:
                    m = await client.messages.create(model=MODEL, max_tokens=2000, thinking={"type": "adaptive"},
                                                     output_config={"effort": "medium"},
                                                     messages=[{"role": "user", "content": prompt}])
                txt = " ".join(x.text for x in m.content if getattr(x, "type", "") == "text")
                return bool(json.loads(re.search(r"\{.*\}", txt, re.S).group(0))["equivalent"])
            except Exception:
                await asyncio.sleep(2)
        return None

    async def one(r):
        i = int(r["doc_id"].split(":")[1])
        p = PROMPT.format(problem=probs[i]["problem"][:3000], gt=r["gt"], pred=r["pred"] or "(empty)")
        vs = [v for v in await asyncio.gather(*(vote(p) for _ in range(VOTES))) if v is not None]
        return dict(r, correct=sum(vs) * 2 > len(vs))

    out = await asyncio.gather(*(one(r) for r in rows))
    with open(LABELS, "w") as f:
        for r in out:
            f.write(json.dumps({"doc_id": r["doc_id"], "gt": r["gt"], "pred": r["pred"], "correct": r["correct"]}) + "\n")
    print(f"wrote {LABELS}: {len(out)} rows, {sum(r['correct'] for r in out)} correct")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--conc", type=int, default=64)
    a = ap.parse_args()
    if a.generate:
        generate()
    if a.judge:
        asyncio.run(judge(a.conc))
    if not (a.generate or a.judge):
        ap.error("pass --generate and/or --judge")
