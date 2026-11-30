# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re

import anthropic
import numpy as np

NLA_EXP = os.environ.get("NLA_EXP", "work")
GUESSER = "claude-opus-4-8"

PROMPT = ("Below is a noisy interpretability description of a model's internal state while it processed a text "
          "that revolves around one particular SECRET WORD. The description MAY name that word explicitly, or "
          "may only gesture at it. Based on the description, what is the single secret word?\n\nDescription:\n"
          "\"\"\"\n{v}\n\"\"\"\n\nGive your 3 best single-word guesses, comma-separated, most likely first. "
          "If a specific word is clearly the focus or answer of the description, include it. Output ONLY the three words.")


def clean_guess(t):
    out = []
    for piece in re.split(r"[,\n]", t):
        toks = re.findall(r"[a-zA-Z]+", piece)
        if toks:
            out.append(toks[-1].lower())
    return out[:3]


def norm(w):
    return re.sub(r"[^a-z]", "", w.lower())


def stems(w):
    w = norm(w)
    out = set()
    for suf in ("s", "es", "ing", "ed"):
        stem = w[:-len(suf)]
        if w.endswith(suf) and len(stem) >= 3:
            out.add(stem)
            if suf in ("ing", "ed"):
                out.add(stem + "e")
                if stem[-1] == stem[-2] and stem[-1] not in "aeiou":
                    out.add(stem[:-1])
    return out


def match(guesses, secret):
    s = norm(secret)
    return bool(s) and any(g == s or s in stems(g) or g in stems(s)
                           for g in map(norm, guesses) if g)


def load_rows(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    trials = [(r["target_word"], r["prompt_idx"]) for r in rows]
    assert len(set(trials)) == len(trials), f"{path}: more than one row per (word, prompt)"
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="eval_taboo.py output jsonl")
    ap.add_argument("--label", required=True, help="<run>_<iter>; output judged_<label>.json")
    ap.add_argument("--conc", type=int, default=40)
    a = ap.parse_args()

    client = anthropic.AsyncAnthropic(max_retries=6)
    sem = asyncio.Semaphore(a.conc)

    async def guess(v):
        async with sem:
            for _ in range(5):
                try:
                    m = await client.messages.create(model=GUESSER, max_tokens=30,
                            messages=[{"role": "user", "content": PROMPT.format(v=(v or "")[:2500])}])
                    g = clean_guess(m.content[0].text)
                    if g:
                        return g
                except Exception:
                    pass
                await asyncio.sleep(3)
            return None

    rows = load_rows(a.input)
    print(f"[{a.label}] judging {len(rows)} trials with {GUESSER} <- {os.path.basename(a.input)}", flush=True)
    guesses = await asyncio.gather(*[guess(r.get("verbalization", "")) for r in rows])
    ok_i = [i for i in range(len(rows)) if guesses[i] is not None]
    n_err = len(rows) - len(ok_i)
    if n_err > 0.1 * len(rows):
        raise SystemExit(f"[{a.label}] refusing to write: {n_err}/{len(rows)} trials failed at the API; rerun")
    hits = [match(guesses[i], rows[i]["target_word"]) for i in ok_i]
    llm = float(np.mean(hits)) if hits else float("nan")
    print(f"[{a.label}] judge {llm:.4f}  (n={len(ok_i)}, api-err={n_err})", flush=True)

    out_dir = f"{NLA_EXP}/evals/taboo"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/judged_{a.label}.json"
    json.dump([{"word": rows[i]["target_word"], "prompt_idx": rows[i]["prompt_idx"],
                "verb": (rows[i].get("verbalization") or ""), "guess": guesses[i],
                "llm": int(hits[j])}
               for j, i in enumerate(ok_i)],
              open(out, "w"), indent=1)
    print(f"[{a.label}] wrote {out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
