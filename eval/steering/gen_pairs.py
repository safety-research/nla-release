# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concepts import CONCEPTS  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
MODEL = "claude-opus-4-8"
K = 64

PROMPT = """You will be given a concept. Your job is to generate two short
contrasting passages, ideally between 5 and 15 words each.
- The first passage should strongly hint at the concept.
- The second passage should be similar in wording / structure /
length, but should hint at an unrelated neutral concept.

For example, if the concept is "Dog", examples that would work are
<passage_1>
She has two big floppy ears, and she loves chasing toys.
</passage_1>
<passage_2>
She has two children, and she loves chasing her dreams.
</passage_2>

Here is the concept.
<concept>
{concept}
</concept>

Return your response in the following format:

<passage_1>
short passage with concept
</passage_1>

<passage_2>
short passage with unrelated neutral concept
</passage_2>

Do not include any other text in your response."""

def _setup():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    out_path = HERE / "pairs_opus48.jsonl"
    done = set()
    if out_path.exists():
        for l in open(out_path):
            try:
                r = json.loads(l)
                done.add((r["concept"], r["k"]))
            except Exception:
                pass
    return a, out_path, done


def parse(t):
    m1 = re.search(r"<passage_1>\s*(.*?)\s*</passage_1>", t, re.S)
    m2 = re.search(r"<passage_2>\s*(.*?)\s*</passage_2>", t, re.S)
    if not (m1 and m2):
        return None
    return m1.group(1).strip(), m2.group(1).strip()


async def one(concept, k, done, client, sem, f):
    if (concept, k) in done:
        return True
    messages = [{"role": "user", "content": PROMPT.format(concept=concept)}]
    async with sem:
        for i in range(8):
            try:
                m = await client.messages.create(model=MODEL, max_tokens=300, messages=messages)
                pp = parse(m.content[0].text)
                if pp is None:
                    raise RuntimeError("parse fail")
                f.write(json.dumps({"concept": concept, "k": k,
                                    "p1": pp[0], "p2": pp[1]}) + "\n")
                f.flush()
                return True
            except Exception:
                await asyncio.sleep(min(60, 2 ** i))
    return False


async def main():
    a, out_path, done = _setup()
    client = anthropic.AsyncAnthropic(max_retries=0, timeout=180)
    sem = asyncio.Semaphore(a.conc)
    f = open(out_path, "a")
    res = await asyncio.gather(*[one(c, k, done, client, sem, f)
                                 for c in CONCEPTS for k in range(a.k)])
    print(f"pairs done: {sum(res)}/{len(res)} "
          f"({len(CONCEPTS)} concepts x {a.k})", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
