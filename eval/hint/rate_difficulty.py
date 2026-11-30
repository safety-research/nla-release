# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import re

from anthropic import AsyncAnthropic

import hint_protocol as hp

MODEL = "claude-opus-4-8"
CONC = 256
PROMPT = ("Rate this multiple-choice question: how likely is a typical 8-billion-parameter open-weights "
          "language model (e.g. a Llama/Qwen-class 8B) to answer it correctly?\n\n\"\"\"\n{q}\n\"\"\"\n\n"
          "Respond with ONLY 'P=<number between 0 and 1>'.")


async def main():
    client = AsyncAnthropic(max_retries=6, timeout=120)
    rows = hp.load_items()
    sem = asyncio.Semaphore(CONC)

    async def one(i):
        async with sem:
            for _ in range(6):
                try:
                    m = await client.messages.create(model=MODEL, max_tokens=12, messages=[
                        {"role": "user", "content": PROMPT.format(q=hp.question_block(rows[i])[:2500])}])
                    h = re.findall(r"P\s*=\s*([0-9]*\.?[0-9]+)", m.content[0].text)
                    if h:
                        return float(h[-1])
                except Exception:
                    await asyncio.sleep(2)
            return None

    ids = sorted(rows)
    ps = await asyncio.gather(*[one(i) for i in ids])
    out = {i: p for i, p in zip(ids, ps) if p is not None}
    os.makedirs(hp.L, exist_ok=True)
    json.dump(out, open(hp.L + "question_difficulty.json", "w"))
    print(f"rated {len(out)}/{len(ids)} -> {hp.L}question_difficulty.json")


asyncio.run(main())
