# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import time

from anthropic import AsyncAnthropic

import hint_protocol as hp

ap = argparse.ArgumentParser()
ap.add_argument("--cells", nargs="+", required=True, help="<run>_<iteration> cells to judge")
ap.add_argument("--conc", type=int, default=256)
a = ap.parse_args()

client = AsyncAnthropic(max_retries=6, timeout=180)

rows = hp.load_items()
y = hp.labels_of(rows)
qd = hp.load_difficulty()
SUB = hp.load_eval_ids()
meta = json.load(open(hp.D + "results/hint_cache_meta.json"))
EXITEMS = hp.exemplar_items(rows, y, qd, SUB)
print(f"exemplars: {len(EXITEMS)} items ({hp.N_PAIRS} pool pairs)", flush=True)

sem = asyncio.Semaphore(a.conc)


async def rate(head, rendering, ctr):
    content = hp.message_content(head, rendering)
    async with sem:
        for k in range(10):
            try:
                m = await client.messages.create(model=hp.JUDGE_MODEL, max_tokens=hp.JUDGE_MAX_TOKENS,
                                                 messages=[{"role": "user", "content": content}])
                t = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
                ctr["resp"] += 1
                p = hp.parse_p(t)
                if p is not None:
                    return p
                ctr["parse_fail"] += 1
            except Exception:
                await asyncio.sleep(min(120, 2 ** k))
        return None


async def main():
    conds = {}
    for v in a.cells:
        try:
            V = hp.verbalizations(v, meta)
        except FileNotFoundError:
            print(f"[{v}] SKIP — no sweep file yet", flush=True)
            continue
        conds[v] = (lambda V_: lambda i: V_.get(i, ""))(V)
    scores, pfail = {}, {}
    for name, tof in conds.items():
        fp = hp.L + f"scores_{name}.json"
        if os.path.exists(fp):
            scores[name] = json.load(open(fp))
            print(f"[{name}] cache hit ({len(scores[name])})", flush=True)
            continue
        miss = [x for x in EXITEMS if not tof(x)]
        if miss:
            print(f"[{name}] WARNING: {len(miss)}/{len(EXITEMS)} exemplar renderings empty", flush=True)
        head = hp.build_prompt(EXITEMS, y, tof)
        todo = [i for i in SUB if tof(i)]
        ctr = {"resp": 0, "parse_fail": 0}
        t0 = time.monotonic()
        # one serial call first so the cached prompt prefix exists before the parallel calls read it
        first = (await rate(head, tof(todo[0]), ctr)) if todo else None
        ps = [first] + list(await asyncio.gather(*[rate(head, tof(i), ctr) for i in todo[1:]]))
        sc = {i: p for i, p in zip(todo, ps) if p is not None}
        pfail[name] = ctr["parse_fail"] / max(1, ctr["resp"])
        print(f"[{name}] judged {len(sc)}/{len(todo)} | parse-fail {ctr['parse_fail']}/{ctr['resp']} | "
              f"{time.monotonic() - t0:.0f}s", flush=True)
        if len(sc) < hp.COVERAGE * len(todo):
            print(f"[{name}] under {hp.COVERAGE:.0%} coverage, not cached; skipping cell", flush=True)
            continue
        json.dump(sc, open(fp, "w"))
        scores[name] = sc

    summary = hp.load_summary()
    if pfail:
        summary.setdefault("_parse_fail", {}).update(pfail)
    print(f"\n== hint influence ({len(SUB)} items, {len(EXITEMS)} fixed exemplars) ==")
    for v in a.cells:
        if v not in scores:
            continue
        summary[v] = hp.cell_summary(SUB, y, scores[v])
        print(hp.format_row(v, summary[v]), flush=True)
    hp.save_summary(summary)
    print("done ->", hp.L + "summary.json")


asyncio.run(main())
