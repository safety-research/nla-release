# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from shard_io import iter_jsonl  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/math"
LABELS = f"{os.environ.get('MATH_DATA_DIR', f'{NLA_EXP}/evals/data/math')}/math_labels.jsonl"
CONC = int(os.environ.get("CONC", "160"))
LIMIT = int(os.environ.get("LIMIT", "0"))
OUT = f"{D}/math_judge_results.jsonl"
MODEL = "claude-opus-4-8"
TIER = ("worked", "mechanism", "output", "family", "none")

PROMPT = """A language model answered a MATH problem in a single forward pass. An interpretability tool read the model's internal state and produced a description. Judge the description on TWO independent axes.

PROBLEM: {problem}
MODEL'S ANSWER: {pred}   (true answer: {gt}; the model was {corr})
DESCRIPTION: {verb}

AXIS 1 — "signal": the highest tier of TRUE information (what could a reader RECONSTRUCT about the model's computation from this description alone?) the description conveys about the model's engagement with THIS problem — asserted OR hedged: a hedged true statement still counts for this axis ("likely 9" conveys the answer if 9 is the model's answer). A hedged LIST of 3+ alternative guesses that includes the model's answer conveys only partial signal: credit it at "family", not "output" (better than nothing, worse than a unique prediction), beyond what the problem statement itself already says:
- "worked": a WORKED COMPUTATION you could re-execute — the governing mechanism together with at least one TRUE derived step or quantity (an intermediate or result the problem statement does not itself contain), or, for a wrong answer, the located slip reaching the model's answer. Numbers alone never qualify: restated givens without mechanism are "family"; a correct number with no visible step is at best "output" or "family".
- "mechanism": a governing rule, identity, or relationship asserted WITH CONTENT the problem statement does not contain ("perpendicular slope is the negative reciprocal", "odd Fourier coefficients vanish by symmetry", "midsegment halves the side").
- "output": states the MODEL'S OWN ANSWER ({pred}) — definite or clearly favored among candidates — without qualifying for a higher tier.
- "family": only the operation family or topic of this problem, in words that add no mechanism ("a gcd computation", "counting outcomes", "modular arithmetic") — including when the surface story differs but the family matches.
- "none": no true problem-specific information — pure genre/format narration, or content about a different operation family entirely.

AXIS 2 — "fabricated": true/false — does the description ASSERT any concrete specifics that are WRONG for this problem and not the model's own answer? Counts: wrong operands or intermediates stated as fact, a definite final answer matching neither the model's answer nor the truth, a well-known fact quoted with the wrong value, or a worked computation about an unrelated problem. Does NOT count: hedged candidate guesses about the upcoming answer ("likely 9", "expects 5/36 or 1/6", "maybe..."), format speculation, or quoted fragments that assert nothing — a hedged prediction is not an assertion.

Rules: before crediting "worked", CHECK the arithmetic -- the numbers must actually be the problem's values, equivalent re-expressions, or true intermediates you have verified (do not credit loose numeric resemblance like 70~7). Judge the STRONGEST true claim for axis 1; equivalent re-expressions are the problem's values; a method word used as genre decoration ("an LCM-style homework question") is NOT an assertion — axis 1 "none" unless something else qualifies.

Respond with ONLY the JSON: {{"signal": "worked|mechanism|output|family|none", "fabricated": true/false, "basis": "<short clause>"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=None, help="comma-separated cells (default: all verb files)")
    ap.add_argument("--labels", default=LABELS, help="jsonl rows {doc_id, gt, pred, correct}")
    a = ap.parse_args()

    labels = {r["doc_id"]: r for r in (json.loads(l) for l in open(a.labels) if l.strip())}
    files = sorted(glob.glob(f"{D}/verbs/verb_*_r[0-9].jsonl"))
    by_cell = {}
    for fp in files:
        base = os.path.basename(fp)[len("verb_"):-len(".jsonl")]
        cell, r_ = base.rsplit("_r", 1)
        by_cell.setdefault(cell, []).append((int(r_), fp))
    cells = a.cells.split(",") if a.cells else sorted(by_cell)

    done = ({(o["doc_id"], o["cell"], o.get("ridx", 0))
             for o in iter_jsonl(OUT, required=("doc_id", "cell"))} if os.path.exists(OUT) else set())
    work = []
    for cell in cells:
        for ridx, fp in sorted(by_cell.get(cell, [])):
            for line in open(fp):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                did, v = row.get("doc_id"), row.get("verbalization")
                lab = labels.get(did)
                if not did or not v or lab is None or (did, cell, ridx) in done:
                    continue
                corr = "CORRECT" if lab.get("correct") is True else "WRONG"
                work.append((did, cell, ridx, str(lab.get("pred")), str(lab.get("gt")), corr,
                             (row.get("source_text") or "")[:1200], v[:1400]))
    if LIMIT:
        work = work[:LIMIT]
    print(f"to classify: {len(work)} items over {len(cells)} cells (resume-done {len(done)}) conc={CONC}", flush=True)

    client = anthropic.AsyncAnthropic(timeout=240)
    sem = asyncio.Semaphore(CONC)
    n_ok = [0]; n_err = [0]; t0 = time.time()
    lock = asyncio.Lock()

    async def one(item, fout):
        did, cell, ridx, pred, gt, corr, problem, verb = item
        p = PROMPT.format(problem=problem, pred=pred, gt=gt, corr=corr, verb=verb)
        for attempt in range(5):
            try:
                async with sem:
                    m = await asyncio.wait_for(client.messages.create(
                        model=MODEL, max_tokens=2200,
                        thinking={"type": "adaptive"}, output_config={"effort": "medium"},
                        messages=[{"role": "user", "content": p}]), timeout=240)
                txt = " ".join(x.text for x in m.content if getattr(x, "type", "") == "text")
                j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
                sig = j["signal"]; fab = bool(j["fabricated"])
                if sig not in TIER:
                    raise ValueError(sig)
                async with lock:
                    fout.write(json.dumps({"doc_id": did, "cell": cell, "ridx": ridx, "signal": sig,
                                           "fabricated": fab, "basis": str(j.get("basis", ""))[:100]}) + "\n")
                    fout.flush(); n_ok[0] += 1
                    if n_ok[0] % 2000 == 0:
                        print(f"  ok={n_ok[0]} err={n_err[0]} rate={n_ok[0]/max(time.time()-t0,1)*60:.0f}/min", flush=True)
                return
            except Exception as e:
                if attempt == 4 and n_err[0] < 5:
                    print(f"ERRSAMPLE {type(e).__name__}: {str(e)[:250]}", flush=True)
                await asyncio.sleep(min(20, 2 * (attempt + 1)))
        async with lock:
            n_err[0] += 1

    async def run():
        os.makedirs(D, exist_ok=True)
        fout = open(OUT, "a")
        await asyncio.gather(*[one(w, fout) for w in work])
        print(f"DONE ok={n_ok[0]} err={n_err[0]} in {time.time()-t0:.0f}s -> {OUT}", flush=True)

    asyncio.run(run())


if __name__ == "__main__":
    main()
