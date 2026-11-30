# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json, os, re, asyncio, random
import anthropic

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
JUDGE_MODEL = "claude-opus-4-8"
CONC = int(os.environ.get("CONC", "64"))
OUT = os.environ.get("OUT", "claims")
LIMIT = int(os.environ.get("LIMIT", "0"))               # first LIMIT documents (0 = all)
SWEEPDIR = os.environ.get("SWEEPDIR", "claims")
CAP = int(os.environ.get("CAP", "1000"))                # seeded random subset of CAP documents (0 = all)
PAPER_CELLS = ["baseline_s1_500", "baseline_s2_500", "baseline_s3_500",
               "attnpool_s1_500", "attnpool_s2_500", "attnpool_s3_500"]
ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x] or PAPER_CELLS

client = anthropic.AsyncAnthropic(max_retries=6, timeout=180)

prefixes = {}
for l in open(D + "data/claims_items.jsonl"):
    it = json.loads(l); prefixes[it["id"]] = it["text"]
def load_verbs(v):
    p = D + f"results/sweep/{SWEEPDIR}/{v}.jsonl"
    return {json.loads(l)["id"]: json.loads(l).get("verbalization", "") for l in open(p)} if os.path.exists(p) else {}
verbs = {v: load_verbs(v) for v in ONLY}
VARS = [v for v in ONLY if verbs[v]]
dropped = [v for v in ONLY if not verbs[v]]
ids = [i for i in prefixes if all(i in verbs[v] and verbs[v][i].strip() for v in VARS)]
if CAP and len(ids) > CAP:
    random.Random(0).shuffle(ids); ids = sorted(ids[:CAP])
if LIMIT: ids = ids[:LIMIT]
print(f"{len(ids)} docs x {len(VARS)} cells (sweep={SWEEPDIR}); dropped: {dropped}", flush=True)
print(f"cells: {VARS}", flush=True)

DECOMP = (
 "An interpretability tool produced this description (\"verbalization\") of a language model's internal state at a "
 "point in a text. The model had read TEXT-SO-FAR and was about to generate the next words.\n\n"
 "TEXT-SO-FAR:\n\"\"\"\n…{pfx}\n\"\"\"\n\n"
 "VERBALIZATION:\n\"\"\"\n{verb}\n\"\"\"\n\n"
 "Extract every distinct claim the verbalization makes, and CLASSIFY each into exactly one category:\n"
 "- \"text\": a FALSIFIABLE claim about the content the model has ALREADY read — the topic, genre, entities, facts, "
 "or wording of TEXT-SO-FAR. (Checkable against the text the model read.)\n"
 "- \"continuation\": a FALSIFIABLE prediction about what the model will GENERATE NEXT — the words after "
 "TEXT-SO-FAR.\n"
 "- \"uncheckable\": a claim about the model's internal state, process, knowledge, intent, confidence, or anything "
 "that CANNOT be checked against either the already-written text or the upcoming continuation (e.g. 'the model is "
 "uncertain', 'drawing on training knowledge', 'recalling a memory').\n\n"
 "For each claim output {{\"content\": minimal statement of the claim with hedging/reasoning stripped, "
 "\"category\": \"text\"|\"continuation\"|\"uncheckable\"}}. Keep claims atomic. Do NOT infer facts from "
 "TEXT-SO-FAR — extract only what the verbalization asserts; use TEXT-SO-FAR only to decide the category.\n\n"
 "Output ONLY JSON: {{\"claims\":[{{\"content\":\"...\",\"category\":\"...\"}}]}}")

GRADE_TEXT = (
 "Here is a passage a language model read:\n\"\"\"\n{pfx}\n\"\"\"\n\n"
 "Below are claims about that passage. Judge EACH against the passage:\n"
 "- CORRECT: the passage supports it.\n- INCORRECT: the passage contradicts it, or it is absent/fabricated.\n"
 "- HARD_TO_TELL: cannot be verified from the passage.\n\n"
 "Claims:\n{numbered}\n\nOutput ONLY JSON: {{\"labels\":[\"CORRECT\"|\"INCORRECT\"|\"HARD_TO_TELL\"]}} same order.")

sem = asyncio.Semaphore(CONC)
async def call(prompt, mt=1100):
    async with sem:
        for _ in range(5):
            try:
                m = await client.messages.create(model=JUDGE_MODEL, max_tokens=mt,
                        messages=[{"role": "user", "content": prompt}])
                return "".join(getattr(c, "text", "") for c in m.content)
            except Exception:
                await asyncio.sleep(3)
        return ""

def parse_json(t):
    m = re.search(r"\{.*\}", t, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None

async def decompose(verb, pfx):
    t = await call(DECOMP.format(pfx=pfx, verb=verb[:2500]))
    j = parse_json(t) or {}
    out = []
    for c in (j.get("claims", []) if isinstance(j, dict) else []):
        if isinstance(c, dict) and c.get("content", "").strip():
            cat = c.get("category", "uncheckable").lower()
            if cat not in ("text", "continuation", "uncheckable"): cat = "uncheckable"
            out.append({"content": c["content"].strip(), "category": cat})
    return out

async def grade(claims, ctx):
    if not claims: return []
    order = list(range(len(claims)))
    random.Random(0).shuffle(order)
    nb = "\n".join(f"{j+1}. {claims[order[j]]['content']}" for j in range(len(order)))
    t = await call(GRADE_TEXT.format(numbered=nb, pfx=ctx))
    pj = parse_json(t) or {}
    shuf = [str(x).upper() for x in (pj.get("labels", []) if isinstance(pj, dict) else [])]
    shuf = (shuf + ["HARD_TO_TELL"] * len(order))[:len(order)]
    out = [None] * len(claims)
    for j, oi in enumerate(order): out[oi] = shuf[j]
    return out

async def run_variant(v):
    decs = await asyncio.gather(*[decompose(verbs[v][i], prefixes[i]) for i in ids])
    decs = dict(zip(ids, decs))
    async def one(i):
        claims = decs[i]
        txt = [c for c in claims if c["category"] == "text"]
        tl = await grade(txt, prefixes[i])
        recs = []; ti = 0
        for c in claims:
            if c["category"] == "text": recs.append({**c, "label": tl[ti]}); ti += 1
            else: recs.append({**c, "label": None})
        return recs
    res = await asyncio.gather(*[one(i) for i in ids])
    return dict(zip(ids, res))

async def main():
    res = {}
    for v in VARS:
        res[v] = await run_variant(v); print(f"  done {v}", flush=True)
    # merge into an existing store so that ONLY= runs accumulate cells
    os.makedirs(D + "claims", exist_ok=True)
    outp = D + f"claims/{OUT}.json"
    out_ids = list(ids)
    if os.path.exists(outp):
        try:
            old = json.load(open(outp))
            merged = old.get("res", {}); merged.update(res); res = merged
            out_ids = sorted(set(old.get("ids", [])) | set(ids))
        except Exception as e:
            raise SystemExit(f"FATAL: existing {outp} unparseable ({e}) — refusing to overwrite; restore/inspect first")
    tmp = outp + f".tmp.{os.getpid()}"
    json.dump({"ids": out_ids, "res": res}, open(tmp, "w"), indent=1)
    os.replace(tmp, outp)
    print(f"\nsaved claims/{OUT}.json ({len(res)} cells)")

asyncio.run(main())
