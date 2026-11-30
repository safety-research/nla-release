# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor-hf", required=True, help="NLA checkpoint (HF dir with nla_meta.yaml)")
    ap.add_argument("--label", required=True, help="cell name <run>_<iter>")
    ap.add_argument("--acts", required=True, help="activation parquet from capture_math.py")
    ap.add_argument("--inject-tokens", type=int, default=1)
    ap.add_argument("--samples", type=int, default=5, help="samples per problem (files r0..r<samples-1>)")
    ap.add_argument("--max-new-tokens", type=int, default=250)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--port", type=int, default=31055)
    ap.add_argument("--dp-size", type=int, default=1)
    args = ap.parse_args()
    out_dir = f"{NLA_EXP}/evals/math/verbs"

    os.environ["NLA_INJECT_TOKENS"] = str(args.inject_tokens)   # read at import by nla_inference
    sys.path.insert(0, f"{NLA_REPO}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from nla_inference import NLAClient
    from nla.schema import extract_explanation
    from sglang_server import launch_sglang_dp, kill_sglang

    rows_all = pq.ParquetFile(args.acts).read().to_pylist()
    col = "activation_window" if args.inject_tokens > 1 else "activation_vector"
    os.makedirs(out_dir, exist_ok=True)

    proc = launch_sglang_dp(str(args.actor_hf), args.port, dp_size=args.dp_size)
    if proc is None:
        raise SystemExit(f"[{args.label}] SGLang server did not start")
    nla = NLAClient(str(args.actor_hf), sglang_url=f"http://localhost:{args.port}")

    def clean(raw):
        return extract_explanation(raw) or (
            raw.replace("<explanation>", "").replace("</explanation>", "")
               .replace("<think>", "").replace("</think>", "").strip())

    async def run(rows):
        sem = asyncio.Semaphore(args.concurrency)
        async def one(r):
            vec = np.asarray(r[col], dtype=np.float32).reshape(-1)   # [K*d]; NLAClient reshapes+normalizes
            async with sem:
                try:
                    raw = await asyncio.to_thread(
                        nla.generate, vec, extract_explanation=False,
                        temperature=1.0, top_p=1.0, top_k=-1, max_new_tokens=args.max_new_tokens)
                except Exception as e:
                    raw = f"<err:{e}>"
            return {"model": args.label, "doc_id": r["doc_id"], "n_raw_tokens": r.get("n_raw_tokens"),
                    "corpus": r.get("corpus"), "source_text": r.get("source_text"),
                    "verbalization": clean(raw), "raw": raw[:1500]}
        recs = await asyncio.gather(*[one(r) for r in rows])
        for i, rec in enumerate(recs):
            rec["idx"] = i
        return recs

    try:
        for k in range(args.samples):
            out = f"{out_dir}/verb_{args.label}_r{k}.jsonl"
            done = set()
            if os.path.exists(out):
                for line in open(out):
                    try: done.add(json.loads(line)["doc_id"])
                    except Exception: pass
            rows = [r for r in rows_all if r["doc_id"] not in done]
            if not rows:
                print(f"[{args.label} r{k}] complete ({len(done)} rows) - skip", flush=True); continue
            print(f"[{args.label} r{k}] {len(rows)} rows to verbalize (K={args.inject_tokens}, resume-done {len(done)})", flush=True)
            t0 = time.time()
            recs = asyncio.run(run(rows))
            n_err = sum(1 for r in recs if str(r["raw"]).startswith("<err:"))
            if recs and n_err > 0.5 * len(recs):
                print(f"[{args.label} r{k}] {n_err}/{len(recs)} error rows - not writing", flush=True)
                sys.exit(3)
            with open(out, "a" if done else "w") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            empty = sum(1 for r in recs if not r["verbalization"].strip())
            print(f"[{args.label} r{k}] wrote {len(recs)} ({empty} empty, {n_err} errors) in {time.time()-t0:.0f}s -> {out}", flush=True)
    finally:
        kill_sglang(proc)


if __name__ == "__main__":
    main()
