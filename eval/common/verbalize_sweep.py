# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse, asyncio, json, os, sys, time
import numpy as np
import requests

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")
sys.path.insert(0, f"{NLA_REPO}")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
# NLA_INJECT_TOKENS must be exported before the process starts: nla_inference reads it at import
from nla_inference import NLAClient            # noqa: E402
from sglang_server import launch_sglang_dp, kill_sglang  # noqa: E402

D = f"{NLA_EXP}/evals/"


def build_v(group, d, pi):
    """-> [4096] for single, [L*4096] for stack."""
    if group == "single":
        return d["l24win"][pi][-1].astype(np.float32)
    if group == "stack":
        return d["ml"][pi].reshape(-1).astype(np.float32)
    raise ValueError(group)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True,
                    help="cache name: <bench>, <bench>_multilayer, <bench>_multipos12 or <bench>_<TAG>")
    ap.add_argument("--group", required=True, choices=["single", "stack"],
                    help="single = last layer-24 activation (K=1), stack = the cached stack (K=12/28/29)")
    ap.add_argument("--manifest", required=True,
                    help='JSON list of {"id": <output stem>, "hf": <checkpoint dir>}')
    ap.add_argument("--port", type=int, default=31100, help="SGLang port (default 31100)")
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="max new tokens per verbalization (default 256)")
    ap.add_argument("--concurrency", type=int, default=48,
                    help="parallel requests (default 48)")
    ap.add_argument("--samples", type=int, default=1,
                    help="verbalizations per position (default 1; rows gain a 'sample' field when > 1)")
    args = ap.parse_args()
    K = int(os.environ.get("NLA_INJECT_TOKENS", "1"))
    print(f"[sweep] bench={args.bench} group={args.group} K={K}", flush=True)

    cache = torch.load(D + f"results/actcache_{args.bench}.pt", weights_only=False)  # holds numpy arrays
    items = cache["items"]
    lim = int(os.environ.get("SWEEP_LIMIT", "0"))
    if lim:
        items = dict(list(items.items())[:lim])
        print(f"[sweep] SWEEP_LIMIT={lim} -> {len(items)} items", flush=True)
    avs = json.load(open(args.manifest))
    outdir = D + f"results/sweep/{args.bench}" + os.environ.get("SWEEP_SUFFIX", "")
    os.makedirs(outdir, exist_ok=True)

    def done(av):
        p = f"{outdir}/{av['id']}.jsonl"
        return os.path.exists(p) and os.path.getsize(p) > 0

    def ready(av):
        ok = os.path.exists(av["hf"] + "/config.json")
        if not ok:
            print(f"  SKIP {av['id']}: hf not present yet ({av['hf']})", flush=True)
        return ok

    todo = [a for a in avs if ready(a) and not done(a)]
    if not todo:
        print("no checkpoints to do for this (bench,group) — all done or hf missing", flush=True)
        return

    URL = f"http://localhost:{args.port}"
    proc = launch_sglang_dp(todo[0]["hf"], args.port, dp_size=1)
    if proc is None:
        print("FATAL: sglang launch failed; exiting without writing outputs", flush=True)
        sys.exit(3)
    try:
        for ai, av in enumerate(todo):
            outp = f"{outdir}/{av['id']}.jsonl"
            if ai > 0:
                r = requests.post(f"{URL}/update_weights_from_disk",
                                  json={"model_path": av["hf"]}, timeout=900)
                print(f"  swap -> {av['id']}: {r.status_code} {r.text[:120]}", flush=True)
            recs = []
            for iid, d in items.items():
                for pi in range(len(d["positions"])):
                    v = build_v(args.group, d, pi)
                    for si in range(args.samples):
                        recs.append((iid, int(d["positions"][pi]), v, si))
            nla = NLAClient(av["hf"], sglang_url=URL)
            sem = asyncio.Semaphore(args.concurrency)

            async def one(r):
                async with sem:
                    try:
                        return await asyncio.to_thread(
                            nla.generate, r[2], extract_explanation=True,
                            temperature=1.0, max_new_tokens=args.max_new_tokens)
                    except Exception as ex:
                        return f"<err:{ex}>"

            async def run():
                # the default executor caps at min(32, cpu+4) threads, so size it to --concurrency
                from concurrent.futures import ThreadPoolExecutor as _TPE
                asyncio.get_running_loop().set_default_executor(_TPE(max_workers=args.concurrency))
                return await asyncio.gather(*[one(r) for r in recs])

            t0 = time.time()
            verbs = asyncio.run(run())
            tmp = outp + ".tmp"
            with open(tmp, "w") as f:
                for (iid, pos, _, si), vb in zip(recs, verbs):
                    row = {"id": iid, "position": pos}
                    if args.samples > 1:
                        row["sample"] = si
                    row["verbalization"] = vb
                    f.write(json.dumps(row) + "\n")
            os.replace(tmp, outp)
            nerr = sum(1 for v in verbs if isinstance(v, str) and v.startswith("<err:"))
            print(f"  {av['id']}: {len(recs)} verbs in {time.time()-t0:.0f}s, errs={nerr} -> {outp}", flush=True)
    finally:
        kill_sglang(proc)


if __name__ == "__main__":
    main()
