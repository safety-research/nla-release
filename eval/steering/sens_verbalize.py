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
import requests

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")
sys.path.insert(0, f"{NLA_REPO}")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import torch  # noqa: E402
from sglang_server import launch_sglang_dp, kill_sglang  # noqa: E402

HERE = Path(f"{NLA_EXP}/evals/steering")

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--concurrency", type=int, default=192)
ap.add_argument("--reads", type=int, default=3)
ap.add_argument("--max-new-tokens", type=int, default=250)
ap.add_argument("--avs", nargs="+", required=True,
                help="checkpoint ids from the manifest (all with the same K)")
ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "checkpoints.json"))
a = ap.parse_args()

MANIFEST = json.load(open(a.manifest))
missing = [x for x in a.avs if x not in MANIFEST]
assert not missing, f"ids not in {a.manifest}: {missing}"
multipos = [x for x in a.avs if MANIFEST[x]["family"] == "multipos"]
if multipos:
    raise SystemExit("[sens] the steering captures hold no multi-position read; "
                     f"cannot verbalize {multipos}")


def ckpt_dir(av_id):
    hf = os.path.expandvars(MANIFEST[av_id]["hf"])
    if os.path.isdir(hf):
        return hf
    from huggingface_hub import snapshot_download
    return snapshot_download(hf)


def family(av_id):
    return MANIFEST[av_id]["family"]


SS_CELLS = set(os.environ.get("SS_CELLS", "").split(",")) - {""}

C = torch.load(os.environ.get("SS_CAPS", str(HERE / "sens_captures.pt")), weights_only=False)
B = C["bundles"]
(HERE / "sens_verbs").mkdir(parents=True, exist_ok=True)


def inputs_for(av_id):
    isbase = family(av_id) == "baseline"
    key = "v24" if isbase else "stack"
    rl = os.environ.get("SS_READLAYER")
    for (w, alpha, pid, cell), b in B.items():
        if SS_CELLS and cell not in SS_CELLS:
            continue
        if isbase and rl:
            # SS_READLAYER=L feeds the baseline block L (stack row L-8) instead of block 24
            v = b["stack"][int(rl) - 8]
        else:
            v = b[key]
        yield (w, alpha, pid, cell, v.astype(np.float32).reshape(-1))


URL = f"http://127.0.0.1:{a.port}"


def serve_and_run(av_ids, K):
    os.environ["NLA_INJECT_TOKENS"] = str(K)
    from nla_inference import NLAClient   # reads NLA_INJECT_TOKENS at import
    proc = launch_sglang_dp(ckpt_dir(av_ids[0]), a.port, dp_size=1)
    if proc is None:
        raise SystemExit("[sens] SGLang server did not start")
    try:
        print(f"[sens] K={K} server up", flush=True)
        for ai, av_id in enumerate(av_ids):
            outp = HERE / "sens_verbs" / f"{av_id}{os.environ.get('SS_OUTSUF', '')}.jsonl"
            if outp.exists() and outp.stat().st_size > 0:
                print(f"[sens] {av_id} exists — skip", flush=True)
                continue
            if ai > 0:
                r = requests.post(f"{URL}/update_weights_from_disk",
                                  json={"model_path": ckpt_dir(av_id)}, timeout=900)
                print(f"[sens] swap -> {av_id}: {r.status_code}", flush=True)
            nla = NLAClient(ckpt_dir(av_id), sglang_url=URL)
            recs = [(w, al, pid, cell, v) for (w, al, pid, cell, v) in inputs_for(av_id)
                    for _ in range(a.reads)]
            reps = []
            k = 0
            prev = None
            for r_ in recs:
                key = r_[:4]
                k = k + 1 if key == prev else 0
                prev = key
                reps.append(k)
            sem = asyncio.Semaphore(a.concurrency)

            async def one(r_):
                async with sem:
                    try:
                        return await asyncio.to_thread(
                            nla.generate, r_[4], extract_explanation=True,
                            temperature=1.0, max_new_tokens=a.max_new_tokens)
                    except Exception as ex:
                        return f"<err:{ex}>"

            async def run():
                from concurrent.futures import ThreadPoolExecutor as _TPE
                asyncio.get_running_loop().set_default_executor(
                    _TPE(max_workers=a.concurrency))
                return await asyncio.gather(*[one(r_) for r_ in recs])

            t0 = time.time()
            verbs = asyncio.run(run())
            tmp = str(outp) + ".tmp"
            with open(tmp, "w") as f:
                for (w, al, pid, cell, _), rep, vb in zip(recs, reps, verbs):
                    f.write(json.dumps({"concept": w, "alpha": al, "pid": pid,
                                        "cell": cell, "rep": rep,
                                        "verbalization": vb}) + "\n")
            os.replace(tmp, outp)
            nerr = sum(1 for v in verbs if isinstance(v, str) and v.startswith("<err:"))
            print(f"[sens] {av_id}: {len(recs)} reads in {time.time()-t0:.0f}s "
                  f"errs={nerr}", flush=True)
    finally:
        kill_sglang(proc)


Ks = {int(MANIFEST[x]["K"]) for x in a.avs}
assert len(Ks) == 1, f"--avs must share one K, got {Ks}"
serve_and_run(a.avs, K=Ks.pop())
print("[sens] all done", flush=True)
