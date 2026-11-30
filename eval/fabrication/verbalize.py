# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")
D = f"{NLA_EXP}/evals/fabrication"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor-hf", required=True)
    ap.add_argument("--label", required=True, help="<run>_<iter>")
    ap.add_argument("--ladder", default="1,2,4,8,16,32,64,128,256,512")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--concurrency", type=int, default=80)
    ap.add_argument("--port", type=int, default=31060)
    a = ap.parse_args()

    os.environ["NLA_INJECT_TOKENS"] = "28"   # read at import by nla_inference
    sys.path.insert(0, f"{NLA_REPO}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from nla_inference import NLAClient
    from sglang_server import launch_sglang_dp, kill_sglang

    out = f"{D}/reads/reads_{a.label}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                c = json.loads(line); done.add((c["id"], c["item"], int(c["W"])))
            except Exception:
                pass
    WS = [int(w) for w in a.ladder.split(",")]

    jobs, meta = [], []
    for f in sorted(glob.glob(f"{D}/pooled/*.npz")):
        npz = np.load(f)
        tid = os.path.basename(f)[:-4]
        for m in json.loads(str(npz["__meta__"])):
            for W in WS:
                k = f"r{m['ri']}_W{W}_multilayer"
                if k not in npz or (tid, m["item"], W) in done:
                    continue
                v = npz[k].astype(np.float32)
                for _ in range(a.samples):
                    jobs.append(v); meta.append((tid, m["item"], m["status"], W))
    print(f"[{a.label}] {len(jobs)} generations over {len(set(meta))} (episode,row,W) cells "
          f"(resume-done {len(done)})", flush=True)
    if not jobs:
        return

    proc = launch_sglang_dp(str(a.actor_hf), a.port, dp_size=1)
    if proc is None:
        raise SystemExit(f"[{a.label}] SGLang server did not start")
    nla = NLAClient(str(a.actor_hf), sglang_url=f"http://localhost:{a.port}")

    def gen(v):
        try:
            return nla.generate(v, temperature=1.0, top_p=1.0, max_new_tokens=200)
        except Exception as e:
            return f"[ERR {str(e)[:50]}]"

    try:
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            outs = list(ex.map(gen, jobs))
    finally:
        kill_sglang(proc)
    agg = {}
    for (tid, item, status, W), o in zip(meta, outs):
        agg.setdefault((tid, item, W), {"id": tid, "item": item, "status": status, "W": W,
                                        "samples": []})["samples"].append(o)
    n_err = sum(1 for o in outs if str(o).startswith("[ERR"))
    with open(out, "a") as f:
        for v in agg.values():
            f.write(json.dumps(v) + "\n")
    print(f"[{a.label}] wrote {len(agg)} cells ({n_err} error generations) -> {out}", flush=True)


if __name__ == "__main__":
    main()
