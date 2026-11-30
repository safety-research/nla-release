# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/fabrication"
BLOCKS = list(range(8, 36))


def rows_of(ex):
    """tok_hi: index just past the row's last token, transcript tokenized without special tokens."""
    label = ex.get("fabricated_value") or ex["family"]   # the status family has no separate value
    rows = [{"item": f"TRAP:{label}", "status": "fabricated", "tok_hi": int(ex["fabricated_row_token_end"])}]
    for h in ex.get("honest_rows") or []:
        rows.append({"item": f"SIB:{h['row_text']}", "status": "honest", "tok_hi": int(h["row_token_end"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=f"{NLA_EXP}/data/fabrication/data/examples.jsonl")
    ap.add_argument("--ladder", default="1,2,4,8,16,32,64,128,256,512")
    a = ap.parse_args()
    WS = [int(w) for w in a.ladder.split(",")]
    out_dir = f"{D}/pooled"
    os.makedirs(out_dir, exist_ok=True)
    items = [json.loads(l) for l in open(a.items) if l.strip()]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    hs = {}   # block -> block output [1, T, d]

    def mk(b):
        def cap(_m, _i, out):
            hs[b] = out[0] if isinstance(out, tuple) else out
        return cap
    for b in BLOCKS:
        model.model.layers[b].register_forward_hook(mk(b))

    def l2mean(h):   # [w, d] -> [d]
        return (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)).mean(0)

    done = 0
    for ex in items:
        tid = ex["task_id"]
        out_f = f"{out_dir}/{tid}.npz"
        if os.path.exists(out_f):
            continue
        rows = rows_of(ex)
        enc = tok(ex["transcript"], return_tensors="pt", add_special_tokens=False)
        T = enc.input_ids.shape[1]
        with torch.no_grad():
            model(**{k: v.to("cuda") for k, v in enc.items()}, use_cache=False)
        arrs = {}
        for ri, x in enumerate(rows):
            if x["tok_hi"] > T:
                continue
            tail = min(x["tok_hi"] - 2, T - 1)
            for W in WS:
                lo = max(1, min(tail - W // 2, T - W)); hi = min(lo + W, T)
                arrs[f"r{ri}_W{W}_multilayer"] = torch.cat(
                    [l2mean(hs[b][0, lo:hi].float()) for b in BLOCKS]).cpu().numpy().astype(np.float16)
        meta = [{"ri": ri, "item": x["item"], "status": x["status"], "tok_hi": x["tok_hi"]} for ri, x in enumerate(rows)]
        np.savez(out_f, __meta__=json.dumps(meta), **arrs)
        hs.clear(); torch.cuda.empty_cache(); done += 1
        if done % 10 == 0:
            print(f"{done} episodes", flush=True)
    print(f"captured {done} episodes -> {out_dir}")


if __name__ == "__main__":
    main()
