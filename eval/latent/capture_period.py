# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
LAYER = 24
N_POS = 4
MAXTOK = 2100
LATE_WINDOW = 512


def main():
    rows = [json.loads(l) for l in open(D + "data/period.jsonl") if l.strip()]
    print(f"[period cache] {len(rows)} excerpts", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    captured = {}
    def cap(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured[LAYER] = hs[0].float().cpu().numpy()  # [seq, 4096]
    hook = model.model.layers[LAYER].register_forward_hook(cap)
    rng = random.Random(0); cache = {}; t0 = time.time()   # one RNG over the corpus, in file order
    for n, r in enumerate(rows):
        ids = tok(r["text"], add_special_tokens=True)["input_ids"][:MAXTOK]
        T = len(ids)
        lo = max(32, T - LATE_WINDOW)
        cand = list(range(lo, T))
        positions = sorted(rng.sample(cand, min(N_POS, len(cand)))) if cand else [T - 1]
        captured.clear()
        with torch.no_grad():
            model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
        cache[r["id"]] = {"positions": positions,
                          "l24win": captured[LAYER][positions][:, None].astype(np.float16)}   # [n_pos,1,4096]
        if (n + 1) % 100 == 0 or n + 1 == len(rows):
            print(f"  {n+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    hook.remove()
    del model; torch.cuda.empty_cache()
    os.makedirs(D + "results", exist_ok=True)
    torch.save({"_meta": dict(bench="period", layer=LAYER, n_pos=N_POS), "items": cache},
               D + "results/actcache_period.pt")
    print(f"wrote actcache_period.pt ({len(cache)})", flush=True)


if __name__ == "__main__":
    main()
