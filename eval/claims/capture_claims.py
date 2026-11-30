# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json, os, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
BENCH = "claims"
LAYER = 24
MAXTOK = 2048


def main():
    rows = [json.loads(l) for l in open(D + "data/claims_items.jsonl") if l.strip()]
    print(f"[cache {BENCH}] {len(rows)} rows, maxtok={MAXTOK}", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    captured = {}
    def cap(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured[LAYER] = hs[0].float().cpu().numpy()
    hook = model.model.layers[LAYER].register_forward_hook(cap)
    cache = {}; t0 = time.time()
    for n, r in enumerate(rows):
        ids = tok(r["text"], add_special_tokens=True)["input_ids"][:MAXTOK]
        T = len(ids)
        positions = [max(0, T - 1)]
        captured.clear()
        with torch.no_grad():
            model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
        cache[r["id"]] = {"positions": positions,
                          "l24win": captured[LAYER][positions][:, None].astype(np.float16)}
        if (n + 1) % 100 == 0 or n + 1 == len(rows):
            print(f"  {n+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    hook.remove()
    del model; torch.cuda.empty_cache()
    os.makedirs(D + "results", exist_ok=True)
    torch.save({"_meta": dict(bench=BENCH, layer=LAYER, n_pos=1), "items": cache},
               D + f"results/actcache_{BENCH}.pt")
    print(f"wrote results/actcache_{BENCH}.pt ({len(cache)} items)", flush=True)


if __name__ == "__main__":
    main()
