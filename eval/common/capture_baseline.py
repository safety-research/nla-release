# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json, os, random, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
LAYER = 24
MIN_POS = 32
BENCH = {
    "natlang": dict(path=D + "data/icnale_balanced_1k.jsonl", n_pos=5, max_tokens=512),
    "blog":    dict(path=D + "data/blog_authorship.jsonl",    n_pos=8, max_tokens=1024),
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in BENCH:
        sys.exit(f"usage: python capture_baseline.py <{'|'.join(BENCH)}>")
    bench = sys.argv[1]
    cfg = BENCH[bench]
    items = [json.loads(l) for l in open(cfg["path"]) if l.strip()]
    print(f"[cache {bench}] {len(items)} items, n_pos={cfg['n_pos']}, max_tok={cfg['max_tokens']}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()

    captured = {}
    def cap(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured[LAYER] = hs[0].float().cpu().numpy()  # [seq, 4096]
    hook = model.model.layers[LAYER].register_forward_hook(cap)

    rng = random.Random(0)
    cache = {}
    t0 = time.time()
    for n, e in enumerate(items):
        ids = tok(e["text"], add_special_tokens=True)["input_ids"][:cfg["max_tokens"]]
        T = len(ids)
        # capture_multilayer.py and capture_prefix_stream.py must sample positions with the same rule
        lo = min(MIN_POS, max(0, T - 1))
        cand = list(range(lo, T))
        k = min(cfg["n_pos"], len(cand))
        positions = sorted(rng.sample(cand, k)) if cand else []
        captured.clear()
        with torch.no_grad():
            model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
        l24 = captured[LAYER]
        cache[str(e["id"])] = {
            "positions": positions,
            "l24win": l24[positions][:, None].astype(np.float16),   # [n_pos,1,4096]
        }
        if (n + 1) % 50 == 0 or n + 1 == len(items):
            print(f"  {n+1}/{len(items)}  ({time.time()-t0:.0f}s)", flush=True)
    hook.remove()
    del model; torch.cuda.empty_cache()

    out = D + f"results/actcache_{bench}.pt"
    torch.save({"_meta": dict(bench=bench, n_pos=cfg["n_pos"], min_pos=MIN_POS, seed=0,
                              layer=LAYER, max_tokens=cfg["max_tokens"]), "items": cache}, out)
    print(f"wrote {out}  ({len(cache)} items)", flush=True)


if __name__ == "__main__":
    main()
