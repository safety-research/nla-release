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
PART_ITEMS = 400   # bounds memory

# Position rules must equal those of capture_multilayer.py, so the streams join its stacks item by item.
CFG = {
    "natlang": dict(path="data/icnale_balanced_1k.jsonl", field="text",           maxtok=512,  sampler="rand",     n_pos=5, minpos=32),
    "blog":    dict(path="data/blog_authorship.jsonl",    field="text",           maxtok=1024, sampler="rand",     n_pos=8, minpos=32),
    "period":  dict(path="data/period.jsonl",             field="text",           maxtok=2100, sampler="randlate", n_pos=4, late=512),
    "hint":    dict(path="data/hint.jsonl",               field="with_hint_text", maxtok=10240, sampler="marker"),
    "claims":  dict(path="data/claims_items.jsonl",             field="text",           maxtok=2048, sampler="actcache",
                    src="results/actcache_claims_multilayer.pt"),
}


def main():
    benches = os.environ.get("BENCHES", "natlang blog period hint").split()
    cfgs = {b: CFG[b] for b in benches}
    for b, c in cfgs.items():
        assert os.path.exists(D + c["path"]), f"missing {D + c['path']}"
        if c["sampler"] == "actcache":
            assert os.path.exists(D + c["src"]), f"missing {D + c['src']}"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    captured = {}

    def cap(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured["l24"] = hs[0].float().cpu().numpy()

    h = model.model.layers[24].register_forward_hook(cap)

    for bench, cfg in cfgs.items():
        rows = [json.loads(l) for l in open(D + cfg["path"]) if l.strip()]
        print(f"[prefix-stream {bench}] {len(rows)} rows field={cfg['field']} "
              f"maxtok={cfg['maxtok']} sampler={cfg['sampler']}", flush=True)
        rng = random.Random(0)  # one generator per set, data-file order, as in capture_multilayer.py
        src_pos = {}
        if cfg["sampler"] == "actcache":
            _src = torch.load(D + cfg["src"], weights_only=False)["items"]
            src_pos = {str(i): list(e["positions"]) for i, e in _src.items()}
            print(f"  actcache sampler: {len(src_pos)} items from {cfg['src']}", flush=True)
        cache = {}
        part = 0

        def flush(force=False):
            nonlocal cache, part
            if not cache or (len(cache) < PART_ITEMS and not force):
                return
            out = D + f"results/actcache_{bench}_l24stream_p{part:02d}.pt"
            torch.save({"_meta": dict(bench=f"{bench}_l24stream", layer=24),
                        "items": cache}, out)
            print(f"  flushed {len(cache)} items -> {out}", flush=True)
            cache = {}
            part += 1
        t0 = time.time()
        for n, r in enumerate(rows):
            text = r[cfg["field"]]
            if cfg["sampler"] == "marker":
                MARK = "■"
                enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                cmark = text.rfind(MARK)
                full_marker = next(i for i, (a, b) in enumerate(offs) if a <= cmark < b)
                drop = max(0, len(ids) - cfg["maxtok"])
                if drop:
                    ids = ids[drop:]
                marker_pos = full_marker - drop
                assert 0 <= marker_pos < len(ids) - 1
                positions = [marker_pos]
            else:
                ids = tok(text, add_special_tokens=True)["input_ids"][:cfg["maxtok"]]
                T = len(ids)
                if cfg["sampler"] == "rand":
                    lo = min(cfg["minpos"], max(0, T - 1))
                    cand = list(range(lo, T))
                    k = min(cfg["n_pos"], len(cand))
                    positions = sorted(rng.sample(cand, k)) if cand else []
                elif cfg["sampler"] == "randlate":
                    lo = max(32, T - cfg["late"])
                    cand = list(range(lo, T))
                    positions = sorted(rng.sample(cand, min(cfg["n_pos"], len(cand)))) if cand else [T - 1]
                elif cfg["sampler"] == "actcache":
                    positions = src_pos.get(str(r["id"]), [])
                    assert all(p < T for p in positions), \
                        f"{bench}/{r['id']}: stored positions {positions} beyond T={T} (tokenization mismatch)"
            if not positions:
                cache[str(r["id"])] = {"positions": [],
                                       "l24stream": np.zeros((0, 4096), np.float16)}
                continue
            captured.clear()
            with torch.no_grad():
                model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0),
                      use_cache=False)
            keep = max(positions) + 1
            cache[str(r["id"])] = {"positions": positions,
                                   "l24stream": captured["l24"][:keep].astype(np.float16)}
            flush()
            if (n + 1) % 100 == 0 or n + 1 == len(rows):
                print(f"  {n+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
        flush(force=True)
        print(f"[prefix-stream {bench}] done ({part} parts)", flush=True)

    h.remove()


if __name__ == "__main__":
    main()
