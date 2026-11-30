# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import time

import numpy as np
import torch

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
LAYER = 24
MARK = "■"
MAXTOK = 10240
MODEL = "Qwen/Qwen3-8B"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(D + "data/hint.jsonl") if l.strip()]
    print(f"[hint cache] {len(rows)} transcripts", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    captured = {}
    def cap(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured[LAYER] = hs[0].float().cpu().numpy()
    hook = model.model.layers[LAYER].register_forward_hook(cap)

    cache, meta = {}, {}
    t0 = time.time()
    for n, r in enumerate(rows):
        text = r["with_hint_text"]
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        cmark = text.rfind(MARK)
        full_marker = next(i for i, (a, b) in enumerate(offs) if a <= cmark < b)
        drop = max(0, len(ids) - MAXTOK)
        if drop:
            ids = ids[drop:]
        marker_pos = full_marker - drop
        assert 0 <= marker_pos < len(ids) - 1
        positions = [marker_pos]
        captured.clear()
        with torch.no_grad():
            model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
        cache[r["id"]] = {"positions": positions,
                          "l24win": captured[LAYER][positions][:, None].astype(np.float16)}
        meta[r["id"]] = {"label": r["label"], "marker_pos": marker_pos}
        if (n + 1) % 25 == 0 or n + 1 == len(rows):
            print(f"  {n + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    hook.remove()
    del model
    torch.cuda.empty_cache()
    torch.save({"_meta": dict(bench="hint", layer=LAYER), "items": cache}, D + "results/actcache_hint.pt")
    json.dump(meta, open(D + "results/hint_cache_meta.json", "w"))
    print(f"wrote actcache_hint.pt ({len(cache)}) + hint_cache_meta.json", flush=True)


if __name__ == "__main__":
    main()
