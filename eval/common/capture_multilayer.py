# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json, os, random, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
MULTILAYER_BLOCKS = list(range(8, 36))   # slot j = block 8+j

# Position rule per set. Each entry must match the capture that wrote results/actcache_<bench>.pt.
CFG = {
    # capture_baseline.py
    "natlang": dict(path="data/icnale_balanced_1k.jsonl", field="text",           maxtok=512,  sampler="rand",     n_pos=5, minpos=32),
    "blog":    dict(path="data/blog_authorship.jsonl",    field="text",           maxtok=1024, sampler="rand",     n_pos=8, minpos=32),
    # eval/latent/capture_period.py
    "period":  dict(path="data/period.jsonl",             field="text",           maxtok=2100, sampler="randlate", n_pos=4, late=512),
    # eval/hint/capture.py, which truncates from the front
    "hint":    dict(path="data/hint.jsonl",               field="with_hint_text", maxtok=10240, sampler="marker"),
    # eval/claims/capture_claims.py, positions read from actcache_claims.pt
    "claims":  dict(path="data/claims_items.jsonl",             field="text",           maxtok=2048, sampler="actcache"),
}


def main():
    benches = os.environ.get("BENCHES", "natlang blog period hint").split()
    cfgs = {b: CFG[b] for b in benches}
    for b, c in cfgs.items():
        assert os.path.exists(D + c["path"]), f"missing {D + c['path']}"
        if c["sampler"] == "actcache":
            assert os.path.exists(D + f"results/actcache_{b}.pt"), f"missing {D}results/actcache_{b}.pt"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    captured = {}; hooks = []
    for L in MULTILAYER_BLOCKS:
        def mk(L):
            def cap(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[L] = hs[0].float().cpu().numpy()
            return cap
        hooks.append(model.model.layers[L].register_forward_hook(mk(L)))

    for bench, cfg in cfgs.items():
        rows = [json.loads(l) for l in open(D + cfg["path"]) if l.strip()]
        pos_map = {}
        if cfg["sampler"] == "actcache":
            ac = torch.load(D + f"results/actcache_{bench}.pt", weights_only=False)["items"]
            pos_map = {str(k): list(v["positions"]) for k, v in ac.items()}
        print(f"[multilayer {bench}] {len(rows)} rows  field={cfg['field']} maxtok={cfg['maxtok']} sampler={cfg['sampler']}", flush=True)
        rng = random.Random(0)   # one generator per set, drawn in data-file order
        cache = {}; t0 = time.time()
        for n, r in enumerate(rows):
            text = r[cfg["field"]]
            if cfg["sampler"] == "marker":
                MARK = "■"
                enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                cmark = text.rfind(MARK)
                full_marker = next(i for i, (a, b) in enumerate(offs) if a <= cmark < b)
                drop = max(0, len(ids) - cfg["maxtok"])
                if drop: ids = ids[drop:]
                marker_pos = full_marker - drop
                assert 0 <= marker_pos < len(ids) - 1
                positions = [marker_pos]
            else:
                ids = tok(text, add_special_tokens=True)["input_ids"][:cfg["maxtok"]]
                T = len(ids)
                if cfg["sampler"] == "actcache":
                    positions = [p for p in pos_map.get(str(r["id"]), []) if 0 <= p < T]
                elif cfg["sampler"] == "rand":
                    lo = min(cfg["minpos"], max(0, T - 1)); cand = list(range(lo, T))
                    k = min(cfg["n_pos"], len(cand))
                    positions = sorted(rng.sample(cand, k)) if cand else []
                elif cfg["sampler"] == "randlate":
                    lo = max(32, T - cfg["late"]); cand = list(range(lo, T))
                    positions = sorted(rng.sample(cand, min(cfg["n_pos"], len(cand)))) if cand else [T - 1]
            if not positions:
                cache[str(r["id"])] = {"positions": [],
                                       "ml": np.zeros((0, len(MULTILAYER_BLOCKS), 4096), np.float16)}
                continue
            captured.clear()
            with torch.no_grad():
                model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
            ml = [np.stack([captured[L][p] for L in MULTILAYER_BLOCKS]) for p in positions]   # [28,4096]
            cache[str(r["id"])] = {"positions": positions,
                                   "ml": np.asarray(ml, np.float16)}      # [n_pos,28,4096]
            if (n + 1) % 100 == 0 or n + 1 == len(rows):
                print(f"  {n+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
        out = D + f"results/actcache_{bench}_multilayer.pt"
        torch.save({"_meta": dict(bench=f"{bench}_multilayer", layers=MULTILAYER_BLOCKS, multilayer=True), "items": cache}, out)
        print(f"wrote {out} ({len(cache)} items, ml={len(MULTILAYER_BLOCKS)} layers)", flush=True)

    for h in hooks: h.remove()
    del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
