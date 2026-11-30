# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""sens_capture.py for one K = 29 checkpoint (attention pooling, supervised), whose pooler is SS_POOLER."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sens_capture import gated_concepts, HERE, MULTILAYER_BLOCKS, SITE, SITE_LAYER  # noqa: E402

NLA_REPO = os.environ.get("NLA_REPO", ".")


def main():
    data = torch.load(HERE / "concept_vectors_pairs64_qwen3_8b.pt", weights_only=False)
    words_all = data["words"]
    med = data["median_norms"]
    concepts = gated_concepts()
    print(f"{len(concepts)} gated concepts", flush=True)
    widx = {w: words_all.index(w) for w in concepts}
    vhat = {L: torch.nn.functional.normalize(data["vectors"][L].float(), dim=-1).cuda()
            for L in MULTILAYER_BLOCKS}

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16).cuda().eval()
    sys.path.insert(0, f"{NLA_REPO}")
    from nla.anchor_prefix_pooler import AnchorPrefixPooler as _APP
    apool = _APP.load(os.environ["SS_POOLER"]).cuda().float().eval()
    print(f"[attnpool] pooler tau={float(apool.tau.detach()):.3f}", flush=True)

    cfile = os.environ.get("SS_CARRIERS", str(HERE / "fineweb_carriers48.jsonl"))
    carriers = [json.loads(l) for l in open(cfile)]
    print(f"{len(carriers)} carriers", flush=True)

    st = {"layers": {}, "alpha": 0.0}

    def mk(L):
        def hook(mod, inp, out):
            if L not in st["layers"]:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[0] = (h[0].float() + st["alpha"] * med[L] * st["layers"][L]).to(h.dtype)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return hook

    captured = {}

    def mkcap(L):
        def cap(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[L] = hs[0].detach().float().cpu()
        return cap

    for L in MULTILAYER_BLOCKS:
        model.model.layers[L].register_forward_hook(mk(L))     # steer first
        model.model.layers[L].register_forward_hook(mkcap(L))  # then capture (sees steered)

    def run(ids):
        captured.clear()
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        return dict(captured)

    out = {}
    alphas = [float(x) for x in os.environ["SS_ALPHAS"].split(",")]
    for ci, w in enumerate(concepts):
        wi = widx[w]
        for p in carriers:
            ids = torch.tensor(tok(p["prompt"], add_special_tokens=True).input_ids,
                               device="cuda").unsqueeze(0)
            pf = ids.shape[1] - 1
            for alpha in alphas:
                st["alpha"] = alpha
                st["layers"] = {SITE_LAYER: vhat[SITE_LAYER][wi]}
                acts = run(ids)
                _stream = acts[24][: pf + 1].float().cuda()
                with torch.no_grad():
                    _z = apool(_stream.unsqueeze(0),
                               torch.tensor([pf + 1], device="cuda"),
                               _stream[-1].unsqueeze(0))[0].cpu()
                out[(w, alpha, p["pid"], SITE)] = {
                    "stack": np.concatenate(
                        [np.stack([acts[L][pf].half().numpy() for L in MULTILAYER_BLOCKS]),
                         _z.half().numpy()[None]], axis=0)}          # [29, 4096]
        if (ci + 1) % 10 == 0:
            print(f"{ci + 1}/{len(concepts)} concepts", flush=True)

    capout = os.environ.get("SS_CAPOUT", str(HERE / "sens_captures.pt"))
    torch.save({"carriers": [p["pid"] for p in carriers], "bundles": out}, capout)
    print(f"wrote {capout} ({len(out)} bundles)", flush=True)


if __name__ == "__main__":
    main()
