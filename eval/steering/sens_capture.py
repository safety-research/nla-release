# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""bundles[(concept, alpha, pid, cell)] = {"v24": [4096] (cell bl12 only), "stack": [28, 4096]}, fp16."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
MULTILAYER_BLOCKS = list(range(8, 36))
SITE, SITE_LAYER = "bl12", 12


def gated_concepts():
    d = json.load(open(Path(__file__).resolve().parent / "gated_concepts.json"))
    return sorted(d["concepts"])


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

    cfile = os.environ.get("SS_CARRIERS", str(HERE / "fineweb_carriers48.jsonl"))
    carriers = [json.loads(l) for l in open(cfile)]
    print(f"{len(carriers)} carriers", flush=True)

    st = {"layers": {}, "alpha": 0.0, "pos": None}

    def mk(L):
        def hook(mod, inp, out):
            if L not in st["layers"]:
                return out
            h = out[0] if isinstance(out, tuple) else out
            v = st["layers"][L]
            if st["pos"] is None:
                h = h.clone()
                h[0] = (h[0].float() + st["alpha"] * med[L] * v).to(h.dtype)
            else:
                p = st["pos"]
                h = h.clone()
                h[0, p] = (h[0, p].float() + st["alpha"] * med[L] * v).to(h.dtype)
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
            T = ids.shape[1]
            pf = T - 1
            widths = [int(x) for x in os.environ.get("SS_WIDTHS", "").split(",") if x]
            if widths:
                # steers position T-w only; "stack" is the plain mean over [T-w .. T-1], read as one position
                for alpha in alphas:
                    for w_ in widths:
                        ps_ = T - w_
                        st["alpha"] = alpha
                        st["pos"] = ps_
                        st["layers"] = {SITE_LAYER: vhat[SITE_LAYER][wi]}
                        acts = run(ids)
                        out[(w, alpha, p["pid"], f"ws{w_}")] = {
                            "stack": np.stack([acts[L][ps_:].mean(0).half().numpy()
                                               for L in MULTILAYER_BLOCKS])}
                continue
            for alpha in alphas:
                st["alpha"] = alpha
                st["pos"] = None
                st["layers"] = {SITE_LAYER: vhat[SITE_LAYER][wi]}
                acts = run(ids)
                out[(w, alpha, p["pid"], SITE)] = {
                    "v24": acts[24][pf].half().numpy(),
                    "stack": np.stack([acts[L][pf].half().numpy() for L in MULTILAYER_BLOCKS])}
        if (ci + 1) % 10 == 0:
            print(f"{ci + 1}/{len(concepts)} concepts", flush=True)

    capout = os.environ.get("SS_CAPOUT", str(HERE / "sens_captures.pt"))
    torch.save({"carriers": [p["pid"] for p in carriers], "bundles": out}, capout)
    print(f"wrote {capout} ({len(out)} bundles)", flush=True)


if __name__ == "__main__":
    main()
