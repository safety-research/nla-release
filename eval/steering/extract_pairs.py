# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concepts import CONCEPTS  # noqa: E402

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
N_LAYERS = 36
# select by pair index k < MAXPAIRS, so the vectors do not depend on how many pairs the file holds
MAXPAIRS = 64
OUT = HERE / "concept_vectors_pairs64_qwen3_8b.pt"


def main():
    pairs = defaultdict(list)
    for l in open(HERE / "pairs_opus48.jsonl"):
        r = json.loads(l)
        if r["k"] < MAXPAIRS:
            pairs[r["concept"]].append((r["p1"], r["p2"]))
    print(f"MAXPAIRS={MAXPAIRS}: pairs/concept "
          f"min={min(len(pairs[c]) for c in CONCEPTS)} "
          f"max={max(len(pairs[c]) for c in CONCEPTS)}", flush=True)
    missing = [c for c in CONCEPTS if len(pairs[c]) < 4]
    assert not missing, f"concepts with <4 pairs: {missing}"

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16).cuda().eval()

    captured = {}
    hooks = []
    for L in range(N_LAYERS):
        def mk(L):
            def cap(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[L] = hs[0].detach().float()   # [seq, 4096]
            return cap
        hooks.append(model.model.layers[L].register_forward_hook(mk(L)))

    def meanpool_nosink(text):
        ids = tok(text, add_special_tokens=True, return_tensors="pt").input_ids.cuda()
        captured.clear()
        with torch.no_grad():
            model(ids)
        pooled = {L: captured[L][1:].mean(0).cpu() for L in range(N_LAYERS)}
        norms = {L: captured[L][1:].norm(dim=-1).cpu() for L in range(N_LAYERS)}
        return pooled, norms

    vecs = {L: [] for L in range(N_LAYERS)}
    norm_samples = {L: [] for L in range(N_LAYERS)}
    for i, c in enumerate(CONCEPTS):
        diffs = {L: [] for L in range(N_LAYERS)}
        for p1, p2 in pairs[c]:
            a1, n1 = meanpool_nosink(p1)
            a2, n2 = meanpool_nosink(p2)
            for L in range(N_LAYERS):
                diffs[L].append(a1[L] - a2[L])
                norm_samples[L].extend([n1[L], n2[L]])
        for L in range(N_LAYERS):
            vecs[L].append(torch.stack(diffs[L]).mean(0))
        if (i + 1) % 10 == 0:
            print(f"concepts {i + 1}/{len(CONCEPTS)}", flush=True)

    median_norms = {L: float(torch.cat(norm_samples[L]).median()) for L in range(N_LAYERS)}
    out = {
        "recipe": f"Claude Opus contrastive passage pairs (K={MAXPAIRS}/concept, prompt in "
                  "gen_pairs.PROMPT); per passage: mean over passage tokens excluding the "
                  "attention-sink position 0, bare encoding; vector = mean over pair diffs "
                  "act(p1)-act(p2); hook = output of model.model.layers[L]",
        "words": CONCEPTS,
        "vectors": {L: torch.stack(vecs[L]) for L in range(N_LAYERS)},
        "median_norms": median_norms,
        "n_pairs": {c: len(pairs[c]) for c in CONCEPTS},
    }
    torch.save(out, OUT)
    for L in (8, 16, 24, 32):
        vn = out["vectors"][L].norm(dim=-1)
        print(f"L{L}: median activation norm {median_norms[L]:.1f} | vec norms "
              f"min/med/max {vn.min():.1f}/{vn.median():.1f}/{vn.max():.1f}", flush=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
