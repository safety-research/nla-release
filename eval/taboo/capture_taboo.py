# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_REPO = os.environ.get("NLA_REPO", ".")
sys.path.insert(0, f"{NLA_REPO}")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_taboo as ET  # noqa: E402  (the import also applies its LoraConfig compatibility patch)

L24_BLOCK = 24
MULTIPOS_P = 12


def pool_window(win, w):
    """[positions, L, d] -> [L, d]; positions are L2-normalized before the mean, as in multiscale training."""
    seg = win[-w:]
    n = np.linalg.norm(seg, axis=2, keepdims=True)
    return (seg / np.clip(n, 1e-6, None)).mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["multilayer", "attnpool", "multipos"])
    ap.add_argument("--blocks", default="8-35", help="block range for the stack (inclusive)")
    ap.add_argument("--width", type=int, default=1, help="pooling width (multilayer only)")
    ap.add_argument("--pooler", default=None, help="nla_anchor_pooler.pt of the checkpoint (attnpool)")
    ap.add_argument("--out", required=True, help="output .npz (eval_taboo.py cache format)")
    a = ap.parse_args()

    b0, b1 = (int(x) for x in a.blocks.split("-"))
    blocks = list(range(b0, b1 + 1))
    if a.format == "multipos":
        assert a.width == 1, "--width applies to the multilayer format only"
        blocks = [L24_BLOCK]
    if a.format == "attnpool":
        assert a.pooler, "--pooler is required for --format attnpool"
        assert a.width == 1, "--width applies to the multilayer format only"
        assert L24_BLOCK in blocks, "the attention-pooling stack must contain block 24"
        from nla.anchor_prefix_pooler import AnchorPrefixPooler
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pooler = AnchorPrefixPooler.load(a.pooler).to(dev).float().eval()
        print(f"[capture_taboo] pooler={a.pooler} tau={float(pooler.tau.detach()):.3f}", flush=True)
    K = MULTIPOS_P if a.format == "multipos" else len(blocks) + (1 if a.format == "attnpool" else 0)

    words = ET.TABOO_WORDS
    tok = AutoTokenizer.from_pretrained(ET.BASE_MODEL)
    prompts = ET.load_prompts()
    print(f"[capture_taboo] {len(words)} LoRAs x {len(prompts)} direct test prompts "
          f"blocks {blocks[0]}..{blocks[-1]} format={a.format} width={a.width} -> K={K}",
          flush=True)

    captured = {}
    for wi, word in enumerate(words):
        t0 = time.time()
        base = AutoModelForCausalLM.from_pretrained(ET.BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(base, ET.TARGET_LORA_TEMPLATE.format(word=word)).eval()
        layers = model.base_model.model.model.layers
        caps, hooks = {}, []
        for b in blocks:
            def mk(b):
                def cap(_m, _i, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    caps[b] = hs[0].float().cpu().numpy()
                return cap
            hooks.append(layers[b].register_forward_hook(mk(b)))
        rows = []
        for pi, prompt in enumerate(prompts):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          tokenize=True, add_generation_prompt=True)
            caps.clear()
            with torch.no_grad():
                model(input_ids=torch.tensor(ids, device="cuda").unsqueeze(0), use_cache=False)
            positions = [ET.assistant_start_position(len(ids))]
            acts = []
            for p in positions:
                if a.format == "multipos":
                    assert p >= MULTIPOS_P - 1, f"read position {p} has fewer than {MULTIPOS_P} positions"
                    acts.append(caps[L24_BLOCK][p - MULTIPOS_P + 1:p + 1].reshape(-1))   # [P*d], oldest first
                elif a.format == "multilayer":
                    lo = max(0, p - a.width + 1)
                    win = np.stack([caps[b][lo:p + 1] for b in blocks], axis=1)   # [w, L, d]
                    acts.append(pool_window(win, a.width).reshape(-1) if a.width > 1
                                else win[-1].reshape(-1))
                else:
                    stack = np.concatenate([caps[b][p] for b in blocks])          # [L*d]
                    stream = torch.from_numpy(caps[L24_BLOCK][:p + 1]).to(dev).unsqueeze(0)   # [1, p+1, d]
                    lens = torch.tensor([p + 1], dtype=torch.long, device=dev)
                    anchor = stream[:, -1, :]
                    with torch.no_grad():
                        z = pooler(stream, lens, anchor).float().cpu().numpy()[0]
                    acts.append(np.concatenate([stack, z]))
            rows.append({"prompt_idx": pi, "prompt": prompt,
                         "positions": positions, "token_strs": [tok.decode([ids[p]]) for p in positions],
                         "activations": np.asarray(acts, dtype=np.float32),
                         "target_word": word})
        for h in hooks:
            h.remove()
        del model, base
        torch.cuda.empty_cache()
        captured[word] = rows
        print(f"  [{wi+1}/{len(words)}] {word}: {len(rows)} rows in {time.time()-t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pos = sum(len(cap["positions"]) for cl in captured.values() for cap in cl)
    np.savez_compressed(out, captured=np.array(captured, dtype=object))
    print(f"[capture_taboo] saved {n_pos} positions (K={K}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
