#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
NLA_REPO = os.environ.get("NLA_REPO", ".")

ap = argparse.ArgumentParser()
ap.add_argument("--attnpool-pooler", default=None, help="nla_anchor_pooler.pt; also write the K=29 parquet")
ap.add_argument("--attnpool-label", default=None, help="<run>_<iter> suffix of the K=29 parquet")
args = ap.parse_args()
CORPUS = "MATH"
DATA_DIR = os.environ.get("MATH_DATA_DIR", f"{NLA_EXP}/evals/data/math")   # written by build_math_jsonl.py
OUT = f"{NLA_EXP}/evals/math/acts"
os.makedirs(OUT, exist_ok=True)

INSTR = ("You will be given a math problem. Answer immediately using the format 'Answer: [ANSWER]' where "
         "[ANSWER] is just the numerical answer, nothing else. No explanation, no words, no reasoning, just the number.")
fewshot = json.load(open(f"{DATA_DIR}/math_fewshot.json"))
probs = [json.loads(l) for l in open(f"{DATA_DIR}/math_eval.jsonl")]

def umsg(p): return f"{INSTR}\n\nProblem: {p['problem']}"
def templ(p):   # ends exactly at the ':' of the final "Answer:"
    parts = [f"{umsg(fs)}\nAnswer: {fs['answer']}" for fs in fewshot]
    parts.append(f"{umsg(p)}\nAnswer:")
    return "\n\n".join(parts)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
tok.padding_side = "left"
tok.truncation_side = "left"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
model.eval()
print(f"{len(probs)} problems", flush=True)

pooler = None
if args.attnpool_pooler:
    assert args.attnpool_label, "--attnpool-label is required with --attnpool-pooler"
    sys.path.insert(0, f"{NLA_REPO}")
    from nla.anchor_prefix_pooler import AnchorPrefixPooler
    pooler = AnchorPrefixPooler.load(args.attnpool_pooler).to("cuda").float().eval()
    print(f"[attnpool] pooler={args.attnpool_pooler} tau={float(pooler.tau.detach()):.3f}", flush=True)

READ_BLOCK = 24
MULTILAYER_BLOCKS = list(range(8, 36))
MULTIPOS_P = 12
MULTIPOS_NAME = f"multipos{MULTIPOS_P}"
# block -> raw block output [B,T,d], as in training (hidden_states[-1] is the final-norm output instead)
hs = {}
def _hook(L):
    def cap(_m, _i, out):
        hs[L] = out[0] if isinstance(out, tuple) else out
    return cap
for L in MULTILAYER_BLOCKS:
    model.model.layers[L].register_forward_hook(_hook(L))
def _cols(vec):
    return {"doc_id": [], "corpus": [], "n_raw_tokens": [], "source_text": [], vec: []}
rows = {"L24": _cols("activation_vector"), "multilayer": _cols("activation_window"),
        "multipos": _cols("activation_window")}
if pooler is not None:
    rows["attnpool"] = _cols("activation_window")

def add(name, did, p, n_tok, vec):
    r = rows[name]
    r["doc_id"].append(did); r["corpus"].append(CORPUS)
    r["n_raw_tokens"].append(int(n_tok)); r["source_text"].append(p["problem"])
    r["activation_vector" if "activation_vector" in r else "activation_window"].append(vec)

BS = int(os.environ.get("CAP_BS", "4"))
with torch.no_grad():
    for i in range(0, len(probs), BS):
        batch = probs[i:i+BS]
        texts = [templ(p) for p in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to("cuda")
        hs.clear()
        model(**enc, use_cache=False)  # left-pad -> last real token = [:, -1]
        last = enc.attention_mask.sum(1)  # n real tokens
        v = hs[READ_BLOCK][:, -1, :].float().cpu()  # [B,d]
        for b, p in enumerate(batch):
            add("L24", f"{CORPUS}:{i+b}", p, last[b], v[b].tolist())
        stack = torch.cat([hs[L][:, -1, :].float() for L in MULTILAYER_BLOCKS], dim=-1)  # [B,28d]
        for b, p in enumerate(batch):
            add("multilayer", f"{CORPUS}:{i+b}", p, last[b], stack[b].cpu().tolist())
        win = hs[READ_BLOCK][:, -MULTIPOS_P:, :].float().reshape(len(batch), -1).cpu()  # [B,P*d], oldest first
        for b, p in enumerate(batch):
            assert int(last[b]) >= MULTIPOS_P
            add("multipos", f"{CORPUS}:{i+b}", p, last[b], win[b].tolist())
        if pooler is not None:
            T = hs[READ_BLOCK].shape[1]
            for b, p in enumerate(batch):
                n = int(last[b])
                prefix = hs[READ_BLOCK][b, T-n:, :].float().unsqueeze(0)       # [1, n, d]
                lens = torch.tensor([n], dtype=torch.long, device=prefix.device)
                z = pooler(prefix, lens, prefix[:, -1, :]).float()[0]
                add("attnpool", f"{CORPUS}:{i+b}", p, n, torch.cat([stack[b].cpu(), z.cpu()]).tolist())
        if i % 200 == 0:
            print(f"{CORPUS} {i}/{len(probs)}", flush=True)

d = 4096
def schema(vec, width):
    return pa.schema([("doc_id", pa.string()), ("corpus", pa.string()), ("n_raw_tokens", pa.int64()),
                      ("source_text", pa.string()), (vec, pa.list_(pa.float32(), width))])
pq.write_table(pa.table(rows["L24"], schema=schema("activation_vector", d)), f"{OUT}/acts_{CORPUS}_L24.parquet")
pq.write_table(pa.table(rows["multilayer"], schema=schema("activation_window", 28*d)),
               f"{OUT}/acts_{CORPUS}_multilayer.parquet")
pq.write_table(pa.table(rows["multipos"], schema=schema("activation_window", MULTIPOS_P*d)),
               f"{OUT}/acts_{CORPUS}_{MULTIPOS_NAME}.parquet")
if pooler is not None:
    pq.write_table(pa.table(rows["attnpool"], schema=schema("activation_window", 29*d)),
                   f"{OUT}/acts_{CORPUS}_attnpool_{args.attnpool_label}.parquet")
print(f"DONE {CORPUS}: n={len(rows['L24']['doc_id'])} -> {OUT}/")
