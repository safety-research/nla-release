# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

NLA_EXP = os.environ.get("NLA_EXP", "work")
HERE = Path(f"{NLA_EXP}/evals/steering")
HERE.mkdir(parents=True, exist_ok=True)
SHARD = hf_hub_download(repo_id="HuggingFaceFW/fineweb-edu", repo_type="dataset",
                        filename="data/CC-MAIN-2013-20/train-00000-of-00014.parquet",
                        revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
N, TOKLEN, SEED = 48, 96, 0

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
tbl = pq.read_table(SHARD, columns=["text"])
texts = tbl["text"].to_pylist()
rng = random.Random(SEED)
rng.shuffle(texts)

out = []
for t in texts:
    ids = tok(t, add_special_tokens=False).input_ids
    if len(ids) < TOKLEN:
        continue
    out.append(tok.decode(ids[:TOKLEN]))
    if len(out) == N:
        break

rows = [{"pid": f"fw{i}", "prompt": p} for i, p in enumerate(out)]
with open(HERE / "fineweb_carriers48.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
# capture shards: 4 x 12 documents over all 48, and 6 x 4 over the first 24 for the width sweep
for s in range(4):
    with open(HERE / f"fineweb_carriers_p{s}.jsonl", "w") as f:
        for r in rows[s * 12:(s + 1) * 12]:
            f.write(json.dumps(r) + "\n")
for s in range(6):
    with open(HERE / f"fineweb_carriers_w{s}.jsonl", "w") as f:
        for r in rows[s * 4:(s + 1) * 4]:
            f.write(json.dumps(r) + "\n")
print(f"wrote {len(out)} carriers; first 3 previews:")
for p in out[:3]:
    print(" -", repr(p[:110]))
