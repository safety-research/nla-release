# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import json, os, random
import pyarrow.parquet as pq
NLA_EXP = os.environ.get("NLA_EXP", "work")
D = f"{NLA_EXP}/evals/"
N_FW, N_WC = 2000, 1000
MAXPFX = int(os.environ.get("MAXPFX", "4000"))   # max prefix length in characters
rng = random.Random(0)

def load(name, n):
    p = f"{NLA_EXP}/datagen/qwen3_8b_{name}/base.parquet"
    t = pq.read_table(p, columns=["detokenized_text_truncated"])
    idx = list(range(t.num_rows)); rng.shuffle(idx)
    seen = set(); out = []
    for i in idx:
        x = (t["detokenized_text_truncated"][i].as_py() or "").strip()
        if len(x) > 800 and x[:200] not in seen:
            seen.add(x[:200]); out.append(x)
            if len(out) >= n: break
    return out

def mkpfx(x):
    hi = min(len(x) - 150, MAXPFX)
    p = rng.randint(200, hi) if hi > 200 else len(x) // 2
    pre = x[:p]
    return pre[:pre.rfind(" ")] if " " in pre else pre

fw = load("fineweb_100k", N_FW); wc = load("wildchat_500k", N_WC)
print(f"loaded {len(fw)} fineweb + {len(wc)} wildchat docs", flush=True)
items = ([{"id": f"rfw{j}", "text": mkpfx(x), "label": "fineweb"} for j, x in enumerate(fw)] +
         [{"id": f"rwc{j}", "text": mkpfx(x), "label": "wildchat"} for j, x in enumerate(wc)])
items = [it for it in items if len(it["text"]) >= 120]
os.makedirs(D + "data", exist_ok=True)
with open(D + "data/claims_items.jsonl", "w") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")
print(f"wrote data/claims_items.jsonl ({len(items)} prefixes)", flush=True)
