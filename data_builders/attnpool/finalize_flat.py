# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import torch

NLA_EXP = os.environ.get('NLA_EXP', 'work')
NLA_REPO = os.environ.get('NLA_REPO', os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nla')))
sys.path.insert(0, f"{NLA_REPO}")
from nla.prefix_reader import PrefixReader  # noqa: E402

A = f"{NLA_EXP}/data/attnpool"
INDEX = os.environ.get("FLAT_SRC_INDEX", A + "/prefix_index_rl.parquet")
SHARDS = os.environ.get("FLAT_SRC_SHARDS", A + "/prefix_shards_rl")
OUT = os.environ.get("FLAT_OUT_DIR", A + "/prefix_flat_rl")
FLAT_INDEX = os.environ.get("FLAT_INDEX", INDEX.replace(".parquet", "_flat.parquet"))

parts = sorted(glob.glob(OUT + "/index_*.parquet"))
assert parts, f"no index_*.parquet parts under {OUT}: run repack_prefix_flat.py for every shard first (FLAT_OUT_DIR={OUT})"
print(f"[finalize] {len(parts)} part indexes")
tbl = pa.concat_tables([pq.read_table(p) for p in parts])
pq.write_table(tbl, FLAT_INDEX + ".tmp")
print(f"[finalize] wrote {FLAT_INDEX}.tmp ({tbl.num_rows} keys)")

src = PrefixReader(INDEX, SHARDS)
flat = PrefixReader(FLAT_INDEX + ".tmp", OUT)
assert flat.flat and not src.flat
missing = [k for k in src.index if k not in flat.index]
assert not missing, f"flat store missing {len(missing)} keys, e.g. {missing[:3]}"
print(f"[finalize] coverage OK: {len(flat.index)}/{len(src.index)} keys")

keys = list(src.index)
random.Random(0).shuffle(keys)
bad = 0
for i, (doc, nrt) in enumerate(keys[:200]):
    a = src.get(doc, nrt)
    b = flat.get(doc, nrt)
    if a.shape != b.shape or not torch.equal(a, b):
        bad += 1
        print(f"  MISMATCH {doc[:30]}/{nrt}: {a.shape} vs {b.shape}")
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/200 checked", flush=True)
if bad:
    print(f"VERIFY_FAILED: {bad}/200 mismatches"); sys.exit(4)
os.rename(FLAT_INDEX + ".tmp", FLAT_INDEX)
print(f"[finalize] renamed -> {FLAT_INDEX}")
print("VERIFY_OK: 200/200 bit-exact, coverage complete")
