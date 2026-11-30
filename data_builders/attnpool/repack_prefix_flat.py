# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_EXP = _os.environ.get('NLA_EXP', 'work')
import os
import sys
import time
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

A = f"{NLA_EXP}/data/attnpool"
INDEX = os.environ.get("FLAT_SRC_INDEX", A + "/prefix_index_rl.parquet")
SHARDS = os.environ.get("FLAT_SRC_SHARDS", A + "/prefix_shards_rl")
OUT = os.environ.get("FLAT_OUT_DIR", A + "/prefix_flat_rl")
D, BYTES_PER = 4096, 2                     # bf16
NSHARDS = int(os.environ.get("NSHARDS", "16"))
SHARD_ID = os.environ.get("SHARD_ID") or sys.exit(
    "usage: NSHARDS=16 SHARD_ID=<i> [FLAT_SRC_INDEX=.. FLAT_SRC_SHARDS=.. FLAT_OUT_DIR=..] python repack_prefix_flat.py")
SHARD_ID = int(SHARD_ID)

os.makedirs(OUT, exist_ok=True)
idx = pq.read_table(INDEX).to_pydict()
by_part = defaultdict(list)
for doc, nrt, part, rg, rig, npf in zip(
        idx["doc_id"], idx["n_raw_tokens"], idx["part"],
        idx["row_group"], idx["row_in_group"], idx["n_prefix"]):
    by_part[part].append((int(rg), int(rig), doc, int(nrt), int(npf)))

parts = sorted(by_part)[SHARD_ID::NSHARDS]
print(f"[repack {SHARD_ID}/{NSHARDS}] {len(parts)} parts, "
      f"{sum(len(by_part[p]) for p in parts)} keys", flush=True)

for pi, part in enumerate(parts):
    t0 = time.time()
    rows = sorted(by_part[part])           # (rg, rig) order = deterministic offsets
    bin_path = OUT + f"/{part}.bin"
    idx_path = OUT + f"/index_{part}.parquet"
    if os.path.exists(idx_path) and os.path.exists(bin_path):
        print(f"  [{pi+1}/{len(parts)}] {part}: already done, skipping", flush=True)
        continue
    pf = pq.ParquetFile(os.path.join(SHARDS, part))
    out_doc, out_nrt, out_off, out_npf = [], [], [], []
    off = 0
    with open(bin_path + ".tmp", "wb") as f:
        cur_rg, blobs = -1, None
        for rg, rig, doc, nrt, npf in rows:
            if rg != cur_rg:
                blobs = pf.read_row_group(rg, columns=["prefix_acts"]) \
                          .column("prefix_acts").to_pylist()
                cur_rg = rg
            buf = blobs[rig]
            assert len(buf) == npf * D * BYTES_PER, (
                f"{part} rg{rg} rig{rig}: blob {len(buf)}B != n_prefix {npf}*{D}*2")
            f.write(buf)
            out_doc.append(doc); out_nrt.append(nrt)
            out_off.append(off); out_npf.append(npf)
            off += len(buf)
    os.rename(bin_path + ".tmp", bin_path)
    pq.write_table(pa.table({
        "doc_id": out_doc, "n_raw_tokens": out_nrt,
        "bin": [f"{part}.bin"] * len(out_doc),
        "offset_bytes": out_off, "n_prefix": out_npf}), idx_path)
    print(f"  [{pi+1}/{len(parts)}] {part}: {len(rows)} rows, {off/1e9:.2f}GB "
          f"({time.time()-t0:.0f}s)", flush=True)
print(f"[repack {SHARD_ID}] done", flush=True)
