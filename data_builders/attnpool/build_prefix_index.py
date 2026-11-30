# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_EXP = _os.environ.get('NLA_EXP', 'work')
import argparse
import glob
import os

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", default=f"{NLA_EXP}/data/attnpool/prefix_shards_rl")
    ap.add_argument("--out", default=f"{NLA_EXP}/data/attnpool/prefix_index_rl.parquet")
    a = ap.parse_args()

    parts = sorted(glob.glob(os.path.join(a.shard_dir, "shard_*_part*.parquet")))
    assert parts, f"no shard parts under {a.shard_dir}"
    print(f"[index] scanning {len(parts)} parts", flush=True)

    docs, nrts, part_col, rgs, rigs, nprefs = [], [], [], [], [], []
    dup = 0
    seen = set()
    for pi, path in enumerate(parts):
        base = os.path.basename(path)
        pf = pq.ParquetFile(path)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["doc_id", "n_raw_tokens", "n_prefix"])
            d = t.column("doc_id").to_pylist()
            n = t.column("n_raw_tokens").to_pylist()
            npf = t.column("n_prefix").to_pylist()
            for rig in range(len(d)):
                key = (d[rig], int(n[rig]))
                if key in seen:
                    dup += 1
                    continue
                seen.add(key)
                docs.append(d[rig]); nrts.append(int(n[rig]))
                part_col.append(base); rgs.append(rg); rigs.append(rig)
                nprefs.append(int(npf[rig]))
        if (pi + 1) % 20 == 0:
            print(f"[index] {pi+1}/{len(parts)} parts, {len(docs)} keys", flush=True)

    tbl = pa.table({
        "doc_id": pa.array(docs, pa.string()),
        "n_raw_tokens": pa.array(nrts, pa.int64()),
        "part": pa.array(part_col, pa.string()),
        "row_group": pa.array(rgs, pa.int32()),
        "row_in_group": pa.array(rigs, pa.int32()),
        "n_prefix": pa.array(nprefs, pa.int64()),
    })
    pq.write_table(tbl, a.out)
    print(f"[index] wrote {len(docs)} keys -> {a.out} "
          f"(skipped {dup} duplicate keys)", flush=True)


if __name__ == "__main__":
    main()
