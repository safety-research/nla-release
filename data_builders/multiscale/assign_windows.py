# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import os
import random
import re

import pyarrow as pa
import pyarrow.parquet as pq

W_TAIL = [4, 16, 64, 256]
W_SALT = "msml"
SUB_SALT = "msml_rl_sub"


def sample_w(doc_id: str, n_raw_tokens: int) -> int:
    seed = int.from_bytes(hashlib.sha256(f"{W_SALT}:{doc_id}:{n_raw_tokens}".encode()).digest()[:8], "little")
    u = random.Random(seed).random()
    if u < 0.75:
        return 1
    return W_TAIL[min(int((u - 0.75) / 0.0625), 3)]


def keep(doc_id: str, n_raw_tokens: int, frac: float) -> bool:
    h = int.from_bytes(hashlib.sha256(f"{SUB_SALT}:{doc_id}:{n_raw_tokens}".encode()).digest()[:8], "little")
    return (h / 2**64) < frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="base RL parquet (single-layer, one <INJECT> marker)")
    ap.add_argument("--output", required=True, help="output parquet (input columns [+ msml_w])")
    ap.add_argument("--target-rows", type=int, default=0,
                    help="approximate number of rows to keep (0 = keep all)")
    ap.add_argument("--no-windows", action="store_true",
                    help="subset only, no msml_w column (the shared RL pool)")
    a = ap.parse_args()

    pf = pq.ParquetFile(a.input)
    total = pf.metadata.num_rows
    assert "msml_w" not in pf.schema_arrow.names, "input already carries msml_w"
    frac = (a.target_rows / total) if a.target_rows else 1.0
    print(f"[assign_windows] {total} input rows, keep fraction {frac:.6f} "
          f"(target {a.target_rows or 'all'})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    out_schema = pf.schema_arrow if a.no_windows else pf.schema_arrow.append(pa.field("msml_w", pa.int64()))
    writer = pq.ParquetWriter(a.output + ".tmp", out_schema)
    kept = 0
    w_hist = {}
    for batch in pf.iter_batches(batch_size=2048):
        d = batch.select(["doc_id", "n_raw_tokens"]).to_pydict()
        idx, ws = [], []
        for i in range(batch.num_rows):
            doc, nrt = d["doc_id"][i], int(d["n_raw_tokens"][i])
            if frac < 1.0 and not keep(doc, nrt, frac):
                continue
            idx.append(i)
            if a.no_windows:
                continue
            w = sample_w(doc, nrt)
            ws.append(w)
            w_hist[w] = w_hist.get(w, 0) + 1
        if not idx:
            continue
        tbl = pa.Table.from_batches([batch.take(idx)])
        if not a.no_windows:
            tbl = tbl.append_column("msml_w", pa.array(ws, pa.int64()))
        writer.write_table(tbl)
        kept += len(idx)
    writer.close()
    os.replace(a.output + ".tmp", a.output)

    print(f"[assign_windows] kept {kept}/{total} rows -> {a.output}")
    for w in sorted(w_hist):
        print(f"  w={w:>3}: {w_hist[w]:>7} ({w_hist[w] / kept:.4f})")
    side_in = a.input + ".nla_meta.yaml"
    if os.path.exists(side_in):
        side = open(side_in).read()
        side = re.sub(r"^row_count:.*$", f"row_count: {kept}", side, flags=re.M)
        open(a.output + ".nla_meta.yaml", "w").write(side)
        print(f"[assign_windows] sidecar copied (row_count {kept})")
    else:
        print(f"[assign_windows] warning: no sidecar at {side_in}")


if __name__ == "__main__":
    main()
