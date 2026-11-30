# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import re

import pyarrow as pa
import pyarrow.parquet as pq

MARKER = "<INJECT>"
K = 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--manifest", required=True, help="manifest parquet from assign_windows.py")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    shards = [f"{a.shard_dir}/capture_shard{i}of{a.num_shards}.parquet" for i in range(a.num_shards)]
    for s in shards:
        assert os.path.exists(s), f"missing {s}"
    out_dir = os.path.dirname(os.path.abspath(a.output))
    os.makedirs(out_dir, exist_ok=True)

    writer = None
    n = 0
    w_hist = {}
    bad_marker = 0
    keys = []
    narrow = ["doc_id", "n_raw_tokens", "msml_w", "prompt"]
    for s in shards:
        pf = pq.ParquetFile(s)
        for b in pf.iter_batches(batch_size=1024):
            if writer is None:
                writer = pq.ParquetWriter(a.output + ".tmp", b.schema)
            writer.write_batch(b)
            d = pa.Table.from_batches([b]).select(narrow).to_pydict()
            for i in range(len(b)):
                keys.append((str(d["doc_id"][i]), int(d["n_raw_tokens"][i])))
                w_hist[int(d["msml_w"][i])] = w_hist.get(int(d["msml_w"][i]), 0) + 1
                nm = sum(m["content"].count(MARKER) for m in d["prompt"][i])
                if nm != K:
                    bad_marker += 1
            n += len(b)
    writer.close()
    print(f"[merge] {n} rows")
    assert bad_marker == 0, f"{bad_marker} prompts without exactly {K} markers"

    # the merged keys must be an order-preserving subsequence of the manifest's (dropped rows may be missing)
    pkeys = []
    pw = {}
    for b in pq.ParquetFile(a.manifest).iter_batches(batch_size=4096,
                                                     columns=["doc_id", "n_raw_tokens", "msml_w"]):
        d = b.to_pydict()
        for i in range(len(b)):
            pkeys.append((str(d["doc_id"][i]), int(d["n_raw_tokens"][i])))
            pw[int(d["msml_w"][i])] = pw.get(int(d["msml_w"][i]), 0) + 1
    j = 0
    for k in keys:
        while j < len(pkeys) and pkeys[j] != k:
            j += 1
        assert j < len(pkeys), f"key {k} not found in manifest order (row order differs from the manifest)"
        j += 1
    print(f"[merge] key order OK: {n}/{len(pkeys)} manifest rows present ({len(pkeys) - n} dropped)")
    for w in sorted(pw):
        pf_, ps_ = pw[w] / len(pkeys), w_hist.get(w, 0) / n
        assert abs(pf_ - ps_) < 0.01, f"w={w}: merged mix {ps_:.4f} vs manifest {pf_:.4f}"
    os.replace(a.output + ".tmp", a.output)

    side_in = a.manifest + ".nla_meta.yaml"
    if os.path.exists(side_in):
        side = re.sub(r"^row_count:.*$", f"row_count: {n}", open(side_in).read(), flags=re.M)
        open(a.output + ".nla_meta.yaml", "w").write(
            side + "\n# multiscale: activation_vector = 28 slots (decoder blocks 8..35), each the mean of\n"
                   "# per-position L2-normalised block outputs over the last min(w, n-1) positions;\n"
                   "# gold = slot 16 (layer 24); prompts carry 28 <INJECT> markers; columns msml_w\n"
                   "# (window) and msml_pooled_tokens (positions pooled)\n")
    else:
        print(f"[merge] warning: no sidecar at {side_in}; none written")
    print(f"[merge] DONE {n} rows, w-hist {dict(sorted(w_hist.items()))} -> {a.output}")


if __name__ == "__main__":
    main()
