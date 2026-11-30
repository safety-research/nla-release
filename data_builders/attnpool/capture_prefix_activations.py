# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os as _os
NLA_REPO = _os.environ.get('NLA_REPO', _os.path.normpath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'nla')))
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, f"{NLA_REPO}")
from nla.datagen.extractors import HFExtractor


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--av-sft-parquet", dest="av_sft_parquet", required=True,
                    help="source parquet with (doc_id, n_raw_tokens, activation_vector)")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--corpus", default="HuggingFaceFW/fineweb")
    ap.add_argument("--corpus-config", default="sample-10BT")
    ap.add_argument("--corpus-revision", default=None,
                    help="Hub revision (commit sha) of the corpus; use the one in recipes/data/*.yaml")
    ap.add_argument("--corpus-split", default="train")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--max-length", type=int, default=4096,
                    help="MUST be >= source capture max_length or high positions are skipped")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--verify-slot", type=int, required=True,
                    help="which d-slice of activation_vector to verify against: slot index "
                         "into the K-stack (16 = layer 24 in the blocks 8..35 multilayer stack)")
    ap.add_argument("--verify-n", type=int, default=64,
                    help="compare the last prefix row with the source vector (see --verify-slot) on N keys")
    ap.add_argument("--part-max-gb", type=float, default=3.5,
                    help="roll to a new part file once the current one exceeds this")
    ap.add_argument("--row-group-size", type=int, default=64)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args()


def _doc_idx(doc_id: str) -> int:
    return int(doc_id.rsplit(":", 1)[1])


def _write_verify_marker(out_dir: str, ok: bool, cos: float, diff: float, n: int) -> None:
    name = "VERIFY_OK" if ok else "VERIFY_FAIL"
    with open(os.path.join(out_dir, name), "w") as f:
        f.write(f"probe-vs-source cosine_min={cos:.6f} max|Δ|={diff:.4g} over {n} keys\n")
    print(f"[shard 0] wrote {name} (cosine_min={cos:.6f} max|Δ|={diff:.4g}, n={n})", flush=True)


def verify_ok(min_probe_cos, max_abs_diff):
    return min_probe_cos > 0.999 and max_abs_diff < 0.5


class PartWriter:
    def __init__(self, out_dir, shard_id, schema, part_max_gb, row_group_size):
        self.out_dir = out_dir
        self.shard_id = shard_id
        self.schema = schema
        self.part_max_bytes = int(part_max_gb * 1e9)
        self.row_group_size = row_group_size
        self.writer = None
        self.part = 0
        self.cur_path = None
        self.parts_done = []

    def write(self, table: pa.Table) -> None:
        if self.writer is None:
            self.cur_path = os.path.join(
                self.out_dir, f"shard_{self.shard_id}_part{self.part:03d}.parquet")
            self.writer = pq.ParquetWriter(self.cur_path, self.schema)
            print(f"[shard {self.shard_id}] opened {os.path.basename(self.cur_path)}", flush=True)
        self.writer.write_table(table, row_group_size=self.row_group_size)
        if os.path.getsize(self.cur_path) >= self.part_max_bytes:
            self.close()
            self.part += 1

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.parts_done.append(self.cur_path)
            print(f"[shard {self.shard_id}] closed {os.path.basename(self.cur_path)} "
                  f"({os.path.getsize(self.cur_path)/1e9:.2f} GB)", flush=True)
            self.writer = None


def main():
    a = parse()
    layer = a.layer
    tdtype = torch.bfloat16  # keeps the fp32 exponent range (fp16 overflows at 65504)
    os.makedirs(a.out_dir, exist_ok=True)

    print(f"[shard {a.shard_id}/{a.num_shards}] reading positions from {a.av_sft_parquet} "
          f"(max_length={a.max_length})", flush=True)

    positions: dict[int, list[int]] = defaultdict(list)
    verify_keys: dict[tuple[int, int], np.ndarray] = {}
    pf = pq.ParquetFile(a.av_sft_parquet)
    want_verify = a.verify_n
    # the key columns are read alone, because converting the wide activation column to Python objects is too slow
    for batch in pf.iter_batches(batch_size=4096,
                                 columns=["doc_id", "n_raw_tokens"]):
        cols = batch.to_pydict()
        for doc_id, nrt in zip(cols["doc_id"], cols["n_raw_tokens"]):
            idx = _doc_idx(doc_id)
            if idx % a.num_shards != a.shard_id:
                continue
            positions[idx].append(int(nrt))
    if want_verify > 0:
        for batch in pf.iter_batches(batch_size=256):
            cols = batch.to_pydict()
            av_col = batch.column("activation_vector")
            av = av_col.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(av_col), -1)
            for i, (doc_id, nrt) in enumerate(zip(cols["doc_id"], cols["n_raw_tokens"])):
                idx = _doc_idx(doc_id)
                if idx % a.num_shards != a.shard_id:
                    continue
                if want_verify > 0:
                    verify_keys[(idx, int(nrt))] = av[i].copy()
                    want_verify -= 1
            if want_verify <= 0:
                break
    n_pos = sum(len(v) for v in positions.values())
    print(f"[shard {a.shard_id}] {len(positions)} docs, {n_pos} positions", flush=True)
    if not positions:
        print("nothing to do for this shard")
        return

    print(f"[shard {a.shard_id}] loading extractor {a.base_model}", flush=True)
    ext = HFExtractor(model_name=a.base_model, max_length=a.max_length, batch_size=a.batch_size)
    d_model = ext.d_model
    _lo = a.verify_slot * d_model
    verify_keys = {k: v[_lo:_lo + d_model] for k, v in verify_keys.items()}

    from datasets import load_dataset
    print(f"[shard {a.shard_id}] loading corpus {a.corpus}:{a.corpus_config}", flush=True)
    ds = load_dataset(a.corpus, name=a.corpus_config, split=a.corpus_split, revision=a.corpus_revision)

    schema = pa.schema([
        ("doc_id", pa.string()),
        ("n_raw_tokens", pa.int64()),
        ("n_prefix", pa.int64()),
        ("prefix_acts", pa.large_binary()),
    ])

    writer = PartWriter(a.out_dir, a.shard_id, schema,
                        a.part_max_gb, a.row_group_size)

    needed = sorted(positions.keys())
    n_written = n_verified = 0
    marker_written = False
    max_abs_diff = 0.0
    min_probe_cos = 1.0
    min_store_cos = 1.0
    max_abs_val = 0.0
    byte_sizes: list[int] = []

    for cstart in range(0, len(needed), a.batch_size):
        chunk = needed[cstart:cstart + a.batch_size]
        texts = [ds[i][a.text_column] for i in chunk]
        results = ext.extract(texts, layer)
        rows = {k: [] for k in schema.names}
        for idx, res in zip(chunk, results):
            hs = res.hidden_states  # torch [seq, d] float32 CPU
            seq = hs.shape[0]
            doc_id = f"{a.corpus}:{a.corpus_split}:{idx}"
            for nrt in positions[idx]:
                pos = nrt - 1
                if pos >= seq:
                    sys.exit(f"{doc_id}: capture position {pos} is beyond the {seq} re-forwarded tokens; "
                             f"--max-length must be >= the source capture's max_length")
                prefix = hs[: pos + 1]                       # [n_prefix, d] float32
                n_prefix = prefix.shape[0]
                buf = prefix.to(tdtype).contiguous().view(torch.uint8).numpy().tobytes()
                rows["doc_id"].append(doc_id)
                rows["n_raw_tokens"].append(nrt)
                rows["n_prefix"].append(n_prefix)
                rows["prefix_acts"].append(buf)
                byte_sizes.append(len(buf))
                probe_f32 = prefix[-1].numpy().astype(np.float32)
                max_abs_val = max(max_abs_val, float(np.abs(probe_f32).max()))
                key = (idx, nrt)
                if key in verify_keys:
                    ref = verify_keys[key]
                    max_abs_diff = max(max_abs_diff, float(np.abs(probe_f32 - ref).max()))
                    min_probe_cos = min(min_probe_cos, float(
                        probe_f32 @ ref / (np.linalg.norm(probe_f32) * np.linalg.norm(ref) + 1e-9)))
                    rt = torch.frombuffer(bytearray(buf), dtype=tdtype).view(n_prefix, d_model)[-1]
                    rt = rt.float().numpy()
                    min_store_cos = min(min_store_cos, float(
                        rt @ probe_f32 / (np.linalg.norm(rt) * np.linalg.norm(probe_f32) + 1e-9)))
                    n_verified += 1
        if rows["doc_id"]:
            tbl = pa.table({
                "doc_id": pa.array(rows["doc_id"], pa.string()),
                "n_raw_tokens": pa.array(rows["n_raw_tokens"], pa.int64()),
                "n_prefix": pa.array(rows["n_prefix"], pa.int64()),
                "prefix_acts": pa.array(rows["prefix_acts"], pa.large_binary()),
            }, schema=schema)
            writer.write(tbl)
            n_written += len(rows["doc_id"])
        if a.shard_id == 0 and not marker_written and n_verified >= a.verify_n:
            _ok = verify_ok(min_probe_cos, max_abs_diff)
            _write_verify_marker(a.out_dir, _ok, min_probe_cos, max_abs_diff, n_verified)
            marker_written = True
            if not _ok:
                sys.exit("verify failed: the re-forwarded prefix does not match the source vectors "
                         "(layer/position mismatch)")
        if (cstart // a.batch_size) % 25 == 0:
            print(f"[shard {a.shard_id}] {cstart + len(chunk)}/{len(needed)} docs, "
                  f"{n_written} rows written", flush=True)
    writer.close()
    if a.shard_id == 0 and n_verified and not marker_written:  # fewer than verify_n keys
        _ok = verify_ok(min_probe_cos, max_abs_diff)
        _write_verify_marker(a.out_dir, _ok, min_probe_cos, max_abs_diff, n_verified)

    if byte_sizes:
        bs = np.asarray(byte_sizes, dtype=np.float64)
        print(f"[shard {a.shard_id}] bytes/row: mean {bs.mean()/1e6:.3f}MB "
              f"p50 {np.percentile(bs,50)/1e6:.3f}MB max {bs.max()/1e6:.3f}MB", flush=True)
    print(f"[shard {a.shard_id}] DONE: {n_written} rows -> {len(writer.parts_done)} parts in {a.out_dir}",
          flush=True)
    print(f"[shard {a.shard_id}] max|activation| over all prefixes = {max_abs_val:.1f} "
          f"(fp16 overflows at 65504)", flush=True)
    if n_verified:
        ok = verify_ok(min_probe_cos, max_abs_diff)
        print(f"[shard {a.shard_id}] VERIFY over {n_verified} keys: "
              f"probe-vs-source cosine min={min_probe_cos:.6f} max|Δ|={max_abs_diff:.4g} | "
              f"stored(bfloat16)-roundtrip cosine min={min_store_cos:.6f} "
              f"-> {'OK' if ok else 'layer/position MISMATCH'}", flush=True)
        if not ok:
            sys.exit("verify failed: the re-forwarded prefix does not match the source vectors")


if __name__ == "__main__":
    main()
