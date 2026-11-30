# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Stage 1: split base.parquet by document into {av_sft,ar_sft,rl}_raw.parquet, so that the subsets share no document."""

import argparse
import random
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nla.datagen.sidecar import read_sidecar, write_sidecar


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="base.parquet from stage0")
    p.add_argument("--av-sft-frac", type=float, default=0.3)
    p.add_argument("--ar-sft-frac", type=float, default=0.3)
    p.add_argument("--rl-frac", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    fracs = (args.av_sft_frac, args.ar_sft_frac, args.rl_frac)
    assert all(f >= 0 for f in fracs), f"fractions must be non-negative, got {fracs}"
    total = sum(fracs)
    assert abs(total - 1.0) < 1e-6, f"fractions must sum to 1.0, got {total}"

    base_meta = read_sidecar(args.base)
    assert base_meta.stage == "base", f"expected stage=base, got stage={base_meta.stage!r}"

    # read only doc_id: a whole-table read of activation_vector can overflow pyarrow's int32 list offsets
    pf = pq.ParquetFile(args.base)
    doc_id_col = pf.read(columns=["doc_id"]).column("doc_id").to_pylist()

    # sort before shuffling: set order depends on the hash seed, and the split must depend only on --seed
    doc_ids = sorted(set(doc_id_col))
    rng = random.Random(args.seed)
    rng.shuffle(doc_ids)

    n_docs = len(doc_ids)
    n_av = int(n_docs * args.av_sft_frac)
    n_ar = int(n_docs * args.ar_sft_frac)
    buckets = {
        "av_sft": set(doc_ids[:n_av]),
        "ar_sft": set(doc_ids[n_av : n_av + n_ar]),
        "rl": set(doc_ids[n_av + n_ar :]),
    }

    schema = pf.schema_arrow
    out_paths = {s: f"{args.output_dir.rstrip('/')}/{s}_raw.parquet" for s in buckets}
    for p in out_paths.values():
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    writers = {s: pq.ParquetWriter(out_paths[s], schema) for s in buckets}
    row_counts = {s: 0 for s in buckets}

    # batches of 65536 rows stay under the int32 limit whatever the row groups on disk
    for batch in pf.iter_batches(batch_size=65536):
        batch_docs = batch.column("doc_id").to_pylist()
        for stage, bucket_ids in buckets.items():
            mask = pa.array([d in bucket_ids for d in batch_docs], type=pa.bool_())
            subset = batch.filter(mask)
            if subset.num_rows > 0:
                writers[stage].write_table(pa.Table.from_batches([subset]))
                row_counts[stage] += subset.num_rows

    for w in writers.values():
        w.close()

    for stage, bucket_ids in buckets.items():
        sub_meta = replace(
            base_meta,
            dataset_id=f"{base_meta.dataset_id}__{stage}_raw",
            stage="base",  # still base-schema rows, and stage 3 requires stage "base" on its input
            row_count=row_counts[stage],
            parent_datasets=[base_meta.dataset_id],
            created_by="nla.datagen.stage1_split",
            created_at="",
        )
        write_sidecar(out_paths[stage], sub_meta)
        print(f"{stage}: {len(bucket_ids)} docs → {row_counts[stage]} rows → {out_paths[stage]}")


if __name__ == "__main__":
    main()
