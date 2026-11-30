# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Stage 0: forward the base model over a corpus slice, sample token positions in each document and
write the raw (unnormalized) block output at each position to base.parquet, with its sidecar."""

import argparse
import hashlib
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset
from tqdm import tqdm

from nla.datagen._common import parse_kwargs
from nla.datagen.extractors import HFExtractor
from nla.datagen.sidecar import NLADatasetMeta, NLAExtractionMeta, write_sidecar

_MIN_POSITION = 50  # need enough left-context for the activation to be meaningful


def _schema(d_model: int) -> pa.Schema:
    # activation_vector is a fixed-size list. A variable-length list overflows its int32 offsets
    # at this scale, and take() returns wrong vectors once the values buffer passes 4 GiB.
    return pa.schema([
        ("n_raw_tokens", pa.int64()),
        ("detokenized_text_truncated", pa.string()),
        ("activation_vector", pa.list_(pa.float32(), d_model)),
        ("activation_layer", pa.int64()),
        ("doc_id", pa.string()),
    ])


def _sample_positions(
    token_ids: list[int], n_positions: int, special_ids: set[int], doc_id: str, seed: int
) -> list[int]:
    # The RNG is keyed on (seed, doc_id), so a document gets the same positions in any slice,
    # chunking or order. merge_base relies on this.
    rng = random.Random(hashlib.sha256(f"{seed}|{doc_id}".encode()).digest())
    candidates = [
        i for i, tid in enumerate(token_ids)
        if i >= _MIN_POSITION and tid not in special_ids
    ]
    if not candidates:
        return []
    k = min(n_positions, len(candidates))
    return rng.sample(candidates, k=k)


def _dataset_id(base_model: str, layer: int, corpus: str, corpus_slice: dict[str, int]) -> str:
    model_tag = base_model.split("/")[-1]
    h = hashlib.sha256(f"{base_model}|{layer}|{corpus}|{corpus_slice}".encode()).hexdigest()[:8]
    return f"base_{model_tag}_L{layer}_{h}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True, help="HF model name/path")
    p.add_argument("--corpus", required=True, help="HF dataset name (e.g. HuggingFaceFW/fineweb), or 'parquet' with --data-files")
    p.add_argument("--corpus-config", default=None, help="HF dataset config name")
    p.add_argument("--corpus-revision", default=None, help="Hub revision (commit sha) of the HF dataset; unset = the current main")
    p.add_argument("--corpus-split", default="train")
    p.add_argument("--data-files", default=None, help="local parquet path, for --corpus parquet")
    p.add_argument("--corpus-start", type=int, default=0)
    p.add_argument("--corpus-length", type=int, required=True, help="number of documents to process")
    p.add_argument("--text-column", default="text")
    p.add_argument("--layer-index", type=int, required=True)
    p.add_argument("--positions-per-doc", type=int, default=10)
    p.add_argument("--chunk-size", type=int, default=256, help="docs per extraction call — also the parquet write granularity")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--extractor-kwargs", default=None, help="JSON dict of extra kwargs for the HFExtractor constructor")
    p.add_argument("--output", required=True, help="output parquet path")
    args = p.parse_args()

    user_kwargs = parse_kwargs(args.extractor_kwargs)
    assert "model_name" not in user_kwargs, (
        "pass --base-model, not --extractor-kwargs '{\"model_name\": ...}'. "
        "If both are set, the kwargs value would silently win and the sidecar "
        "would record the wrong model."
    )
    extractor_kwargs = {"model_name": args.base_model, **user_kwargs}
    extractor = HFExtractor(**extractor_kwargs)
    d_model = extractor.d_model
    tokenizer = extractor.tokenizer
    schema = _schema(d_model)

    special_ids = set(tokenizer.all_special_ids)
    # the check needs a pad id that differs from EOS, which can end a document legitimately
    pad_id_to_check = tokenizer.pad_token_id if (
        tokenizer.pad_token_id is not None
        and tokenizer.pad_token_id != tokenizer.eos_token_id
    ) else None

    ds = load_dataset(args.corpus, name=args.corpus_config, data_files=args.data_files,
                      split=args.corpus_split, revision=args.corpus_revision)
    assert isinstance(ds, Dataset), (
        f"expected a concrete Dataset, got {type(ds).__name__}. "
        f"Pass an explicit split (e.g. --corpus-split train), not a streaming/dict dataset."
    )
    ds = ds.select(range(args.corpus_start, args.corpus_start + args.corpus_length))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    n_docs_skipped = 0
    n_docs_short_sampled = 0

    with pq.ParquetWriter(args.output, schema) as writer:
        for chunk_start in tqdm(range(0, len(ds), args.chunk_size), desc="chunks"):
            chunk = ds.select(range(chunk_start, min(chunk_start + args.chunk_size, len(ds))))
            texts = chunk[args.text_column]
            results = extractor.extract(texts, args.layer_index)

            rows: dict[str, list[Any]] = {k: [] for k in schema.names}
            for doc_offset, res in enumerate(results):
                doc_idx = args.corpus_start + chunk_start + doc_offset
                doc_id = f"{args.corpus}:{args.corpus_split}:{doc_idx}"
                if pad_id_to_check is not None:
                    assert pad_id_to_check not in res.token_ids, (
                        f"pad_token_id {pad_id_to_check} found in res.token_ids for {doc_id}. "
                        f"The extractor's [:seq_len] slice is broken — all position indices "
                        f"are now suspect. Fix the extractor."
                    )
                positions = _sample_positions(
                    res.token_ids, args.positions_per_doc, special_ids, doc_id, args.seed
                )
                if not positions:
                    n_docs_skipped += 1
                    continue
                if len(positions) < args.positions_per_doc:
                    n_docs_short_sampled += 1
                for pos in positions:
                    vec = res.hidden_states[pos]
                    n_raw_tokens = pos + 1  # count of tokens up to and including the position
                    truncated_ids = res.token_ids[:n_raw_tokens]
                    rows["n_raw_tokens"].append(n_raw_tokens)
                    rows["detokenized_text_truncated"].append(
                        tokenizer.decode(truncated_ids, skip_special_tokens=True)
                    )
                    rows["activation_vector"].append(vec.tolist())
                    rows["activation_layer"].append(args.layer_index)
                    rows["doc_id"].append(doc_id)

            writer.write_table(pa.Table.from_pydict(rows, schema=schema))
            row_count += len(rows["doc_id"])

    corpus_slice = {"start": args.corpus_start, "length": args.corpus_length}
    meta = NLADatasetMeta(
        dataset_id=_dataset_id(args.base_model, args.layer_index, args.corpus, corpus_slice),
        stage="base",
        row_count=row_count,
        extraction=NLAExtractionMeta(
            base_model=args.base_model,
            d_model=d_model,
            layer_index=args.layer_index,
            norm="none",
            corpus=args.corpus,
            corpus_slice=corpus_slice,
            positions_per_doc=args.positions_per_doc,
        ),
        created_by="nla.datagen.stage0_extract",
    )
    write_sidecar(args.output, meta)
    print(f"wrote {row_count} rows → {args.output}")
    print(f"  skipped {n_docs_skipped} docs (too short / all-special past position {_MIN_POSITION})")
    print(f"  short-sampled {n_docs_short_sampled} docs (fewer than {args.positions_per_doc} valid positions)")
    print(f"sidecar → {args.output}.nla_meta.yaml")


if __name__ == "__main__":
    main()
