# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Stage 3: build one training parquet (av_sft, ar_sft or rl) and its complete sidecar from a stage-1 or stage-2 split.
AV and RL prompts carry the literal `<INJECT>` placeholder, which training replaces with the injection character."""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from nla.datagen._common import load_tokenizer
from nla.datagen.injection_tokens import build_token_meta
from nla.datagen.sidecar import read_sidecar, write_sidecar
from nla.schema import INJECT_PLACEHOLDER, wrap_explanation

# The sidecar records the token ids on both sides of {injection_char}, so keep the <concept> tags tight around it.
_DEFAULT_ACTOR_TEMPLATE = """You are a meticulous AI researcher conducting an important investigation into activation vectors from a language model. Your overall task is to describe the semantic content of that activation vector.

We will pass the vector enclosed in <concept> tags into your context. You must then produce an explanation for the vector, enclosed within <explanation> tags. The explanation consists of 2-3 text snippets describing that vector.

Here is the vector:

<concept>{injection_char}</concept>

Please provide an explanation."""
# the AR is read at the last token of this prompt
_DEFAULT_CRITIC_TEMPLATE = "Summary of the following text: <text>{explanation}</text> <summary>"
_CHUNK_SIZE = 4096

# carried into every training parquet: the data builders re-forward the text and the judge reward
# reads it as the document prefix
_ROW_META_COLS = ["n_raw_tokens", "activation_layer", "doc_id", "detokenized_text_truncated"]

_PROMPT_STRUCT = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
_ROW_META_FIELDS = [
    ("n_raw_tokens", pa.int64()),
    ("activation_layer", pa.int64()),
    ("doc_id", pa.string()),
    ("detokenized_text_truncated", pa.string()),
]


def _schema_for(stage: str, d_model: int) -> pa.Schema:
    # fixed-size list: take() on a variable-length list returns wrong vectors once the values buffer passes 4 GiB
    av = pa.list_(pa.float32(), d_model)
    match stage:
        case "av_sft":
            core = [
                ("prompt", _PROMPT_STRUCT),
                ("response", pa.string()),
                ("activation_vector", av),
            ]
        case "rl":
            core = [
                ("prompt", _PROMPT_STRUCT),
                ("activation_vector", av),
            ]
        case "ar_sft":
            core = [
                ("prompt", pa.string()),
                ("activation_vector", av),
            ]
        case _:
            raise AssertionError(f"unreachable: stage={stage!r}")
    return pa.schema(core + _ROW_META_FIELDS)


def _build_av_sft_cols(
    batch: pa.RecordBatch, actor_prompt_content: str
) -> dict[str, pa.Array]:
    n = len(batch)
    api_expl = batch.column("api_explanation").to_pylist()
    prompt_msg = [{"role": "user", "content": actor_prompt_content}]
    return {
        "prompt": pa.array([prompt_msg] * n, type=_PROMPT_STRUCT),
        "response": pa.array([wrap_explanation(e) for e in api_expl], type=pa.string()),
    }


def _build_rl_cols(batch: pa.RecordBatch, actor_prompt_content: str) -> dict[str, pa.Array]:
    n = len(batch)
    prompt_msg = [{"role": "user", "content": actor_prompt_content}]
    return {
        "prompt": pa.array([prompt_msg] * n, type=_PROMPT_STRUCT),
    }


def _build_ar_sft_cols(
    batch: pa.RecordBatch, critic_template: str, suffix_ids: list[int], tokenizer: Any
) -> dict[str, pa.Array]:
    api_expl = batch.column("api_explanation").to_pylist()
    prompts: list[str] = []
    n_suf = len(suffix_ids)
    for expl in api_expl:
        prompt = critic_template.format(explanation=expl)
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        assert len(ids) >= n_suf and ids[-n_suf:] == suffix_ids, (
            f"critic prompt does not end with expected suffix IDs {suffix_ids}. "
            f"Got tail: {ids[-n_suf:] if len(ids) >= n_suf else ids}. "
            f"Prompt: {prompt[:200]!r}... "
            f"This means the explanation's final characters merged with the "
            f"template suffix at the BPE boundary. Either the explanation ends "
            f"with an unusual sequence, or the critic template needs a delimiter "
            f"before the suffix."
        )
        prompts.append(prompt)
    return {
        "prompt": pa.array(prompts, type=pa.string()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="stage2 output (for av_sft/ar_sft) or stage1 output (for rl)")
    p.add_argument("--stage", required=True, choices=["av_sft", "ar_sft", "rl"])
    p.add_argument("--output", required=True)
    args = p.parse_args()

    in_meta = read_sidecar(args.input)
    assert in_meta.stage == "base", (
        f"expected stage=base input (from stage1 or stage2), got stage={in_meta.stage!r}. "
        f"Re-feeding stage3 output into stage3 would produce double-wrapped garbage."
    )
    assert in_meta.extraction.norm == "none", (
        f"expected raw vectors (norm='none') from upstream, got norm={in_meta.extraction.norm!r}. "
        f"Data-gen never normalizes — if this sidecar claims otherwise, something "
        f"upstream transformed the data or the sidecar is stale. Training-side code "
        f"is the only place that should normalize."
    )

    tokenizer = load_tokenizer(in_meta.extraction.base_model)

    critic_template_for_meta = _DEFAULT_CRITIC_TEMPLATE if args.stage == "ar_sft" else None
    token_meta = build_token_meta(
        tokenizer, _DEFAULT_ACTOR_TEMPLATE, critic_template=critic_template_for_meta
    )
    inj_id = token_meta.injection_token_id
    suffix_ids = token_meta.critic_suffix_ids

    actor_prompt_content = _DEFAULT_ACTOR_TEMPLATE.format(injection_char=INJECT_PLACEHOLDER)

    in_pf = pq.ParquetFile(args.input)
    in_col_names = in_pf.schema_arrow.names
    if args.stage in ("av_sft", "ar_sft"):
        assert "api_explanation" in in_col_names, (
            f"stage={args.stage} requires api_explanation column — run stage2 first. "
            f"Available columns: {in_col_names}"
        )
    assert in_pf.metadata.num_rows > 0, (
        "input parquet is empty — nothing to build. Check upstream split fractions."
    )

    out_schema = _schema_for(args.stage, in_meta.extraction.d_model)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    passthrough_cols = ["activation_vector", *_ROW_META_COLS]
    with pq.ParquetWriter(args.output, out_schema) as writer:
        for batch in tqdm(in_pf.iter_batches(batch_size=_CHUNK_SIZE), desc="chunks",
                          total=(in_pf.metadata.num_rows + _CHUNK_SIZE - 1) // _CHUNK_SIZE):
            match args.stage:
                case "av_sft":
                    built = _build_av_sft_cols(batch, actor_prompt_content)
                case "ar_sft":
                    assert suffix_ids is not None
                    built = _build_ar_sft_cols(batch, _DEFAULT_CRITIC_TEMPLATE, suffix_ids, tokenizer)
                case "rl":
                    built = _build_rl_cols(batch, actor_prompt_content)
                case _:
                    raise AssertionError(f"unreachable: stage={args.stage!r}")

            for col in passthrough_cols:
                built[col] = batch.column(col)

            writer.write_table(pa.table(built, schema=out_schema))
            row_count += len(batch)

    out_meta = replace(
        in_meta,
        dataset_id=f"{args.stage}_{in_meta.dataset_id.removeprefix('base_')}",
        stage=args.stage,
        row_count=row_count,
        tokens=token_meta,
        prompt_templates={"actor": _DEFAULT_ACTOR_TEMPLATE, "critic": _DEFAULT_CRITIC_TEMPLATE},
        parent_datasets=[in_meta.dataset_id],
        created_by="nla.datagen.stage3_build",
        created_at="",
    )
    write_sidecar(args.output, out_meta)
    print(f"wrote {row_count} rows ({args.stage}) → {args.output}")
    print(f"injection: {token_meta.injection_char!r} id={inj_id} "
          f"neighbors=({token_meta.injection_left_neighbor_id}, {token_meta.injection_right_neighbor_id})")
    if args.stage == "ar_sft":
        print(f"critic_suffix_ids: {suffix_ids} (extraction at tokens[-1])")


if __name__ == "__main__":
    main()
