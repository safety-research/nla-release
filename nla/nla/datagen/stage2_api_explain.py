# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: add an `api_explanation` column, written by Claude (Anthropic Message Batches API) from each row's text.
Rows without a usable response are dropped. Finished chunks are kept in `<output>.chunks/` and skipped on restart."""

import argparse
import re
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from nla.datagen._common import parse_kwargs
from nla.datagen.batch_provider import BatchAnthropicProvider
from nla.datagen.sidecar import NLAApiSummaryMeta, read_sidecar, write_sidecar

# The target-generation prompt of the paper's appendix. Its word limit keeps a response and its
# closing tag inside max_tokens.
_DEFAULT_INSTRUCTION = """A language model needs to predict what text comes next after a snippet which will be presented to you shortly. Identify the 2-3 most important features it would use for this prediction.
Focus on what the language model must be "thinking about" at the point where the provided text ends. You should not need to reference the fact that the text is truncated/incomplete/a prefix: the language model is causal, so only sees the prefix to what it predicts and this is implicit.
Order features by what is most important for predicting the next tokens. Each feature should consist of a concise ~10-20 word description. Feel free to include specific textual examples inline.

Feature types to consider (as inspiration, not a rigid checklist):
- Syntactic/structural constraints: "unclosed parenthesis requires matching close"
- Immediate semantic expectations: "list promised three items but only two given"
- Stylistic/register patterns: "formal academic tone maintained throughout"
- Narrative/argumentative momentum: "thesis stated, supporting evidence now expected"
- Domain/genre signals: "medical case history following SOAP format"
- Repetition/continuation patterns: "same phrase structure repeating with variations"

The final feature must describe the very end of the presented sequence: its role, what it's part of, and immediate constraints on what follows.

Format — IMPORTANT: keep to ~80-100 words total and ALWAYS close the tag:
<analysis>
[first feature — include specific examples when relevant]
[second feature]
[final feature: the last token, its role, immediate constraints]
</analysis>

Text to analyze:

<begin_text>{text}<end_text>"""

_DEFAULT_RESPONSE_PATTERN = r"<analysis>\s*(.*?)\s*</analysis>"

_MIN_FEATURES = 2

_LIST_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"[-*•+–—]"
    r"|\d+[.)]"
    r"|\(\d+\)"
    r"|[a-zA-Z][.)]"
    r"|\([a-zA-Z]\)"
    r"|[ivxIVX]+[.)]"
    r")\s+"
)
_BOLD_WRAP_RE = re.compile(r"^\*\*(.+?)\*\*\s*")


def _extract_and_clean(raw: str, pattern: str) -> str | None:
    m = re.search(pattern, raw, flags=re.DOTALL)
    if m is None:
        return None
    content = m.group(1)

    cleaned: list[str] = []
    for line in content.split("\n"):
        line = _LIST_PREFIX_RE.sub("", line)
        line = _BOLD_WRAP_RE.sub(r"\1 ", line)
        line = line.strip().strip("*_")
        if line:
            cleaned.append(line)
    return "\n\n".join(cleaned)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="SFT subset parquet from stage1 (av_sft_raw or ar_sft_raw)")
    p.add_argument("--output", required=True)
    p.add_argument("--provider-kwargs", default=None,
                   help="JSON dict of extra kwargs for the BatchAnthropicProvider constructor")
    p.add_argument("--chunk-size", type=int, default=512, help="rows per provider.complete() call")
    args = p.parse_args()

    in_meta = read_sidecar(args.input)
    provider = BatchAnthropicProvider(**parse_kwargs(args.provider_kwargs))

    table = pq.read_table(args.input)
    out_schema = table.schema.append(pa.field("api_explanation", pa.string()))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    chunks_dir = Path(f"{args.output}.chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    def _process_chunk(chunk: pa.Table) -> tuple[pa.Table, int]:
        texts = chunk.column("detokenized_text_truncated").to_pylist()
        prompts = [_DEFAULT_INSTRUCTION.format(text=t) for t in texts]
        raw_completions = provider.complete(prompts) if prompts else []
        assert len(raw_completions) == len(prompts), (
            f"provider returned {len(raw_completions)} completions for {len(prompts)} prompts"
        )
        dropped = 0
        keep_mask: list[bool] = []
        explanations: list[str] = []
        for j, raw in enumerate(raw_completions):
            if raw is not None:
                assert isinstance(raw, str) and raw, (
                    f"provider returned bad completion at index {j}: {raw!r} (must be str or None)."
                )
            cleaned = None if raw is None else _extract_and_clean(raw, _DEFAULT_RESPONSE_PATTERN)
            if cleaned is None or cleaned.count("\n\n") + 1 < _MIN_FEATURES:
                dropped += 1
                keep_mask.append(False)
                continue
            keep_mask.append(True)
            explanations.append(cleaned)
        if not all(keep_mask):
            chunk = chunk.filter(pa.array(keep_mask, type=pa.bool_()))
        return chunk.append_column("api_explanation", pa.array(explanations, type=pa.string())), dropped

    dropped_count = 0
    chunk_paths: list[Path] = []
    chunk_starts = list(range(0, table.num_rows, args.chunk_size))
    skipped = 0
    for chunk_start in tqdm(chunk_starts, desc="chunks"):
        chunk_path = chunks_dir / f"chunk_{chunk_start:08d}.parquet"
        chunk_paths.append(chunk_path)
        if chunk_path.exists():
            skipped += 1
            continue
        chunk_out, dropped = _process_chunk(table.slice(chunk_start, args.chunk_size))
        dropped_count += dropped
        tmp = chunk_path.with_suffix(".tmp")
        pq.write_table(chunk_out, tmp)
        tmp.rename(chunk_path)
    if skipped:
        print(f"  resumed: skipped {skipped}/{len(chunk_starts)} already-completed chunks")

    row_count = 0
    with pq.ParquetWriter(args.output, out_schema) as writer:
        for p in chunk_paths:
            t = pq.read_table(p)
            writer.write_table(t)
            row_count += t.num_rows

    api_meta = NLAApiSummaryMeta(
        model=provider.model,
        max_tokens=provider.max_tokens,
        temperature=provider.temperature,
        instruction_prompt=_DEFAULT_INSTRUCTION,
    )
    out_meta = replace(
        in_meta,
        dataset_id=f"{in_meta.dataset_id}__explained",
        row_count=row_count,
        api_summaries=api_meta,
        parent_datasets=[in_meta.dataset_id],
        created_by="nla.datagen.stage2_api_explain",
        created_at="",
    )
    write_sidecar(args.output, out_meta)
    assert row_count > 0, (
        f"ALL {dropped_count} rows dropped — either responses didn't match "
        f"{_DEFAULT_RESPONSE_PATTERN!r} (truncated?), or had fewer than {_MIN_FEATURES} "
        f"features after cleanup. Try increasing max_tokens."
    )
    print(f"wrote {row_count} rows → {args.output}")
    if dropped_count > 0:
        print(f"  DROPPED {dropped_count} rows (response didn't match extract pattern)")


if __name__ == "__main__":
    main()
