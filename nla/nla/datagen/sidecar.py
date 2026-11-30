# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from nla.schema import SIDECAR_SUFFIX, NLATokenMeta

SCHEMA_VERSION = 1


@dataclass
class NLAExtractionMeta:
    base_model: str
    d_model: int
    layer_index: int
    norm: str  # always "none": vectors are stored raw and training rescales them
    corpus: str
    corpus_slice: dict[str, int]
    positions_per_doc: int


@dataclass
class NLAApiSummaryMeta:
    model: str
    max_tokens: int
    temperature: float
    instruction_prompt: str


@dataclass
class NLADatasetMeta:
    dataset_id: str
    stage: str  # base | av_sft | ar_sft | rl
    row_count: int
    extraction: NLAExtractionMeta
    kind: str = "nla_dataset"
    schema_version: int = SCHEMA_VERSION
    tokens: NLATokenMeta | None = None
    prompt_templates: dict[str, str] = field(default_factory=dict)
    api_summaries: NLAApiSummaryMeta | None = None
    parent_datasets: list[str] = field(default_factory=list)
    created_at: str = ""
    created_by: str = ""


_TRAINING_STAGES = {"av_sft", "ar_sft", "rl"}


def serialize_sidecar(meta: NLADatasetMeta) -> str:
    if meta.stage in _TRAINING_STAGES:
        assert meta.tokens is not None, (
            f"stage={meta.stage!r} requires NLATokenMeta — training-side config.py "
            f"reads the injection token IDs from it. Set meta.tokens before writing."
        )
        assert meta.prompt_templates.get("actor"), (
            f"stage={meta.stage!r} requires prompt_templates['actor'] — training MUST use "
            f"the exact template or injection position drifts."
        )
        if meta.stage == "ar_sft":
            assert meta.tokens.critic_suffix_ids is not None, (
                "stage=ar_sft requires critic_suffix_ids for last-token extraction verification"
            )
            assert meta.prompt_templates.get("critic"), (
                "stage=ar_sft requires prompt_templates['critic']"
            )
    if not meta.created_at:
        meta.created_at = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()

    d = {k: v for k, v in asdict(meta).items() if v is not None}
    return yaml.safe_dump(d, sort_keys=False)


def deserialize_sidecar(text: str) -> NLADatasetMeta:
    d = yaml.safe_load(text)
    assert d["kind"] == "nla_dataset", f"not an NLA dataset sidecar: kind={d['kind']!r}"
    assert d["schema_version"] == SCHEMA_VERSION, (
        f"sidecar schema version {d['schema_version']} != expected {SCHEMA_VERSION}"
    )

    d["extraction"] = NLAExtractionMeta(**d["extraction"])
    if d.get("tokens") is not None:
        d["tokens"] = NLATokenMeta(**d["tokens"])
    if d.get("api_summaries") is not None:
        d["api_summaries"] = NLAApiSummaryMeta(**d["api_summaries"])

    known = {f.name for f in dataclasses.fields(NLADatasetMeta)}
    return NLADatasetMeta(**{k: v for k, v in d.items() if k in known})


def write_sidecar(parquet_path: str, meta: NLADatasetMeta) -> None:
    Path(parquet_path + SIDECAR_SUFFIX).write_text(serialize_sidecar(meta))


def read_sidecar(parquet_path: str) -> NLADatasetMeta:
    return deserialize_sidecar(Path(parquet_path + SIDECAR_SUFFIX).read_text())

