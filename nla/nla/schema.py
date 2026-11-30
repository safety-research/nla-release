# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

SIDECAR_SUFFIX = ".nla_meta.yaml"  # dataset sidecar: {parquet_path}.nla_meta.yaml
SIDECAR_BASENAME = "nla_meta.yaml"  # checkpoint sidecar: {checkpoint_dir}/nla_meta.yaml

EXPLANATION_OPEN = "<explanation>"
EXPLANATION_CLOSE = "</explanation>"
EXPLANATION_RE = re.compile(
    f"{re.escape(EXPLANATION_OPEN)}(.*?){re.escape(EXPLANATION_CLOSE)}",
    re.DOTALL,
)


def wrap_explanation(text: str) -> str:
    return f"{EXPLANATION_OPEN}\n{text}\n{EXPLANATION_CLOSE}"


def extract_explanation(response: str) -> str | None:
    """Stripped, so that the critic prompt matches the AR warm-start data."""
    m = EXPLANATION_RE.search(response)
    return m.group(1).strip() if m else None


# Flat [K*d_model] list, raw (not rescaled). A block stack is ordered earliest block first.
ACTIVATION_COLUMN = "activation_vector"

INJECT_PLACEHOLDER = "<INJECT>"

# keys of Sample.multimodal_train_inputs
MM_ACTIVATION_KEY = "nla_activation"  # [1, K*d_model], raw
MM_CRITIC_TOKENS_KEY = "nla_critic_tokens"  # [seq_len]
# The warm start stores the sample's prefix [n_prefix, d_model] in bf16. The RL rollout stores a [1, 2] int64
# (row id, n_prefix) and the trainer reads the prefix from the flat store.
MM_PREFIX_KEY = "nla_prefix"

SCALE_SQRT_D = "sqrt_d_model"


def resolve_target_scale(raw: float | str | None, d_model: int) -> float | None:
    if raw is None:
        return None
    if raw == SCALE_SQRT_D:
        return math.sqrt(d_model)
    if isinstance(raw, str):
        return float(raw)
    assert isinstance(raw, (int, float)), (
        f"scale must be None, {SCALE_SQRT_D!r}, or a number; got {raw!r}"
    )
    return float(raw)


@dataclass
class NLATokenMeta:
    injection_char: str
    injection_token_id: int
    injection_left_neighbor_id: int
    injection_right_neighbor_id: int
    critic_suffix_ids: list[int] | None = None


def sidecar_path_for(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir() or (not p.exists() and p.suffix == ""):
        return p / SIDECAR_BASENAME
    return p.with_name(p.name + SIDECAR_SUFFIX)


def normalize_activation(v: torch.Tensor, target_scale: float | None) -> torch.Tensor:
    if target_scale is None:
        return v
    norm_fp32 = v.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v / (norm_fp32 / target_scale).to(v.dtype)


def compute_predict_mean_baselines(vectors: torch.Tensor, mse_scale: float | None) -> float:
    v_norm = normalize_activation(vectors.float(), mse_scale)
    mu = v_norm.mean(dim=0, keepdim=True)
    return ((v_norm - mu) ** 2).mean().item()


def recon_readout_offsets(device=None) -> "torch.Tensor | None":
    """Offsets from the last prompt token. The AR reads block j (in NLA_RECON_STACK_IDX order) at the j-th offset."""
    if os.environ.get("NLA_RECON_READOUT", "head") != "tokens":
        return None
    R = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
    assert R > 1, "NLA_RECON_READOUT=tokens needs NLA_RECON_ALL_LAYERS >= 2"
    return torch.arange(-(R - 1), 1, device=device)


def select_recon_gold(v: "torch.Tensor", d_model: int, n_recon: int) -> "torch.Tensor":
    """[..., G*d] -> [..., n_recon*d]: the blocks at the 0-based stack positions NLA_RECON_STACK_IDX."""
    idx = [int(x) for x in os.environ["NLA_RECON_STACK_IDX"].split(",") if x.strip()]
    assert len(idx) == n_recon, f"NLA_RECON_STACK_IDX has {len(idx)} idx != n_recon {n_recon}"
    lead = v.shape[:-1]
    G = v.shape[-1] // d_model
    return v.reshape(*lead, G, d_model)[..., idx, :].reshape(*lead, len(idx) * d_model).contiguous()


def load_predict_mean_baselines(
    parquet_source: str, mse_scale: float | None, max_rows: int = 50_000,
    last_d: int | None = None,
) -> float:
    """`last_d=d` keeps the last slot of a [K*d] column, the critic's target when no stack positions are selected."""
    mat = _read_first_rows(parquet_source, max_rows)
    if last_d is not None:
        mat = mat[:, -last_d:]
    V = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32))
    return compute_predict_mean_baselines(V, mse_scale)


def _read_first_rows(parquet_source: str, max_rows: int) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor
    pf = pq.ParquetFile(parquet_source)
    rgs, n = [], 0
    for i in range(pf.metadata.num_row_groups):
        rgs.append(i)
        n += pf.metadata.row_group(i).num_rows
        if n >= max_rows:
            break

    def _one(i):
        col = pq.ParquetFile(parquet_source).read_row_group(i, columns=[ACTIVATION_COLUMN], use_threads=False).column(0)
        parts = [c.flatten().to_numpy(zero_copy_only=False) for c in col.chunks]
        flat = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return flat.reshape(len(col), -1)

    with ThreadPoolExecutor(16) as ex:
        return np.concatenate(list(ex.map(_one, rgs)), axis=0)[:max_rows]


def load_predict_mean_baselines_perlayer(
    parquet_source: str, mse_scale: float | None, n_layers: int, d_model: int,
    max_rows: int = 50_000,
) -> list[float]:
    """Each block is rescaled to `mse_scale` separately, as in the loss."""
    _mat = _read_first_rows(parquet_source, max_rows)
    _n = _mat.shape[0]
    # the same selection as select_recon_gold
    _idx = [int(x) for x in os.environ["NLA_RECON_STACK_IDX"].split(",") if x.strip()]
    _G = _mat.shape[1] // d_model
    _mat = _mat.reshape(_n, _G, d_model)[:, _idx, :].reshape(_n, len(_idx) * d_model)
    V = torch.from_numpy(np.ascontiguousarray(_mat, dtype=np.float32))
    v_norm = normalize_activation(V.view(-1, n_layers, d_model), mse_scale)
    mu = v_norm.mean(dim=0, keepdim=True)                                    # [1, N, d]
    rawvar = ((v_norm - mu) ** 2).mean(dim=(0, 2))                           # [N]
    return [float(x) for x in rawvar]


def compute_canonical_neighbors(
    tokenizer: Any,
    actor_template: str,
    injection_char: str,
    injection_token_id: int,
) -> tuple[int, int]:
    content = actor_template.format(injection_char=injection_char)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
    )
    matches = [i for i, tid in enumerate(ids) if tid == injection_token_id]
    assert len(matches) == 1, (
        f"injection token id {injection_token_id} ({injection_char!r}) appears "
        f"{len(matches)}× in canonical actor prompt (expected 1). Template: {content!r}"
    )
    p = matches[0]
    assert 0 < p < len(ids) - 1, (
        f"injection token at position {p} is at edge of sequence (len={len(ids)})"
    )
    return ids[p - 1], ids[p + 1]
