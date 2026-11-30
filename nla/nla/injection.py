# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import torch


def inject_at_marked_positions(
    input_ids: torch.Tensor,
    embeddings: torch.Tensor,
    vectors: torch.Tensor,
    inj_id: int,
    left_id: int,
    right_id: int,
    skip_neighbor_check: bool = False,
) -> torch.Tensor:
    """input_ids is [B, S], or [1, T] for a packed stream. `vectors` [N, d], already rescaled to `injection_scale`,
    are consumed in stream order, one per marker. A marker counts only between left_id and right_id (this rejects
    the marker character in response text), except with `skip_neighbor_check`, for K consecutive markers."""
    seq_len = input_ids.shape[-1]
    assert input_ids.shape == embeddings.shape[:-1], (
        f"input_ids {tuple(input_ids.shape)} and embeddings "
        f"{tuple(embeddings.shape[:-1])} batch dims must match"
    )
    assert vectors.ndim == 2 and vectors.shape[1] == embeddings.shape[-1], (
        f"vectors must be [N, d_model], got {tuple(vectors.shape)}, "
        f"d_model={embeddings.shape[-1]}"
    )
    out = embeddings.clone()
    vectors = vectors.to(out.device, out.dtype)
    matches = (input_ids == inj_id).nonzero()  # [M, 2] rows of (batch_idx, seq_idx), sorted row-major
    match_list = matches.tolist()
    vec_idx = 0
    for b, p in match_list:
        if p == 0 or p == seq_len - 1:
            continue
        if not skip_neighbor_check:
            if not (input_ids[b, p - 1] == left_id and input_ids[b, p + 1] == right_id):
                continue
        # the bound check sends an overflow to the count-mismatch error below instead of an IndexError
        if vec_idx < vectors.shape[0]:
            out[b, p] = vectors[vec_idx]
        vec_idx += 1
    expected = vectors.shape[0]
    if vec_idx != expected:
        msg = (
            f"found {vec_idx} injection sites with correct neighbors, expected {expected}. "
            f"Check prompt template drift, tokenizer version, cp accidentally >1, "
            f"or (RL) rollout samples with multimodal_train_inputs=None skipped in concat."
        )
        # An exception on one rank leaves the others waiting in a collective until the NCCL timeout.
        if torch.distributed.is_initialized():
            print(f"[inject_at_marked_positions] FATAL: {msg}", flush=True)
            torch.distributed.destroy_process_group()
        raise RuntimeError(msg)
    return out
