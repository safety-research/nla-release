# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os

import numpy as np
import ray
import torch

from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample

from nla.config import load_nla_config
from nla.schema import extract_explanation, normalize_activation, select_recon_gold


# The reward of an orthogonal reconstruction at the default mse_scale. The miles patch hard-codes the same value.
FAILED_EXTRACTION_REWARD = -2.0

# Samples arrive staggered over the generation window, so a shorter timeout would flush small batches.
_TAIL_FLUSH_SECONDS = 5.0

_REWARD_BATCH_SIZE = 192

_TOKENIZER = None
_CFG = None

_pending: list[tuple[Sample, asyncio.Future]] = []
_drain_task: asyncio.Task | None = None


def _lazy_init(args):
    global _TOKENIZER, _CFG
    if _TOKENIZER is not None:
        return
    sidecar_dir = args.critic_load
    _TOKENIZER = load_tokenizer(sidecar_dir, trust_remote_code=True)
    # critic_fwd reads the last real token of each row, so with right padding it never attends to padding
    _TOKENIZER.padding_side = "right"
    _CFG = load_nla_config(sidecar_dir, _TOKENIZER)
    assert _CFG.critic_prompt_template is not None, (
        f"critic sidecar at {sidecar_dir!r} has no critic_prompt_template"
    )


def _critic_prompt(explanation: str) -> str:
    return _CFG.critic_prompt_template.format(explanation=explanation)


def _prep_batch(samples: list[Sample]):
    prompts, golds, orig_idx = [], [], []
    for i, s in enumerate(samples):
        # nla_generate also marks as FAILED a response that hit the length cap after closing the tag.
        if s.status != Sample.Status.COMPLETED:
            continue
        expl = extract_explanation(s.response)
        if expl is not None:
            prompts.append(_critic_prompt(expl))
            golds.append(s.metadata["activation_vector"])
            orig_idx.append(i)
    if not prompts:
        return None, []
    # add_special_tokens=True, as in the critic warm start (rollout/sft_critic.py)
    tok = _TOKENIZER(prompts, add_special_tokens=True, padding=True, return_tensors="pt")
    gold = torch.from_numpy(np.stack([np.asarray(g, dtype=np.float32) for g in golds]))  # raw, [B, d] or [B, K*d]
    _nla_K = int(os.environ.get("NLA_INJECT_TOKENS", "1"))
    # With attention pooling, NLA_INJECT_TOKENS also counts the pooled slot, which the stored gold lacks.
    if os.environ.get("NLA_ANCHOR_POOL_RL_TRAIN") == "1":
        _nla_K = _nla_K - 1
    _recon = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
    if _recon > 0:
        _d = gold.shape[1] // _nla_K
        gold = select_recon_gold(gold, _d, _recon)
    elif _nla_K > 1:
        _d = gold.shape[1] // _nla_K
        gold = gold[:, -_d:].contiguous()
    return (tok["input_ids"], tok["attention_mask"], gold), orig_idx


def _mse_to_reward(pred: torch.Tensor, gold: torch.Tensor, scale: float) -> list[float]:
    # As in the critic loss, each reconstructed block is normalized separately so every block weighs equally.
    _recon_all = int(os.environ.get("NLA_RECON_ALL_LAYERS", "0"))
    if _recon_all > 0:
        _N = _recon_all
        d = gold.shape[1] // _N
        pn = normalize_activation(pred.reshape(pred.shape[0], _N, d), scale)
        gn = normalize_activation(gold.reshape(gold.shape[0], _N, d), scale)
        mse = ((pn - gn) ** 2).mean(dim=(1, 2))  # [B]
        return (-mse).tolist()
    pn = normalize_activation(pred, scale)
    gn = normalize_activation(gold, scale)
    mse = ((pn - gn) ** 2).mean(dim=1)  # [B]
    return (-mse).tolist()


async def _drain(args):
    global _drain_task
    _drain_task = None
    batch, _pending[:] = _pending[:], []
    if not batch:
        return
    # A failure below must reach every awaiting future, or the nla_rm callers hang.
    try:
        samples = [s for s, _ in batch]
        rewards = [FAILED_EXTRACTION_REWARD] * len(samples)

        payload, orig_idx = await asyncio.to_thread(_prep_batch, samples)
        if payload is not None:
            ids, mask, gold = payload
            # Every critic rank must take part in the FSDP all-gather. The results are identical.
            handles = args._nla_critic_handles
            refs = [h.critic_fwd.remote(ids, mask) for h in handles]
            pred = await asyncio.to_thread(lambda: ray.get(refs)[0])  # [B, d] or [B, N*d], CPU
            for j, r in zip(orig_idx, _mse_to_reward(pred, gold, _CFG.mse_scale), strict=True):
                rewards[j] = r

        for (_, fut), r in zip(batch, rewards, strict=True):
            fut.set_result(r)
    except BaseException as exc:
        for _, fut in batch:
            if not fut.done():
                fut.set_exception(exc)
        raise


async def _flush_after_timeout(args):
    await asyncio.sleep(_TAIL_FLUSH_SECONDS)
    if _drain_task is not None:  # still us, nobody drained in the window
        await _drain(args)


async def nla_rm(args, sample, **_kwargs):
    global _drain_task
    _lazy_init(args)

    fut = asyncio.get_running_loop().create_future()
    _pending.append((sample, fut))
    if len(_pending) >= _REWARD_BATCH_SIZE:
        if _drain_task is not None:
            _drain_task.cancel()
        await _drain(args)
    elif _drain_task is None:
        _drain_task = asyncio.create_task(_flush_after_timeout(args))
    return await fut
