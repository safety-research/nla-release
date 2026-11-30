# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import torch

from miles.utils.processing_utils import load_tokenizer

from nla.config import load_nla_config, resolve_sidecar_source, verify_critic_suffix
from nla.schema import MM_ACTIVATION_KEY


_TOKENIZER = None
_SUFFIX_IDS: list[int] | None = None
_SUFFIX_CHECKED = False


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    assert args.rollout_global_dataset

    global _TOKENIZER, _SUFFIX_IDS, _SUFFIX_CHECKED
    if _TOKENIZER is None:
        _TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        cfg = load_nla_config(
            resolve_sidecar_source(
                explicit=getattr(args, "nla_sidecar_source", None),
                hf_checkpoint=args.hf_checkpoint,
                prompt_data=getattr(args, "prompt_data", None),
            ),
            _TOKENIZER,
        )
        _SUFFIX_IDS = cfg.critic_suffix_ids

    samples = data_buffer.get_samples(args.rollout_batch_size)

    for group in samples:
        (sample,) = group
        prompt = sample.prompt
        assert isinstance(prompt, str), (
            f"critic SFT requires string prompt (got {type(prompt).__name__}). "
            f"AR-SFT parquet's prompt column should be the complete formatted critic input."
        )

        # add_special_tokens=True matches the tokenization at activation capture (a no-op for Qwen: no BOS token).
        token_ids = _TOKENIZER(prompt, add_special_tokens=True)["input_ids"]

        if not _SUFFIX_CHECKED and _SUFFIX_IDS is not None:
            verify_critic_suffix(token_ids, _SUFFIX_IDS, context=f"rollout_id={rollout_id}, first sample")
            _SUFFIX_CHECKED = True

        sample.tokens = token_ids
        sample.response_length = 0
        sample.reward = 0.0
        sample.loss_mask = []

        activation = torch.tensor(
            sample.metadata["activation_vector"], dtype=torch.float32
        ).view(1, -1)
        sample.multimodal_train_inputs = {MM_ACTIVATION_KEY: activation}

    return samples
