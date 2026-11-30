# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os

import torch

from miles.utils.mask_utils import MultiTurnLossMaskGenerator
from miles.utils.processing_utils import load_tokenizer

from nla.schema import MM_ACTIVATION_KEY, MM_PREFIX_KEY


_TOKENIZER = None
_MASK_GEN = None
_PREFIX_READER = None


def _get_prefix_reader():
    global _PREFIX_READER
    if _PREFIX_READER is None:
        from nla.prefix_reader import PrefixReader
        _PREFIX_READER = PrefixReader(
            index_path=os.environ["NLA_PREFIX_INDEX"],
            shard_dir=os.environ["NLA_PREFIX_SHARD_DIR"],
        )
    return _PREFIX_READER


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    assert args.rollout_global_dataset

    global _TOKENIZER, _MASK_GEN
    if _TOKENIZER is None:
        _TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    if _MASK_GEN is None:
        _MASK_GEN = MultiTurnLossMaskGenerator(_TOKENIZER, tokenizer_type=args.loss_mask_type)

    samples = data_buffer.get_samples(args.rollout_batch_size)

    for group in samples:
        (sample,) = group
        messages = sample.prompt
        assert isinstance(messages, list), (
            f"actor SFT requires list[dict] prompt (got {type(messages).__name__}). "
            f"NLADataSource keeps list prompts as messages."
        )
        response = sample.metadata["response"]
        messages = messages + [{"role": "assistant", "content": response}]

        token_ids, loss_mask = _MASK_GEN.get_loss_mask(messages)
        response_length = _MASK_GEN.get_response_lengths([loss_mask])[0]

        sample.tokens = token_ids
        sample.response_length = response_length
        sample.reward = 0.0
        sample.loss_mask = loss_mask[-response_length:]

        activation = torch.tensor(
            sample.metadata["activation_vector"], dtype=torch.float32
        ).view(1, -1)
        sample.multimodal_train_inputs = {MM_ACTIVATION_KEY: activation}

        # The layer-24 prefix, [n_prefix, d_model]. Training pools it into the last injected slot.
        if os.environ.get("NLA_ANCHOR_POOL") == "1":
            reader = _get_prefix_reader()
            prefix = reader.get(sample.metadata["doc_id"], sample.metadata["n_raw_tokens"])
            sample.multimodal_train_inputs[MM_PREFIX_KEY] = prefix

    return samples
