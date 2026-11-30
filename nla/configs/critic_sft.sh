#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: bash critic_sft.sh [train.py flags], run from the miles checkout. The flags given override those below.

: "${AR_SFT_PARQUET:?set AR_SFT_PARQUET to the AR warm-start parquet (ar_sft.parquet)}"
: "${CRITIC_INIT_CKPT:?set CRITIC_INIT_CKPT to the nla.scripts.prepare_critic_checkpoint output dir}"
: "${SAVE_DIR:?set SAVE_DIR for output}"

python train.py \
    --train-backend fsdp \
    --custom-actor-cls-path nla.train_actor.NLAFSDPActor \
    --nla-model-is-critic \
    --loss-type custom_loss \
    --custom-loss-function-path nla.loss.nla_critic_loss \
    --debug-train-only \
    --disable-compute-advantages-and-returns \
    --rollout-function-path nla.rollout.sft_critic.generate_rollout \
    --data-source-path nla.data_source.NLADataSource \
    --prompt-data "$AR_SFT_PARQUET" \
    --input-key prompt \
    --hf-checkpoint "$CRITIC_INIT_CKPT" \
    --save "$SAVE_DIR" \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 4 \
    --rollout-batch-size 256 \
    --global-batch-size 256 \
    --micro-batch-size 32 \
    --lr 1e-5 --lr-decay-style constant \
    --n-samples-per-prompt 1 \
    --num-epoch "${NUM_EPOCH:-1}" \
    --save-interval "${SAVE_INTERVAL:-500}" \
    "$@"
