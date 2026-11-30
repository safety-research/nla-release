#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: bash rl.sh [train.py flags], run from the miles checkout. The flags given override those below.

: "${RL_PARQUET:?set RL_PARQUET to the RL parquet (e.g. .../data/rl_pool.parquet)}"
: "${INSTRUCT_MODEL:?HF checkpoint supplying tokenizer/config (e.g. Qwen/Qwen3-8B or the warm-start hf/ dir)}"
: "${ACTOR_SFT_CKPT:?iter dir of the actor warm start (e.g. .../runs/sft_baseline/iter_0000966) — supplies nla_meta.yaml; the weights come from --load (README.md, Training)}"
: "${CRITIC_SL_CKPT:?HF dir from critic_sft.sh (e.g. .../runs/sft_critic/iter_0000965/hf) — already truncated, depth is in its config.json}"
: "${RUN_DIR:?}"

# a fixed run id with resume=allow makes a restarted job continue the same wandb run
name=$(basename "$RUN_DIR"); export WANDB_RUN_ID=${WANDB_RUN_ID:-$name} WANDB_RUN_NAME=${WANDB_RUN_NAME:-$name} WANDB_RESUME=${WANDB_RESUME:-allow}

# --use-kl-loss is the KL term of GRPO (the GRPO estimator ignores --kl-coef)
KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"

# The actor dumps its embedding table here after every weight sync. A tmpfs path is much faster than disk.
export NLA_EMBED_DUMP_DIR="${NLA_EMBED_DUMP_DIR:-/dev/shm/nla}"
mkdir -p "$NLA_EMBED_DUMP_DIR"

# the actor and critic data-parallel sizes must be equal (train_actor asserts it)
ACTOR_NODES=${ACTOR_NODES:-1}
ACTOR_GPUS=${ACTOR_GPUS:-4}
CRITIC_NODES=${CRITIC_NODES:-$ACTOR_NODES}
CRITIC_GPUS=${CRITIC_GPUS:-4}
ROLLOUT_GPUS=${ROLLOUT_GPUS:-4}

# actor and critic log to one wandb run (train/* is the actor, train/critic-* the critic)
WANDB_FLAGS=()
if [ "${NLA_WANDB:-1}" = "1" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || [ "${WANDB_MODE:-}" = "offline" ] \
            || grep -qs 'api.wandb.ai' "${HOME}/.netrc"; then
        WANDB_DIR_RESOLVED="${WANDB_DIR:-$RUN_DIR/wandb}"
        mkdir -p "$WANDB_DIR_RESOLVED"
        WANDB_FLAGS=(
            --use-wandb
            --wandb-project "${WANDB_PROJECT:-nla}"
            --wandb-group "$WANDB_RUN_NAME"
            --disable-wandb-random-suffix
            --wandb-dir "$WANDB_DIR_RESOLVED"
        )
        [ -n "${WANDB_TEAM:-}" ] && WANDB_FLAGS+=(--wandb-team "$WANDB_TEAM")
        [ -n "${WANDB_MODE:-}" ] && WANDB_FLAGS+=(--wandb-mode "$WANDB_MODE")
        echo "[rl.sh] wandb ON: project=${WANDB_PROJECT:-nla} run=$WANDB_RUN_NAME dir=$WANDB_DIR_RESOLVED"
    else
        echo "[rl.sh] NLA_WANDB=1 but no WANDB_API_KEY and no 'wandb login' credentials — wandb DISABLED. Set WANDB_API_KEY, run 'wandb login', or set NLA_WANDB=0 to silence." >&2
    fi
fi

python train.py \
    "${WANDB_FLAGS[@]}" \
    --train-backend fsdp \
    --custom-actor-cls-path nla.train_actor.NLAFSDPActor \
    --loss-type policy_loss \
    --advantage-estimator grpo \
    --force-use-critic \
    --n-samples-per-prompt 8 \
    --rollout-function-path miles.rollout.sglang_rollout.generate_rollout \
    --custom-generate-function-path nla.rollout.nla_generate.generate \
    --custom-rm-path nla.reward.nla_rm \
    --data-source-path nla.data_source.NLADataSource \
    --prompt-data "$RL_PARQUET" \
    --input-key prompt \
    --hf-checkpoint "$INSTRUCT_MODEL" \
    --ref-load "$ACTOR_SFT_CKPT" \
    --load "$ACTOR_SFT_CKPT" \
    --nla-sidecar-source "$ACTOR_SFT_CKPT" \
    --save "$RUN_DIR/actor" \
    --critic-load "$CRITIC_SL_CKPT" \
    --critic-save "$RUN_DIR/critic" \
    --critic-lr "${CRITIC_LR:-5e-6}" \
    --actor-num-nodes "$ACTOR_NODES" \
    --actor-num-gpus-per-node "$ACTOR_GPUS" \
    --critic-num-nodes "$CRITIC_NODES" \
    --critic-num-gpus-per-node "$CRITIC_GPUS" \
    --rollout-num-gpus "$ROLLOUT_GPUS" \
    --rollout-max-response-len 150 \
    --rollout-max-context-len 300 \
    `# radix cache off: every request carries the same token ids and differs only in the injected embeddings` \
    --sglang-disable-radix-cache \
    --sglang-context-length 300 \
    --router-history-backend none \
    `# round_robin + no history backend: the cache_aware policy keeps every multi-MB input_embeds body in memory` \
    `# circuit breaker off, short retries: large bodies can drop connections and a tripped breaker idles an engine` \
    --router-policy round_robin \
    --router-disable-circuit-breaker \
    --router-retry-max-backoff-ms 500 --router-retry-max-retries 2 \
    --rollout-batch-size 256 \
    --global-batch-size 256 \
    --num-rollout 500 \
    --rollout-shuffle \
    --micro-batch-size "${ACTOR_MICRO:-8}" \
    --lr "${ACTOR_LR:-5e-6}" --lr-decay-style constant \
    --use-kl-loss --kl-loss-coef "$KL_LOSS_COEF" \
    --save-interval "${SAVE_INTERVAL:-50}" \
    --loss-mask-type qwen \
    ${NLA_DET:+--sglang-enable-deterministic-inference} \
    "$@"
