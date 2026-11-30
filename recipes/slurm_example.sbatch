#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: sbatch -J nla_<recipe>_s<seed> recipes/slurm_example.sbatch <recipe> [<seed>]
# Slurm does not expand shell variables in the --output path below.
#SBATCH --job-name=nla
#SBATCH --partition=PARTITION
#SBATCH --qos=QOS
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=1-12:00:00
#SBATCH --output=/path/to/logs/%x_%j.out
set -uo pipefail
RECIPE=${1:?recipe: file stem in recipes/settings/}
SEED=${2:-1234}
case "$SEED" in 1234) _tag=s1 ;; 2024) _tag=s2 ;; 42) _tag=s3 ;; *) _tag=s$SEED ;; esac; SEED_TAG=${SEED_TAG:-$_tag}

# source /path/to/venv/bin/activate
export NLA_EXP=${NLA_EXP:?experiment root (holds datagen/, data/, runs/)}
export NLA_REPO=${NLA_REPO:?path to the nla/ directory of this repository}
export MILES_REPO=${MILES_REPO:?patched miles checkout}
export HF_HOME=${HF_HOME:?Hugging Face cache directory}
export PYTHONPATH="$NLA_REPO:$MILES_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export NCCL_NVLS_ENABLE=0
export NLA_PG_READY_MAX_TRIES=16

export NLA_EMBED_DUMP_DIR=${NLA_EMBED_DUMP_DIR:-/dev/shm/nla_${SLURM_JOB_ID:-$$}}
mkdir -p "$NLA_EMBED_DUMP_DIR"
cleanup() { trap - SIGTERM SIGINT SIGQUIT EXIT; kill -TERM -$$ 2>/dev/null; wait; rm -rf "$NLA_EMBED_DUMP_DIR"; exit 143; }
trap cleanup SIGTERM SIGINT SIGQUIT
trap 'rm -rf "$NLA_EMBED_DUMP_DIR"' EXIT

source "$NLA_REPO/../recipes/settings/$RECIPE.env"

case "$ENTRY" in
  rl.sh)
    for f in "$RL_PARQUET" "$INSTRUCT_MODEL/config.json" "$CRITIC_SL_CKPT/value_head.safetensors"; do
      [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }
    done
    mkdir -p "$RUN_DIR"
    if [ -f "$RUN_DIR/actor/latest_checkpointed_iteration.txt" ]; then
      echo "[nla] resume $RUN_DIR at iteration $(cat "$RUN_DIR/actor/latest_checkpointed_iteration.txt")"
      LOAD_ARGS=(--load "$RUN_DIR/actor" --critic-load "$CRITIC_SL_CKPT" --critic-load-dcp "$RUN_DIR/critic")
      if [ -n "${NLA_ANCHOR_POOL_INIT:-}" ]; then
        # attention pooling resumes the run's own pooler and its AdamW state, not the warm start's
        AP_DIR="$RUN_DIR/actor/iter_$(printf %07d "$(cat "$RUN_DIR/actor/latest_checkpointed_iteration.txt")")"
        [ -f "$AP_DIR/nla_anchor_pooler.pt" ] || { echo "FATAL: missing $AP_DIR/nla_anchor_pooler.pt"; exit 1; }
        export NLA_ANCHOR_POOL_INIT="$AP_DIR/nla_anchor_pooler.pt"
        [ -f "$AP_DIR/nla_anchor_pooler_optim.pt" ] && export NLA_ANCHOR_POOL_OPTIM_INIT="$AP_DIR/nla_anchor_pooler_optim.pt"
      fi
    else
      echo "[nla] fresh start from $ACTOR_BASE (actor optimizer: ${ACTOR_INIT_OPTIM:-unset})"
      LOAD_ARGS=(--load "$ACTOR_BASE" --critic-load "$CRITIC_SL_CKPT" --finetune)
      case "${ACTOR_INIT_OPTIM:-}" in
        fresh) LOAD_ARGS+=(--nla-no-load-optim) ;;
        load) ;;
        *) echo "FATAL: set ACTOR_INIT_OPTIM=fresh|load in $RECIPE.env"; exit 1 ;;
      esac
    fi
    # rl.sh appends "$@" last, so these override its own --load and --ref-load defaults
    ENTRY_ARGS+=(--seed "$SEED" --ref-load "$INSTRUCT_MODEL" "${LOAD_ARGS[@]}")
    ;;
  critic_sft.sh)
    if [ ! -f "$CRITIC_INIT_CKPT/config.json" ]; then
      srun --ntasks=1 python -m nla.scripts.prepare_critic_checkpoint \
        --base-model "$BASE_MODEL" --num-layers "$CRITIC_NUM_LAYERS" \
        --dataset-sidecar "$AR_SFT_PARQUET" --output "$CRITIC_INIT_CKPT" || exit 1
    fi
    ;;
esac
if declare -F precheck >/dev/null; then precheck || exit 1; fi

srun --ntasks=1 bash -c 'ray stop --force >/dev/null 2>&1 || true'
cd "$MILES_REPO"
echo "[nla] $RECIPE seed=$SEED start $(date)"
srun bash "$NLA_REPO/configs/$ENTRY" "${ENTRY_ARGS[@]}"
rc=$?
if [ "$rc" -eq 0 ] && declare -F postcheck >/dev/null; then postcheck || rc=1; fi
echo "[nla] $RECIPE seed=$SEED done $(date) rc=$rc"
exit $rc
