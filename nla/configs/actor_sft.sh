#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: bash actor_sft.sh [train.py flags], run from the miles checkout. The flags given override those below.

: "${AV_SFT_PARQUET:?set AV_SFT_PARQUET to the AV warm-start parquet (av_sft.parquet)}"
: "${INSTRUCT_MODEL:?set INSTRUCT_MODEL to the HF checkpoint supplying tokenizer, config and initial weights}"
: "${SAVE_DIR:?set SAVE_DIR for output}"
: "${INJ_SCALE:?set INJ_SCALE — L2 norm injected vectors are rescaled to (paper: 150; or sqrt_d_model)}"

python train.py \
    --train-backend fsdp \
    --custom-actor-cls-path nla.train_actor.NLAFSDPActor \
    --loss-type sft_loss \
    --debug-train-only \
    --disable-compute-advantages-and-returns \
    --rollout-function-path nla.rollout.sft_actor.generate_rollout \
    --data-source-path nla.data_source.NLADataSource \
    --prompt-data "$AV_SFT_PARQUET" \
    --input-key prompt \
    --hf-checkpoint "$INSTRUCT_MODEL" \
    --save "$SAVE_DIR" \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 4 \
    --rollout-batch-size 256 \
    --global-batch-size 256 \
    --micro-batch-size 4 \
    --lr 1e-5 --lr-decay-style constant \
    --n-samples-per-prompt 1 \
    --loss-mask-type qwen \
    --nla-injection-scale "$INJ_SCALE" \
    --num-epoch "${NUM_EPOCH:-1}" \
    --save-interval "${SAVE_INTERVAL:-500}" \
    "$@"
rc=$?

# FSDP saves only the distributed checkpoint, and rl.sh needs an hf/ export of the final iteration as INSTRUCT_MODEL.
if [ "$rc" -eq 0 ] && [ -f "$SAVE_DIR/latest_checkpointed_iteration.txt" ]; then
    _LAST=$(cat "$SAVE_DIR/latest_checkpointed_iteration.txt")
    _ITER="$SAVE_DIR/$(printf 'iter_%07d' "$_LAST")"
    if [ -d "$_ITER/model" ] && [ ! -f "$_ITER/hf/config.json" ]; then
        _ORIGIN="$INSTRUCT_MODEL"
        # a Hub id resolves to its snapshot in the local HF cache
        [ -d "$_ORIGIN" ] || _ORIGIN=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${INSTRUCT_MODEL//\//--}/snapshots/"*/ "${HF_HOME:-$HOME/.cache/huggingface}/models--${INSTRUCT_MODEL//\//--}/snapshots/"*/ 2>/dev/null | head -1)
        _REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
        echo "[actor_sft inline hf-export] $_ITER/model -> hf (origin=$_ORIGIN)"
        if [ -n "$_ORIGIN" ] && [ -d "$_ORIGIN" ] && python "$_REPO/../third_party/miles/convert_fsdp_to_hf.py" \
                --input-dir "$_ITER" --output-dir "$_ITER/hf" --origin-hf-dir "$_ORIGIN" --force; then
            [ -f "$_ITER/nla_meta.yaml" ] && cp "$_ITER/nla_meta.yaml" "$_ITER/hf/nla_meta.yaml"
            echo "[actor_sft inline hf-export] done (safetensors + tokenizer + nla_meta in $_ITER/hf)"
        else
            echo "[actor_sft inline hf-export] SKIPPED/FAILED (origin=$_ORIGIN) — DCP intact; re-run third_party/miles/convert_fsdp_to_hf.py manually"
            [ "${NLA_HF_EXPORT_STRICT:-0}" = "1" ] && { echo "[actor_sft inline hf-export] NLA_HF_EXPORT_STRICT=1 -> failing job"; exit 1; }
        fi
    fi
fi
exit $rc
