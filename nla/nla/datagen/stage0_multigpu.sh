#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Usage: [NGPU=<n>] stage0_multigpu.sh <nla.datagen.stage0_extract arguments>
set -euo pipefail

if [[ -z "${NGPU:-}" ]]; then
    NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
fi
if [[ "$NGPU" -lt 1 ]]; then
    echo "error: NGPU=$NGPU (no GPUs detected and no override set)" >&2
    exit 1
fi

OUTPUT=""
CORPUS_LENGTH=""
CORPUS_START=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output)
            OUTPUT="$2"; shift 2 ;;
        --corpus-length)
            CORPUS_LENGTH="$2"; shift 2 ;;
        --corpus-start)
            CORPUS_START="$2"; shift 2 ;;
        *)
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$OUTPUT" ]]; then
    echo "error: --output is required" >&2; exit 1
fi
if [[ -z "$CORPUS_LENGTH" ]]; then
    echo "error: --corpus-length is required" >&2; exit 1
fi
if [[ "$CORPUS_LENGTH" -lt "$NGPU" ]]; then
    echo "error: --corpus-length ($CORPUS_LENGTH) < NGPU ($NGPU)" >&2; exit 1
fi

SHARD_DIR="${OUTPUT}.shards"
mkdir -p "$SHARD_DIR"

PER_SHARD=$(( CORPUS_LENGTH / NGPU ))

declare -a SHARD_START SHARD_LEN SHARD_OUT
for (( i=0; i<NGPU; i++ )); do
    SHARD_START[i]=$(( CORPUS_START + i * PER_SHARD ))
    if [[ $i -eq $(( NGPU - 1 )) ]]; then
        SHARD_LEN[i]=$(( CORPUS_LENGTH - i * PER_SHARD ))
    else
        SHARD_LEN[i]=$PER_SHARD
    fi
    SHARD_OUT[i]="$SHARD_DIR/shard_${i}.parquet"
done

echo "=== stage0 multi-GPU: $NGPU shards, corpus [$CORPUS_START, $((CORPUS_START + CORPUS_LENGTH))) ==="
for (( i=0; i<NGPU; i++ )); do
    echo "  gpu $i: start=${SHARD_START[i]} len=${SHARD_LEN[i]} → ${SHARD_OUT[i]}"
done
echo

# stage0_extract writes the sidecar last. The footer is read too, because an interrupted re-run can leave a
# truncated parquet next to an older sidecar.
_shard_complete () {
    local pq="$1"
    [[ -f "${pq}.nla_meta.yaml" ]] && python -c "
import sys, pyarrow.parquet as pq
pq.ParquetFile(sys.argv[1]).metadata.num_rows
" "$pq" 2>/dev/null
}

# shard i runs on the i-th GPU of the allocation, which on a shared node need not be 0..N-1
_alloc_src="${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}}"
if [[ -n "$_alloc_src" ]]; then
    IFS=',' read -ra ALLOC_GPUS <<< "$_alloc_src"
else
    ALLOC_GPUS=($(seq 0 $((NGPU - 1))))
fi
if [[ "${#ALLOC_GPUS[@]}" -lt "$NGPU" ]]; then
    echo "error: NGPU=$NGPU but only ${#ALLOC_GPUS[@]} GPUs in allocation (${ALLOC_GPUS[*]})" >&2
    exit 1
fi
echo "GPU allocation: shards 0..$((NGPU-1)) → GPUs ${ALLOC_GPUS[*]:0:$NGPU}"

declare -a PIDS SKIPPED
for (( i=0; i<NGPU; i++ )); do
    LOG="$SHARD_DIR/shard_${i}.log"
    if _shard_complete "${SHARD_OUT[i]}"; then
        echo "shard $i: SKIP (valid footer + sidecar at ${SHARD_OUT[i]})"
        SKIPPED[i]=1
        continue
    fi
    SKIPPED[i]=0
    CUDA_VISIBLE_DEVICES=${ALLOC_GPUS[i]} python -m nla.datagen.stage0_extract \
        "${EXTRA_ARGS[@]}" \
        --corpus-start "${SHARD_START[i]}" \
        --corpus-length "${SHARD_LEN[i]}" \
        --output "${SHARD_OUT[i]}" \
        > "$LOG" 2>&1 &
    PIDS[i]=$!
    echo "launched shard $i (pid ${PIDS[i]}) → log: $LOG"
done
echo

FAILED=0
for (( i=0; i<NGPU; i++ )); do
    if [[ "${SKIPPED[i]}" == "1" ]]; then
        continue
    fi
    if wait "${PIDS[i]}"; then
        echo "shard $i: OK"
    else
        FAILED=1
        echo "shard $i: FAILED (exit $?) — log tail:" >&2
        tail -n 50 "$SHARD_DIR/shard_${i}.log" >&2
        echo >&2
    fi
done

if [[ $FAILED -ne 0 ]]; then
    echo "=== one or more shards failed; shards left in $SHARD_DIR ===" >&2
    exit 1
fi

echo
echo "=== merging shards → $OUTPUT ==="
python -m nla.datagen.merge_base \
    --inputs "${SHARD_OUT[@]}" \
    --output "$OUTPUT"

echo
echo "=== done; shards kept in $SHARD_DIR ==="
