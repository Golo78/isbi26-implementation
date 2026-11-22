#!/usr/bin/env bash
# Error-map heads (model/error_map_head.py), 3T->1.5T: variant A (CE + Dice of g_hat,
# emapdice_<k>) and variant B (CE only, flip threshold chosen on val, emapce_<k>).
# Jobs are dealt round-robin to the GPUs; each GPU runs its jobs in sequence.
#   -> pre-trained/error-map-heads/*-<name>_<k>_*.ckpt, results/error_map_head/<ckpt>/eval_data.pkl
#   -> logs/train_<name>_head_<k>.log
#   usage: GPUS="2 3 4 6 7" [ITERS_A="0 1 2 3 4"] [ITERS_B="0"] [ADV_OVERSHOOT_CAP=2.0]
#          [other train_error_map_head.sh overrides] bash run_error_map_queue.sh
set -uo pipefail

GPUS=(${GPUS:?set GPUS, e.g. "2 3 4"})
ITERS_A=${ITERS_A:-"0 1 2 3 4"}
ITERS_B=${ITERS_B:-"0"}
HERE="$(cd "$(dirname "$0")" && pwd)"
LOGDIR="$HERE/../../logs"
mkdir -p "$LOGDIR"

JOBS=()
for k in $ITERS_A; do JOBS+=("emapdice:1.0:$k"); done
for k in $ITERS_B; do JOBS+=("emapce:0.0:$k"); done

run_gpu() {
    local gpu=$1; shift
    for job in "$@"; do
        local name w k
        IFS=: read -r name w k <<< "$job"
        local log="$LOGDIR/train_${name}_head_${k}.log"
        echo "[$(date +%H:%M)] GPU $gpu: ${name}_$k -> $log"
        CUDA_DEVICE=$gpu ITERATIONS=$k DICE_WEIGHT=$w NAME_OVERRIDE=$name \
            bash "$HERE/train_error_map_head.sh" > "$log" 2>&1 \
            || echo "[$(date +%H:%M)]   !! FAILED: ${name}_$k (see $log)"
    done
    echo "[$(date +%H:%M)] GPU $gpu done"
}

for g in "${!GPUS[@]}"; do
    mine=()
    for j in "${!JOBS[@]}"; do (( j % ${#GPUS[@]} == g )) && mine+=("${JOBS[$j]}"); done
    (( ${#mine[@]} )) && run_gpu "${GPUS[$g]}" "${mine[@]}" &
done
wait
echo "[$(date +%H:%M)] error-map head queue done"
