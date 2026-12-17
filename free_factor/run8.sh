#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
task="${1%.py}"
shift
mkdir -p results/logs
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.free --format=csv -l 5 > "results/logs/$task-gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
pids=()
for id in {0..7}; do
    nice -n 8 python -u "$task.py" "$id" "$@" > "results/logs/$task-$id.txt" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
