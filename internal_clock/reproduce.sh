#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/logs
bash build.sh
bash run8.sh generate
python decode.py
bash run8.sh replay
python summarize_history.py
bash run8.sh replication
python summarize_replication.py
bash run8.sh rotor
bash run8.sh energy
bash run8.sh winding
python summarize_rotor.py
python verify.py
python archive_measurements.py
python blind_only.py
python compare.py | tee results/logs/compare.txt
python hardware.py > results/logs/hardware.txt
python render.py
