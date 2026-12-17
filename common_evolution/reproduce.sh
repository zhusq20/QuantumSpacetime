#!/usr/bin/env bash
# Run in a fresh copy to preserve the distributed measurements and logs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/logs
python prior/same-state/pilot.py > results/pilot.txt
bash build.sh
bash run8.sh pockets --batch 256
python summarize_pockets.py
bash run8.sh weak
python summarize_weak.py
bash run8.sh common_pair
python summarize_pair.py
bash run8.sh spin
bash check_end.sh
bash run8.sh fields
python validate_fields.py | tee results/logs/check-fields.txt
python summarize_fields.py
python pulse.py > results/logs/pulse.txt
python better_trial.py
python packets.py
python stats_hardware.py
python figures.py
