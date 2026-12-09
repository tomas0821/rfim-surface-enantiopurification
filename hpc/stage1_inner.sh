#!/bin/bash
# Stage 1 production on a CPU node: one driver process with $SLURM_CPUS_PER_TASK workers, configs given as $1.
set -eo pipefail
export OMP_NUM_THREADS=1
PY=$HOME/deepmd-kit/envs/rfim/bin/python
cd /scratch/global/tomas.rojas_s/rfim
$PY stage1/stage1.py --now --workers "$SLURM_CPUS_PER_TASK" --configs "$1" --out /scratch/global/tomas.rojas_s/rfim/stage1/results
