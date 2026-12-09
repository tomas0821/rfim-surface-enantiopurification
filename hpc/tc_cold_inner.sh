#!/bin/bash
# tc_cold (zero-field T_c(p) from ordered starts) as an extra step inside the running Stage 2 allocation (job 149471),
# sharing its A100. Writes stage2/results/tc_cold.jsonl; the production step's files are untouched.
set -eo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true
R=/scratch/global/tomas.rojas_s/rfim
PY=$HOME/deepmd-kit/envs/rfim/bin/python
cd $R/stage2 && $PY stage2.py --sets tc_cold --out $R/stage2/results
