#!/bin/bash
set -eo pipefail
export OMP_NUM_THREADS=1
PY=$HOME/deepmd-kit/envs/rfim/bin/python
R=/scratch/global/tomas.rojas_s/rfim
cd $R/pilot
$PY test_bruteforce.py | tee $R/slurm/amplog_tests.txt
$PY test_wide.py | tee -a $R/slurm/amplog_tests.txt
grep -q "300/300" $R/slurm/amplog_tests.txt && grep -q "120/120" $R/slurm/amplog_tests.txt \
  && grep -q "agree (same scale) in 10/10" $R/slurm/amplog_tests.txt && grep -q "log grid: True" $R/slurm/amplog_tests.txt \
  || { echo "AMPLOG-TESTS FAILED"; exit 1; }
echo "AMPLOG-TESTS PASSED"
cd $R
$PY stage1/stage1.py --now --workers "$SLURM_CPUS_PER_TASK" \
  --configs amplog_gauss_D0.86,amplog_gauss_D1.15,amplog_lines_l20_D0.86,amplog_dil_p0.8_D0.35 --out $R/stage1/results
echo "AMPLOG DONE"
