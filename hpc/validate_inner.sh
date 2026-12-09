#!/bin/bash
set -eo pipefail   # any failed test aborts the job, so afterok holds production back
# Validation of the Stage 1 stack on a compute node: test suites, a reproducibility batch, one L = 1024 timing.
export OMP_NUM_THREADS=1
PY=$HOME/deepmd-kit/envs/rfim/bin/python
cd /scratch/global/tomas.rojas_s/rfim
echo "node $(hostname)"; lscpu | grep -E "Model name|^CPU\(s\)"
$PY -c "import rfim_gs, sys; print('solver', rfim_gs.SOLVER)" 2>/dev/null || (cd pilot && $PY -c "import rfim_gs; print('solver', rfim_gs.SOLVER)")
(cd pilot && $PY test_bruteforce.py)
(cd code && $PY test_stage1.py | tail -2)
rm -rf /scratch/global/tomas.rojas_s/rfim/repro
$PY stage1/stage1.py --now --workers 8 --sizes 64:3 --configs gauss,lines_l20,dil_gauss_p0.8,jneg_l20_10,amp_gauss_D0.86,kinks_r0.3 --out /scratch/global/tomas.rojas_s/rfim/repro
$PY slurm/compare_repro.py /scratch/global/tomas.rojas_s/rfim/repro_ref /scratch/global/tomas.rojas_s/rfim/repro
(cd pilot && $PY -c "
import time, numpy as np
from rfim_gs import delta_star
from g1_pilot import lam_guess
L = 1024; z = np.random.default_rng([2026, 12, L, 0]).normal(size=L * L)
t = time.time(); d, n = delta_star(L, z, lam0=lam_guess(L)); print(f'L=1024 Delta* {d:.4f} in {n} solves, {time.time()-t:.1f} s (local: 0.6107, 7 solves, 26.8 s)')
")
echo done
