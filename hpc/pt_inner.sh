#!/bin/bash
# Stage 2 fix-up on one A100 [A10, A11]: exact PT test, Kaufman self-test and the clean TI gate first (set -e gates
# production), then thermodynamic-integration branch runs (stage2/ti_run.py), then PT (stage2/pt_run.py).
set -eo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true
R=/scratch/global/tomas.rojas_s/rfim
PY=""
for e in rfim rfim-cu12; do
  c=$HOME/deepmd-kit/envs/$e/bin/python
  if $c -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then PY=$c; break; fi
done
[ -n "$PY" ] || { echo "no env with a working CUDA torch"; exit 1; }
echo "node $(hostname); env $PY"
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
cd $R/code && $PY test_pt_gpu.py && $PY kaufman.py | tail -1 && $PY ti.py
cd $R/gates && $PY ti_clean.py
cd $R/stage2 && $PY ti_run.py --out $R/stage2/results_pt --maxsites $((1<<24))
cd $R/stage2 && $PY pt_run.py --out $R/stage2/results_pt --maxsites $((1<<24))
echo "STAGE2-FIX DONE"
