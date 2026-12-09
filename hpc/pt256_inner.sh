#!/bin/bash
# Stage 3 L = 256 finite-T test on one A100 (test of the σ(T) correction behind the regime map's dashed boundary [A12]).
# Same pipeline as Stage 2 TI + PT [A10, A11]: exact PT test and the TI quadrature self-check first (set -e gates
# production), then TI branch runs, then PT. Ladders: stage2/pt_ladders.json '<config>|256' (stage3/build_ladders_256.py).
set -eo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true
R=/scratch/global/tomas.rojas_s/rfim
O=$R/stage2/results_pt256
MS=$((1<<24))
PY=""
for e in rfim rfim-cu12; do
  c=$HOME/deepmd-kit/envs/$e/bin/python
  if $c -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then PY=$c; break; fi
done
[ -n "$PY" ] || { echo "no env with a working CUDA torch"; exit 1; }
echo "node $(hostname); env $PY"
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
cd $R/code && $PY test_pt_gpu.py && $PY ti.py
cd $R/stage2
$PY ti_run.py --out $O --configs main_lines_l20_p1.0_D1.1 --Ls 256 --nreal 40 --maxsites $MS
$PY ti_run.py --out $O --configs weak_lines_l20_D0.75,weak_gauss_D0.5 --Ls 256 --nreal 16 --maxsites $MS
$PY pt_run.py --out $O --configs main_lines_l20_p1.0_D1.1 --Ls 256 --nhot 40 --ncold 12 --sweeps 100000 --maxsites $MS
$PY pt_run.py --out $O --configs weak_lines_l20_D0.75 --Ls 256 --nhot 16 --ncold 10 --sweeps 100000 --maxsites $MS
$PY pt_run.py --out $O --configs weak_gauss_D0.5 --Ls 256 --nhot 16 --ncold 10 --sweeps 150000 --maxsites $MS
echo "STAGE3-PT256 DONE"
