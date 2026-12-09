#!/bin/bash
# Referee round 3 optional runs (2026-12-08; reviews/reserve.md), one A100:
#  (1) L = 128 kink lines, Delta_eff 1.1 and 1.3, PT ladder extended down to T = 0.8 (stage2/pt_ladders_x128.json,
#      stage3/build_ladders_x128.py), so the melting temperatures now extrapolated below T = 1.5 are measured.
#      Same 200 realisations as job 149515; TI 'ord' and 'high' rows rerun on the new ladder; exchange every sweep.
#  (2) L = 256 weak point fields (Delta_eff 0.5): the PT stage of job 149555 that failed on window alignment, with
#      160 000 sweeps; its TI rows are already in results_pt256.
# Gate: exact PT tests (now also with exchange every sweep) and the TI quadrature self-check first (set -e).
set -eo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true
R=/scratch/global/tomas.rojas_s/rfim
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
X=$R/stage2/results_pt128x
CF=main_lines_l20_p1.0_D1.1,main_lines_l20_p1.0_D1.3
PT_LADDERS=$R/stage2/pt_ladders_x128.json $PY ti_run.py --out $X --configs $CF --Ls 128 --maxsites $MS
PT_LADDERS=$R/stage2/pt_ladders_x128.json $PY pt_run.py --out $X --configs $CF --Ls 128 --ex-every 1 --maxsites $MS
echo "PTX L128 DONE"
$PY pt_run.py --out $R/stage2/results_pt256 --configs weak_gauss_D0.5 --Ls 256 --nhot 16 --ncold 10 --sweeps 160000 \
  --ex-every 1 --maxsites $MS
echo "PTX DONE"
