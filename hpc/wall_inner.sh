#!/bin/bash
# Walled tempering + integration (IJMPC revision R2.6/R1.7), one MIG slice per piece. $1 = gate | 0..7. Resumable.
set -eo pipefail
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true
R=/scratch/global/tomas.rojas_s/rfim; PY=""
for e in rfim rfim-cu12; do c=$HOME/deepmd-kit/envs/$e/bin/python
  $c -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null && { PY=$c; break; }; done
[ -n "$PY" ] || { echo "no env with a working CUDA torch"; exit 1; }
echo "node $(hostname) env $PY piece $1"; nvidia-smi -L
export PT_LADDERS=$R/stage2/pt_ladders_wall.json
A=main_lines_l20_p1.0_D1.1; B=main_lines_l20_p1.0_D1.3; W=weak_gauss_D0.5,weak_lines_l20_D0.5,weak_lines_l20_D0.75
if [ "$1" = gate ]; then
  cd $R/code; $PY test_mc_gpu.py; $PY test_pt_gpu.py; $PY test_wall.py
  cd $R/stage2; X=$(mktemp -d); trap 'rm -rf "$X"' EXIT   # timing on the largest cell
  $PY pt_run.py --wall --out $X --configs $A --Ls 128 --nhot 4 --ncold 0 --sweeps 2000 --ex-every 1 --maxsites $((1<<23))
  $PY ti_run.py --wall --out $X --configs $A --Ls 128 --nreal 2 --quick --maxsites $((1<<23))
  echo "GATE PASSED"; exit 0
fi
case $1 in
  0) C=$A L=128 k0=0   k1=67;; 1) C=$A L=128 k0=67  k1=134;; 2) C=$A L=128 k0=134 k1=200;;
  3) C=$B L=128 k0=0   k1=67;; 4) C=$B L=128 k0=67  k1=134;; 5) C=$B L=128 k0=134 k1=200;;
  6) C=$A,$B L=32,64 k0=0 k1=200;;
  # piece 7 split (2026-12-22) so each part fits a short backfill window
  10) C=weak_gauss_D0.5 L=128 k0=0 k1=10;; 11) C=weak_gauss_D0.5 L=128 k0=10 k1=20;; 12) C=weak_gauss_D0.5 L=32,64 k0=0 k1=20;;
  13) C=weak_lines_l20_D0.5 L=32,64,128 k0=0 k1=20;;
  14) C=weak_lines_l20_D0.75 L=32,64,128 k0=0 k1=10;; 15) C=weak_lines_l20_D0.75 L=32,64,128 k0=10 k1=20;;
  *) exit 2;;
esac
cd $R/stage2; X=$R/stage2/results_wall/part$1; M=$((1<<23))
$PY ti_run.py --wall --out $X --configs $C --Ls $L --kmin $k0 --nreal $k1 --maxsites $M
$PY pt_run.py --wall --out $X --configs $C --Ls $L --kmin $k0 --nhot $k1 --ncold 0 --ex-every 1 --maxsites $M
echo "PIECE $1 DONE"
