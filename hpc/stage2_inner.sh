#!/bin/bash
# Stage 2 on one A100: pick the env whose torch sees the GPU, exact kernel tests, G2-GPU gate, then production.
# set -e: a failed test or gate stops the job before any production batch runs.
set -eo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source /etc/profile.d/lmod.sh 2>/dev/null && module load gnu15 2>/dev/null || true   # a C compiler for Triton
R=/scratch/global/tomas.rojas_s/rfim
PY=""
for E in rfim rfim-cu12; do
  P=$HOME/deepmd-kit/envs/$E/bin/python
  if $P -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then PY=$P; break; fi
done
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv || true
if [ -z "$PY" ]; then echo "no env's torch sees the GPU"; exit 1; fi
echo "node $(hostname); env $PY"
cd $R/code && $PY test_mc_gpu.py
cd $R/gates && $PY g2_gpu.py --tag a100
cd $R/stage2 && $PY stage2.py --out $R/stage2/results --max-hours 10.5
