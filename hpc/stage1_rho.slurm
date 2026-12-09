#!/bin/bash
#SBATCH --job-name=rfim_rho
#SBATCH --partition=shared
#SBATCH --account=c4139
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/stage1_rho_%j.out
# Referee round 1 (2026-12-07): l = 20 kink lines at rho = 0.025 (W = 32, kappa = 0.8; W = 8, kappa = 0.2) to test
# whether the line law depends on rho only through Delta_eff at fixed l. Same driver and resumable jsonl as Stage 1.
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/stage1_inner.sh "lines_l20_W32,lines_l20_k0.2"
