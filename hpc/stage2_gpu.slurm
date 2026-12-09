#!/bin/bash
#SBATCH --job-name=rfim_s2
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/stage2_%j.out
# Stage 2 (finite-T Metropolis, GPU) as ONE job on one full A100: the gpu QOS caps jobs per user at 20, so one job
# holding a whole A100 (= 7 MIG slices) beats 7 slice jobs. Validation and production run in sequence inside it.
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/stage2_inner.sh
