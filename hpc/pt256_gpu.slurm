#!/bin/bash
#SBATCH --job-name=rfim_pt256
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/pt256_%j.out
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/pt256_inner.sh "$@"
