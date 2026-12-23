#!/bin/bash
#SBATCH --job-name=rfim_wall_run
#SBATCH --partition=gpu-mig
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=23:30:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/wall_run_%A_%a.out
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/wall_inner.sh $SLURM_ARRAY_TASK_ID
