#!/bin/bash
#SBATCH --job-name=rfim_validate
#SBATCH --partition=shared
#SBATCH --account=c4139
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/validate_%j.out
# Validation of the Stage 1 stack: the work is in validate_inner.sh, launched as one srun step (site rule).
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/validate_inner.sh
