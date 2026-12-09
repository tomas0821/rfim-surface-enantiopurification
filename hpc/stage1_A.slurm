#!/bin/bash
#SBATCH --job-name=rfim_s1A
#SBATCH --partition=shared
#SBATCH --account=c4139
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/stage1_A_%j.out
# Stage 1 production, part A (exact ground states, Boykov-Kolmogorov). Results stream to stage1/results/<config>.jsonl
# and the driver resumes, so a resubmission continues where it stopped.
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/stage1_inner.sh "gauss,kinks_r0.3,lines_l1,lines_l5,lines_l10,lines_l20,lines_l50"
