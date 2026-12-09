#!/bin/bash
#SBATCH --job-name=rfim_amplog
#SBATCH --partition=shared
#SBATCH --account=c4139
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/stage1_amplog_%j.out
# T = 0 amplification on a log field grid (decision 2026-12-07): solver tests first (default and wide mode), then the
# four amplog configs. Results stream to stage1/results/amplog_*.jsonl; the driver resumes on resubmission.
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/amplog_inner.sh
