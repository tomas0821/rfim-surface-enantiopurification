#!/bin/bash
#SBATCH --job-name=rfim_s1B
#SBATCH --partition=shared
#SBATCH --account=c4139
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/stage1_B_%j.out
# Stage 1 production, part B (exact ground states, Boykov-Kolmogorov). Results stream to stage1/results/<config>.jsonl
# and the driver resumes, so a resubmission continues where it stopped.
srun --exact -n 1 -c $SLURM_CPUS_PER_TASK bash /scratch/global/tomas.rojas_s/rfim/slurm/stage1_inner.sh "dil_gauss_p0.9,dil_lines_l20_p0.9,dil_gauss_p0.8,dil_lines_l20_p0.8,dil_gauss_p0.7,dil_lines_l20_p0.7,jp0.5_W8,jp0.5_W32,jp0.0_W8,jp0.0_W32,h0_0.05,h0_0.1,jneg_l5_10,jneg_l5_11,jneg_l20_10,jneg_l20_11,jneg_l50_10,jneg_l50_11,lines_l20_11,amp_gauss_D0.86,amp_gauss_D1.15,amp_lines_l20_D0.86,amp_jneg_l20_10_D0.86,amp_jneg_l20_11_D0.86,amp_dil_p0.8_D0.35"
