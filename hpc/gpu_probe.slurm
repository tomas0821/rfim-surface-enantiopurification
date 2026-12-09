#!/bin/bash
#SBATCH --job-name=rfim_gpuprobe
#SBATCH --partition=gpu-mig
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/global/tomas.rojas_s/rfim/slurm/gpuprobe_%j.out
srun --exact -n 1 -c 1 nvidia-smi -L
srun --exact -n 1 -c 1 nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
