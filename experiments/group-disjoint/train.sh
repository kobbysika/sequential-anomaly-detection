#!/bin/bash
#SBATCH --job-name=group-train
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=group-train-%j.log

set -e
cd "$HOME/cs540-project"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate sequential-anomaly

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CONDA_PREFIX"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

prepared="$PWD/results/group-disjoint/prepared"
checkpoints="$PWD/artifacts/checkpoints/group-disjoint"
nvidia-smi

for model in dablog deeplog; do
    echo "Starting $model at $(date)"
    python -u -m sequential_anomaly.cli.train \
        --config "configs/${model}.yaml" \
        --prepared "$prepared" \
        --output "$checkpoints/$model" \
        --epochs 32
    echo "Finished $model at $(date)"
done