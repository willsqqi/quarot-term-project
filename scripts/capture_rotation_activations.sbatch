#!/usr/bin/env bash
#SBATCH --job-name=quarot-figure5
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=85000M
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
set -euo pipefail
w="${QUAROT_WORK:-/scratch/$USER/quarot-7b}"
export CUDA_HOME="$w/env" PATH="$w/env/bin:$PATH"
export LD_LIBRARY_PATH="$w/env/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$w/hf-cache}"
unset PYTHONHOME PYTHONPATH
exec "$w/env/bin/python" -u "$SLURM_SUBMIT_DIR/capture_rotation_activations.py" \
    --root "$w" --checkout "$w/QuaRot" --out "$SLURM_SUBMIT_DIR/activations-$SLURM_JOB_ID"
