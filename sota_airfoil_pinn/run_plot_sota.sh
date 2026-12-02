#!/bin/bash
#SBATCH --job-name=plot_sota
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=plot_sota_%j.out
#SBATCH --error=plot_sota_%j.err

set -euo pipefail

cd "/scratch/$USER/cylinder_dataset"

RUN_DIR=${1:-sota_airfoil_pinn/runs/sota_airfoil_job_19146}
AIRFOIL_DATA=${2:-proprietary_data/300_1pt0/300_1pt0}

ENV_DIR=$(mktemp -d "/tmp/pinn_${USER}_XXXXXX")
trap 'rm -rf "$ENV_DIR"' EXIT

tar -xzf pinn_env.tar.gz -C "$ENV_DIR"
set +u
source "$ENV_DIR/bin/activate"
set -u
conda-unpack || true

python -u sota_airfoil_pinn/plot_results.py \
    --run-dir "$RUN_DIR" \
    --airfoil-data "$AIRFOIL_DATA" \
    --device cuda
