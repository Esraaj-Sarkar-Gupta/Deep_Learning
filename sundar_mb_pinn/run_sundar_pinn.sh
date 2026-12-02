#!/bin/bash
#SBATCH --job-name=sundar_pinn
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=sundar_pinn_%j.out
#SBATCH --error=sundar_pinn_%j.err

set -euo pipefail

cd "/scratch/$USER/cylinder_dataset"

CONFIG=${1:-sundar_mb_pinn/configs/paper_fast_pilot.json}
RUN_DIR=${2:-sundar_mb_pinn/runs/pilot_job_${SLURM_JOB_ID}}
AIRFOIL_DATA=${3:-proprietary_data/300_1pt0/300_1pt0}
RESUME_FLAG=${4:-}

echo "Job ID: ${SLURM_JOB_ID}"
echo "Compute node: $(hostname)"
echo "Started at: $(date)"
echo "Config: ${CONFIG}"
echo "Run dir: ${RUN_DIR}"
echo "Airfoil data: ${AIRFOIL_DATA}"

ENV_DIR=$(mktemp -d "/tmp/pinn_${USER}_XXXXXX")
trap 'rm -rf "$ENV_DIR"' EXIT

tar -xzf pinn_env.tar.gz -C "$ENV_DIR"
set +u
source "$ENV_DIR/bin/activate"
set -u
conda-unpack || true

echo "Python: $(which python)"
python -c "import torch, numpy; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

python -u sundar_mb_pinn/train.py \
    --config "$CONFIG" \
    --airfoil-data "$AIRFOIL_DATA" \
    --run-dir "$RUN_DIR" \
    --device cuda \
    $RESUME_FLAG

echo "Finished at: $(date)"
