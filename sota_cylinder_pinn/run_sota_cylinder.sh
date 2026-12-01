#!/bin/bash
#SBATCH --job-name=sota_cyl
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=sota_cyl_%j.out
#SBATCH --error=sota_cyl_%j.err

set -euo pipefail

cd "/scratch/$USER/cylinder_dataset"

CONFIG=${1:-sota_cylinder_pinn/configs/cylinder_transolver.yaml}
RUN_NAME=${2:-cylinder_transolver}
DATA_PATH=${3:-Data/prepared/cylinder_crop.npz}
BATCH_OVERRIDE=${4:-}
RUN_DIR="sota_cylinder_pinn/runs/${RUN_NAME}_job_${SLURM_JOB_ID}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Compute node: $(hostname)"
echo "Started at: $(date)"
echo "Config: ${CONFIG}"
echo "Data: ${DATA_PATH}"
echo "Run dir: ${RUN_DIR}"

ENV_DIR=$(mktemp -d "/tmp/pinn_${USER}_XXXXXX")
trap 'rm -rf "$ENV_DIR"' EXIT

tar -xzf pinn_env.tar.gz -C "$ENV_DIR"
set +u
source "$ENV_DIR/bin/activate"
set -u
conda-unpack || true

echo "Python: $(which python)"
python -c "import torch, numpy; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

EXTRA_ARGS=""
if [ -n "$BATCH_OVERRIDE" ]; then
    EXTRA_ARGS="--batch_size $BATCH_OVERRIDE"
fi

PYTHONPATH="/scratch/$USER/cylinder_dataset/sota_cylinder_pinn:${PYTHONPATH:-}" \
python -u sota_cylinder_pinn/train.py \
    --config "$CONFIG" \
    --data_dir "$DATA_PATH" \
    --save_dir "$RUN_DIR" \
    $EXTRA_ARGS

echo "Finished at: $(date)"
