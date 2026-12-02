#!/bin/bash
#SBATCH --job-name=sota_airfoil
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=sota_airfoil_%j.out
#SBATCH --error=sota_airfoil_%j.err

set -euo pipefail

cd "/scratch/$USER/cylinder_dataset"

CONFIG=${1:-sota_airfoil_pinn/configs/sota_airfoil.json}
RUN_NAME=${2:-sota_airfoil}
AIRFOIL_DATA=${3:-proprietary_data/300_1pt0/300_1pt0}
RUN_DIR="sota_airfoil_pinn/runs/${RUN_NAME}_job_${SLURM_JOB_ID}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Compute node: $(hostname)"
echo "Started at: $(date)"
echo "Config: ${CONFIG}"
echo "Airfoil data: ${AIRFOIL_DATA}"
echo "Run dir: ${RUN_DIR}"

# Extract portable PyTorch environment onto compute node's local /tmp (avoids Lustre issues)
ENV_DIR=$(mktemp -d "/tmp/pinn_${USER}_XXXXXX")
trap 'rm -rf "$ENV_DIR"' EXIT

tar -xzf pinn_env.tar.gz -C "$ENV_DIR"
set +u
source "$ENV_DIR/bin/activate"
set -u
conda-unpack || true

echo "Python: $(which python)"
python -c "import torch, numpy; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

python -u sota_airfoil_pinn/train.py \
    --config "$CONFIG" \
    --airfoil-data "$AIRFOIL_DATA" \
    --run-dir "$RUN_DIR" \
    --device cuda

echo "Finished at: $(date)"
