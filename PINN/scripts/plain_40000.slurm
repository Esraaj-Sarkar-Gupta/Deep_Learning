#!/bin/bash
#SBATCH --job-name=pinn-plain-40000
#SBATCH --output=slurm-%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:2g.48gb:1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

echo "Node: $(hostname)"
echo "Compute-node temporary filesystem:"
findmnt -T /tmp
df -h /tmp

# The environment is created on this compute node, not under /home.
JOB_TMP=$(mktemp -d "/tmp/cylinder-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$JOB_TMP"' EXIT

BASE_PYTHON=/opt/ohpc/pub/apps/miniforge3/envs/jupyter/bin/python
"$BASE_PYTHON" -m venv "$JOB_TMP/env"
PYTHON="$JOB_TMP/env/bin/python"

# Dependencies are staged on the login node because compute-node DNS is unavailable.
"$PYTHON" -m pip install --no-index --find-links "$SLURM_SUBMIT_DIR/wheelhouse-cu128" \
  "numpy==2.4.6" "matplotlib==3.11.2" "torch==2.11.0+cu128"

"$PYTHON" -m pip check
"$PYTHON" -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.version.cuda); print("GPU available:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0)); print("Architectures:", torch.cuda.get_arch_list())'

# A unique directory and no --resume guarantee a fresh model.
RUN_DIR="runs/plain_40000-${SLURM_JOB_ID}"
mkdir "$RUN_DIR"
cp runs/overnight/sensors.npz "$RUN_DIR/sensors.npz"
cmp runs/overnight/sensors.npz "$RUN_DIR/sensors.npz"
cp configs/plain_40000.json "$RUN_DIR/config.json"
cp train.py "$RUN_DIR/train.py"
echo "Results: $SLURM_SUBMIT_DIR/$RUN_DIR"
"$PYTHON" train.py verify --data-path prepared/cylinder_crop.npz --run-dir "$RUN_DIR"

export PINN_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$PYTHON" train.py train \
  --data-path prepared/cylinder_crop.npz \
  --run-dir "$RUN_DIR" \
  --config "$RUN_DIR/config.json" \
  --experiment plain \
  --device cuda
