#!/bin/bash
#SBATCH --job-name=sensor_pinn
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=sensor_%j.out
#SBATCH --error=sensor_%j.err

set -e

cd /scratch/$USER/cylinder_dataset

CASE=${1:-cylinder}
NOISE=${2:-0.0}
STEPS=${3:-5000}
SENSORS=${4:-64}
SEED=${5:-42}

case "$CASE" in
    cylinder)
        DATA="Data/prepared/cylinder_crop.npz"
        SCRIPT="sensor_observation_PINN/train_cylinder.py"
        ;;
    airfoil)
        DATA="proprietary_data/300_1pt0/300_1pt0"
        SCRIPT="sensor_observation_PINN/train_airfoil.py"
        ;;
    *)
        echo "Invalid dataset: $CASE"
        exit 1
        ;;
esac

echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Dataset: $CASE"
echo "Noise: $NOISE"
echo "Steps: $STEPS"
echo "Sensors: $SENSORS"

# Check required files
test -e "$DATA"
test -f "$SCRIPT"
test -f generalized_PINN/train.py
test -f sensor_observation_PINN/trainer.py

# Extract portable PyTorch environment
ENV_DIR=$(mktemp -d /tmp/pinn_${USER}_XXXXXX)
trap 'rm -rf "$ENV_DIR"' EXIT

echo "Extracting environment..."
tar -xzf pinn_env.tar.gz -C "$ENV_DIR"

source "$ENV_DIR/bin/activate"
conda-unpack

export PINN_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

nvidia-smi

python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

RUN_DIR="sensor_observation_PINN/runs/${CASE}_noise_${NOISE}_sensors_${SENSORS}_steps_${STEPS}_seed_${SEED}_job_${SLURM_JOB_ID}"

mkdir -p "$RUN_DIR"

python -u "$SCRIPT" \
    --data "$DATA" \
    --device cuda \
    --steps "$STEPS" \
    --sensors "$SENSORS" \
    --width 96 \
    --batch 64 \
    --context-radius 2 \
    --mask-fraction 0.2 \
    --collocation 64 \
    --boundary 64 \
    --physics-weight 1.0 \
    --boundary-weight 1.0 \
    --noise-level "$NOISE" \
    --seed "$SEED" \
    --run-dir "$RUN_DIR"

echo "Results: $RUN_DIR"
echo "Job finished: $(date)"
