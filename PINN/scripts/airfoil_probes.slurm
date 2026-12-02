#!/usr/bin/env bash
#SBATCH --job-name=airfoil-probes
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the PINN directory}"
: "${DATA_PATH:?Set DATA_PATH to the prepared data path}"
: "${RUN_DIR:?Set RUN_DIR to the shared run directory}"
PYTHON=${PYTHON:-python}
export PINN_THREADS=${SLURM_CPUS_PER_TASK:-4}

"$PYTHON" airfoil.py probes --data "$DATA_PATH" --run "$RUN_DIR" --device cpu
