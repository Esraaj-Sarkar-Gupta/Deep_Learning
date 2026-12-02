#!/usr/bin/env bash
#SBATCH --job-name=regional-mom
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "$HOME/airfoil-match-20261202/scripts/airfoil_offline_env.sh"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PYTHON" train.py --payload payload --out runs --device cuda
