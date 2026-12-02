#!/usr/bin/env bash
#SBATCH --job-name=regional-seeds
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
budget=$($PYTHON -c 'import json; d=json.load(open("runs/selection.json")); assert d["selected"]=="wake_weighted"; print(d["budget"])')
for seed in 20261203 20261204; do
  "$PYTHON" repeat.py --payload payload --budget "$budget" --seed "$seed" --device cuda --out "repeat_$seed"
done
