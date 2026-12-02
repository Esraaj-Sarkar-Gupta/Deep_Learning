#!/usr/bin/env bash
#SBATCH --job-name=mbpinn-paper
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
set -euo pipefail
: "${EXPERIMENT_DIR:?Absolute path of this experiment's code directory}"
: "${AIRFOIL_PREPARED:?Absolute path of prepared.npz}"
: "${ARCHIVE:?Absolute path of 300_1pt0.zip}"
: "${RUN_DIR:?New absolute output directory; must not already exist}"
PYTHON=${PYTHON:-python}
PRESET=${PRESET:-matched-full}
"$PYTHON" -c 'import torch; assert torch.cuda.is_available()'
"$PYTHON" "$EXPERIMENT_DIR/experiment.py" run --preset "$PRESET" --device cuda \
  --data "$AIRFOIL_PREPARED" --archive "$ARCHIVE" --out "$RUN_DIR"
