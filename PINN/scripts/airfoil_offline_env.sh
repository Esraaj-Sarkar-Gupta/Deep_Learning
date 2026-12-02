#!/usr/bin/env bash
# Source from a Slurm job; remove the node-local environment on exit.
set -euo pipefail
AIRFOIL_JOB_TMP=$(mktemp -d "/tmp/airfoil-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$AIRFOIL_JOB_TMP"' EXIT
/opt/ohpc/pub/apps/miniforge3/envs/jupyter/bin/python -m venv "$AIRFOIL_JOB_TMP/env"
export PYTHON="$AIRFOIL_JOB_TMP/env/bin/python"
"$PYTHON" -m pip install --no-index --find-links "$HOME/cylinder-pinn/wheelhouse-cu128" \
  'numpy==2.4.6' 'matplotlib==3.11.2' 'torch==2.11.0+cu128'
"$PYTHON" -m pip check
