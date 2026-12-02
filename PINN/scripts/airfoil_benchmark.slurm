#!/usr/bin/env bash
#SBATCH --job-name=airfoil-match
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the PINN directory}"
: "${ARCHIVE:?Set ARCHIVE to the absolute path of 300_1pt0.zip}"
: "${AIRFOIL_RE:?Set AIRFOIL_RE to the confirmed Reynolds number}"
: "${DATA_PATH:?Set DATA_PATH to the prepared data path}"
: "${RUN_DIR:?Set RUN_DIR to the shared run directory}"
PYTHON=${PYTHON:-python}
export PINN_THREADS=${SLURM_CPUS_PER_TASK:-4}

"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
if [[ ! -f "$DATA_PATH" ]]; then
    "$PYTHON" airfoil.py prepare --archive "$ARCHIVE" --output "$DATA_PATH" --re "$AIRFOIL_RE"
fi
"$PYTHON" -c 'import numpy as np,sys
with np.load(sys.argv[1], allow_pickle=False) as data:
    if float(data["re"]) != float(sys.argv[2]):
        raise SystemExit("Prepared data Reynolds number disagrees with AIRFOIL_RE")
' "$DATA_PATH" "$AIRFOIL_RE"
"$PYTHON" airfoil.py benchmark --data "$DATA_PATH" --run "$RUN_DIR" --device cuda
