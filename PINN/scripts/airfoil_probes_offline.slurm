#!/usr/bin/env bash
#SBATCH --job-name=airfoil-probes
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/airfoil_offline_env.sh
bash scripts/airfoil_probes.slurm
