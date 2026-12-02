#!/usr/bin/env bash
#SBATCH --job-name=airfoil-match
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:2g.48gb:1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/airfoil_offline_env.sh
bash scripts/airfoil_benchmark.slurm
