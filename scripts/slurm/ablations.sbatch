#!/bin/bash
#SBATCH --job-name=tls-ablations
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/slurm/%x-%j.out
# Train-only CV ablations. Needs the conditions qc_sfl (prepare) and qc_sfl_feat (prepare + train).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
.venv/bin/python scripts/cv_ablations.py
