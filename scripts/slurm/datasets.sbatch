#!/bin/bash
#SBATCH --job-name=tls-datasets
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/%x-%j.out
# Notebooks of the external datasets: scripts/slurm/datasets.sbatch <dataset ...> [--only download|annotations|qc]
# Idempotent: executed notebooks and complete downloads are skipped.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-.}"
# --inexact: only add missing packages; the shared .venv is in use by the training jobs (tabpfn group stays).
uv sync --inexact --group tabpfn
.venv/bin/python scripts/run_dataset_notebooks.py "$@"
