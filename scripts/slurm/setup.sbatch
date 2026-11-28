#!/bin/bash
#SBATCH --job-name=tls-setup
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/%x-%j.out
# Environment, section files and the QC table. Idempotent: downloads and section files that exist are kept.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-.}"
uv sync --group tabpfn
uv run --script scripts/lightautoml_fit_predict.py --smoke --cpu-limit "${SLURM_CPUS_PER_TASK:-8}"
.venv/bin/python scripts/run_notebooks.py 01
