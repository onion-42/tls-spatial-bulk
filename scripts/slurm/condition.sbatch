#!/bin/bash
#SBATCH --job-name=tls-condition
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --output=results/slurm/%x-%j.out
# One condition of the comparison, every CPU step. Usage: sbatch scripts/slurm/condition.sbatch <code>
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
.venv/bin/python scripts/run_conditions.py "$1"
