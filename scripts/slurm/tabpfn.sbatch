#!/bin/bash
#SBATCH --job-name=tls-tabpfn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=results/slurm/%x-%j.out
# TabPFN for one condition, then the comparison tables. Needs TABPFN_TOKEN in the environment.
# Usage: sbatch scripts/slurm/tabpfn.sbatch <code>
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-.}"
.venv/bin/python scripts/run_conditions.py "$1" --steps tabpfn collect
