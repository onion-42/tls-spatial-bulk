# Cluster jobs (Slurm)

Training does not fit on a laptop (the unit table alone is about 7 GB in memory, a run takes hours). Every heavy
step runs as a Slurm job. Submit from the repository root; job logs go to `results/slurm/`.

```bash
mkdir -p results/slurm
setup=$(sbatch --parsable scripts/slurm/setup.sbatch)              # environment, section files, QC table
for code in base qc qc_sfl qc_sfl_feat qc_sfl_feat_pen; do
  cpu=$(sbatch --parsable --dependency=afterok:$setup -J tls-$code scripts/slurm/condition.sbatch $code)
  sbatch --dependency=afterany:$cpu -J tls-$code-tabpfn scripts/slurm/tabpfn.sbatch $code   # GPU; needs TABPFN_TOKEN
done
```

| script | what it runs | resources asked |
|---|---|---|
| `setup.sbatch` | `uv sync --group tabpfn`, LightAutoML environment + smoke fit, notebook 01 (downloads, section files, `results/visium_qc.tsv`) | 8 cores, 32 GB |
| `condition.sbatch <code>` | `scripts/run_conditions.py <code>`: prepare, train, holdout, baselines, logreg / lgbm / PCA baseline, LightAutoML | 16 cores, 96 GB |
| `tabpfn.sbatch <code>` | `scripts/run_conditions.py <code> --steps tabpfn collect` | 1 GPU, 8 cores, 24 GB |
| `ablations.sbatch` | `scripts/cv_ablations.py`: train-only CV tables (maturity labels, new features); needs the conditions `qc_sfl` and `qc_sfl_feat` | 16 cores, 64 GB |
| `datasets.sbatch <dataset ...> [--only kind]` | `scripts/run_dataset_notebooks.py`: download, annotation and QC notebooks of the external datasets (QC of large scRNA sets: raise `--mem`) | 2 cores, 8 GB |

Partition names and limits differ between clusters: override them on the command line (`sbatch -p <partition> ...`).
Every job is idempotent: a finished step is skipped on a re-submit (`results/<code>/.done/`).
