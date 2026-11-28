"""The notebook templates in `datasets/_templates` run end to end on small synthetic inputs."""

from pathlib import Path

import papermill as pm

from tls_model.omicsqc import synthetic

TEMPLATES = Path(__file__).resolve().parents[2] / "datasets" / "_templates"


def _run(name: str, tmp_path: Path, parameters: dict) -> Path:
    out_dir = tmp_path / "qc_out"
    executed = tmp_path / f"{name}_executed.ipynb"
    pm.execute_notebook(
        str(TEMPLATES / f"{name}.ipynb"),
        str(executed),
        parameters={"out_dir": str(out_dir), **parameters},
        kernel_name="python3",
        cwd=str(tmp_path),
        progress_bar=False,
    )
    return out_dir


def test_bulk_template_runs_and_writes_a_summary(tmp_path):
    expr, annotation = synthetic.make_bulk_counts(n_samples=8, n_genes=300, seed=0)
    counts_path = tmp_path / "counts.tsv.gz"
    metadata_path = tmp_path / "samples.tsv"
    expr.to_csv(counts_path, sep="\t")
    annotation.to_csv(metadata_path, sep="\t")

    out_dir = _run(
        "bulk_qc",
        tmp_path,
        {
            "dataset": "demo",
            "counts_path": str(counts_path),
            "counts_kind": "counts",
            "metadata_path": str(metadata_path),
            "group_column": "group",
        },
    )

    assert (out_dir / "demo_bulk_qc_summary.tsv").is_file()


def test_bulk_template_skips_count_only_checks_for_log2tpm(tmp_path):
    expr, _ = synthetic.make_bulk_counts(n_samples=6, n_genes=300, log_scaled=True, seed=0)
    counts_path = tmp_path / "log2tpm.csv"
    expr.to_csv(counts_path)

    out_dir = _run(
        "bulk_qc",
        tmp_path,
        {"dataset": "demo_log", "counts_path": str(counts_path), "counts_kind": "log2tpm"},
    )

    assert (out_dir / "demo_log_bulk_qc_summary.tsv").is_file()


def test_sctcr_template_runs_and_writes_a_summary(tmp_path):
    for name in ("s1", "s2"):
        contigs = synthetic.make_tcr_contigs(n_cells=60, seed=0)
        contigs.to_csv(tmp_path / f"{name}.csv", index=False)

    out_dir = _run(
        "sctcr_qc",
        tmp_path,
        {"dataset": "demo", "contigs_glob": str(tmp_path / "s*.csv"), "chain_type": "TCR"},
    )

    assert (out_dir / "demo_sctcr_qc_summary.tsv").is_file()
    assert (out_dir / "demo_sctcr_per_cell.tsv").is_file()


def test_scrna_template_runs_and_writes_a_summary(tmp_path):
    for name in ("s1", "s2", "s3"):
        sample = synthetic.make_sc_counts(
            n_cells=150, n_genes=400, n_empty=60, n_doublets=10, n_high_mito=8, n_samples=1, seed=0
        )
        sample.obs = sample.obs.drop(columns=["sample"], errors="ignore")
        sample.write_h5ad(tmp_path / f"{name}.h5ad")

    out_dir = _run(
        "scrna_qc",
        tmp_path,
        {
            "dataset": "demo",
            "input_glob": str(tmp_path / "s*.h5ad"),
            "modality": "cell",
            "max_cells_per_sample": 120,
        },
    )

    assert (out_dir / "demo_scrna_qc_summary.tsv").is_file()
