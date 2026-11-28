"""Loaders used by the QC notebook templates: glob expansion, per-file samples."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from tls_model.omicsqc import io, synthetic


@pytest.fixture()
def h5ad_dir(tmp_path):
    """Three single-sample ``.h5ad`` files, one per sample."""
    for name in ("s1", "s2", "s3"):
        small = synthetic.make_sc_counts(n_cells=20, n_empty=5, n_doublets=0, n_high_mito=0, seed=0)
        small.obs = small.obs.drop(columns=[io.SAMPLE_OBS], errors="ignore")
        small.write_h5ad(tmp_path / f"{name}.h5ad")
    return tmp_path


def test_resolve_glob_sorts_and_requires_matches(tmp_path):
    for name in ("b.csv", "a.csv"):
        (tmp_path / name).write_text("x\n")

    found = io.resolve_glob(str(tmp_path / "*.csv"))

    assert [p.name for p in found] == ["a.csv", "b.csv"]
    with pytest.raises(FileNotFoundError, match="matched no files"):
        io.resolve_glob(str(tmp_path / "*.tsv"))


def test_read_10x_files_stacks_samples_and_prefixes_barcodes(h5ad_dir):
    paths = io.resolve_glob(str(h5ad_dir / "*.h5ad"))

    adata = io.read_10x_files(paths)

    assert isinstance(adata, ad.AnnData)
    assert set(adata.obs[io.SAMPLE_OBS]) == {"s1", "s2", "s3"}
    assert adata.obs_names.is_unique
    assert all(name.startswith(("s1_", "s2_", "s3_")) for name in adata.obs_names)
    assert adata.n_obs == 3 * 25


def test_read_10x_files_rejects_an_empty_list():
    with pytest.raises(ValueError, match="at least one file"):
        io.read_10x_files([])


def test_read_contig_tables_adds_sample_and_prefixes_barcodes(tmp_path):
    for name in ("s1", "s2"):
        contigs = synthetic.make_tcr_contigs(n_cells=20, seed=0)
        contigs.to_csv(tmp_path / f"{name}.csv", index=False)
    paths = io.resolve_glob(str(tmp_path / "*.csv"))

    table = io.read_contig_tables(paths)

    assert isinstance(table, pd.DataFrame)
    assert set(table[io.SAMPLE_OBS]) == {"s1", "s2"}
    assert table["barcode"].str.startswith(("s1_", "s2_")).all()
    assert table["raw_clonotype_id"].str.startswith(("s1_", "s2_")).all()


def test_read_contig_tables_rejects_an_empty_list():
    with pytest.raises(ValueError, match="at least one file"):
        io.read_contig_tables([])


def test_read_10x_files_keeps_inputs_untouched(h5ad_dir):
    paths = io.resolve_glob(str(h5ad_dir / "*.h5ad"))
    before = ad.read_h5ad(paths[0])

    io.read_10x_files(paths)

    after = ad.read_h5ad(paths[0])
    assert list(after.obs_names) == list(before.obs_names)
    assert np.array_equal(after.X.toarray(), before.X.toarray())
