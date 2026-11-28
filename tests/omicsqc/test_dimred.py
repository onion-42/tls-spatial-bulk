import logging

import numpy as np
import pandas as pd
import pytest

from tls_model.omicsqc import dimred


@pytest.fixture(scope="module")
def pca_cells(sc_cells):
    return dimred.run_pca(sc_cells, n_comps=30)


def test_run_pca_keeps_counts_and_input(sc_cells, pca_cells):
    assert "X_pca" not in sc_cells.obsm
    assert pca_cells.obsm["X_pca"].shape == (sc_cells.n_obs, 30)
    assert (pca_cells.layers["counts"] != sc_cells.X).nnz == 0
    assert pca_cells.var["highly_variable"].sum() == min(2000, sc_cells.n_vars)


def test_pca_elbow_between_2_and_10(pca_cells):
    elbow = dimred.pca_elbow(pca_cells)
    assert 2 <= elbow.n_pcs <= 10
    assert len(elbow.variance_ratio) == 30


def test_find_pca_elbow_flat_input_falls_back(caplog):
    with caplog.at_level(logging.WARNING, logger="omicsqc.dimred"):
        n = dimred.find_pca_elbow(np.full(15, 0.05))
    assert n == 15
    assert "no PCA elbow" in caplog.text


def test_find_pca_elbow_errors(sc_cells):
    with pytest.raises(ValueError):
        dimred.find_pca_elbow(np.array([]))
    with pytest.raises(KeyError):
        dimred.pca_elbow(sc_cells)


# ---- sample / cell embeddings -------------------------------------------------------------


def test_sample_embedding_shape_and_input_untouched(bulk_counts):
    expr, _ = bulk_counts
    before = expr.copy()
    emb = dimred.sample_embedding(expr)
    assert list(emb.coords.columns) == ["PC1", "PC2", "UMAP1", "UMAP2"]
    assert list(emb.coords.index) == list(expr.columns)
    assert np.isfinite(emb.coords.to_numpy()).all()
    assert emb.variance_ratio[0] >= emb.variance_ratio[1] > 0
    pd.testing.assert_frame_equal(expr, before)


def test_sample_embedding_logs_counts_itself(bulk_counts):
    expr, _ = bulk_counts
    raw = dimred.sample_embedding(expr).coords[["PC1", "PC2"]].abs()
    logged = dimred.sample_embedding(np.log2(expr + 1)).coords[["PC1", "PC2"]].abs()
    np.testing.assert_allclose(raw.to_numpy(), logged.to_numpy(), atol=1e-6)


def test_sample_embedding_separates_planted_outlier(bulk_counts):
    expr, ann = bulk_counts
    pcs = dimred.sample_embedding(expr).coords[["PC1", "PC2"]]
    dist = (pcs - pcs.median()).pow(2).sum(axis=1)
    assert ann.loc[dist.idxmax(), "truth"] != "good"


def test_sample_embedding_works_with_three_samples_and_rejects_two(bulk_counts):
    expr, _ = bulk_counts
    assert dimred.sample_embedding(expr.iloc[:, :3]).coords.shape == (3, 4)
    with pytest.raises(ValueError, match="at least 3 samples"):
        dimred.sample_embedding(expr.iloc[:, :2])


def test_pseudobulk_is_log2_cpm_of_summed_counts(sc_cells):
    pb = dimred.pseudobulk(sc_cells, groupby="sample")
    samples = sorted(sc_cells.obs["sample"].unique())
    assert list(pb.columns) == samples
    assert list(pb.index) == list(sc_cells.var_names)
    mask = (sc_cells.obs["sample"] == samples[0]).to_numpy()
    summed = np.asarray(sc_cells.X[mask].sum(axis=0)).ravel()
    expected = np.log2(summed / summed.sum() * 1e6 + 1)
    np.testing.assert_allclose(pb[samples[0]].to_numpy(), expected)


def test_pseudobulk_missing_column(sc_cells):
    with pytest.raises(KeyError, match="nope"):
        dimred.pseudobulk(sc_cells, groupby="nope")


def test_cell_embedding_adds_pca_and_umap(sc_cells):
    emb = dimred.cell_embedding(sc_cells, n_pcs=5)
    assert "X_umap" not in sc_cells.obsm
    assert emb.obsm["X_umap"].shape == (sc_cells.n_obs, 2)
    assert emb.obsm["X_pca"].shape[0] == sc_cells.n_obs
    assert emb.uns["embedding_n_pcs"] == 5
    assert emb.n_vars == 0  # no expression matrix: embeddings of big datasets stay small
    assert not emb.layers


def test_cell_embedding_defaults_to_elbow(sc_cells):
    emb = dimred.cell_embedding(sc_cells)
    assert emb.uns["embedding_n_pcs"] == dimred.pca_elbow(emb).n_pcs
