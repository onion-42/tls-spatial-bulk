import logging

import numpy as np
import pytest

from tls_model.omicsqc import ambient, synthetic


@pytest.fixture(scope="module")
def contaminated():
    """Cells only; sample_1 is clean (2 % ambient), sample_2 is dirty (30 %)."""
    return synthetic.make_sc_counts(
        n_cells=600,
        n_empty=0,
        n_doublets=0,
        n_high_mito=0,
        n_samples=2,
        marker_off_fold=0.05,
        ambient_fraction=[0.02, 0.30],
        seed=0,
    )


def test_run_decontx_ranks_dirty_sample_higher(contaminated):
    x_before = contaminated.X.copy()

    out = ambient.run_decontx(contaminated)

    cont = out.obs[ambient.CONTAMINATION_KEY]
    by_sample = cont.groupby(out.obs["sample"]).mean()
    assert cont.between(0, 1).all()
    assert by_sample["sample_2"] > by_sample["sample_1"] + 0.05
    assert by_sample["sample_1"] < 0.10
    assert (contaminated.X != x_before).nnz == 0  # input untouched
    assert (out.X != x_before).nnz == 0  # raw counts stay in X
    assert ambient.CONTAMINATION_KEY not in contaminated.obs


def test_run_decontx_layer_removes_counts(contaminated):
    out = ambient.run_decontx(contaminated)

    clean = out.layers[ambient.COUNTS_LAYER]
    removed = 1 - np.asarray(clean.sum(axis=1)).ravel() / np.asarray(out.X.sum(axis=1)).ravel()
    dirty = (out.obs["sample"] == "sample_2").to_numpy()
    assert clean.shape == out.shape
    assert removed.min() >= -1e-9
    assert removed[dirty].mean() > removed[~dirty].mean()
    assert out.obs[ambient.CLUSTER_KEY].str.startswith(("sample_1:", "sample_2:")).all()


def test_run_decontx_small_group_is_skipped(contaminated, caplog):
    cells = contaminated.copy()
    cells.obs["batch"] = ["tiny" if i < 10 else "big" for i in range(cells.n_obs)]

    with caplog.at_level(logging.WARNING, logger="omicsqc.ambient"):
        out = ambient.run_decontx(cells, groupby="batch")

    tiny = (out.obs["batch"] == "tiny").to_numpy()
    assert "tiny" in caplog.text
    assert out.obs.loc[tiny, ambient.CONTAMINATION_KEY].isna().all()
    assert out.obs.loc[~tiny, ambient.CONTAMINATION_KEY].notna().all()
    assert (out.layers[ambient.COUNTS_LAYER][tiny] != out.X[tiny]).nnz == 0


def test_run_decontx_no_groupby_and_bad_key(contaminated):
    out = ambient.run_decontx(contaminated, groupby=None)

    assert out.obs[ambient.CONTAMINATION_KEY].notna().all()
    with pytest.raises(KeyError):
        ambient.run_decontx(contaminated, groupby="nope")


def test_removed_genes_ranks_markers_of_other_cell_types_first(contaminated):
    out = ambient.run_decontx(contaminated)

    table = ambient.removed_genes(out, top=20)

    assert list(table.columns) == ["raw_counts", "removed_counts", "pct_removed"]
    assert len(table) == 20
    assert table["removed_counts"].is_monotonic_decreasing
    assert table["pct_removed"].between(0, 100).all()
    full = ambient.removed_genes(out, top=out.n_vars)
    assert full["removed_counts"].sum() == out.X.sum() - out.layers[ambient.COUNTS_LAYER].sum()
    with pytest.raises(KeyError):
        ambient.removed_genes(contaminated)


def test_run_decontx_removes_markers_of_other_cell_types(contaminated):
    out = ambient.run_decontx(contaminated)

    n_fixed = synthetic.N_MITO_GENES + synthetic.N_RIBO_GENES + synthetic.N_HB_GENES
    block = (out.n_vars - n_fixed) // 4
    type_0 = (out.obs["cell_type"] == "type_0").to_numpy()
    own, foreign = slice(n_fixed, n_fixed + block), slice(n_fixed + block, n_fixed + 3 * block)

    def removed_share(columns):
        raw = out.X[type_0][:, columns].sum()
        return 1 - out.layers[ambient.COUNTS_LAYER][type_0][:, columns].sum() / raw

    assert removed_share(own) < 0.10
    assert removed_share(foreign) > 0.80


def test_run_decontx_keeps_every_row_aligned_with_its_cell(contaminated):
    cells = contaminated.copy()
    cells.obs["batch"] = [f"b{i % 3}" for i in range(cells.n_obs)]  # interleaved groups

    out = ambient.run_decontx(cells, groupby="batch")

    raw = out.X.toarray()
    clean = out.layers[ambient.COUNTS_LAYER].toarray()
    assert (clean <= raw).all()  # a misplaced row would exceed another cell's counts
    assert (clean.sum(axis=1) >= 0.4 * raw.sum(axis=1)).all()


def test_run_decontx_rejects_missing_group_labels(contaminated):
    cells = contaminated.copy()
    cells.obs["batch"] = cells.obs["sample"].astype(object)
    cells.obs.iloc[::7, cells.obs.columns.get_loc("batch")] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        ambient.run_decontx(cells, groupby="batch")


def test_run_decontx_skips_group_with_single_cluster(contaminated, caplog, monkeypatch):
    monkeypatch.setattr(ambient, "cluster_cells", lambda sub, *a, **k: np.full(sub.n_obs, "0"))

    with caplog.at_level(logging.WARNING, logger="omicsqc.ambient"):
        out = ambient.run_decontx(contaminated)

    assert "single cluster" in caplog.text
    assert out.obs[ambient.CONTAMINATION_KEY].isna().all()
    assert (out.obs[ambient.CLUSTER_KEY] == ambient.SKIPPED_CLUSTER).all()
    assert (out.layers[ambient.COUNTS_LAYER] != out.X).nnz == 0
