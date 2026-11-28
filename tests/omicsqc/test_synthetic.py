import hashlib

import numpy as np
import pytest
from scipy import sparse

from tls_model.omicsqc import synthetic


def test_sc_counts_shape_and_truth(sc_raw):
    assert sc_raw.n_obs == 300 + 200 + 20 + 15
    assert sc_raw.n_vars == 1500
    assert sparse.issparse(sc_raw.X)
    assert set(sc_raw.obs["truth"].cat.categories) == {
        synthetic.TRUTH_CELL,
        synthetic.TRUTH_EMPTY,
        synthetic.TRUTH_DOUBLET,
        synthetic.TRUTH_HIGH_MITO,
    }
    assert sc_raw.var_names.str.startswith("MT-").sum() == synthetic.N_MITO_GENES


def test_sc_counts_artefacts_are_separable(sc_raw):
    totals = np.asarray(sc_raw.X.sum(axis=1)).ravel()
    truth = sc_raw.obs["truth"].to_numpy()
    assert (
        totals[truth == synthetic.TRUTH_EMPTY].max() < totals[truth == synthetic.TRUTH_CELL].min()
    )
    mito = np.asarray(sc_raw[:, sc_raw.var_names.str.startswith("MT-")].X.sum(axis=1)).ravel()
    pct_mt = 100 * mito / totals
    assert pct_mt[truth == synthetic.TRUTH_HIGH_MITO].min() > 30
    assert np.median(pct_mt[truth == synthetic.TRUTH_CELL]) < 15


def test_sc_counts_deterministic():
    a = synthetic.make_sc_counts(n_cells=50, n_empty=20, n_doublets=2, n_high_mito=2, seed=3)
    b = synthetic.make_sc_counts(n_cells=50, n_empty=20, n_doublets=2, n_high_mito=2, seed=3)
    assert (a.X != b.X).nnz == 0
    assert list(a.obs["truth"]) == list(b.obs["truth"])


def test_bulk_counts(bulk_counts):
    expr, ann = bulk_counts
    assert expr.shape == (2000, 20)
    assert list(expr.columns) == list(ann.index)
    assert (ann["truth"] == "outlier").sum() == 1
    assert (ann["truth"] == "low_corr").sum() == 1
    assert (expr >= 0).all().all()


def test_bulk_log_scaled(bulk_log):
    expr, _ = bulk_log
    assert expr.max().max() < 30


def test_tcr_contigs(tcr_contigs, sc_raw):
    required = {"barcode", "chain", "productive", "cdr3", "raw_clonotype_id", "umis"}
    assert required <= set(tcr_contigs.columns)
    assert set(tcr_contigs["chain"]) == {"TRA", "TRB"}
    assert set(tcr_contigs["barcode"]) <= set(sc_raw.obs_names)
    assert (~tcr_contigs["productive"]).sum() > 0


def test_heterotypic_doublets_need_two_types():
    import pytest

    with pytest.raises(ValueError, match="n_cell_types"):
        synthetic.make_sc_counts(n_cell_types=1, n_doublets=5)


def _cells_only(**kwargs):
    return synthetic.make_sc_counts(
        n_cells=200, n_empty=50, n_doublets=0, n_high_mito=0, n_samples=2, seed=3, **kwargs
    )


def test_sc_counts_defaults_match_the_pre_ambient_generator(sc_raw):
    # checksum of make_sc_counts(seed=0) taken before the ambient / marker options were added
    counts = np.ascontiguousarray(sc_raw.X.toarray().astype(np.int64))

    assert int(counts.sum()) == 1070711
    assert hashlib.sha256(counts.tobytes()).hexdigest()[:16] == "e129064264c090ec"
    explicit = synthetic.make_sc_counts(seed=0, ambient_fraction=0.0, marker_off_fold=1.0)
    assert (sc_raw.X != explicit.X).nnz == 0


def test_sc_counts_ambient_fraction_adds_counts_to_cells_only():
    plain = _cells_only()
    dirty = _cells_only(ambient_fraction=[0.0, 0.2])

    totals_plain = np.asarray(plain.X.sum(axis=1)).ravel()
    totals_dirty = np.asarray(dirty.X.sum(axis=1)).ravel()
    is_cell = (plain.obs["truth"] == synthetic.TRUTH_CELL).to_numpy()
    in_s2 = (plain.obs["sample"] == "sample_2").to_numpy()
    added = (totals_dirty - totals_plain) / totals_dirty
    assert np.array_equal(totals_plain[~in_s2], totals_dirty[~in_s2])
    assert np.array_equal(totals_plain[~is_cell], totals_dirty[~is_cell])  # empties untouched
    assert added[is_cell & in_s2].mean() == pytest.approx(0.2, abs=0.02)


def test_sc_counts_marker_off_fold_makes_markers_private():
    shared = _cells_only()
    private = _cells_only(marker_off_fold=0.05)

    def off_type_share(adata):
        cells = adata[adata.obs["cell_type"] == "type_0"]
        n_fixed = synthetic.N_MITO_GENES + synthetic.N_RIBO_GENES + synthetic.N_HB_GENES
        block = (adata.n_vars - n_fixed) // 4
        other = np.asarray(cells.X[:, n_fixed + block : n_fixed + 3 * block].sum())
        return other / cells.X.sum()

    assert off_type_share(private) < off_type_share(shared) / 5


def test_sc_counts_rejects_bad_ambient_options():
    with pytest.raises(ValueError, match="ambient_fraction"):
        _cells_only(ambient_fraction=1.0)
    with pytest.raises(ValueError, match="ambient_fraction"):
        _cells_only(ambient_fraction=[0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="marker_off_fold"):
        _cells_only(marker_off_fold=0.0)


def test_tcr_contigs_have_variable_cdr3_length():
    contigs = synthetic.make_tcr_contigs(n_cells=200, seed=0)

    lengths = contigs.loc[contigs["productive"], "cdr3"].str.len()
    assert lengths.nunique() > 3
    assert lengths.between(11, 18).all()
