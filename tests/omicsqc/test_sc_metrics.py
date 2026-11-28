import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc

from tls_model.omicsqc import sc_metrics


@pytest.fixture(scope="module")
def qc_cells(sc_cells: ad.AnnData) -> ad.AnnData:
    return sc_metrics.compute_qc_metrics(sc_cells)


def test_annotate_gene_groups_marks_prefixes_and_keeps_input(sc_cells):
    var_before = sc_cells.var.columns.tolist()
    out = sc_metrics.annotate_gene_groups(sc_cells)
    assert sc_cells.var.columns.tolist() == var_before
    assert out.var["mt"].sum() == 13
    assert out.var["ribo"].sum() == 80
    assert out.var["hb"].sum() == 3


def test_compute_qc_metrics_adds_obs_columns(qc_cells, sc_cells):
    for col in ["total_counts", "pct_counts_mt", "pct_counts_hb", "pct_counts_in_top_20_genes"]:
        assert col in qc_cells.obs
    assert "total_counts" not in sc_cells.obs


def test_compute_qc_metrics_reuses_existing_annotation(sc_cells):
    annotated = sc_metrics.annotate_gene_groups(sc_cells)
    out = sc_metrics.compute_qc_metrics(annotated)
    assert "pct_counts_ribo" in out.obs


def test_is_mad_outlier_sides():
    values = pd.Series([1.0, 1.0, 1.1, 0.9, 1.0, 10.0, -8.0], index=list("abcdefg"))
    both = sc_metrics.is_mad_outlier(values, 3)
    upper = sc_metrics.is_mad_outlier(values, 3, "upper")
    lower = sc_metrics.is_mad_outlier(values, 3, "lower")
    assert list(both[both].index) == ["f", "g"]
    assert list(upper[upper].index) == ["f"]
    assert list(lower[lower].index) == ["g"]


def test_is_mad_outlier_rejects_bad_side():
    with pytest.raises(ValueError, match="side"):
        sc_metrics.is_mad_outlier(pd.Series([1.0]), 3, "middle")


def test_flag_low_quality_catches_high_mito_not_cells(qc_cells):
    obs_before = qc_cells.obs.columns.tolist()
    out = sc_metrics.flag_low_quality(qc_cells)
    truth = out.obs["truth"]
    assert qc_cells.obs.columns.tolist() == obs_before
    assert out.obs.loc[truth == "high_mito", "low_quality"].mean() >= 0.9
    assert out.obs.loc[truth == "cell", "low_quality"].mean() < 0.1
    assert out.uns["qc_thresholds"]["max_pct_mt"] == 20.0


def test_nucleus_modality_flags_more_cells(qc_cells):
    # Synthetic good cells all sit at ~1 % mito; spread mito over 0-12 % (fine for
    # cells, too high for nuclei above 5 %) so the two modality limits can differ.
    shifted = qc_cells.copy()
    shifted.obs["pct_counts_mt"] = np.linspace(0.0, 12.0, shifted.n_obs)
    n_cell = sc_metrics.flag_low_quality(shifted, modality="cell", groupby=None)
    n_nuc = sc_metrics.flag_low_quality(shifted, modality="nucleus", groupby=None)
    n_cell = n_cell.obs["low_quality"].sum()
    n_nuc = n_nuc.obs["low_quality"].sum()
    assert n_nuc > n_cell


def test_flag_low_quality_without_groupby_and_custom_thresholds(qc_cells):
    t = sc_metrics.QcThresholds(max_pct_mt=100.0, n_mads=5.0, min_genes=0, min_counts=0)
    out = sc_metrics.flag_low_quality(qc_cells, groupby=None, thresholds=t)
    assert out.uns["qc_thresholds"]["max_pct_mt"] == 100.0
    assert out.obs["low_quality"].dtype == bool


def test_flag_low_quality_input_errors(sc_cells, qc_cells):
    with pytest.raises(ValueError, match="compute_qc_metrics"):
        sc_metrics.flag_low_quality(sc_cells)
    with pytest.raises(ValueError, match="modality"):
        sc_metrics.flag_low_quality(qc_cells, modality="organoid")
    with pytest.raises(KeyError, match="nope"):
        sc_metrics.flag_low_quality(qc_cells, groupby="nope")


def test_qc_summary_has_optional_columns(qc_cells):
    flagged = sc_metrics.flag_low_quality(qc_cells)
    flagged.obs["predicted_doublet"] = flagged.obs["truth"] == "doublet"
    flagged.obs["is_cell"] = True
    summary = sc_metrics.qc_summary(flagged)
    assert list(summary.index) == ["sample_1", "sample_2"]
    assert summary["n_cells"].sum() == qc_cells.n_obs
    assert summary["n_predicted_doublets"].sum() == 20
    assert summary["n_empty"].sum() == 0
    assert "pct_low_quality" in summary


def test_qc_summary_missing_columns_raises(qc_cells):
    with pytest.raises(KeyError, match="low_quality"):
        sc_metrics.qc_summary(qc_cells)


def test_check_raw_counts_on_raw_and_log(sc_cells):
    raw = sc_metrics.check_raw_counts(sc_cells)
    logged = sc_cells.copy()
    sc.pp.normalize_total(logged)
    sc.pp.log1p(logged)
    log_check = sc_metrics.check_raw_counts(logged)
    assert raw.is_integer and not raw.looks_log_transformed
    assert "raw counts" in raw.message
    assert log_check.looks_log_transformed and not log_check.is_integer


def test_check_raw_counts_dense_layers_and_errors():
    x = np.array([[-1.5, 2.0], [100.5, 0.0]])
    adata = ad.AnnData(X=x, layers={"big": np.array([[0.5, 50.5], [1.0, 0.0]])})
    neg = sc_metrics.check_raw_counts(adata)
    big = sc_metrics.check_raw_counts(adata, layer="big")
    assert neg.has_negative and "negative" in neg.message
    assert not big.looks_log_transformed and "normalised" in big.message
    with pytest.raises(KeyError):
        sc_metrics.check_raw_counts(adata, layer="missing")


def test_qc_summary_reports_ribo_and_hb_medians(sc_cells):
    adata = sc_metrics.flag_low_quality(sc_metrics.compute_qc_metrics(sc_cells))

    summary = sc_metrics.qc_summary(adata)

    expected = adata.obs.groupby("sample", observed=True)["pct_counts_ribo"].median()
    assert summary["median_pct_ribo"].to_dict() == pytest.approx(expected.to_dict())
    assert "median_pct_hb" in summary
    assert "median_pct_contamination" not in summary


def test_qc_summary_reports_contamination_when_present(sc_cells):
    adata = sc_metrics.flag_low_quality(sc_metrics.compute_qc_metrics(sc_cells))
    adata.obs["decontX_contamination"] = 0.25

    summary = sc_metrics.qc_summary(adata)

    assert (summary["median_pct_contamination"] == 25.0).all()
