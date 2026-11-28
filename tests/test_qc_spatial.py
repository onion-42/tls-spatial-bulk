import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from tls_model import qc_spatial


def _section(genes_per_spot, gene_names=None, labels=None, spatial=False, excluded=None):
    """AnnData with one row per spot; every detected gene has count 2."""
    width = max(genes_per_spot) if genes_per_spot else 3
    rows = [[2.0] * n + [0.0] * (width - n) for n in genes_per_spot]
    counts = sp.csr_matrix(np.array(rows, dtype=np.float32).reshape(len(genes_per_spot), width))
    var = pd.DataFrame(index=list(gene_names) if gene_names else [f"G{i}" for i in range(width)])
    obs = pd.DataFrame(index=[f"spot{i}" for i in range(len(genes_per_spot))])
    if labels is not None:
        obs["label_raw"] = list(labels)
    if excluded is not None:
        obs["excluded"] = list(excluded)
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    if spatial:
        adata.obsm["spatial"] = np.arange(2 * adata.n_obs, dtype=float).reshape(adata.n_obs, 2)
    return adata


def _write(tmp_path, name, section):
    path = tmp_path / f"{name}.h5ad"
    section.write_h5ad(path)
    return path


def test_load_sections_is_sorted_by_file_stem(tmp_path):
    _write(tmp_path, "b_two", _section([3]))
    _write(tmp_path, "a_one", _section([3]))

    sections = qc_spatial.load_sections(tmp_path)

    assert list(sections) == ["a_one", "b_two"]


def test_load_sections_without_a_match_raises_with_the_directory_and_pattern(tmp_path):
    with pytest.raises(ValueError, match="no .h5ad"):
        qc_spatial.load_sections(tmp_path)


def test_spot_table_uses_the_qc_threshold_of_tls_model_qc():
    table = qc_spatial.spot_table(_section([199, 200, 350]), min_genes=200)

    assert table["n_genes"].tolist() == [199, 200, 350]
    assert table["n_umi"].tolist() == [398.0, 400.0, 700.0]
    assert table["qc_pass"].tolist() == [False, True, True]


def test_spot_table_mt_share_is_the_count_share_of_mt_genes_case_insensitive():
    section = _section([3, 3], gene_names=["MT-CO1", "mt-nd1", "ACTB"])

    table = qc_spatial.spot_table(section, min_genes=1)

    assert table["mt_share"].tolist() == [pytest.approx(2 / 3), pytest.approx(2 / 3)]


def test_spot_table_mt_share_is_nan_when_the_panel_has_no_mt_genes():
    table = qc_spatial.spot_table(_section([2, 2], gene_names=["ACTB", "CD19"]), min_genes=1)

    assert table["mt_share"].isna().all()


def test_section_metrics_report_medians_drops_and_the_low_depth_flag():
    section = _section([1, 1, 400], gene_names=[f"G{i}" for i in range(400)])

    metrics = qc_spatial.section_metrics("s1", section, min_genes=200, low_depth_median_umi=1000)

    assert metrics["section"] == "s1"
    assert metrics["spots"] == 3
    assert metrics["median_umi"] == 2.0
    assert metrics["median_genes"] == 1.0
    assert metrics["spots_dropped"] == 2
    assert metrics["share_dropped"] == pytest.approx(2 / 3)
    assert metrics["low_depth"] is True
    assert np.isnan(metrics["median_mt_share"])


def test_section_metrics_of_a_deep_section_are_not_low_depth():
    section = _section([600] * 3, gene_names=[f"G{i}" for i in range(600)])

    metrics = qc_spatial.section_metrics("s1", section, min_genes=200, low_depth_median_umi=1000)

    assert metrics["median_umi"] == 1200.0
    assert metrics["low_depth"] is False
    assert metrics["spots_dropped"] == 0


def test_section_metrics_of_a_section_without_spots_are_empty_and_not_low_depth():
    section = _section([], gene_names=["MT-CO1", "ACTB", "CD19"])

    metrics = qc_spatial.section_metrics("empty", section, min_genes=200, low_depth_median_umi=1000)

    assert metrics["spots"] == 0
    assert np.isnan(metrics["median_umi"])
    assert metrics["spots_dropped"] == 0
    assert np.isnan(metrics["share_dropped"])
    assert metrics["low_depth"] is False


def test_label_counts_count_qc_passed_spots_after_and_name_unlabelled_spots():
    section = _section([200, 1, 200], gene_names=[f"G{i}" for i in range(200)], labels=["tls", "tls", ""])
    spots = qc_spatial.spot_table(section, min_genes=200)

    counts = qc_spatial.label_counts(section, spots, "label_raw")

    assert counts.set_index("label")["before"].to_dict() == {"tls": 2, "(no label)": 1}
    assert counts.set_index("label")["after"].to_dict() == {"tls": 1, "(no label)": 1}


def test_label_counts_of_an_empty_label_column_are_all_unlabelled():
    section = _section([200, 200], gene_names=[f"G{i}" for i in range(200)], labels=["", ""])
    spots = qc_spatial.spot_table(section, min_genes=200)

    counts = qc_spatial.label_counts(section, spots, "label_raw")

    assert counts["label"].tolist() == ["(no label)"]
    assert counts["before"].tolist() == [2]


def test_label_counts_leave_excluded_spots_out_of_the_labels():
    section = _section(
        [200, 200], gene_names=[f"G{i}" for i in range(200)], labels=["tls", "tls"], excluded=[False, True]
    )
    spots = qc_spatial.spot_table(section, min_genes=200)

    counts = qc_spatial.label_counts(section, spots, "label_raw")

    assert counts.set_index("label")["before"].to_dict() == {"tls": 1}


def test_label_counts_raise_when_the_column_is_missing():
    section = _section([3])

    with pytest.raises(KeyError, match="missing"):
        qc_spatial.label_counts(section, qc_spatial.spot_table(section, 1), "nope")


def test_pseudobulk_sums_the_counts_over_the_common_genes():
    sections = {
        "a": _section([2, 2], gene_names=["ACTB", "CD19"]),
        "b": _section([2], gene_names=["CD19", "ACTB"]),
    }

    table = qc_spatial.pseudobulk(sections)

    assert sorted(table.columns) == ["ACTB", "CD19"]
    assert table.loc["a", "ACTB"] == 4.0
    assert table.loc["b", "ACTB"] == 2.0


def test_pseudobulk_masks_restrict_the_summed_spots():
    sections = {"a": _section([2, 2], gene_names=["ACTB", "CD19"])}
    masks = {"a": np.array([True, False])}

    table = qc_spatial.pseudobulk(sections, masks)

    assert table.loc["a", "ACTB"] == 2.0


def test_pseudobulk_of_a_section_without_kept_spots_is_zero():
    sections = {"a": _section([2, 2], gene_names=["ACTB", "CD19"])}

    table = qc_spatial.pseudobulk(sections, {"a": np.array([False, False])})

    assert table.loc["a"].tolist() == [0.0, 0.0]


def test_pseudobulk_pca_returns_one_row_per_section():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.integers(1, 100, size=(4, 6)).astype(float),
                         index=["a", "b", "c", "d"], columns=[f"G{i}" for i in range(6)])

    pcs = qc_spatial.pseudobulk_pca(table)

    assert list(pcs.columns) == ["PC1", "PC2"]
    assert list(pcs.index) == ["a", "b", "c", "d"]


def test_pseudobulk_pca_of_fewer_than_three_sections_is_empty():
    table = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["a", "b"], columns=["G0", "G1"])

    assert qc_spatial.pseudobulk_pca(table).empty


def test_pipeline_runs_on_a_single_section_directory(tmp_path):
    _write(tmp_path, "only", _section([200] * 3, gene_names=[f"G{i}" for i in range(200)]))

    sections = qc_spatial.load_sections(tmp_path)
    metrics = [qc_spatial.section_metrics(n, s, 200, 1000) for n, s in sections.items()]

    assert [m["section"] for m in metrics] == ["only"]
    assert qc_spatial.pseudobulk_pca(qc_spatial.pseudobulk(sections)).empty
