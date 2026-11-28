import pandas as pd
import pytest

from tls_model.omicsqc import bulk_qc


@pytest.mark.parametrize("fixture", ["bulk_counts", "bulk_log"])
def test_report_flags_planted_samples(fixture, request):
    expr, ann = request.getfixturevalue(fixture)
    report = bulk_qc.bulk_qc_report(expr)
    bad = ann.index[ann["truth"] != "good"]
    assert report.loc[bad, "is_flagged"].all()
    assert report.loc[ann.index[ann["truth"] == "good"], "is_flagged"].sum() <= 1


def test_log_scaling(bulk_counts, bulk_log):
    raw = bulk_qc.check_log_scaling(bulk_counts[0])
    log = bulk_qc.check_log_scaling(bulk_log[0])
    assert not raw.is_log_scaled and raw.unscaled_samples
    assert log.is_log_scaled and log.unscaled_samples == ()


def test_negatives_and_zero_fraction():
    expr = pd.DataFrame(
        {"A": [0, -2, 3, 0], "B": [0, 0, -1, 0], "C": [0, 1, 1, 0]},
        index=["g1", "g2", "g3", "g4"],
    )
    neg = bulk_qc.count_negative_values(expr)
    assert neg.to_dict() == {"A": 1, "B": 1, "C": 0}
    assert bulk_qc.all_zero_gene_fraction(expr) == 50.0
    assert bulk_qc.all_zero_gene_fraction(expr, ["g1", "g2", "g3", "zz"]) == 33.33
    with pytest.raises(ValueError):
        bulk_qc.all_zero_gene_fraction(expr, ["zz"])


def test_gene_overlap(bulk_counts):
    expr = bulk_counts[0]
    res = bulk_qc.gene_overlap(expr, [*expr.index[:10], "NOTAGENE"])
    assert (res.n_shared, res.n_reference_genes, res.missing) == (10, 11, ("NOTAGENE",))
    assert res.pct_reference_covered == pytest.approx(90.91)
    with pytest.raises(ValueError):
        bulk_qc.gene_overlap(expr, [])


def test_library_stats(bulk_counts):
    stats = bulk_qc.library_stats(bulk_counts[0])
    assert list(stats.columns) == ["total_counts", "n_detected_genes", "pct_top50_genes"]
    assert (stats["pct_top50_genes"].between(0, 100)).all()


def test_validation_and_method():
    with pytest.raises(ValueError):
        bulk_qc.check_log_scaling(pd.DataFrame())
    with pytest.raises(ValueError):
        bulk_qc.count_negative_values(pd.DataFrame({"a": ["x"]}))
    with pytest.raises(ValueError):
        bulk_qc.low_correlation_samples(pd.DataFrame({"a": [1.0]}), method="kendall")


def test_inputs_not_mutated(bulk_counts):
    expr = bulk_counts[0]
    before = expr.copy()
    bulk_qc.bulk_qc_report(expr)
    pd.testing.assert_frame_equal(expr, before)
