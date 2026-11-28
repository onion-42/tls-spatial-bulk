import pandas as pd
import pytest

from tls_model.omicsqc import tcr


def _contig(barcode, chain, clono="c1", productive=True):
    return {
        "barcode": barcode,
        "chain": chain,
        "productive": productive,
        "full_length": True,
        "high_confidence": True,
        "cdr3": "CASSF",
        "umis": 5,
        "raw_clonotype_id": clono,
    }


@pytest.fixture()
def tiny_contigs():
    spec = {
        "a": "AB",
        "b": "AAB",
        "c": "ABB",
        "d": "AABB",
        "e": "A",
        "f": "B",
        "g": "AAAB",
    }
    rows = [
        _contig(bc, "TRA" if ch == "A" else "TRB", clono="c1" if bc in "abc" else "c2")
        for bc, chains in spec.items()
        for ch in chains
    ]
    return pd.DataFrame(rows)


def test_chain_pairing_categories(tiny_contigs):
    pairing = tcr.chain_pairing(tiny_contigs)
    assert pairing["pairing"].to_dict() == {
        "a": "1a1b",
        "b": "2a1b",
        "c": "1a2b",
        "d": "2a2b",
        "e": "orphan_alpha",
        "f": "orphan_beta",
        "g": "multichain",
    }
    assert pairing.loc["g", "n_tra"] == 3


def test_chain_pairing_single_chain_type():
    df = pd.DataFrame([_contig("x", "TRB")])
    assert tcr.chain_pairing(df).loc["x", "pairing"] == "orphan_beta"


def test_load_contigs_coerces_string_booleans(tmp_path, tiny_contigs):
    df = tiny_contigs.astype({"productive": str})
    df["productive"] = ["true", "False", "None"] + ["True"] * (len(df) - 3)
    df["is_cell"] = "true"
    path = tmp_path / "filtered_contig_annotations.csv"
    df.to_csv(path, index=False)
    loaded = tcr.load_contigs(path)
    assert loaded["productive"].dtype == bool
    assert loaded["productive"].tolist()[:3] == [True, False, False]
    assert loaded["is_cell"].all()


def test_missing_column_raises(tiny_contigs):
    with pytest.raises(ValueError, match="umis"):
        tcr.validate_contigs(tiny_contigs.drop(columns="umis"))


def test_validate_does_not_mutate(tcr_contigs):
    before = tcr_contigs.copy()
    tcr.tcr_qc_summary(tcr_contigs)
    pd.testing.assert_frame_equal(tcr_contigs, before)


def test_filter_contigs_drops_nonproductive(tcr_contigs):
    filtered = tcr.filter_contigs(tcr_contigs)
    assert filtered["productive"].all()
    assert len(filtered) < len(tcr_contigs)
    assert len(tcr.filter_contigs(tcr_contigs, productive_only=False)) == len(tcr_contigs)


def test_clonotype_frequencies_sum_to_one(tcr_contigs, tiny_contigs):
    sizes = tcr.clonotype_sizes(tcr_contigs)
    tiny = tcr.clonotype_sizes(tiny_contigs)
    assert sizes["frequency"].sum() == pytest.approx(1.0)
    assert sizes["n_cells"].is_monotonic_decreasing
    assert tiny.set_index("clonotype_id")["n_cells"].to_dict() == {"c2": 4, "c1": 3}


def test_gex_overlap_on_fixture(tcr_contigs, sc_raw):
    overlap = tcr.gex_overlap(tcr_contigs, sc_raw.obs_names)
    assert overlap.n_vdj_cells == 200
    assert overlap.n_shared == 200
    assert overlap.pct_vdj_in_gex == 100.0
    assert overlap.pct_gex_with_tcr == pytest.approx(100.0 * 200 / sc_raw.n_obs)


def test_tcr_qc_summary_fields(tcr_contigs, sc_raw):
    summary = tcr.tcr_qc_summary(tcr_contigs, gex_barcodes=sc_raw.obs_names)
    assert summary["n_cells"] == 200
    assert 40 < summary["pct_1a1b"] < 90
    assert summary["pct_productive"] < 100
    assert summary["n_shared"] == 200
    assert "n_shared" not in tcr.tcr_qc_summary(tcr_contigs)
