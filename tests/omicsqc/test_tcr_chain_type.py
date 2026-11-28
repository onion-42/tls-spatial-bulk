"""BCR support: the contig QC functions work for immunoglobulin chains too."""

import pandas as pd
import pytest

from tls_model.omicsqc import tcr


def _bcr_contigs() -> pd.DataFrame:
    """Four barcodes: paired, two light chains, heavy only, light only."""
    rows = [
        ("c1", "IGH"), ("c1", "IGK"),
        ("c2", "IGH"), ("c2", "IGK"), ("c2", "IGL"),
        ("c3", "IGH"),
        ("c4", "IGL"),
    ]  # fmt: skip
    return pd.DataFrame(
        {
            "barcode": [b for b, _ in rows],
            "chain": [c for _, c in rows],
            "productive": True,
            "full_length": True,
            "high_confidence": True,
            "cdr3": "CASSIRSSYEQYF",
            "umis": 5,
            "raw_clonotype_id": [f"clone_{b}" for b, _ in rows],
        }
    )


def test_chain_spec_lists_the_expected_chains():
    assert tcr.chain_spec("TCR").chains == ("TRA", "TRB")
    assert set(tcr.chain_spec("BCR").chains) == {"IGH", "IGK", "IGL"}
    with pytest.raises(ValueError, match="chain_type"):
        tcr.chain_spec("ADT")


def test_filter_contigs_keeps_immunoglobulin_chains_for_bcr():
    contigs = _bcr_contigs()

    assert len(tcr.filter_contigs(contigs, chain_type="BCR")) == len(contigs)
    assert tcr.filter_contigs(contigs, chain_type="TCR").empty


def test_chain_pairing_names_heavy_light_categories():
    pairing = tcr.chain_pairing(_bcr_contigs(), chain_type="BCR")

    assert dict(pairing["pairing"]) == {
        "c1": "1l1h",
        "c2": "2l1h",
        "c3": "orphan_heavy",
        "c4": "orphan_light",
    }
    assert dict(pairing["n_light"]) == {"c1": 1, "c2": 2, "c3": 0, "c4": 1}
    assert dict(pairing["n_heavy"]) == {"c1": 1, "c2": 1, "c3": 1, "c4": 0}


def test_qc_summary_uses_the_chain_type_specific_paired_key():
    summary = tcr.tcr_qc_summary(_bcr_contigs(), chain_type="BCR")

    assert summary["pct_1l1h"] == pytest.approx(25.0)
    assert summary["n_cells"] == 4


def test_tcr_pairing_is_unchanged_by_the_new_parameter(tcr_contigs):
    assert tcr.chain_pairing(tcr.filter_contigs(tcr_contigs)).equals(
        tcr.chain_pairing(tcr.filter_contigs(tcr_contigs, chain_type="TCR"), chain_type="TCR")
    )
