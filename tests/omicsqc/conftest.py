"""Shared synthetic fixtures. Everything here is small and deterministic."""

import anndata as ad
import pandas as pd
import pytest

from tls_model.omicsqc import synthetic


@pytest.fixture(scope="session")
def sc_raw() -> ad.AnnData:
    """Unfiltered single-cell counts with empties, doublets and high-mito cells."""
    return synthetic.make_sc_counts(seed=0)


@pytest.fixture(scope="session")
def sc_cells(sc_raw: ad.AnnData) -> ad.AnnData:
    """Only the droplets that are real cells / doublets / damaged cells (no empties)."""
    return sc_raw[sc_raw.obs["truth"] != synthetic.TRUTH_EMPTY].copy()


@pytest.fixture(scope="session")
def bulk_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bulk raw counts (genes x samples) and sample annotation with truth."""
    return synthetic.make_bulk_counts(seed=0)


@pytest.fixture(scope="session")
def bulk_log() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bulk log2 expression (genes x samples) and sample annotation."""
    return synthetic.make_bulk_counts(log_scaled=True, seed=0)


@pytest.fixture(scope="session")
def tcr_contigs(sc_raw: ad.AnnData) -> pd.DataFrame:
    """10x-style contig table whose barcodes overlap the GEX object."""
    return synthetic.make_tcr_contigs(n_cells=200, barcodes=list(sc_raw.obs_names), seed=0)
