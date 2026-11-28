"""Single-cell TCR contig QC for 10x Cell Ranger ``filtered_contig_annotations.csv``."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    "barcode",
    "chain",
    "productive",
    "full_length",
    "high_confidence",
    "cdr3",
    "umis",
    "raw_clonotype_id",
)
BOOL_COLUMNS = ("productive", "full_length", "high_confidence", "is_cell")
_TRUE_STRINGS = {"true", "t", "1", "yes"}
MAX_CHAINS_PAIRED = 2


@dataclass(frozen=True)
class ChainSpec:
    """Which chains a receptor has and how its pairing categories are named.

    Attributes
    ----------
    chains
        Chain names kept by :func:`filter_contigs`.
    primary_chains, secondary_chains
        The two groups that are paired in one cell (TCR: alpha and beta;
        BCR: light and heavy).
    primary_letter, secondary_letter
        Short letters used in the pairing labels (``1a1b``, ``1l1h``).
    primary_name, secondary_name
        Words used in the orphan labels (``orphan_alpha``, ``orphan_heavy``).
    """

    chains: tuple[str, ...]
    primary_chains: tuple[str, ...]
    secondary_chains: tuple[str, ...]
    primary_letter: str
    secondary_letter: str
    primary_name: str
    secondary_name: str

    @property
    def paired_label(self) -> str:
        """Label of a cell with exactly one chain of each group."""
        return f"1{self.primary_letter}1{self.secondary_letter}"


CHAIN_SPECS = {
    "TCR": ChainSpec(
        chains=("TRA", "TRB"),
        primary_chains=("TRA",),
        secondary_chains=("TRB",),
        primary_letter="a",
        secondary_letter="b",
        primary_name="alpha",
        secondary_name="beta",
    ),
    "BCR": ChainSpec(
        chains=("IGH", "IGK", "IGL"),
        primary_chains=("IGK", "IGL"),
        secondary_chains=("IGH",),
        primary_letter="l",
        secondary_letter="h",
        primary_name="light",
        secondary_name="heavy",
    ),
}
DEFAULT_CHAIN_TYPE = "TCR"


def chain_spec(chain_type: str = DEFAULT_CHAIN_TYPE) -> ChainSpec:
    """Look up the :class:`ChainSpec` of ``"TCR"`` or ``"BCR"``.

    Parameters
    ----------
    chain_type
        ``"TCR"`` or ``"BCR"``.

    Returns
    -------
    ChainSpec
        The chain definition.

    Raises
    ------
    ValueError
        If ``chain_type`` is not a known receptor type.
    """
    if chain_type not in CHAIN_SPECS:
        msg = f"chain_type must be one of {sorted(CHAIN_SPECS)}, got {chain_type!r}"
        raise ValueError(msg)
    return CHAIN_SPECS[chain_type]


def _to_bool(series: pd.Series) -> pd.Series:
    """Coerce strings like ``True``/``false``/``None`` to bool (unknown -> False)."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(_TRUE_STRINGS)


def validate_contigs(contigs: pd.DataFrame) -> pd.DataFrame:
    """Validate a contig table and coerce boolean columns.

    Parameters
    ----------
    contigs
        Contig table with the 10x columns.

    Returns
    -------
    pandas.DataFrame
        Copy with boolean ``productive``, ``full_length``, ``high_confidence``
        (and ``is_cell`` if present).

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in contigs.columns]
    if missing:
        msg = f"contig table is missing required columns: {missing}"
        raise ValueError(msg)
    out = contigs.copy()
    for col in BOOL_COLUMNS:
        if col in out.columns:
            out[col] = _to_bool(out[col])
    return out


def load_contigs(path: str | Path) -> pd.DataFrame:
    """Read and validate ``filtered_contig_annotations.csv``.

    Parameters
    ----------
    path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Validated contig table.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    return validate_contigs(pd.read_csv(path))


def filter_contigs(
    contigs: pd.DataFrame,
    productive_only: bool = True,
    full_length_only: bool = True,
    high_confidence_only: bool = True,
    chains: tuple[str, ...] | None = None,
    chain_type: str = DEFAULT_CHAIN_TYPE,
) -> pd.DataFrame:
    """Keep only good contigs.

    Parameters
    ----------
    contigs
        Contig table.
    productive_only, full_length_only, high_confidence_only
        Drop contigs failing the respective flag.
    chains
        Chains to keep. Defaults to the chains of ``chain_type``.
    chain_type
        ``"TCR"`` or ``"BCR"``; used when ``chains`` is ``None``.

    Returns
    -------
    pandas.DataFrame
        Filtered copy.

    Raises
    ------
    ValueError
        If ``chain_type`` is unknown.
    """
    chains = chains if chains is not None else chain_spec(chain_type).chains
    df = validate_contigs(contigs)
    mask = df["chain"].isin(chains)
    if productive_only:
        mask &= df["productive"]
    if full_length_only:
        mask &= df["full_length"]
    if high_confidence_only:
        mask &= df["high_confidence"]
    return df.loc[mask].copy()


def _pairing_label(n_primary: int, n_secondary: int, spec: ChainSpec) -> str:
    """Name the pairing category of one cell (``1a1b``, ``orphan_beta``, ...)."""
    if n_primary > MAX_CHAINS_PAIRED or n_secondary > MAX_CHAINS_PAIRED:
        return "multichain"
    if n_secondary == 0:
        return f"orphan_{spec.primary_name}"
    if n_primary == 0:
        return f"orphan_{spec.secondary_name}"
    return f"{n_primary}{spec.primary_letter}{n_secondary}{spec.secondary_letter}"


def _count_chains(counts: pd.DataFrame, chains: tuple[str, ...]) -> pd.Series:
    """Sum the per-barcode counts of the given chains (0 when none are present)."""
    present = [c for c in chains if c in counts.columns]
    if not present:
        return pd.Series(0, index=counts.index, dtype=int)
    return counts[present].sum(axis=1).astype(int)


def chain_pairing(contigs: pd.DataFrame, chain_type: str = DEFAULT_CHAIN_TYPE) -> pd.DataFrame:
    """Count the two chain groups per barcode and name the pairing.

    Parameters
    ----------
    contigs
        Contig table (usually after :func:`filter_contigs`).
    chain_type
        ``"TCR"`` (alpha / beta) or ``"BCR"`` (light / heavy).

    Returns
    -------
    pandas.DataFrame
        Index ``barcode``; columns ``n_<primary>``, ``n_<secondary>`` (for a
        TCR: ``n_tra`` and ``n_trb``; for a BCR: ``n_light`` and ``n_heavy``)
        and ``pairing``.

    Raises
    ------
    ValueError
        If ``chain_type`` is unknown.
    """
    spec = chain_spec(chain_type)
    primary, secondary = _pairing_columns(spec)
    df = validate_contigs(contigs)
    counts = pd.crosstab(df["barcode"], df["chain"])
    out = pd.DataFrame(index=counts.index)
    out[primary] = _count_chains(counts, spec.primary_chains)
    out[secondary] = _count_chains(counts, spec.secondary_chains)
    out["pairing"] = [
        _pairing_label(a, b, spec) for a, b in zip(out[primary], out[secondary], strict=True)
    ]
    out.index.name = "barcode"
    return out


def _pairing_columns(spec: ChainSpec) -> tuple[str, str]:
    """Column names for the two chain-group counts of ``spec``."""
    if len(spec.primary_chains) == 1 and len(spec.secondary_chains) == 1:
        return f"n_{spec.primary_chains[0].lower()}", f"n_{spec.secondary_chains[0].lower()}"
    return f"n_{spec.primary_name}", f"n_{spec.secondary_name}"


def clonotype_sizes(contigs: pd.DataFrame) -> pd.DataFrame:
    """Count cells per clonotype.

    Parameters
    ----------
    contigs
        Contig table.

    Returns
    -------
    pandas.DataFrame
        Columns ``clonotype_id``, ``n_cells``, ``frequency``, sorted by ``n_cells`` desc.
    """
    df = validate_contigs(contigs)
    cells = df[["barcode", "raw_clonotype_id"]].dropna().drop_duplicates()
    sizes = cells.groupby("raw_clonotype_id").size().sort_values(ascending=False, kind="stable")
    out = pd.DataFrame({"clonotype_id": sizes.index, "n_cells": sizes.to_numpy()})
    total = out["n_cells"].sum()
    out["frequency"] = out["n_cells"] / total if total else 0.0
    return out


@dataclass(frozen=True)
class GexOverlap:
    """Overlap between VDJ and gene-expression barcodes."""

    n_vdj_cells: int
    n_gex_cells: int
    n_shared: int
    pct_vdj_in_gex: float
    pct_gex_with_tcr: float


def gex_overlap(contigs: pd.DataFrame, gex_barcodes: Iterable[str]) -> GexOverlap:
    """Compare VDJ barcodes with gene-expression barcodes.

    Parameters
    ----------
    contigs
        Contig table.
    gex_barcodes
        Cell barcodes of the GEX object.

    Returns
    -------
    GexOverlap
        Counts and percentages of shared barcodes.
    """
    vdj = set(validate_contigs(contigs)["barcode"])
    gex = set(gex_barcodes)
    shared = len(vdj & gex)
    return GexOverlap(
        n_vdj_cells=len(vdj),
        n_gex_cells=len(gex),
        n_shared=shared,
        pct_vdj_in_gex=100.0 * shared / len(vdj) if vdj else 0.0,
        pct_gex_with_tcr=100.0 * shared / len(gex) if gex else 0.0,
    )


def tcr_qc_summary(
    contigs: pd.DataFrame,
    gex_barcodes: Iterable[str] | None = None,
    chain_type: str = DEFAULT_CHAIN_TYPE,
) -> pd.Series:
    """Summarise TCR / BCR contig QC in one series.

    Parameters
    ----------
    contigs
        Raw contig table.
    gex_barcodes
        Optional GEX barcodes to add overlap fields.
    chain_type
        ``"TCR"`` or ``"BCR"``.

    Returns
    -------
    pandas.Series
        ``n_contigs``, ``pct_productive``, ``pct_full_length``, ``n_cells``,
        ``pct_1a1b`` (``pct_1l1h`` for a BCR), ``n_clonotypes``,
        ``top_clonotype_pct`` and, if given, the :class:`GexOverlap` fields.

    Raises
    ------
    ValueError
        If ``chain_type`` is unknown.
    """
    spec = chain_spec(chain_type)
    df = validate_contigs(contigs)
    good = filter_contigs(df, chain_type=chain_type)
    pairing = chain_pairing(good, chain_type=chain_type)
    sizes = clonotype_sizes(good)
    n = len(df)
    paired = spec.paired_label
    summary: dict[str, float] = {
        "n_contigs": n,
        "pct_productive": 100.0 * df["productive"].mean() if n else 0.0,
        "pct_full_length": 100.0 * df["full_length"].mean() if n else 0.0,
        "n_cells": df["barcode"].nunique(),
        f"pct_{paired}": 100.0 * (pairing["pairing"] == paired).mean() if len(pairing) else 0.0,
        "n_clonotypes": len(sizes),
        "top_clonotype_pct": 100.0 * sizes["frequency"].iloc[0] if len(sizes) else 0.0,
    }
    if gex_barcodes is not None:
        summary.update(asdict(gex_overlap(df, gex_barcodes)))
    return pd.Series(summary)
