"""Barcode-rank knee and empty-droplet calling."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import anndata as ad
import numpy as np
import pandas as pd
from kneed import KneeLocator

logger = logging.getLogger(__name__)

DEFAULT_MIN_COUNTS = 10
INFLECTION_GRID_POINTS = 200  # even log-rank grid used to resample the curve
PREFILTERED_MIN_COUNTS = 200


def _total_counts(adata: ad.AnnData) -> np.ndarray:
    """Sum counts per barcode (sparse-safe)."""
    return np.asarray(adata.X.sum(axis=1)).ravel().astype(float)


def barcode_rank(adata: ad.AnnData) -> pd.DataFrame:
    """Rank barcodes by total counts.

    Parameters
    ----------
    adata
        Raw (unfiltered) count object.

    Returns
    -------
    pandas.DataFrame
        Columns ``barcode``, ``total_counts``, ``rank`` (1 = largest), sorted by rank.
    """
    totals = _total_counts(adata)
    df = pd.DataFrame({"barcode": adata.obs_names.to_numpy(), "total_counts": totals})
    df = df.sort_values("total_counts", ascending=False, kind="stable").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


@dataclass(frozen=True)
class KneeResult:
    """Position of the knee on the barcode-rank curve."""

    knee_rank: int
    knee_counts: float
    n_cells_called: int


def find_knee(
    ranks: pd.DataFrame, min_counts: int = DEFAULT_MIN_COUNTS, sensitivity: float = 1.0
) -> KneeResult:
    """Find the knee of the log-log barcode-rank curve with ``kneed``.

    On log-log axes the curve is S-shaped: a cell plateau, a cliff, then a tail
    of empty droplets. Run on the whole curve, ``kneed`` fails either way:
    ``curve="convex"`` returns rank 1 and ``curve="concave"`` returns the end of
    the empty-droplet tail (calls most empties as cells); concave knees on the
    plateau alone land inside the cells. So the method is two-step:
    ``KneeLocator(log10(rank), log10(total_counts), curve="concave",
    direction="decreasing")`` marks where the noisy empty tail starts; above
    that point the curve is resampled on an even log-rank grid and the
    threshold is the log-midpoint of the steepest drop (the DropletUtils
    "inflection" idea). Every barcode with at least that many UMIs is a cell.

    Parameters
    ----------
    ranks
        Output of :func:`barcode_rank`.
    min_counts
        Barcodes below this total are ignored (noise floor).
    sensitivity
        ``S`` parameter of ``KneeLocator``.

    Returns
    -------
    KneeResult
        Knee rank, total counts at the knee and number of barcodes at or above it.

    Raises
    ------
    KeyError
        If ``total_counts`` or ``rank`` columns are missing.
    ValueError
        If too few barcodes remain or no knee is found.
    """
    missing = [c for c in ("total_counts", "rank") if c not in ranks]
    if missing:
        msg = f"ranks is missing columns {missing}; use barcode_rank()"
        raise KeyError(msg)
    kept = ranks[ranks["total_counts"] >= min_counts].sort_values("rank")
    if len(kept) < 3:
        msg = f"only {len(kept)} barcodes with >= {min_counts} counts; cannot find a knee"
        raise ValueError(msg)
    x = np.log10(kept["rank"].to_numpy(dtype=float))
    y = np.log10(kept["total_counts"].to_numpy(dtype=float))
    locator = KneeLocator(x, y, curve="concave", direction="decreasing", S=sensitivity)
    if locator.knee is None:
        msg = "kneed found no knee on the barcode-rank curve"
        raise ValueError(msg)
    tail_start = int(np.argmin(np.abs(x - locator.knee)))
    if tail_start < 2:
        msg = "kneed knee is at the top of the curve; no cell plateau found"
        raise ValueError(msg)
    # Adjacent barcodes deep in the curve are ~1e-4 apart in log-rank, so the slope between
    # two neighbours is noise. Resample on an even log-rank grid first; the threshold is the
    # log-midpoint of the steepest grid interval (DropletUtils' "inflection").
    grid = np.linspace(x[0], x[tail_start], INFLECTION_GRID_POINTS)
    y_grid = np.interp(grid, x[: tail_start + 1], y[: tail_start + 1])
    steepest = int(np.argmin(np.diff(y_grid)))
    knee_counts = float(10 ** ((y_grid[steepest] + y_grid[steepest + 1]) / 2))
    n_called = int((ranks["total_counts"] >= knee_counts).sum())
    return KneeResult(n_called, knee_counts, n_called)


def call_empty_droplets(
    adata: ad.AnnData, knee: KneeResult | None = None, min_counts: int = DEFAULT_MIN_COUNTS
) -> ad.AnnData:
    """Call cells vs empty droplets with a barcode-rank knee.

    Parameters
    ----------
    adata
        Raw (unfiltered) count object.
    knee
        Precomputed knee; computed with :func:`find_knee` if ``None``.
    min_counts
        Passed to :func:`find_knee`.

    Returns
    -------
    anndata.AnnData
        Copy with ``obs["barcode_rank"]`` (int), ``obs["is_cell"]`` (bool) and
        ``uns["knee"]`` (dict).
    """
    ranks = barcode_rank(adata)
    if knee is None:
        knee = find_knee(ranks, min_counts=min_counts)
    out = adata.copy()
    rank_map = ranks.set_index("barcode")["rank"]
    out.obs["barcode_rank"] = rank_map.reindex(out.obs_names).to_numpy().astype(int)
    out.obs["is_cell"] = _total_counts(out) >= knee.knee_counts
    out.uns["knee"] = asdict(knee)
    logger.info("called %d cells out of %d barcodes", int(out.obs["is_cell"].sum()), out.n_obs)
    return out


def looks_prefiltered(
    adata: ad.AnnData, min_counts_threshold: int = PREFILTERED_MIN_COUNTS
) -> bool:
    """Tell whether empty droplets were already removed by the authors.

    Parameters
    ----------
    adata
        Count object.
    min_counts_threshold
        If every barcode has at least this many counts the matrix is filtered.

    Returns
    -------
    bool
        ``True`` if the knee plot is uninformative because empties are gone.
    """
    totals = _total_counts(adata)
    return bool(totals.size > 0 and totals.min() >= min_counts_threshold)
