"""Per-sample Scrublet wrapper (``scanpy.pp.scrublet``)."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import scanpy as sc

logger = logging.getLogger(__name__)

DOUBLET_RATE_PER_1000 = 0.008  # 10x Chromium: ~0.8 % per 1000 recovered cells
MIN_DOUBLET_RATE = 0.01
MAX_DOUBLET_RATE = 0.30


def expected_doublet_rate(n_cells: int, rate_per_1000: float = DOUBLET_RATE_PER_1000) -> float:
    """Return the expected doublet rate for a 10x channel.

    Parameters
    ----------
    n_cells
        Number of recovered cells in the channel.
    rate_per_1000
        Doublet rate added per 1000 cells.

    Returns
    -------
    float
        ``n_cells / 1000 * rate_per_1000`` clipped to [0.01, 0.30].

    Raises
    ------
    ValueError
        If ``n_cells`` is negative.
    """
    if n_cells < 0:
        msg = f"n_cells must be >= 0, got {n_cells}"
        raise ValueError(msg)
    rate = n_cells / 1000 * rate_per_1000
    return float(np.clip(rate, MIN_DOUBLET_RATE, MAX_DOUBLET_RATE))


def run_scrublet(
    adata: ad.AnnData,
    groupby: str | None = "sample",
    expected_rate: float | None = None,
    min_cells: int = 100,
    random_state: int = 0,
) -> ad.AnnData:
    """Score doublets per group with ``scanpy.pp.scrublet``.

    Parameters
    ----------
    adata
        Raw count object (Scrublet needs raw counts).
    groupby
        ``obs`` column defining 10x channels; ``None`` = one group.
    expected_rate
        Fixed expected doublet rate; default is :func:`expected_doublet_rate`
        of the group size.
    min_cells
        Groups smaller than this are skipped (score NaN, not predicted).
    random_state
        Seed passed to Scrublet.

    Returns
    -------
    anndata.AnnData
        Copy with ``obs["doublet_score"]`` (float) and ``obs["predicted_doublet"]`` (bool).

    Raises
    ------
    KeyError
        If ``groupby`` is not an ``obs`` column.
    """
    if groupby is not None and groupby not in adata.obs:
        msg = f"groupby column {groupby!r} not in obs"
        raise KeyError(msg)
    out = adata.copy()
    scores = np.full(out.n_obs, np.nan)
    predicted = np.zeros(out.n_obs, dtype=bool)
    if groupby is None:
        groups = {"all": np.arange(out.n_obs)}
    else:
        labels = out.obs[groupby].astype(str).to_numpy()
        groups = {g: np.flatnonzero(labels == g) for g in np.unique(labels)}
    for name, idx in groups.items():
        if len(idx) < min_cells:
            logger.warning(
                "group %s has %d cells (< %d); skipping Scrublet", name, len(idx), min_cells
            )
            continue
        sub = ad.AnnData(X=out.X[idx].copy(), obs=out.obs.iloc[idx][[]].copy())
        rate = expected_rate if expected_rate is not None else expected_doublet_rate(len(idx))
        sc.pp.scrublet(sub, expected_doublet_rate=rate, random_state=random_state)
        scores[idx] = sub.obs["doublet_score"].to_numpy(dtype=float)
        predicted[idx] = sub.obs["predicted_doublet"].to_numpy(dtype=bool)
        logger.info("group %s: %d predicted doublets", name, int(predicted[idx].sum()))
    out.obs["doublet_score"] = scores
    out.obs["predicted_doublet"] = predicted
    return out
