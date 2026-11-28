"""QC for bulk expression matrices (genes x samples)."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

LOG_SCALE_MAX_MEAN = 20.0
"""Original rule: if the largest per-sample mean is <= 20 the data are probably log-scaled."""
MAD_NORMAL_SCALE = 1.4826
TOP_N_GENES = 50
MIN_LOW_CORR_FRACTION = 0.5


def _validate(expr: pd.DataFrame) -> None:
    """Raise ``ValueError`` for an empty or non-numeric matrix."""
    if not isinstance(expr, pd.DataFrame) or expr.empty:
        msg = "expr must be a non-empty genes x samples DataFrame"
        raise ValueError(msg)
    if not all(pd.api.types.is_numeric_dtype(t) for t in expr.dtypes):
        msg = "expr must contain only numeric columns"
        raise ValueError(msg)


@dataclass(frozen=True)
class LogScalingCheck:
    """Result of :func:`check_log_scaling`."""

    is_log_scaled: bool
    max_value: float
    unscaled_samples: tuple[str, ...]


def check_log_scaling(expr: pd.DataFrame) -> LogScalingCheck:
    """Guess whether an expression matrix is log-scaled.

    The data are called log-scaled when the largest per-sample mean is at most
    ``LOG_SCALE_MAX_MEAN`` (20).

    Parameters
    ----------
    expr
        Genes x samples matrix.

    Returns
    -------
    LogScalingCheck
        ``unscaled_samples`` lists samples whose mean exceeds the threshold.
    """
    _validate(expr)
    means = expr.mean(axis=0)
    unscaled = tuple(str(s) for s in means.index[means > LOG_SCALE_MAX_MEAN])
    is_log = len(unscaled) == 0
    logger.info("Log scaling: %s (max sample mean %.2f)", is_log, means.max())
    return LogScalingCheck(is_log, float(expr.to_numpy().max()), unscaled)


def count_negative_values(expr: pd.DataFrame) -> pd.Series:
    """Count negative values per sample.

    Parameters
    ----------
    expr
        Genes x samples matrix.

    Returns
    -------
    pandas.Series
        Number of negative values per sample.
    """
    _validate(expr)
    counts = (expr < 0).sum(axis=0).rename("n_negative")
    if counts.sum() > 0:
        logger.warning("The dataset contains %d negative values", int(counts.sum()))
    return counts


def all_zero_gene_fraction(expr: pd.DataFrame, genes: Iterable[str] | None = None) -> float:
    """Percent of genes that are zero in every sample.

    Parameters
    ----------
    expr
        Genes x samples matrix.
    genes
        Optional subset of genes; only genes present in ``expr`` are counted.

    Returns
    -------
    float
        Percentage (0-100), rounded to 2 decimals.

    Raises
    ------
    ValueError
        If no requested gene is present.
    """
    _validate(expr)
    sub = expr if genes is None else expr.loc[expr.index.intersection(list(genes))]
    if sub.empty:
        msg = "none of the requested genes are in expr"
        raise ValueError(msg)
    n_zero = int((sub == 0).all(axis=1).sum())
    return round(100.0 * n_zero / len(sub), 2)


@dataclass(frozen=True)
class GeneOverlap:
    """Result of :func:`gene_overlap`."""

    n_expr_genes: int
    n_reference_genes: int
    n_shared: int
    pct_reference_covered: float
    missing: tuple[str, ...]


def gene_overlap(expr: pd.DataFrame, reference_genes: Iterable[str]) -> GeneOverlap:
    """Compare matrix genes with a user-supplied reference gene list.

    Parameters
    ----------
    expr
        Genes x samples matrix.
    reference_genes
        Expected genes (e.g. the genes a downstream model needs).

    Returns
    -------
    GeneOverlap
        Counts, coverage percent and sorted missing reference genes.

    Raises
    ------
    ValueError
        If the reference list is empty.
    """
    _validate(expr)
    reference = set(reference_genes)
    if not reference:
        msg = "reference_genes must not be empty"
        raise ValueError(msg)
    shared = reference & set(expr.index)
    pct = round(100.0 * len(shared) / len(reference), 2)
    logger.info("%d of %d reference genes present (%.2f%%)", len(shared), len(reference), pct)
    return GeneOverlap(
        len(expr.index), len(reference), len(shared), pct, tuple(sorted(reference - shared))
    )


def _log_if_needed(expr: pd.DataFrame) -> pd.DataFrame:
    """Return ``log2(x + 1)`` unless the matrix already looks log-scaled."""
    if check_log_scaling(expr).is_log_scaled:
        return expr
    return np.log2(expr.clip(lower=0) + 1)


def pca_outliers(
    expr: pd.DataFrame, n_mads: float = 6.0, n_components: int = 2, max_iter: int = 10
) -> pd.Series:
    """Flag outlier samples by iterative PCA + MAD.

    On each round, samples further than ``n_mads`` scaled MADs from the median
    on any PC are flagged and removed, and PCA is refitted.

    Parameters
    ----------
    expr
        Genes x samples matrix (log2(x+1) is applied if not log-scaled).
    n_mads
        Threshold in MADs.
    n_components
        Number of PCs.
    max_iter
        Maximum number of rounds.

    Returns
    -------
    pandas.Series
        Boolean per sample, ``True`` for outliers.
    """
    _validate(expr)
    data = _log_if_needed(expr).T
    flagged = pd.Series(False, index=expr.columns, name="pca_outlier")
    keep = data.index
    for _ in range(max_iter):
        if len(keep) <= n_components:
            break
        coords = PCA(n_components=n_components).fit_transform(data.loc[keep].to_numpy())
        mads = median_abs_deviation(coords, axis=0) * MAD_NORMAL_SCALE
        mads[mads == 0] = np.inf
        dist = np.abs((coords - np.median(coords, axis=0)) / mads)
        is_out = (dist > n_mads).any(axis=1)
        if not is_out.any():
            break
        logger.info("PCA outliers: %s", list(keep[is_out]))
        flagged.loc[keep[is_out]] = True
        keep = keep[~is_out]
    return flagged


def low_correlation_samples(
    expr: pd.DataFrame,
    method: Literal["spearman", "pearson"] = "spearman",
    corr_threshold: float = 0.6,
    num_corrs: int = 2,
) -> pd.Series:
    """Flag samples with low correlation to many other samples.

    A sample is flagged when its correlation is below ``corr_threshold`` with at
    least ``num_corrs`` other samples and with at least half of them.

    Parameters
    ----------
    expr
        Genes x samples matrix.
    method
        Correlation method.
    corr_threshold
        Correlations below this value count as low.
    num_corrs
        Minimum number of low correlations to flag a sample.

    Returns
    -------
    pandas.Series
        Boolean per sample.
    """
    _validate(expr)
    if method not in ("spearman", "pearson"):
        msg = f"method must be 'spearman' or 'pearson', got {method!r}"
        raise ValueError(msg)
    corr = expr.corr(method=method)
    n_low = (corr < corr_threshold).sum(axis=0)
    # A good sample also correlates poorly with the bad ones, so with several bad samples
    # the plain ``>= num_corrs`` rule flags everyone; require half of the others too.
    min_low = max(num_corrs, int(np.ceil(MIN_LOW_CORR_FRACTION * (expr.shape[1] - 1))))
    flags = (n_low >= min_low).rename("low_correlation")
    if flags.any():
        logger.info("Low-correlated samples: %s", list(flags.index[flags]))
    return flags


def library_stats(counts: pd.DataFrame) -> pd.DataFrame:
    """Per-sample library statistics.

    Parameters
    ----------
    counts
        Genes x samples raw counts.

    Returns
    -------
    pandas.DataFrame
        Columns ``total_counts``, ``n_detected_genes``, ``pct_top50_genes``.
    """
    _validate(counts)
    total = counts.sum(axis=0)
    top = counts.apply(lambda col: col.nlargest(TOP_N_GENES).sum(), axis=0)
    safe_total = total.replace(0, np.nan)
    return pd.DataFrame(
        {
            "total_counts": total,
            "n_detected_genes": (counts > 0).sum(axis=0),
            "pct_top50_genes": (100.0 * top / safe_total).fillna(0.0),
        }
    )


def bulk_qc_report(expr: pd.DataFrame) -> pd.DataFrame:
    """Combine all per-sample bulk checks.

    Parameters
    ----------
    expr
        Genes x samples matrix (raw or log-scaled).

    Returns
    -------
    pandas.DataFrame
        Columns ``n_negative``, ``pca_outlier``, ``low_correlation``, ``is_flagged``.
    """
    report = pd.concat(
        [count_negative_values(expr), pca_outliers(expr), low_correlation_samples(expr)], axis=1
    )
    report["is_flagged"] = (
        (report["n_negative"] > 0) | report["pca_outlier"] | report["low_correlation"]
    )
    return report
