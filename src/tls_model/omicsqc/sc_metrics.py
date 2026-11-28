"""Per-cell QC metrics and MAD-based low-quality cell flags."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import median_abs_deviation

logger = logging.getLogger(__name__)

QC_VARS = ("mt", "ribo", "hb")
TOP_N_GENES = 20
LOG_MAX_VALUE = 30.0
REQUIRED_QC_OBS = (
    "total_counts",
    "n_genes_by_counts",
    "log1p_total_counts",
    "log1p_n_genes_by_counts",
    "pct_counts_in_top_20_genes",
    "pct_counts_mt",
)


OPTIONAL_SUMMARY_MEDIANS = {"pct_counts_ribo": "median_pct_ribo", "pct_counts_hb": "median_pct_hb"}
CONTAMINATION_OBS = "decontX_contamination"  # written by omicsqc.ambient.run_decontx


@dataclass(frozen=True)
class QcThresholds:
    """Thresholds for flagging low-quality cells."""

    max_pct_mt: float
    n_mads: float
    min_genes: int
    min_counts: int


MODALITY_DEFAULTS: dict[str, QcThresholds] = {
    "cell": QcThresholds(20.0, 5.0, 200, 500),
    # snRNA-seq: nuclei should have almost no mitochondrial reads.
    "nucleus": QcThresholds(5.0, 5.0, 200, 500),
}


def annotate_gene_groups(
    adata: ad.AnnData,
    mito_prefixes: tuple[str, ...] = ("MT-", "mt-"),
    ribo_prefixes: tuple[str, ...] = ("RPS", "RPL", "Rps", "Rpl"),
    hb_pattern: str = r"^(HB[ABDEGMQZ]\d?|Hb[abdegmqz])",
) -> ad.AnnData:
    """Mark mitochondrial, ribosomal and haemoglobin genes.

    Parameters
    ----------
    adata
        Input object; gene symbols are taken from ``var_names``.
    mito_prefixes, ribo_prefixes
        Symbol prefixes for mitochondrial and ribosomal genes.
    hb_pattern
        Regular expression for haemoglobin genes.

    Returns
    -------
    anndata.AnnData
        Copy with boolean ``var`` columns ``mt``, ``ribo`` and ``hb``.
    """
    out = adata.copy()
    names = out.var_names.to_series().astype(str)
    out.var["mt"] = names.str.startswith(mito_prefixes).to_numpy()
    out.var["ribo"] = names.str.startswith(ribo_prefixes).to_numpy()
    hb_regex = re.compile(hb_pattern)
    out.var["hb"] = np.array([bool(hb_regex.search(n)) for n in names])
    return out


def compute_qc_metrics(adata: ad.AnnData) -> ad.AnnData:
    """Compute per-cell QC metrics with scanpy.

    Parameters
    ----------
    adata
        Raw count object.

    Returns
    -------
    anndata.AnnData
        Copy whose ``obs`` holds total counts, genes detected, percentage of
        mito / ribo / Hb counts, their ``log1p_`` versions and
        ``pct_counts_in_top_20_genes``.
    """
    has_groups = all(col in adata.var for col in QC_VARS)
    out = adata.copy() if has_groups else annotate_gene_groups(adata)
    sc.pp.calculate_qc_metrics(
        out, qc_vars=list(QC_VARS), percent_top=[TOP_N_GENES], log1p=True, inplace=True
    )
    return out


def is_mad_outlier(
    values: pd.Series,
    n_mads: float,
    side: Literal["both", "lower", "upper"] = "both",
) -> pd.Series:
    """Flag values more than ``n_mads`` raw MADs away from the median.

    Parameters
    ----------
    values
        Numeric values.
    n_mads
        Number of median absolute deviations (raw MAD, ``scale=1``).
    side
        Which tail(s) to flag.

    Returns
    -------
    pandas.Series
        Boolean series with the same index.

    Raises
    ------
    ValueError
        If ``side`` is not one of ``both``, ``lower``, ``upper``.
    """
    if side not in ("both", "lower", "upper"):
        msg = f"side must be 'both', 'lower' or 'upper', got {side!r}"
        raise ValueError(msg)
    arr = values.to_numpy(dtype=float)
    median = np.median(arr)
    mad = median_abs_deviation(arr, scale=1.0)
    lower = arr < median - n_mads * mad
    upper = arr > median + n_mads * mad
    flags = {"both": lower | upper, "lower": lower, "upper": upper}[side]
    return pd.Series(flags, index=values.index)


def _flag_group(obs: pd.DataFrame, t: QcThresholds) -> pd.DataFrame:
    """Compute outlier columns for one group of cells."""
    out_mt = is_mad_outlier(obs["pct_counts_mt"], t.n_mads, "upper") | (
        obs["pct_counts_mt"] > t.max_pct_mt
    )
    return pd.DataFrame(
        {
            "outlier_counts": is_mad_outlier(obs["log1p_total_counts"], t.n_mads),
            "outlier_genes": is_mad_outlier(obs["log1p_n_genes_by_counts"], t.n_mads),
            "outlier_top20": is_mad_outlier(obs["pct_counts_in_top_20_genes"], t.n_mads, "upper"),
            "outlier_mt": out_mt,
            "below_min": (obs["total_counts"] < t.min_counts)
            | (obs["n_genes_by_counts"] < t.min_genes),
        },
        index=obs.index,
    )


def flag_low_quality(
    adata: ad.AnnData,
    modality: Literal["cell", "nucleus"] = "cell",
    groupby: str | None = "sample",
    thresholds: QcThresholds | None = None,
) -> ad.AnnData:
    """Flag low-quality cells with per-group MAD outliers and hard limits.

    Parameters
    ----------
    adata
        Object with QC metrics from :func:`compute_qc_metrics`.
    modality
        ``cell`` (scRNA-seq) or ``nucleus`` (snRNA-seq) default thresholds.
    groupby
        ``obs`` column to compute MADs within (e.g. sample); ``None`` = whole object.
    thresholds
        Overrides the modality defaults.

    Returns
    -------
    anndata.AnnData
        Copy with boolean ``obs`` columns ``outlier_counts``, ``outlier_genes``,
        ``outlier_top20``, ``outlier_mt``, ``below_min`` and ``low_quality``;
        ``uns["qc_thresholds"]`` holds the thresholds used.

    Raises
    ------
    ValueError
        If QC metrics are missing or ``modality`` is unknown.
    KeyError
        If ``groupby`` is not an ``obs`` column.
    """
    missing = [c for c in REQUIRED_QC_OBS if c not in adata.obs]
    if missing:
        msg = f"QC metrics missing from obs: {missing}; run compute_qc_metrics first"
        raise ValueError(msg)
    if thresholds is None:
        if modality not in MODALITY_DEFAULTS:
            msg = f"unknown modality {modality!r}; use one of {list(MODALITY_DEFAULTS)}"
            raise ValueError(msg)
        thresholds = MODALITY_DEFAULTS[modality]
    if groupby is not None and groupby not in adata.obs:
        msg = f"groupby column {groupby!r} not in obs"
        raise KeyError(msg)

    out = adata.copy()
    if groupby is None:
        flags = _flag_group(out.obs, thresholds)
    else:
        parts = [
            _flag_group(group, thresholds) for _, group in out.obs.groupby(groupby, observed=True)
        ]
        flags = pd.concat(parts).reindex(out.obs_names)
    for col in flags.columns:
        out.obs[col] = flags[col].astype(bool)
    out.obs["low_quality"] = flags.any(axis=1).astype(bool)
    out.uns["qc_thresholds"] = asdict(thresholds)
    logger.info(
        "flagged %d / %d cells as low quality", int(out.obs["low_quality"].sum()), out.n_obs
    )
    return out


def qc_summary(adata: ad.AnnData, groupby: str = "sample") -> pd.DataFrame:
    """Summarise QC per group.

    Parameters
    ----------
    adata
        Object with QC metrics and ``low_quality`` flags.
    groupby
        ``obs`` column to group by.

    Returns
    -------
    pandas.DataFrame
        One row per group with cell counts, medians and low-quality counts,
        plus ribosomal / haemoglobin medians, the median DecontX contamination
        and doublet and empty-droplet counts when those columns exist.

    Raises
    ------
    KeyError
        If required ``obs`` columns are missing.
    """
    needed = [groupby, "total_counts", "n_genes_by_counts", "pct_counts_mt", "low_quality"]
    missing = [c for c in needed if c not in adata.obs]
    if missing:
        msg = f"obs is missing columns {missing}"
        raise KeyError(msg)
    grouped = adata.obs.groupby(groupby, observed=True)
    summary = pd.DataFrame(
        {
            "n_cells": grouped.size(),
            "median_counts": grouped["total_counts"].median(),
            "median_genes": grouped["n_genes_by_counts"].median(),
            "median_pct_mt": grouped["pct_counts_mt"].median(),
            "n_low_quality": grouped["low_quality"].sum().astype(int),
        }
    )
    summary["pct_low_quality"] = 100.0 * summary["n_low_quality"] / summary["n_cells"]
    for column, name in OPTIONAL_SUMMARY_MEDIANS.items():
        if column in adata.obs:
            summary[name] = grouped[column].median()
    if CONTAMINATION_OBS in adata.obs:
        summary["median_pct_contamination"] = 100.0 * grouped[CONTAMINATION_OBS].median()
    if "predicted_doublet" in adata.obs:
        summary["n_predicted_doublets"] = grouped["predicted_doublet"].sum().astype(int)
        summary["pct_predicted_doublets"] = (
            100.0 * summary["n_predicted_doublets"] / summary["n_cells"]
        )
    if "is_cell" in adata.obs:
        summary["n_empty"] = grouped["is_cell"].apply(lambda s: int((~s.astype(bool)).sum()))
    return summary


@dataclass(frozen=True)
class RawCountsCheck:
    """Verdict on whether a matrix holds raw counts."""

    is_integer: bool
    has_negative: bool
    max_value: float
    looks_log_transformed: bool
    message: str


def check_raw_counts(adata: ad.AnnData, layer: str | None = None) -> RawCountsCheck:
    """Check whether ``X`` (or a layer) looks like raw UMI counts.

    Parameters
    ----------
    adata
        Input object.
    layer
        Layer to check; ``None`` checks ``X``.

    Returns
    -------
    RawCountsCheck
        Flags plus a one-sentence verdict.

    Raises
    ------
    KeyError
        If ``layer`` is not present.
    """
    if layer is not None and layer not in adata.layers:
        msg = f"layer {layer!r} not in adata.layers"
        raise KeyError(msg)
    mat = adata.X if layer is None else adata.layers[layer]
    data = mat.data if sparse.issparse(mat) else np.asarray(mat).ravel()
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        data = np.zeros(1)
    is_integer = bool(np.all(np.mod(data, 1) == 0))
    has_negative = bool(np.any(data < 0))
    max_value = float(data.max())
    looks_log = (not is_integer) and max_value < LOG_MAX_VALUE
    if is_integer and not has_negative:
        message = "Values are non-negative integers, so this looks like raw counts."
    elif looks_log:
        message = "Values are non-integer and small, so this looks log-transformed, not raw."
    elif has_negative:
        message = "Matrix has negative values, so it is scaled or corrected, not raw counts."
    else:
        message = "Values are non-integer, so this is normalised data, not raw counts."
    return RawCountsCheck(is_integer, has_negative, max_value, looks_log, message)
