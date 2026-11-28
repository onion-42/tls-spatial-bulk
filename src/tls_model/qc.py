"""Spot QC and the low-depth section flag. Label-free, one rule for train, test and holdout sections.

A spot fails QC when fewer than `qc.min_genes` genes have a non-zero count. A section whose median UMI count per
spot is below `qc.low_depth_median_umi` is kept but flagged `low_depth`; metrics are reported with and without the
flagged sections. `qc.filter_spots` decides whether failed spots are removed before units are built; the `qc_pass`
column is written either way, so an unfiltered run can still be scored on the QC-passed rows.
Without a `qc` section in the config nothing is filtered and nothing is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass(frozen=True)
class Settings:
    min_genes: int = 0
    low_depth_median_umi: float = 0
    filter_spots: bool = False


def settings(cfg: dict) -> Settings:
    section = cfg.get("qc") or {}
    return Settings(
        min_genes=int(section.get("min_genes", 0)),
        low_depth_median_umi=section.get("low_depth_median_umi", 0),
        filter_spots=bool(section.get("filter_spots", False)),
    )


def spot_qc(counts, min_genes: int) -> pd.DataFrame:
    """Per-spot n_umi, n_genes (genes with a non-zero count) and qc_pass = n_genes >= min_genes."""
    counts = sp.csr_matrix(counts)
    n_genes = np.asarray((counts > 0).sum(axis=1)).ravel().astype(int)
    return pd.DataFrame(
        {
            "n_umi": np.asarray(counts.sum(axis=1)).ravel().astype(float),
            "n_genes": n_genes,
            "qc_pass": n_genes >= min_genes,
        }
    )


def is_low_depth(n_umi: np.ndarray, threshold: float) -> bool:
    """True when the median UMI count per spot of a section is below `threshold`."""
    return bool(len(n_umi) and np.median(n_umi) < threshold)


def keep_mask(excluded: np.ndarray, qc_pass: np.ndarray, filter_spots: bool) -> np.ndarray:
    """Spots that enter the units: never the excluded ones, and only QC-passed ones when filtering."""
    keep = ~np.asarray(excluded, dtype=bool)
    return keep & np.asarray(qc_pass, dtype=bool) if filter_spots else keep


def mt_share(counts, var_names) -> np.ndarray:
    """Share of each spot's counts in mitochondrial genes (symbol starts with MT-); NaN when the panel has none."""
    counts = sp.csr_matrix(counts)
    is_mt = np.array([str(name).upper().startswith("MT-") for name in var_names])
    if not is_mt.any():
        return np.full(counts.shape[0], np.nan)
    total = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    mito = np.asarray(counts[:, is_mt].sum(axis=1)).ravel().astype(float)
    return np.divide(mito, total, out=np.zeros_like(total), where=total > 0)


def section_summary(obs: pd.DataFrame, low_depth_median_umi: float) -> dict:
    """What spot QC removes in one section (columns n_umi, qc_pass, tls, tls_mature) and the low-depth flag."""
    dropped = ~obs["qc_pass"].to_numpy(dtype=bool)
    mature = obs["tls_mature"].to_numpy(dtype=float)
    return {
        "spots_dropped": int(dropped.sum()),
        "share_dropped": float(dropped.mean()) if len(obs) else 0.0,
        "tls_spots_dropped": int((dropped & (obs["tls"].to_numpy(dtype=float) == 1)).sum()),
        "mature_spots_dropped": int((dropped & (mature == 1)).sum()),
        "immature_spots_dropped": int((dropped & (mature == 0)).sum()),
        "low_depth": is_low_depth(obs["n_umi"].to_numpy(dtype=float), low_depth_median_umi),
    }
