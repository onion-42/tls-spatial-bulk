"""Dataset-agnostic spot QC over a directory of section `.h5ad` files, behind the spatial QC notebook template.

Input contract: one `.h5ad` per section, `X` = raw counts (spots x genes, in-tissue spots only), `var_names` =
gene symbols. Optional: a label column in `obs`, `obsm["spatial"]` (x, y) and a boolean `obs["excluded"]`.
The thresholds themselves live in `tls_model.qc` (`spot_qc`, `is_low_depth`) and are not re-implemented here.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from tls_model.qc import is_low_depth, spot_qc

MT_PREFIX = "MT-"
NO_LABEL = "(no label)"


def load_sections(h5ad_dir: Path | str, pattern: str = "*.h5ad") -> dict[str, ad.AnnData]:
    """Section file stem -> AnnData for every file matching `pattern`, sorted by stem."""
    directory = Path(h5ad_dir)
    paths = sorted(directory.glob(pattern), key=lambda p: p.stem)
    if not paths:
        raise ValueError(f"no .h5ad file matching {pattern!r} in {directory}")
    return {path.stem: ad.read_h5ad(path) for path in paths}


def _mt_share(section: ad.AnnData, n_umi: np.ndarray) -> np.ndarray:
    """Share of counts in MT- genes per spot; NaN everywhere when the panel carries no such gene."""
    is_mt = np.array([str(name).upper().startswith(MT_PREFIX) for name in section.var_names], dtype=bool)
    if not is_mt.any():
        return np.full(section.n_obs, np.nan)
    counts = sp.csr_matrix(section.X)
    mt_umi = np.asarray(counts[:, is_mt].sum(axis=1)).ravel().astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_umi > 0, mt_umi / n_umi, np.nan)


def spot_table(section: ad.AnnData, min_genes: int) -> pd.DataFrame:
    """Per spot `n_umi`, `n_genes`, `mt_share` and `qc_pass` (index = obs_names of the section)."""
    table = spot_qc(section.X, min_genes)
    table.index = section.obs_names
    table["mt_share"] = _mt_share(section, table["n_umi"].to_numpy())
    return table[["n_umi", "n_genes", "mt_share", "qc_pass"]]


def section_metrics(name: str, section: ad.AnnData, min_genes: int, low_depth_median_umi: float) -> dict:
    """One row of the per-section QC table. Medians and `share_dropped` are NaN for a section without spots."""
    spots = spot_table(section, min_genes)
    n_umi = spots["n_umi"].to_numpy()
    dropped = int((~spots["qc_pass"]).sum())
    return {
        "section": name,
        "spots": int(len(spots)),
        "median_umi": float(np.median(n_umi)) if len(spots) else float("nan"),
        "median_genes": float(np.median(spots["n_genes"].to_numpy())) if len(spots) else float("nan"),
        "median_mt_share": float(np.nanmedian(spots["mt_share"])) if spots["mt_share"].notna().any() else float("nan"),
        "spots_dropped": dropped,
        "share_dropped": dropped / len(spots) if len(spots) else float("nan"),
        "low_depth": is_low_depth(n_umi, low_depth_median_umi),
    }


def _label_series(section: ad.AnnData, label_column: str) -> pd.Series:
    if label_column not in section.obs.columns:
        raise KeyError(f"label column {label_column!r} is missing; obs has {list(section.obs.columns)}")
    labels = section.obs[label_column].astype(object)
    labels = labels.where(labels.notna(), "").astype(str).str.strip()
    return labels.replace("", NO_LABEL)


def label_counts(section: ad.AnnData, spots: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """Spots per label before and after QC. Excluded spots are left out; unlabelled spots form the `(no label)` row."""
    labels = _label_series(section, label_column)
    keep = ~section.obs["excluded"].to_numpy(dtype=bool) if "excluded" in section.obs.columns else np.ones(
        section.n_obs, dtype=bool
    )
    before = labels[keep]
    after = labels[keep & spots["qc_pass"].to_numpy(dtype=bool)]
    table = pd.DataFrame(
        {"before": before.value_counts(), "after": after.value_counts()}
    ).fillna(0).astype(int)
    return table.sort_index().rename_axis("label").reset_index()


def pseudobulk(sections: dict[str, ad.AnnData], masks: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Sections x common genes, counts summed over the kept spots (all spots when `masks` has no entry)."""
    if not sections:
        raise ValueError("no section to aggregate")
    genes = sorted(set.intersection(*(set(map(str, s.var_names)) for s in sections.values())))
    if not genes:
        raise ValueError("the sections share no gene symbol")
    rows = {}
    for name, section in sections.items():
        mask = np.ones(section.n_obs, dtype=bool) if masks is None else np.asarray(masks[name], dtype=bool)
        counts = sp.csr_matrix(section.X)[mask]
        totals = pd.Series(np.asarray(counts.sum(axis=0)).ravel().astype(float), index=list(map(str, section.var_names)))
        rows[name] = totals.groupby(level=0).sum().reindex(genes).to_numpy()
    return pd.DataFrame(rows, index=genes).T


def pseudobulk_pca(table: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """CPM, log1p, centre, PCA. Fewer than three sections give an empty frame (the notebook skips the plot)."""
    if len(table) < 3:
        return pd.DataFrame()
    totals = table.sum(axis=1).to_numpy()[:, None]
    cpm = np.log1p(np.divide(table.to_numpy(), totals, out=np.zeros_like(table.to_numpy()), where=totals > 0) * 1e6)
    centred = cpm - cpm.mean(axis=0, keepdims=True)
    components = min(n_components, *centred.shape)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    scores = centred @ vt[:components].T
    return pd.DataFrame(scores, index=table.index, columns=[f"PC{i + 1}" for i in range(components)])
