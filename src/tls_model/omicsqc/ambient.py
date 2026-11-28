"""Per-sample ambient RNA estimation with DecontX (``decontx-python``)."""

from __future__ import annotations

import logging

import anndata as ad
import decontx
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from tls_model.omicsqc.dimred import pca_elbow, run_pca

logger = logging.getLogger(__name__)

CONTAMINATION_KEY = "decontX_contamination"
COUNTS_LAYER = "decontX_counts"
CLUSTER_KEY = "decontX_cluster"
MIN_CLUSTERS = 2  # DecontX models contamination as RNA from the *other* clusters
SKIPPED_CLUSTER = "skipped"


def cluster_cells(
    adata: ad.AnnData, resolution: float = 0.5, n_neighbors: int = 15, random_state: int = 0
) -> np.ndarray:
    """Cluster cells of one channel with Leiden on the PCA neighbour graph.

    Parameters
    ----------
    adata
        Raw count object.
    resolution
        Leiden resolution; higher gives more clusters.
    n_neighbors
        Neighbourhood size (capped at ``n_obs - 1``).
    random_state
        Seed for PCA, neighbours and Leiden.

    Returns
    -------
    numpy.ndarray
        One cluster label (str) per cell.
    """
    detected = np.asarray(adata.X.sum(axis=0)).ravel() > 0  # all-zero genes have no dispersion
    work = run_pca(adata[:, detected], random_state=random_state)
    n_pcs = max(2, min(pca_elbow(work).n_pcs, work.obsm["X_pca"].shape[1]))
    sc.pp.neighbors(
        work, n_neighbors=min(n_neighbors, work.n_obs - 1), n_pcs=n_pcs, random_state=random_state
    )
    sc.tl.leiden(
        work,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=random_state,
    )
    return work.obs["leiden"].astype(str).to_numpy()


def removed_genes(adata: ad.AnnData, top: int = 20) -> pd.DataFrame:
    """List the genes that lose the most counts to the DecontX correction.

    Parameters
    ----------
    adata
        Output of :func:`run_decontx`.
    top
        Number of genes to return.

    Returns
    -------
    pandas.DataFrame
        Index = gene; ``raw_counts`` and ``removed_counts`` summed over all
        cells, ``pct_removed`` = 100 x removed / raw; sorted by
        ``removed_counts`` descending.

    Raises
    ------
    KeyError
        If the corrected layer is missing.
    """
    if COUNTS_LAYER not in adata.layers:
        msg = f"layer {COUNTS_LAYER!r} not found; run run_decontx first"
        raise KeyError(msg)
    raw = np.asarray(adata.X.sum(axis=0)).ravel().astype(float)
    corrected = np.asarray(adata.layers[COUNTS_LAYER].sum(axis=0)).ravel().astype(float)
    table = pd.DataFrame(
        {"raw_counts": raw, "removed_counts": raw - corrected}, index=adata.var_names.copy()
    )
    table["pct_removed"] = np.where(raw > 0, 100.0 * table["removed_counts"] / raw, 0.0)
    return table.sort_values("removed_counts", ascending=False, kind="stable").head(top)


def run_decontx(
    adata: ad.AnnData,
    groupby: str | None = "sample",
    resolution: float = 0.5,
    min_cells: int = 100,
    random_state: int = 0,
) -> ad.AnnData:
    """Estimate and remove ambient RNA per group with DecontX.

    Each group (10x channel) is clustered on its own with :func:`cluster_cells`;
    DecontX then models every cell as a mixture of its cluster's profile and
    the profiles of the other clusters. Cells are never removed here.

    Parameters
    ----------
    adata
        Raw counts of real cells (after empty-droplet, low-quality and doublet
        removal). Empty droplets are not needed.
    groupby
        ``obs`` column defining 10x channels; ``None`` = one group.
    resolution
        Leiden resolution of the per-group clustering.
    min_cells
        Groups smaller than this are skipped.
    random_state
        Seed for clustering and DecontX.

    Returns
    -------
    anndata.AnnData
        Copy with ``obs["decontX_contamination"]`` (estimated ambient share per
        cell, NaN if skipped), ``obs["decontX_cluster"]`` (``group:cluster``)
        and ``layers["decontX_counts"]`` (corrected counts; raw counts for
        skipped groups). ``X`` keeps the raw counts.

    Raises
    ------
    KeyError
        If ``groupby`` is not an ``obs`` column.
    ValueError
        If ``groupby`` has missing values (cells of unknown channel would be
        pooled into one fake channel).
    """
    if groupby is not None and groupby not in adata.obs:
        msg = f"groupby column {groupby!r} not in obs"
        raise KeyError(msg)
    out = adata.copy()
    if groupby is None:
        groups = {"all": np.arange(out.n_obs)}
    else:
        if out.obs[groupby].isna().any():
            msg = f"groupby column {groupby!r} has missing values; every cell needs a channel"
            raise ValueError(msg)
        labels = out.obs[groupby].astype(str).to_numpy()
        groups = {g: np.flatnonzero(labels == g) for g in np.unique(labels)}

    contamination = np.full(out.n_obs, np.nan)
    clusters = np.full(out.n_obs, SKIPPED_CLUSTER, dtype=object)
    blocks = []
    for name, idx in groups.items():
        sub = ad.AnnData(X=sparse.csr_matrix(out.X[idx]), var=out.var[[]].copy())
        corrected = sub.X
        if len(idx) < min_cells:
            logger.warning(
                "group %s has %d cells (< %d); skipping DecontX", name, len(idx), min_cells
            )
        else:
            sub.obs["cluster"] = cluster_cells(sub, resolution, random_state=random_state)
            n_clusters = sub.obs["cluster"].nunique()
            if n_clusters < MIN_CLUSTERS:
                logger.warning("group %s has a single cluster; skipping DecontX", name)
            else:
                decontx.decontx(sub, cluster_key="cluster", seed=random_state, verbose=False)
                corrected = sub.layers[COUNTS_LAYER]
                contamination[idx] = sub.obs[CONTAMINATION_KEY].to_numpy(dtype=float)
                clusters[idx] = [f"{name}:{c}" for c in sub.obs["cluster"]]
                logger.info(
                    "group %s: %d clusters, median contamination %.1f %%",
                    name,
                    n_clusters,
                    100 * float(np.median(contamination[idx])),
                )
        blocks.append(sparse.csr_matrix(corrected))

    row_order = np.argsort(np.concatenate(list(groups.values())), kind="stable")
    out.layers[COUNTS_LAYER] = sparse.vstack(blocks, format="csr")[row_order]
    out.obs[CONTAMINATION_KEY] = contamination
    out.obs[CLUSTER_KEY] = pd.Categorical(clusters)
    return out
