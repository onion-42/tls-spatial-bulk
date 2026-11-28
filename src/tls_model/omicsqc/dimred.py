"""PCA elbow selection and PCA / UMAP embeddings of samples and cells."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from kneed import KneeLocator
from scipy import sparse
from sklearn.decomposition import PCA

from tls_model.omicsqc.bulk_qc import check_log_scaling

logger = logging.getLogger(__name__)

MIN_SAMPLES_EMBEDDING = 3
CPM_SCALE = 1e6


def run_pca(
    adata: ad.AnnData,
    n_comps: int = 50,
    n_top_genes: int = 2000,
    target_sum: float = 1e4,
    random_state: int = 0,
) -> ad.AnnData:
    """Normalise, log-transform, select HVGs and run PCA.

    Parameters
    ----------
    adata
        Raw count object.
    n_comps
        Requested number of PCs (capped at ``min(n_obs, n_vars) - 1``).
    n_top_genes
        Number of highly variable genes (capped at ``n_vars``).
    target_sum
        Library size after normalisation.
    random_state
        Seed for PCA.

    Returns
    -------
    anndata.AnnData
        Copy with raw counts in ``layers["counts"]``, log-normalised ``X``,
        ``var["highly_variable"]``, ``obsm["X_pca"]`` and ``uns["pca"]``.
    """
    out = adata.copy()
    out.layers["counts"] = out.X.copy()
    sc.pp.normalize_total(out, target_sum=target_sum)
    sc.pp.log1p(out)
    sc.pp.highly_variable_genes(out, flavor="seurat", n_top_genes=min(n_top_genes, out.n_vars))
    comps = min(n_comps, out.n_obs - 1, out.n_vars - 1)
    sc.pp.pca(out, n_comps=comps, mask_var="highly_variable", random_state=random_state)
    return out


def find_pca_elbow(variance_ratio: np.ndarray, sensitivity: float = 1.0) -> int:
    """Pick the number of PCs at the elbow of the variance-ratio curve.

    Parameters
    ----------
    variance_ratio
        Explained variance ratio per PC, in decreasing order.
    sensitivity
        ``S`` parameter of ``kneed.KneeLocator``.

    Returns
    -------
    int
        1-based number of PCs; all PCs (with a warning) if no knee is found.

    Raises
    ------
    ValueError
        If ``variance_ratio`` is empty.
    """
    vr = np.asarray(variance_ratio, dtype=float)
    if vr.size == 0:
        msg = "variance_ratio is empty"
        raise ValueError(msg)
    x = np.arange(1, vr.size + 1)
    knee = KneeLocator(x, vr, curve="convex", direction="decreasing", S=sensitivity).knee
    if knee is None:
        logger.warning("no PCA elbow found; using all %d PCs", vr.size)
        return int(vr.size)
    return int(knee)


@dataclass(frozen=True)
class PcaElbow:
    """Elbow of the PCA variance-ratio curve."""

    n_pcs: int
    variance_ratio: np.ndarray


def pca_elbow(adata: ad.AnnData) -> PcaElbow:
    """Find the PCA elbow of an object processed by :func:`run_pca`.

    Parameters
    ----------
    adata
        Object with ``uns["pca"]["variance_ratio"]``.

    Returns
    -------
    PcaElbow
        Chosen number of PCs and the variance ratios.

    Raises
    ------
    KeyError
        If PCA results are missing.
    """
    if "pca" not in adata.uns or "variance_ratio" not in adata.uns["pca"]:
        msg = "adata.uns['pca']['variance_ratio'] missing; run run_pca first"
        raise KeyError(msg)
    vr = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=float)
    return PcaElbow(find_pca_elbow(vr), vr)


@dataclass(frozen=True)
class SampleEmbedding:
    """PCA and UMAP coordinates of samples.

    ``coords`` has one row per sample and columns ``PC1``, ``PC2``, ``UMAP1``,
    ``UMAP2``; ``variance_ratio`` is the explained variance ratio of every PC.
    """

    coords: pd.DataFrame
    variance_ratio: np.ndarray


def sample_embedding(
    expr: pd.DataFrame,
    n_top_genes: int = 2000,
    n_pcs: int = 10,
    n_neighbors: int = 15,
    random_state: int = 0,
) -> SampleEmbedding:
    """Embed samples of a genes x samples matrix with PCA and UMAP.

    Steps: ``log2(x + 1)`` unless the matrix already looks log-scaled; keep
    the ``n_top_genes`` genes with the highest variance across samples; PCA
    on the centred samples x genes matrix; UMAP on the first ``n_pcs`` PCs
    with ``n_neighbors`` capped at ``n_samples - 1`` and PCA initialisation
    (stable for very few samples).

    Parameters
    ----------
    expr
        Genes x samples matrix (counts, TPM, CPM or log-expression).
    n_top_genes
        Number of most variable genes used.
    n_pcs
        Number of PCs computed and passed to UMAP (capped at
        ``n_samples - 1``).
    n_neighbors
        UMAP neighbourhood size.
    random_state
        Seed for UMAP.

    Returns
    -------
    SampleEmbedding
        Sample coordinates and PCA variance ratios.

    Raises
    ------
    ValueError
        If there are fewer than 3 samples.
    """
    import umap  # slow import (numba): load only when needed

    n_samples = expr.shape[1]
    if n_samples < MIN_SAMPLES_EMBEDDING:
        msg = f"PCA / UMAP needs at least {MIN_SAMPLES_EMBEDDING} samples, got {n_samples}"
        raise ValueError(msg)
    data = expr if check_log_scaling(expr).is_log_scaled else np.log2(expr.clip(lower=0) + 1)
    variance = data.var(axis=1)
    top = variance[variance > 0].nlargest(n_top_genes).index
    matrix = data.loc[top].T.to_numpy(dtype=float)
    pca = PCA(n_components=min(n_pcs, n_samples - 1, len(top)), random_state=random_state)
    pcs = pca.fit_transform(matrix)
    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, n_samples - 1), init="pca", random_state=random_state
    )
    umap_xy = reducer.fit_transform(pcs)
    coords = pd.DataFrame(
        {"PC1": pcs[:, 0], "PC2": pcs[:, 1], "UMAP1": umap_xy[:, 0], "UMAP2": umap_xy[:, 1]},
        index=expr.columns,
    )
    return SampleEmbedding(coords, pca.explained_variance_ratio_)


def pseudobulk(adata: ad.AnnData, groupby: str = "sample") -> pd.DataFrame:
    """Sum raw counts of all cells per group and return log2(CPM + 1).

    Pseudobulk turns a single-cell object into one profile per sample, so
    samples can be compared like bulk RNA-seq (e.g. with
    :func:`sample_embedding`).

    Parameters
    ----------
    adata
        Object with raw counts in ``X``.
    groupby
        ``obs`` column with the sample id.

    Returns
    -------
    pandas.DataFrame
        Genes x groups matrix of ``log2(CPM + 1)``, groups sorted by name.

    Raises
    ------
    KeyError
        If ``groupby`` is not in ``obs``.
    """
    if groupby not in adata.obs:
        msg = f"'{groupby}' not in adata.obs"
        raise KeyError(msg)
    labels = adata.obs[groupby].astype(str).to_numpy()
    matrix = sparse.csr_matrix(adata.X)
    profiles = {
        group: np.asarray(matrix[labels == group].sum(axis=0), dtype=float).ravel()
        for group in sorted(set(labels))
    }
    summed = pd.DataFrame(profiles, index=adata.var_names)
    cpm = summed / summed.sum(axis=0) * CPM_SCALE
    return np.log2(cpm + 1)


def cell_embedding(
    adata: ad.AnnData, n_pcs: int | None = None, n_neighbors: int = 15, random_state: int = 0
) -> ad.AnnData:
    """PCA, neighbour graph and UMAP of cells.

    Runs :func:`run_pca` (normalise to 10^4, log1p, HVGs, PCA), builds the
    k-nearest-neighbour graph on the first ``n_pcs`` PCs (default: the PCA
    elbow from :func:`pca_elbow`) and computes UMAP on that graph.

    Parameters
    ----------
    adata
        Raw count object.
    n_pcs
        Number of PCs for the neighbour graph; ``None`` uses the elbow.
    n_neighbors
        Neighbourhood size (capped at ``n_obs - 1``).
    random_state
        Seed for PCA, neighbours and UMAP.

    Returns
    -------
    anndata.AnnData
        Cells only (no genes): ``obs``, ``obsm["X_pca"]``, ``obsm["X_umap"]``,
        ``uns["pca"]`` and ``uns["embedding_n_pcs"]``. The expression matrix is
        dropped so that several embeddings of a large dataset fit in memory.
    """
    out = run_pca(adata, random_state=random_state)
    n = n_pcs if n_pcs is not None else pca_elbow(out).n_pcs
    n = max(2, min(n, out.obsm["X_pca"].shape[1]))
    sc.pp.neighbors(
        out, n_neighbors=min(n_neighbors, out.n_obs - 1), n_pcs=n, random_state=random_state
    )
    sc.tl.umap(out, random_state=random_state)
    return ad.AnnData(
        obs=out.obs,
        obsm={key: out.obsm[key] for key in ("X_pca", "X_umap")},
        uns={"pca": out.uns["pca"], "embedding_n_pcs": n},
    )
