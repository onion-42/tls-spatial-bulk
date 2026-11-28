"""Small synthetic datasets for tests and notebook demos.

Every generator is deterministic for a given ``seed`` and small enough to run
in a few seconds on a laptop. The data imitate the *shape* of real inputs
(10x count matrices, GEO series matrices, Cell Ranger VDJ contig tables,
FastQC / kallisto|bustools output files) so that every QC function can be
exercised without downloading anything.

Ground truth is stored alongside the data (``obs["truth"]`` for cells,
``sample_annotation["truth"]`` for bulk samples) so tests can measure recall.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

N_MITO_GENES = 13
N_RIBO_GENES = 80
N_HB_GENES = 3

TRUTH_CELL = "cell"
TRUTH_EMPTY = "empty"
TRUTH_DOUBLET = "doublet"
TRUTH_HIGH_MITO = "high_mito"


def _gene_names(n_genes: int) -> list[str]:
    """Build gene symbols with realistic mito / ribo / haemoglobin prefixes."""
    mito = [f"MT-GENE{i}" for i in range(N_MITO_GENES)]
    ribo = [f"RPS{i}" for i in range(N_RIBO_GENES // 2)]
    ribo += [f"RPL{i}" for i in range(N_RIBO_GENES - N_RIBO_GENES // 2)]
    hb = ["HBB", "HBA1", "HBA2"][:N_HB_GENES]
    n_rest = n_genes - len(mito) - len(ribo) - len(hb)
    if n_rest < 10:
        msg = f"n_genes={n_genes} too small for the fixed marker genes"
        raise ValueError(msg)
    rest = [f"GENE{i}" for i in range(n_rest)]
    return mito + ribo + hb + rest


def _nb_counts(
    rng: np.random.Generator,
    n_cells: int,
    gene_means: np.ndarray,
    size_factors: np.ndarray,
    dispersion: float = 0.3,
) -> np.ndarray:
    """Draw negative-binomial counts (gamma-Poisson) for ``n_cells`` x genes."""
    mu = np.outer(size_factors, gene_means)
    shape = 1.0 / dispersion
    lam = rng.gamma(shape, mu / shape)
    return rng.poisson(lam).astype(np.int32)


def _cell_type_means(
    rng: np.random.Generator, n_genes: int, n_cell_types: int, marker_off_fold: float = 1.0
) -> np.ndarray:
    """Return an ``n_cell_types x n_genes`` matrix of normalised mean expression.

    All types share a baseline profile; each type multiplies its own block of
    ordinary genes (never mito / ribo / Hb) by 8 and the blocks of the other
    types by ``marker_off_fold`` (1 = shared baseline, < 1 = private markers).
    """
    n_marker = N_MITO_GENES + N_RIBO_GENES + N_HB_GENES
    base = rng.lognormal(mean=0.0, sigma=1.2, size=n_genes)
    base[:N_MITO_GENES] *= 4.0  # mito genes are highly expressed
    base[N_MITO_GENES : N_MITO_GENES + N_RIBO_GENES] *= 3.0
    base[N_MITO_GENES + N_RIBO_GENES : n_marker] *= 0.05  # Hb is rare outside blood
    block = (n_genes - n_marker) // (n_cell_types + 1)
    means = np.tile(base, (n_cell_types, 1))
    for t in range(n_cell_types):
        start = n_marker + t * block
        if marker_off_fold != 1.0:
            means[:t, start : start + block] *= marker_off_fold
            means[t + 1 :, start : start + block] *= marker_off_fold
        means[t, start : start + block] *= 8.0
    return means / means.sum(axis=1, keepdims=True)


def _ambient_fractions(ambient_fraction: float | Sequence[float], n_samples: int) -> np.ndarray:
    """Return one ambient fraction per sample, validated to lie in [0, 1)."""
    fractions = np.atleast_1d(np.asarray(ambient_fraction, dtype=float))
    if fractions.size == 1:
        fractions = np.repeat(fractions, n_samples)
    if fractions.size != n_samples:
        msg = f"ambient_fraction needs 1 or {n_samples} values, got {fractions.size}"
        raise ValueError(msg)
    if ((fractions < 0) | (fractions >= 1)).any():
        msg = f"ambient_fraction must be in [0, 1), got {fractions.tolist()}"
        raise ValueError(msg)
    return fractions


def _add_ambient(
    x: np.ndarray, ambient: np.ndarray, fractions: np.ndarray, is_cell: np.ndarray, seed: int
) -> np.ndarray:
    """Add ambient counts so that ``fractions[i]`` of a cell's UMIs are soup.

    Uses its own random stream, so the cells themselves are identical to a
    run without ambient RNA.
    """
    rng = np.random.default_rng([seed, 1])
    expected = x.sum(axis=1) * fractions / (1.0 - fractions) * is_cell
    return x + rng.poisson(np.outer(expected, ambient)).astype(x.dtype)


def make_sc_counts(
    n_cells: int = 300,
    n_genes: int = 1500,
    n_empty: int = 200,
    n_doublets: int = 20,
    n_high_mito: int = 15,
    n_samples: int = 2,
    n_cell_types: int = 3,
    seed: int = 0,
    marker_off_fold: float = 1.0,
    ambient_fraction: float | Sequence[float] = 0.0,
) -> ad.AnnData:
    """Generate a raw (unfiltered) single-cell count matrix with planted artefacts.

    Parameters
    ----------
    n_cells
        Number of good cells (before adding artefacts).
    n_genes
        Total number of genes, including the fixed marker genes.
    n_empty
        Number of empty droplets (ambient-like, very low UMI).
    n_doublets
        Number of heterotypic doublets, each the sum of two good cells of
        different cell types (what Scrublet is designed to find).
    n_high_mito
        Number of damaged cells with ~45 % mitochondrial counts.
    n_samples
        Barcodes are assigned round-robin to this many samples.
    n_cell_types
        Number of cell types; each up-regulates its own block of genes, which
        gives PCA a clear elbow and makes doublets detectable.
    seed
        Random seed.
    marker_off_fold
        Factor applied to the marker block of every *other* cell type. The
        default 1 keeps a shared baseline; a value such as 0.05 makes markers
        nearly private to their type, which is what ambient-RNA tools need to
        tell contamination from native expression.
    ambient_fraction
        Share of each non-empty barcode's UMIs that is ambient RNA (the average
        profile of all cell types), added on top of the cell's own counts. One
        value for all samples or one value per sample.

    Returns
    -------
    anndata.AnnData
        ``X`` is CSR int32 counts, ``obs`` has ``sample``, ``cell_type`` and
        ``truth`` (``cell`` / ``empty`` / ``doublet`` / ``high_mito``),
        ``var`` has ``gene_symbols``.
    """
    if n_cell_types < 2 and n_doublets > 0:
        msg = "heterotypic doublets need n_cell_types >= 2"
        raise ValueError(msg)
    if marker_off_fold <= 0:
        msg = f"marker_off_fold must be > 0, got {marker_off_fold}"
        raise ValueError(msg)
    sample_fractions = _ambient_fractions(ambient_fraction, n_samples)
    rng = np.random.default_rng(seed)
    genes = _gene_names(n_genes)
    type_means = _cell_type_means(rng, n_genes, n_cell_types, marker_off_fold)
    ambient = type_means.mean(axis=0)

    cell_types = rng.integers(0, n_cell_types, size=n_cells)
    cell_sf = rng.lognormal(mean=np.log(3000), sigma=0.3, size=n_cells)
    cells = np.vstack(
        [_nb_counts(rng, 1, type_means[t], cell_sf[i : i + 1]) for i, t in enumerate(cell_types)]
    )

    empty_sf = rng.lognormal(mean=np.log(40), sigma=0.5, size=n_empty)
    empties = _nb_counts(rng, n_empty, ambient, empty_sf)

    first = rng.choice(n_cells, size=n_doublets, replace=True)
    second = np.array(
        [rng.choice(np.flatnonzero(cell_types != cell_types[i])) for i in first], dtype=int
    )
    doublets = cells[first] + cells[second] if n_doublets else np.empty((0, n_genes), np.int32)

    mito_means = ambient.copy()
    mito_means[:N_MITO_GENES] = 0.45 / N_MITO_GENES
    mito_means[N_MITO_GENES:] *= 0.55 / mito_means[N_MITO_GENES:].sum()
    hm_sf = rng.lognormal(mean=np.log(2500), sigma=0.3, size=n_high_mito)
    high_mito = _nb_counts(rng, n_high_mito, mito_means, hm_sf)

    x = np.vstack([cells, empties, doublets, high_mito])
    truth = (
        [TRUTH_CELL] * n_cells
        + [TRUTH_EMPTY] * n_empty
        + [TRUTH_DOUBLET] * n_doublets
        + [TRUTH_HIGH_MITO] * n_high_mito
    )
    type_labels = (
        [f"type_{t}" for t in cell_types]
        + ["none"] * n_empty
        + ["doublet"] * n_doublets
        + ["damaged"] * n_high_mito
    )
    n_total = x.shape[0]
    order = rng.permutation(n_total)
    x = x[order]
    if sample_fractions.any():
        is_cell = np.array([truth[i] != TRUTH_EMPTY for i in order])
        fractions = sample_fractions[np.arange(n_total) % n_samples]
        x = _add_ambient(x, ambient, fractions, is_cell, seed)

    obs = pd.DataFrame(
        {
            "sample": [f"sample_{i % n_samples + 1}" for i in range(n_total)],
            "cell_type": pd.Categorical([type_labels[i] for i in order]),
            "truth": pd.Categorical([truth[i] for i in order]),
        },
        index=[f"BC{i:05d}-1" for i in range(n_total)],
    )
    var = pd.DataFrame({"gene_symbols": genes}, index=genes)
    return ad.AnnData(X=sparse.csr_matrix(x), obs=obs, var=var)


def make_bulk_counts(
    n_samples: int = 20,
    n_genes: int = 2000,
    n_outliers: int = 1,
    n_low_corr: int = 1,
    log_scaled: bool = False,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a bulk RNA-seq expression matrix with planted bad samples.

    Parameters
    ----------
    n_samples, n_genes
        Matrix shape (genes x samples, as in GEO / TCGA tables).
    n_outliers
        Samples whose library size is 20x larger and whose top genes are
        shuffled: should be caught by PCA outlier detection.
    n_low_corr
        Samples with gene identities permuted: near-zero correlation with
        the rest.
    log_scaled
        If ``True`` return ``log2(x + 1)`` instead of raw counts.
    seed
        Random seed.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        ``(expression, sample_annotation)``; the annotation has columns
        ``group`` (``A``/``B``) and ``truth`` (``good`` / ``outlier`` /
        ``low_corr``).
    """
    rng = np.random.default_rng(seed)
    genes = _gene_names(n_genes)
    gene_means = rng.lognormal(mean=2.0, sigma=1.5, size=n_genes)
    sf = rng.lognormal(mean=0.0, sigma=0.2, size=n_samples)
    x = _nb_counts(rng, n_samples, gene_means / gene_means.mean(), sf * 200, dispersion=0.1)
    x = x.astype(float)

    truth = np.array(["good"] * n_samples, dtype=object)
    bad = rng.choice(n_samples, size=n_outliers + n_low_corr, replace=False)
    for i in bad[:n_outliers]:
        x[i] = rng.permutation(x[i]) * 20.0
        truth[i] = "outlier"
    for i in bad[n_outliers:]:
        x[i] = rng.permutation(x[i])
        truth[i] = "low_corr"

    samples = [f"S{i:03d}" for i in range(n_samples)]
    expr = pd.DataFrame(x.T, index=genes, columns=samples)
    if log_scaled:
        expr = np.log2(expr + 1)
    annotation = pd.DataFrame(
        {"group": ["A" if i % 2 == 0 else "B" for i in range(n_samples)], "truth": truth},
        index=samples,
    )
    return expr, annotation


def make_microarray_matrix(
    n_samples: int = 10,
    n_probes: int = 200,
    n_genes: int = 50,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a microarray intensity matrix in GEO series-matrix layout.

    Parameters
    ----------
    n_samples, n_probes
        Matrix shape (probes x samples), as in a GEO series matrix.
    n_genes
        Number of distinct gene symbols the probes map to; several probes
        per gene, as on a real array.
    seed
        Random seed.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series]
        ``(intensities, probe_to_gene)``: log2 intensities indexed by probe id
        with ``GSM`` accessions as columns, and the probe -> gene symbol map.

    Raises
    ------
    ValueError
        If ``n_genes`` is larger than ``n_probes`` or any size is below one.
    """
    if min(n_samples, n_probes, n_genes) < 1:
        msg = "n_samples, n_probes and n_genes must all be at least 1"
        raise ValueError(msg)
    if n_genes > n_probes:
        msg = f"n_genes={n_genes} cannot exceed n_probes={n_probes}"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    probes = [f"PROBE_{i:05d}_at" for i in range(n_probes)]
    genes = [f"GENE{i}" for i in range(n_genes)]
    probe_to_gene = pd.Series(
        [genes[i % n_genes] for i in range(n_probes)],
        index=pd.Index(probes, name="ID_REF"),
        name="gene",
    )
    probe_means = rng.normal(loc=7.0, scale=2.0, size=n_probes)
    sample_shift = rng.normal(loc=0.0, scale=0.3, size=n_samples)
    values = probe_means[:, None] + sample_shift[None, :]
    values = values + rng.normal(loc=0.0, scale=0.4, size=(n_probes, n_samples))
    samples = [f"GSM{1000 + i}" for i in range(n_samples)]
    intensities = pd.DataFrame(
        np.clip(values, 0.0, None),
        index=probe_to_gene.index,
        columns=samples,
    )
    return intensities, probe_to_gene


def make_tcr_contigs(
    n_cells: int = 200,
    seed: int = 0,
    barcodes: list[str] | None = None,
) -> pd.DataFrame:
    """Generate a Cell Ranger VDJ ``filtered_contig_annotations.csv`` table.

    Pairing categories are planted in fixed proportions: ~60 % 1 alpha + 1 beta,
    ~10 % 2 alpha + 1 beta, ~10 % orphan alpha, ~10 % orphan beta, ~10 % with
    a non-productive extra contig. A few clonotypes are expanded.

    Parameters
    ----------
    n_cells
        Number of barcodes.
    seed
        Random seed.
    barcodes
        Optional barcode list to reuse (e.g. from ``make_sc_counts().obs_names``)
        so that GEX / VDJ overlap can be tested. Must have at least ``n_cells``.

    Returns
    -------
    pandas.DataFrame
        One row per contig with the standard 10x columns.
    """
    rng = np.random.default_rng(seed)
    if barcodes is None:
        barcodes = [f"BC{i:05d}-1" for i in range(n_cells)]
    barcodes = list(barcodes)[:n_cells]
    categories = rng.choice(
        ["1a1b", "2a1b", "orphan_a", "orphan_b", "nonprod"],
        size=n_cells,
        p=[0.6, 0.1, 0.1, 0.1, 0.1],
    )
    clonotypes = rng.choice(
        [f"clonotype{i}" for i in range(1, 60)],
        size=n_cells,
        p=_expanded_clonotype_probs(59),
    )
    rows: list[dict[str, object]] = []
    for bc, cat, clono in zip(barcodes, categories, clonotypes, strict=True):
        chains = {"1a1b": "AB", "2a1b": "AAB", "orphan_a": "A", "orphan_b": "B", "nonprod": "AB"}[
            cat
        ]
        for k, ch in enumerate(chains):
            rows.append(_contig_row(rng, bc, ch, k, clono, productive=True))
        if cat == "nonprod":
            rows.append(_contig_row(rng, bc, "B", 2, clono, productive=False))
    return pd.DataFrame(rows)


def _expanded_clonotype_probs(n: int) -> np.ndarray:
    """Zipf-like clonotype frequencies: a few expanded, a long tail."""
    p = 1.0 / np.arange(1, n + 1) ** 1.2
    return p / p.sum()


def _contig_row(
    rng: np.random.Generator,
    barcode: str,
    chain_letter: str,
    k: int,
    clonotype: str,
    productive: bool,
) -> dict[str, object]:
    chain = "TRA" if chain_letter == "A" else "TRB"
    cdr3_inner = 9 + int(rng.binomial(7, 0.5))  # bell of 11-18 aa including the C ... F anchors
    cdr3 = "C" + "".join(rng.choice(list("ASGRTYLVFEQ"), size=cdr3_inner)) + "F"
    return {
        "barcode": barcode,
        "is_cell": True,
        "contig_id": f"{barcode}_contig_{k + 1}",
        "high_confidence": True,
        "length": int(rng.integers(450, 700)),
        "chain": chain,
        "v_gene": f"{chain}V{int(rng.integers(1, 30))}",
        "d_gene": f"TRBD{int(rng.integers(1, 3))}" if chain == "TRB" else "None",
        "j_gene": f"{chain}J{int(rng.integers(1, 50))}",
        "c_gene": f"{chain}C",
        "full_length": True,
        "productive": productive,
        "cdr3": cdr3 if productive else "None",
        "cdr3_nt": "".join(rng.choice(list("ACGT"), size=42)),
        "reads": int(rng.integers(500, 20000)),
        "umis": int(rng.integers(2, 60)),
        "raw_clonotype_id": clonotype,
        "raw_consensus_id": f"{clonotype}_consensus_{k + 1}",
    }
