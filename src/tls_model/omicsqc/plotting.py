"""Matplotlib / seaborn figures for every QC check.

Every function takes plain DataFrames / arrays and returns a
:class:`matplotlib.figure.Figure`; nothing is shown or saved here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter
from sklearn.decomposition import PCA

from tls_model.omicsqc.bulk_qc import check_log_scaling
from tls_model.omicsqc.dimred import SampleEmbedding

PHRED_GOOD = 28
PHRED_OK = 20
PANEL_SIZE = 4.0
DEFAULT_QC_COLUMNS = ("total_counts", "n_genes_by_counts", "pct_counts_mt")
SAMPLE_POINT_SIZE = 40
MAX_LEGEND_ITEMS = 20


def _require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise ``ValueError`` if any column is missing."""
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        msg = f"missing columns: {missing}"
        raise ValueError(msg)


def qc_histograms(
    obs: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_QC_COLUMNS,
    thresholds: Mapping[str, float] | None = None,
    bins: int = 100,
    log_x: Sequence[str] = ("total_counts",),
) -> Figure:
    """Histogram per QC metric with dashed threshold lines.

    Parameters
    ----------
    obs
        Per-cell metrics table.
    columns
        Metrics to plot, one panel each.
    thresholds
        ``{column: cutoff}`` drawn as vertical dashed lines.
    bins
        Number of bins.
    log_x
        Columns shown on a log x axis.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(obs, columns)
    thresholds = thresholds or {}
    fig, axes = plt.subplots(1, len(columns), figsize=(PANEL_SIZE * len(columns), PANEL_SIZE))
    for ax, col in zip(np.atleast_1d(axes), columns, strict=True):
        values = obs[col].to_numpy(dtype=float)
        if col in log_x:
            values = values[values > 0]
            edges = np.logspace(np.log10(values.min()), np.log10(values.max()), bins)
            ax.hist(values, bins=edges)
            ax.set_xscale("log")
        else:
            ax.hist(values, bins=bins)
        if col in thresholds:
            ax.axvline(thresholds[col], color="red", linestyle="--", label="threshold")
            ax.legend()
        ax.set(title=col, xlabel=col, ylabel="number of cells")
    fig.tight_layout()
    return fig


def qc_violins(
    obs: pd.DataFrame, columns: Sequence[str] = DEFAULT_QC_COLUMNS, groupby: str = "sample"
) -> Figure:
    """Violin plot of each QC metric split by a grouping column.

    Parameters
    ----------
    obs
        Per-cell metrics table.
    columns
        Metrics to plot.
    groupby
        Grouping column (e.g. sample).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(obs, [*columns, groupby])
    fig, axes = plt.subplots(1, len(columns), figsize=(PANEL_SIZE * len(columns), PANEL_SIZE))
    for ax, col in zip(np.atleast_1d(axes), columns, strict=True):
        sns.violinplot(data=obs, x=groupby, y=col, ax=ax, cut=0)
        ax.set(title=f"{col} by {groupby}")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def _group_values(frame: pd.DataFrame, groupby: str | None) -> list[tuple[str, pd.DataFrame]]:
    """Split a table into ``(label, rows)`` pairs; one group ``all`` if ``groupby`` is None."""
    if groupby is None:
        return [("all", frame)]
    return [(str(name), rows) for name, rows in frame.groupby(groupby, observed=True, sort=True)]


def density_by_group(
    frame: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_QC_COLUMNS,
    groupby: str | None = "sample",
    log_x: Sequence[str] = ("total_counts",),
    thresholds: Mapping[str, float] | None = None,
) -> Figure:
    """Probability density of each metric, one curve per group (e.g. per sample).

    Every curve is a kernel density estimate normalised to area 1, so groups
    of different size can be compared directly.

    Parameters
    ----------
    frame
        Table with one row per observation (cell, contig, ...).
    columns
        Metrics to plot, one panel each.
    groupby
        Grouping column; ``None`` draws one curve for all rows.
    log_x
        Columns shown on a log x axis (values <= 0 are dropped there).
    thresholds
        ``{column: cutoff}`` drawn as vertical dashed lines.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.

    Raises
    ------
    ValueError
        If a column is missing.
    """
    _require_columns(frame, [*columns, *([groupby] if groupby else [])])
    thresholds = thresholds or {}
    groups = _group_values(frame, groupby)
    palette = sns.color_palette(n_colors=len(groups))
    fig, axes = plt.subplots(1, len(columns), figsize=(PANEL_SIZE * len(columns), PANEL_SIZE))
    for i, (ax, col) in enumerate(zip(np.atleast_1d(axes), columns, strict=True)):
        use_log = col in log_x
        for (name, rows), color in zip(groups, palette, strict=True):
            values = rows[col].dropna().to_numpy(dtype=float)
            values = values[values > 0] if use_log else values
            sns.kdeplot(
                x=values, ax=ax, log_scale=use_log, cut=0, color=color, label=name,
                linewidth=1, warn_singular=False,
            )  # fmt: skip
        if use_log:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())  # minor labels overlap
        if col in thresholds:
            ax.axvline(thresholds[col], color="red", linestyle="--")
        ax.set(title=col, xlabel=col, ylabel="density")
        if i == 0 and len(groups) <= MAX_LEGEND_ITEMS and ax.get_legend_handles_labels()[0]:
            ax.legend(title=groupby, fontsize="small")
    fig.tight_layout()
    return fig


def boil_plot(
    obs: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_QC_COLUMNS,
    groupby: str = "sample",
    min_nonzero: int = 10,
    max_points: int = 500,
    random_state: int = 0,
) -> Figure:
    """Boil plot: non-zero values and the share of non-zero cells, drawn separately.

    A violin of a zero-inflated metric is dominated by the spike at zero and
    hides both how many cells are non-zero and what the non-zero values look
    like. Here the upper panel shows a violin and jittered points of the
    non-zero values only; the lower panel shows the share of non-zero cells
    (coloured bar) against all cells (grey bar = 100 %).

    The idea follows BoilPlot by Lara Jerman
    (https://github.com/laraj1/boilplot-python, MIT), which draws gene
    expression from an AnnData; this version takes any per-cell table.

    Parameters
    ----------
    obs
        Per-cell metrics table.
    columns
        Metrics to plot, one column of panels each.
    groupby
        Grouping column (e.g. sample).
    min_nonzero
        Groups with fewer non-zero values get points but no violin.
    max_points
        At most this many points are drawn per group.
    random_state
        Seed for the jitter and the point subsample.

    Returns
    -------
    matplotlib.figure.Figure
        The figure; axes are labelled ``<column>:values`` and ``<column>:nonzero``.

    Raises
    ------
    ValueError
        If a column is missing.
    """
    _require_columns(obs, [*columns, groupby])
    groups = _group_values(obs, groupby)
    names = [name for name, _ in groups]
    positions = np.arange(len(groups))
    palette = sns.color_palette(n_colors=len(groups))
    rng = np.random.default_rng(random_state)
    width = max(PANEL_SIZE, 0.6 * len(groups)) * len(columns)
    fig, axes = plt.subplots(
        2, len(columns), figsize=(width, PANEL_SIZE * 1.3), sharex="col", squeeze=False,
        height_ratios=(4, 1),
    )  # fmt: skip
    for j, col in enumerate(columns):
        top, bottom = axes[0][j], axes[1][j]
        top.set_label(f"{col}:values")
        bottom.set_label(f"{col}:nonzero")
        shares = []
        for pos, (_, rows), color in zip(positions, groups, palette, strict=True):
            values = rows[col].dropna().to_numpy(dtype=float)
            nonzero = values[values != 0]
            shares.append(100.0 * len(nonzero) / len(values) if len(values) else 0.0)
            if len(nonzero) >= min_nonzero and np.ptp(nonzero) > 0:
                parts = top.violinplot(nonzero, positions=[pos], widths=0.8, showextrema=False)
                for body in parts["bodies"]:
                    body.set(facecolor=color, edgecolor=color, alpha=0.45)
            points = nonzero
            if len(points) > max_points:
                points = rng.choice(points, size=max_points, replace=False)
            jitter = rng.uniform(-0.1, 0.1, size=len(points))
            top.scatter(pos + jitter, points, s=3, color=color, alpha=0.6, linewidths=0)
        bottom.bar(positions, 100.0, color="lightgrey")
        bottom.bar(positions, shares, color=palette)
        bottom.set(ylim=(0, 100), ylabel="% non-zero", xlabel=groupby)
        bottom.set_xticks(positions, names, rotation=45, ha="right")
        top.set(title=col, ylabel="non-zero values")
    fig.tight_layout()
    return fig


def counts_vs_genes(obs: pd.DataFrame, color: str = "pct_counts_mt") -> Figure:
    """Log-log scatter of total counts vs detected genes, coloured by a metric.

    Parameters
    ----------
    obs
        Table with ``total_counts`` and ``n_genes_by_counts``.
    color
        Column used for colour.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(obs, ["total_counts", "n_genes_by_counts", color])
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    points = ax.scatter(obs["total_counts"], obs["n_genes_by_counts"], c=obs[color], s=5)
    fig.colorbar(points, ax=ax, label=color)
    ax.set(xscale="log", yscale="log", xlabel="total counts (UMIs)",
           ylabel="detected genes", title="Counts vs genes")  # fmt: skip
    return fig


def knee_plot(ranks: pd.DataFrame, knee_counts: float | None = None) -> Figure:
    """Barcode-rank (knee) plot.

    Parameters
    ----------
    ranks
        Table with ``rank`` and ``total_counts``.
    knee_counts
        UMI count at the knee, drawn as a horizontal line.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(ranks, ["rank", "total_counts"])
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    ax.plot(ranks["rank"], ranks["total_counts"])
    if knee_counts is not None:
        ax.axhline(knee_counts, color="red", linestyle="--", label=f"knee = {knee_counts:.0f}")
        ax.legend()
    ax.set(xscale="log", yscale="log", xlabel="barcode rank", ylabel="total UMI counts",
           title="Barcode rank plot")  # fmt: skip
    return fig


def pca_elbow_plot(variance_ratio: np.ndarray, n_pcs: int | None = None) -> Figure:
    """Explained variance ratio per PC with the chosen number of PCs.

    Parameters
    ----------
    variance_ratio
        Explained variance ratio per component.
    n_pcs
        Chosen number of PCs (vertical line).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    ratio = np.asarray(variance_ratio, dtype=float)
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    ax.plot(np.arange(1, len(ratio) + 1), ratio, marker="o")
    if n_pcs is not None:
        ax.axvline(n_pcs, color="red", linestyle="--", label=f"n_pcs = {n_pcs}")
        ax.legend()
    ax.set(xlabel="principal component", ylabel="explained variance ratio",
           title="PCA elbow plot")  # fmt: skip
    return fig


def doublet_score_hist(
    obs: pd.DataFrame, score_col: str = "doublet_score", groupby: str | None = "sample"
) -> Figure:
    """Histogram of doublet scores, optionally per group.

    Parameters
    ----------
    obs
        Per-cell table.
    score_col
        Score column.
    groupby
        Optional grouping column (overlaid histograms).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(obs, [score_col] if groupby is None else [score_col, groupby])
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    sns.histplot(data=obs, x=score_col, hue=groupby, bins=50, ax=ax, element="step")
    ax.set(xlabel="doublet score", ylabel="number of cells", title="Doublet scores")
    return fig


def tcr_pairing_bar(pairing: pd.DataFrame) -> Figure:
    """Bar chart of TCR chain-pairing categories.

    Parameters
    ----------
    pairing
        Table with a ``pairing`` column.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(pairing, ["pairing"])
    counts = pairing["pairing"].value_counts()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 1, PANEL_SIZE))
    ax.bar(counts.index.astype(str), counts.to_numpy())
    ax.set(xlabel="chain pairing", ylabel="number of cells", title="TCR chain pairing")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def clonotype_size_plot(sizes: pd.DataFrame, top_n: int = 20) -> Figure:
    """Bar chart of the largest clonotypes.

    Parameters
    ----------
    sizes
        Table with ``clonotype_id`` and ``n_cells``.
    top_n
        Number of clonotypes to show.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(sizes, ["clonotype_id", "n_cells"])
    top = sizes.nlargest(top_n, "n_cells")
    fig, ax = plt.subplots(figsize=(PANEL_SIZE * 2, PANEL_SIZE))
    ax.bar(top["clonotype_id"].astype(str), top["n_cells"])
    ax.set(xlabel="clonotype", ylabel="number of cells", title=f"Top {top_n} clonotypes")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return fig


def sample_distributions(
    expr: pd.DataFrame, kind: Literal["box", "kde"] = "box", max_samples: int = 60
) -> Figure:
    """Per-sample value distributions (boxplots or KDE curves).

    Parameters
    ----------
    expr
        Features x samples matrix.
    kind
        ``"box"`` or ``"kde"``.
    max_samples
        Only the first ``max_samples`` samples are drawn.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    if kind not in ("box", "kde"):
        msg = f"kind must be 'box' or 'kde', got {kind!r}"
        raise ValueError(msg)
    sub = expr.iloc[:, :max_samples]
    fig, ax = plt.subplots(figsize=(max(PANEL_SIZE * 2, 0.25 * sub.shape[1]), PANEL_SIZE))
    if kind == "box":
        ax.boxplot(sub.to_numpy(), showfliers=False)
        ax.set_xticks(range(1, sub.shape[1] + 1), sub.columns, rotation=90)
        ax.set(xlabel="sample", ylabel="value")
    else:
        for col in sub.columns:
            sns.kdeplot(sub[col], ax=ax, linewidth=0.8)
        ax.set(xlabel="value", ylabel="density")
    ax.set_title("Per-sample distributions")
    fig.tight_layout()
    return fig


def pca_scatter(
    expr: pd.DataFrame,
    annotation: pd.DataFrame | None = None,
    color: str | None = None,
    highlight: Iterable[str] | None = None,
    log_transform: bool = False,
) -> Figure:
    """PC1 vs PC2 of samples with % explained variance on the axes.

    Parameters
    ----------
    expr
        Features x samples matrix.
    annotation
        Samples x fields table used for colour.
    color
        Column of ``annotation`` to colour by.
    highlight
        Samples to circle and label (e.g. QC outliers).
    log_transform
        Apply ``log2(x + 1)`` first (also applied when data are not log-scaled).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    data = expr
    if log_transform or not check_log_scaling(expr).is_log_scaled:
        data = np.log2(expr.clip(lower=0) + 1)
    pca = PCA(n_components=2)
    coords = pd.DataFrame(pca.fit_transform(data.T.to_numpy()), index=expr.columns)
    fig, ax = plt.subplots(figsize=(PANEL_SIZE + 2, PANEL_SIZE + 1))
    if annotation is not None and color is not None:
        groups = annotation.reindex(coords.index)[color].astype(str)
        for name, idx in groups.groupby(groups).groups.items():
            ax.scatter(coords.loc[idx, 0], coords.loc[idx, 1], label=name, s=25)
        ax.legend(title=color, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        ax.scatter(coords[0], coords[1], s=25)
    for sample in [] if highlight is None else list(highlight):
        if sample in coords.index:
            x, y = coords.loc[sample]
            ax.scatter(x, y, s=120, facecolors="none", edgecolors="red")
            ax.annotate(str(sample), (x, y), textcoords="offset points", xytext=(5, 5))
    ratio = pca.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({ratio[0]:.1f}%)", ylabel=f"PC2 ({ratio[1]:.1f}%)", title="Sample PCA")
    fig.tight_layout()
    return fig


def correlation_heatmap(expr: pd.DataFrame, method: str = "spearman") -> Figure:
    """Clustered sample-sample correlation heatmap.

    Parameters
    ----------
    expr
        Features x samples matrix.
    method
        Correlation method for :meth:`pandas.DataFrame.corr`.

    Returns
    -------
    matplotlib.figure.Figure
        The clustermap figure.
    """
    grid = sns.clustermap(expr.corr(method=method), cmap="viridis", figsize=(8, 8))
    grid.figure.suptitle(f"Sample {method} correlation", y=1.02)
    return grid.figure


def rle_boxplot(rle: pd.DataFrame) -> Figure:
    """Relative log expression boxplot per sample.

    Parameters
    ----------
    rle
        Probes x samples RLE matrix.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig = sample_distributions(rle, kind="box", max_samples=rle.shape[1])
    ax = fig.axes[0]
    ax.axhline(0, color="red", linestyle="--")
    ax.set(ylabel="RLE (value - probe median)", title="Relative log expression")
    return fig


def library_size_bar(stats: pd.DataFrame, column: str = "total_counts") -> Figure:
    """Bar chart of a per-sample library statistic.

    Parameters
    ----------
    stats
        Samples x statistics table.
    column
        Column to plot.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    _require_columns(stats, [column])
    fig, ax = plt.subplots(figsize=(max(PANEL_SIZE * 2, 0.3 * len(stats)), PANEL_SIZE))
    ax.bar(stats.index.astype(str), stats[column])
    ax.set(xlabel="sample", ylabel=column, title=f"{column} per sample")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return fig


def biotype_bar(fractions: pd.DataFrame) -> Figure:
    """Stacked bars of % TPM per biotype for each sample.

    Parameters
    ----------
    fractions
        Samples x biotypes percentages.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(max(PANEL_SIZE * 2, 0.4 * len(fractions)), PANEL_SIZE))
    fractions.plot(kind="bar", stacked=True, ax=ax, width=0.8)
    ax.set(xlabel="sample", ylabel="% of TPM", title="Transcript biotypes")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def _is_numeric(values: pd.Series) -> bool:
    """Return True for numeric, non-boolean columns (drawn with a colour bar)."""
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _scatter_by(ax: plt.Axes, xy: np.ndarray, values: pd.Series | None, size: float) -> None:
    """Scatter ``xy`` on ``ax`` coloured by ``values`` (categorical legend or colour bar)."""
    if values is None:
        ax.scatter(xy[:, 0], xy[:, 1], s=size)
        return
    if _is_numeric(values):
        points = ax.scatter(xy[:, 0], xy[:, 1], c=values.to_numpy(dtype=float), s=size)
        ax.figure.colorbar(points, ax=ax, label=str(values.name))
        return
    labels = values.astype(str).to_numpy()
    for name in sorted(set(labels)):  # sorted: for booleans "True" is drawn on top
        mask = labels == name
        ax.scatter(xy[mask, 0], xy[mask, 1], s=size, label=name)
    if len(set(labels)) <= MAX_LEGEND_ITEMS:
        ax.legend(title=str(values.name), fontsize="small", markerscale=2,
                  bbox_to_anchor=(1.02, 1), loc="upper left")  # fmt: skip


def sample_embedding_plot(
    embedding: SampleEmbedding,
    annotation: pd.DataFrame | None = None,
    color: str | None = None,
    highlight: Iterable[str] | None = None,
    title: str = "Samples",
) -> Figure:
    """Two panels, PCA (PC1 vs PC2) and UMAP, of the samples.

    Parameters
    ----------
    embedding
        Output of :func:`omicsqc.dimred.sample_embedding`.
    annotation
        Samples x fields table used for colour.
    color
        Column of ``annotation`` to colour by (categorical or numeric).
    highlight
        Samples to circle in red and label (e.g. QC outliers).
    title
        Prefix of the panel titles.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    coords = embedding.coords
    values = None
    if annotation is not None and color is not None:
        _require_columns(annotation, [color])
        values = annotation.reindex(coords.index)[color].rename(color)
    ratio = embedding.variance_ratio * 100
    fig, axes = plt.subplots(1, 2, figsize=(PANEL_SIZE * 3, PANEL_SIZE + 0.5))
    panels = [("PC1", "PC2", f"{title}: PCA"), ("UMAP1", "UMAP2", f"{title}: UMAP")]
    for ax, (x, y, name) in zip(axes, panels, strict=True):
        xy = coords[[x, y]].to_numpy()
        _scatter_by(ax, xy, values, SAMPLE_POINT_SIZE)
        for sample in [] if highlight is None else list(highlight):
            if sample in coords.index:
                px, py = coords.loc[sample, [x, y]]
                ax.scatter(px, py, s=SAMPLE_POINT_SIZE * 4, facecolors="none", edgecolors="red")
                ax.annotate(str(sample), (px, py), textcoords="offset points", xytext=(5, 5))
        ax.set(xlabel=x, ylabel=y, title=name)
    axes[0].set(xlabel=f"PC1 ({ratio[0]:.1f}%)", ylabel=f"PC2 ({ratio[1]:.1f}%)")
    fig.tight_layout()
    return fig


def cell_embedding_plot(
    adata: ad.AnnData, colors: Sequence[str], bases: Sequence[str] = ("pca", "umap")
) -> Figure:
    """Grid of cell embeddings: one row per basis, one column per ``obs`` colour.

    Parameters
    ----------
    adata
        Object with ``obsm["X_<basis>"]`` (e.g. from
        :func:`omicsqc.dimred.cell_embedding`).
    colors
        ``obs`` columns to colour by (categorical, boolean or numeric).
    bases
        Embeddings to draw, e.g. ``("pca", "umap")``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.

    Raises
    ------
    KeyError
        If an embedding is missing from ``obsm``.
    """
    _require_columns(adata.obs, colors)
    for basis in bases:
        if f"X_{basis}" not in adata.obsm:
            msg = f"adata.obsm['X_{basis}'] missing; run dimred.cell_embedding first"
            raise KeyError(msg)
    size = max(1.0, min(20.0, 20000 / adata.n_obs))
    fig, axes = plt.subplots(
        len(bases), len(colors), squeeze=False,
        figsize=(PANEL_SIZE * 1.4 * len(colors), PANEL_SIZE * len(bases)),
    )  # fmt: skip
    for row, basis in zip(axes, bases, strict=True):
        xy = np.asarray(adata.obsm[f"X_{basis}"])[:, :2]
        label = "PC" if basis == "pca" else basis.upper()
        for ax, col in zip(row, colors, strict=True):
            _scatter_by(ax, xy, adata.obs[col].rename(col), size)
            ax.set(title=f"{basis.upper()}: {col}", xlabel=f"{label}1", ylabel=f"{label}2",
                   xticks=[], yticks=[])  # fmt: skip
    fig.tight_layout()
    return fig
