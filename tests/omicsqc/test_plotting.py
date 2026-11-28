import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from tls_model.omicsqc import plotting  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture()
def obs():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "total_counts": rng.lognormal(7, 1, n),
            "n_genes_by_counts": rng.lognormal(6, 0.5, n),
            "pct_counts_mt": rng.uniform(0, 20, n),
            "doublet_score": rng.uniform(0, 1, n),
            "sample": rng.choice(["s1", "s2"], n),
        }
    )


def _ok(fig):
    assert isinstance(fig, Figure) and len(fig.axes) >= 1


def test_sc_plots(obs):
    _ok(plotting.qc_histograms(obs, thresholds={"pct_counts_mt": 10}))
    _ok(plotting.qc_violins(obs))
    _ok(plotting.counts_vs_genes(obs))
    ranks = pd.DataFrame({"rank": np.arange(1, 101), "total_counts": np.arange(100, 0, -1)})
    _ok(plotting.knee_plot(ranks, knee_counts=50))
    _ok(plotting.pca_elbow_plot(np.linspace(0.3, 0.01, 20), n_pcs=8))
    _ok(plotting.doublet_score_hist(obs))
    _ok(plotting.doublet_score_hist(obs, groupby=None))
    _ok(plotting.tcr_pairing_bar(pd.DataFrame({"pairing": ["1a1b", "1a1b", "orphan_a"]})))
    sizes = pd.DataFrame({"clonotype_id": [f"c{i}" for i in range(30)], "n_cells": range(30)})
    _ok(plotting.clonotype_size_plot(sizes, top_n=5))
    with pytest.raises(ValueError, match="missing"):
        plotting.qc_histograms(obs, columns=("nope",))


def test_bulk_plots(bulk_counts):
    expr, ann = bulk_counts
    small = expr.iloc[:200]
    _ok(plotting.sample_distributions(small))
    _ok(plotting.sample_distributions(np.log2(small + 1), kind="kde", max_samples=3))
    with pytest.raises(ValueError):
        plotting.sample_distributions(small, kind="violin")
    _ok(plotting.pca_scatter(small, ann, color="truth", highlight=["S000", "missing"]))
    _ok(plotting.pca_scatter(np.log2(small + 1), log_transform=True))
    _ok(plotting.correlation_heatmap(small.iloc[:, :6]))
    rle = np.log2(small + 1).sub(np.log2(small + 1).median(axis=1), axis=0)
    _ok(plotting.rle_boxplot(rle))
    _ok(plotting.library_size_bar(pd.DataFrame({"total_counts": [1, 2]}, index=["a", "b"])))


def test_biotype_bar():
    fr = pd.DataFrame({"protein_coding": [80, 60], "rRNA": [5, 30], "other": [15, 10]},
                      index=["S1", "S2"])  # fmt: skip
    _ok(plotting.biotype_bar(fr))

def test_sample_embedding_plot(bulk_counts):
    from tls_model.omicsqc import dimred

    expr, ann = bulk_counts
    emb = dimred.sample_embedding(expr.iloc[:300])
    fig = plotting.sample_embedding_plot(emb, ann, color="truth", highlight=["S000", "missing"])
    titles = [ax.get_title() for ax in fig.axes]
    assert any("PCA" in t for t in titles) and any("UMAP" in t for t in titles)
    assert "PC1 (" in fig.axes[0].get_xlabel()
    numeric = ann.assign(score=np.arange(len(ann), dtype=float))
    _ok(plotting.sample_embedding_plot(emb, numeric, color="score"))
    _ok(plotting.sample_embedding_plot(emb))
    with pytest.raises(ValueError, match="missing"):
        plotting.sample_embedding_plot(emb, ann, color="nope")


def test_cell_embedding_plot(sc_cells):
    from tls_model.omicsqc import dimred

    emb = dimred.cell_embedding(sc_cells, n_pcs=5)
    emb.obs["total_counts"] = np.asarray(sc_cells.X.sum(axis=1)).ravel()
    emb.obs["is_flagged"] = emb.obs["truth"] != "cell"
    fig = plotting.cell_embedding_plot(emb, colors=["sample", "total_counts", "is_flagged"])
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert len(panels) == 6  # 2 bases x 3 colours
    _ok(plotting.cell_embedding_plot(emb, colors=["sample"], bases=("umap",)))
    with pytest.raises(ValueError, match="missing"):
        plotting.cell_embedding_plot(emb, colors=["nope"])
    with pytest.raises(KeyError, match="X_tsne"):
        plotting.cell_embedding_plot(emb, colors=["sample"], bases=("tsne",))


def test_highlight_accepts_pandas_index(bulk_counts):
    from tls_model.omicsqc import dimred

    expr, ann = bulk_counts
    flagged = pd.Index(["S000"])
    _ok(plotting.pca_scatter(expr.iloc[:200], highlight=flagged))
    emb = dimred.sample_embedding(expr.iloc[:200])
    _ok(plotting.sample_embedding_plot(emb, highlight=flagged))


@pytest.fixture()
def zero_inflated():
    """s1: 40 % non-zero, s2: 5 non-zero cells out of 100 (too few for a violin)."""
    rng = np.random.default_rng(1)
    hb = np.zeros(200)
    hb[:40] = rng.uniform(0.5, 5, 40)
    hb[100:105] = rng.uniform(0.5, 5, 5)
    return pd.DataFrame(
        {
            "pct_counts_hb": hb,
            "total_counts": rng.lognormal(7, 1, 200),
            "sample": ["s1"] * 100 + ["s2"] * 100,
        }
    )


def _axis(fig, label):
    return next(ax for ax in fig.axes if ax.get_label() == label)


def test_boil_plot_bar_shows_share_of_nonzero_cells(zero_inflated):
    fig = plotting.boil_plot(zero_inflated, columns=["pct_counts_hb", "total_counts"])

    hb_bars = _axis(fig, "pct_counts_hb:nonzero").containers[-1]
    umi_bars = _axis(fig, "total_counts:nonzero").containers[-1]
    assert [bar.get_height() for bar in hb_bars] == pytest.approx([40.0, 5.0])
    assert [bar.get_height() for bar in umi_bars] == pytest.approx([100.0, 100.0])


def test_boil_plot_skips_violin_for_groups_with_few_nonzero_cells(zero_inflated):
    fig = plotting.boil_plot(zero_inflated, columns=["pct_counts_hb"], min_nonzero=10)
    fig_all = plotting.boil_plot(zero_inflated, columns=["pct_counts_hb"], min_nonzero=3)

    def n_violins(figure):
        collections = _axis(figure, "pct_counts_hb:values").collections
        return sum(isinstance(c, PolyCollection) for c in collections)

    assert n_violins(fig) == 1
    assert n_violins(fig_all) == 2


def test_boil_plot_rejects_missing_columns(zero_inflated):
    with pytest.raises(ValueError, match="missing columns"):
        plotting.boil_plot(zero_inflated, columns=["nope"])
    with pytest.raises(ValueError, match="missing columns"):
        plotting.boil_plot(zero_inflated, columns=["pct_counts_hb"], groupby="nope")


def test_density_by_group_draws_one_curve_per_group(obs):
    fig = plotting.density_by_group(
        obs,
        columns=["total_counts", "pct_counts_mt"],
        log_x=("total_counts",),
        thresholds={"pct_counts_mt": 10},
    )

    umi_ax, mt_ax = fig.axes[:2]
    assert len(fig.axes) == 2
    assert umi_ax.get_xscale() == "log"
    assert len(umi_ax.get_lines()) == 2  # s1, s2
    assert len(mt_ax.get_lines()) == 3  # s1, s2 + threshold
    assert {t.get_text() for t in umi_ax.get_legend().get_texts()} == {"s1", "s2"}


def test_density_by_group_handles_constant_and_missing(obs):
    flat = obs.assign(pct_counts_hb=0.0)

    _ok(plotting.density_by_group(flat, columns=["pct_counts_hb"]))
    _ok(plotting.density_by_group(obs, columns=["pct_counts_mt"], groupby=None))
    with pytest.raises(ValueError, match="missing columns"):
        plotting.density_by_group(obs, columns=["nope"])
