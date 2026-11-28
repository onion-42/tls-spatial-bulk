"""Build `datasets/_templates/scrna_qc.ipynb` (never hand-write the .ipynb JSON).

    uv run python datasets/_templates/build_scrna_qc.py

The notebook is written without outputs; `papermill` replaces the cell tagged `parameters`.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "scrna_qc.ipynb"

TITLE = """# Single-cell / single-nucleus RNA-seq matrix QC

Quality control of one single-cell dataset: raw-count sanity, per-cell UMI / gene / mitochondrial / ribosomal /
haemoglobin metrics, empty droplets (barcode-rank knee), per-sample MAD filters, doublets (Scrublet, per sample),
ambient RNA (DecontX, per sample) and the PCA elbow. The notebook is executed unchanged on every dataset; only the
papermill parameters differ.

**Input contract.** `input_glob` matches 10x `.h5` or `.h5ad` count files, one file per sample; the sample id is
the file name without its suffixes and is written to `obs["sample"]`, barcodes are prefixed with it. `X` must hold
raw integer UMI counts and `var_names` gene symbols, because every check below assumes raw counts. Set
`modality="nucleus"` for single-nucleus data: nuclei carry almost no mitochondrial transcripts, so the hard
mitochondrial ceiling drops from 20 % to 5 %. `max_cells_per_sample` subsamples every sample with a fixed seed
before the doublet and ambient steps, which are the slow ones; `0` keeps all cells.

**Before you start, read the methods of the paper.** Sorted or enriched tissue (CD45+ only, for example) is
missing cell types by design, not by failure. Droplet protocols have UMIs; plate protocols do not, so the
raw-count check does not apply to them as is. Dissociation also loses fragile cell types, so a cell type that is
rare here is not necessarily rare in the tissue.

**Outputs.** One table, `<out_dir>/<dataset>_scrna_qc_summary.tsv`, with one row per sample. Every figure stays
inline.
"""

PARAMETERS = '''dataset = ""  # dataset id, used in titles and in the output file name
input_glob = ""  # glob matching 10x .h5 or .h5ad files; one file = one sample
modality = "cell"  # "cell" for scRNA-seq, "nucleus" for snRNA-seq (lower mitochondrial ceiling)
max_cells_per_sample = 0  # optional cap per sample before the doublet / ambient steps; 0 = keep all
out_dir = ""  # directory for the summary table
'''

SETUP = '''from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tls_model.omicsqc import ambient, dimred, doublets, droplets, io, plotting, sc_metrics

missing = [n for n in ("dataset", "input_glob", "out_dir") if not str(globals()[n]).strip()]
if missing:
    raise ValueError(f"required parameter(s) not set: {', '.join(missing)}")
if modality not in sc_metrics.MODALITY_DEFAULTS:
    raise ValueError(f"modality must be one of {sorted(sc_metrics.MODALITY_DEFAULTS)}, got {modality!r}")

SAMPLE_KEY = io.SAMPLE_OBS
MIN_COUNTS_FOR_KNEE = 10  # barcodes below this are ignored when looking for the knee
QC_MAIN = ["total_counts", "n_genes_by_counts", "pct_counts_mt"]
QC_COMPOSITION = ["pct_counts_ribo", "pct_counts_hb", "pct_counts_in_top_20_genes"]
LOG_X = ("total_counts", "n_genes_by_counts")

out_path = Path(out_dir)
out_path.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 100
'''

LOAD = '''paths = io.resolve_glob(input_glob)
adata = io.read_10x_files(paths)
funnel = {"loaded barcodes": adata.n_obs}

print(f"dataset={dataset} modality={modality} files={len(paths)}")
print(f"{adata.n_obs} barcodes x {adata.n_vars} genes")
print(adata.obs[SAMPLE_KEY].value_counts().sort_index().to_string())
'''

RAW_CHECK = '''raw_check = sc_metrics.check_raw_counts(adata)
print(raw_check.message)
if not raw_check.is_integer or raw_check.has_negative:
    raise ValueError("this QC needs raw UMI counts; find the raw matrix or re-quantify from FASTQ")
'''

METRICS = '''adata = sc_metrics.compute_qc_metrics(adata)
plotting.density_by_group(adata.obs, columns=QC_MAIN, groupby=SAMPLE_KEY, log_x=LOG_X)
plt.show()
'''

COMPOSITION = '''plotting.density_by_group(adata.obs, columns=QC_COMPOSITION, groupby=SAMPLE_KEY)
plt.show()
'''

COUNTS_VS_GENES = '''plotting.counts_vs_genes(adata.obs, color="pct_counts_mt")
plt.show()
'''

KNEE = '''ranks = droplets.barcode_rank(adata)
if droplets.looks_prefiltered(adata):
    print("matrix looks pre-filtered by the depositors: knee not used, all barcodes kept")
    plotting.knee_plot(ranks)
else:
    knee = droplets.find_knee(ranks, min_counts=MIN_COUNTS_FOR_KNEE)
    print(knee)
    plotting.knee_plot(ranks, knee_counts=knee.knee_counts)
    adata = droplets.call_empty_droplets(adata, knee=knee)
    adata = adata[adata.obs["is_cell"]].copy()
plt.show()
funnel["after empty-droplet removal"] = adata.n_obs
print(f"{adata.n_obs} barcodes left")
'''

LOW_QUALITY = '''adata = sc_metrics.flag_low_quality(adata, modality=modality, groupby=SAMPLE_KEY)
print("thresholds:", adata.uns["qc_thresholds"])
flag_cols = ["outlier_counts", "outlier_genes", "outlier_top20", "outlier_mt", "below_min"]
adata.obs[flag_cols + ["low_quality"]].sum()
'''

BOIL_MAIN = '''plotting.boil_plot(adata.obs, columns=QC_MAIN, groupby=SAMPLE_KEY)
plt.show()
'''

BOIL_COMPOSITION = '''plotting.boil_plot(adata.obs, columns=QC_COMPOSITION, groupby=SAMPLE_KEY)
plt.show()
'''

SUMMARY_BEFORE = '''sc_metrics.qc_summary(adata, groupby=SAMPLE_KEY).round(1)
'''

CELLS_BEFORE = '''emb_before = dimred.cell_embedding(adata)
plotting.cell_embedding_plot(
    emb_before, colors=[SAMPLE_KEY, "total_counts", "pct_counts_mt", "low_quality"]
)
plt.show()
'''

PSEUDOBULK_BEFORE = '''pb_before = dimred.pseudobulk(adata, groupby=SAMPLE_KEY)
if pb_before.shape[1] >= dimred.MIN_SAMPLES_EMBEDDING:
    plotting.sample_embedding_plot(
        dimred.sample_embedding(pb_before),
        sc_metrics.qc_summary(adata, groupby=SAMPLE_KEY),
        color="pct_low_quality",
        title="Pseudobulk before QC",
    )
    plt.show()
else:
    print(f"{pb_before.shape[1]} sample(s): the pseudobulk embedding needs at least "
          f"{dimred.MIN_SAMPLES_EMBEDDING}")
'''

DROP_LOW_QUALITY = '''adata = adata[~adata.obs["low_quality"]].copy()
funnel["after low-quality removal"] = adata.n_obs
max_mt = sc_metrics.MODALITY_DEFAULTS[modality].max_pct_mt
plotting.density_by_group(
    adata.obs, columns=QC_MAIN, groupby=SAMPLE_KEY, log_x=LOG_X, thresholds={"pct_counts_mt": max_mt}
)
plt.show()
'''

SUBSAMPLE = '''if max_cells_per_sample and max_cells_per_sample > 0:
    rng = np.random.default_rng(0)
    keep = []
    for name, idx in adata.obs.groupby(SAMPLE_KEY, observed=True).indices.items():
        chosen = idx if len(idx) <= max_cells_per_sample else rng.choice(
            idx, size=max_cells_per_sample, replace=False
        )
        keep.extend(sorted(chosen))
        print(f"{name}: kept {len(chosen)} of {len(idx)} cells")
    adata = adata[adata.obs_names[sorted(keep)]].copy()
    funnel["after subsampling"] = adata.n_obs
    print(f"subsampled to {adata.n_obs} cells in total (seed 0)")
else:
    print("max_cells_per_sample not set: all cells kept")
'''

DOUBLETS = '''adata = doublets.run_scrublet(adata, groupby=SAMPLE_KEY)
plotting.doublet_score_hist(adata.obs, groupby=SAMPLE_KEY)
plt.show()
adata.obs.groupby(SAMPLE_KEY, observed=True)["predicted_doublet"].agg(["sum", "mean"]).round(3)
'''

DROP_DOUBLETS = '''adata = adata[~adata.obs["predicted_doublet"]].copy()
funnel["after doublet removal"] = adata.n_obs
print(f"{adata.n_obs} cells left")
'''

AMBIENT = '''adata = ambient.run_decontx(adata, groupby=SAMPLE_KEY)
plotting.density_by_group(
    adata.obs, columns=[ambient.CONTAMINATION_KEY], groupby=SAMPLE_KEY, log_x=()
)
plt.show()
(100 * adata.obs.groupby(SAMPLE_KEY, observed=True)[ambient.CONTAMINATION_KEY].describe()).round(1)[
    ["mean", "25%", "50%", "75%", "max"]
]
'''

REMOVED_GENES = '''ambient.removed_genes(adata, top=15).round(1)
'''

ELBOW = '''adata_pca = dimred.run_pca(adata)
elbow = dimred.pca_elbow(adata_pca)
print("suggested number of PCs:", elbow.n_pcs)
plotting.pca_elbow_plot(elbow.variance_ratio, n_pcs=elbow.n_pcs)
plt.show()
'''

CELLS_AFTER = '''emb_after = dimred.cell_embedding(adata, n_pcs=elbow.n_pcs)
after_colors = [SAMPLE_KEY, "total_counts", "pct_counts_mt", ambient.CONTAMINATION_KEY]
plotting.cell_embedding_plot(emb_after, colors=after_colors)
plt.show()
'''

PSEUDOBULK_AFTER = '''pb_after = dimred.pseudobulk(adata, groupby=SAMPLE_KEY)
if pb_after.shape[1] >= dimred.MIN_SAMPLES_EMBEDDING:
    plotting.sample_embedding_plot(
        dimred.sample_embedding(pb_after),
        sc_metrics.qc_summary(adata, groupby=SAMPLE_KEY),
        color="n_cells",
        title="Pseudobulk after QC",
    )
    plt.show()
else:
    print(f"{pb_after.shape[1]} sample(s): the pseudobulk embedding needs at least "
          f"{dimred.MIN_SAMPLES_EMBEDDING}")
'''

FUNNEL = '''funnel_table = pd.Series(funnel, name="cells").to_frame()
funnel_table["kept_%"] = (100 * funnel_table["cells"] / funnel_table["cells"].iloc[0]).round(1)
funnel_table
'''

OUTPUTS = '''summary = sc_metrics.qc_summary(adata, groupby=SAMPLE_KEY)
summary.insert(0, "dataset", dataset)
summary.insert(1, "modality", modality)
summary["n_pcs_elbow"] = elbow.n_pcs
summary.index.name = "sample"

summary_file = out_path / f"{dataset}_scrna_qc_summary.tsv"
summary.to_csv(summary_file, sep="\\t")
print(f"wrote {summary_file}")
summary.round(2)
'''

CELLS = [
    ("md", TITLE),
    ("md", "## Parameters\n\nSet by papermill; the defaults below are empty and only document the names. "
           "`dataset`, `input_glob` and `out_dir` are required and raise when left empty."),
    ("params", PARAMETERS),
    ("code", SETUP),
    ("md", "## Load the samples\n\nOne file is one sample. Check that the expected number of files was found and "
           "that the barcode counts per sample look plausible; a wrong `input_glob` shows up here as a missing "
           "sample."),
    ("code", LOAD),
    ("md", "## 1. Are these raw UMI counts?\n\nThe stored values of `X` are inspected: integer and non-negative = "
           "raw counts, small non-integers = log-transformed, negatives = scaled or corrected. Every step below "
           "assumes raw integer counts, and many public uploads contain normalised values instead, so the "
           "notebook stops rather than produce meaningless metrics."),
    ("code", RAW_CHECK),
    ("md", "## 2. Per-cell QC metrics\n\nGenes are marked mitochondrial (`MT-`), ribosomal (`RPS` / `RPL`) or "
           "haemoglobin (`HB[ABDEGMQZ]`) by symbol prefix, then per barcode: `total_counts` (UMIs), "
           "`n_genes_by_counts` (genes with at least one UMI), `pct_counts_<group>` and "
           "`pct_counts_in_top_20_genes` (library complexity). The plot is a kernel density of each metric, one "
           "curve per sample (area under every curve = 1, so samples of different size are comparable): total "
           "UMIs and detected genes on a log axis, then the mitochondrial share.\n\nLook for a main peak of "
           "cells, a second peak at very low UMIs (empty droplets), a long tail of high mitochondrial share "
           "(damaged cells whose cytoplasm leaked out) and the same shape in every sample. Two peaks are not "
           "always an artefact: red blood cells and platelets express very few genes, neurons and embryonic cells "
           "many, so check which cell types sit in each mode before cutting between them."),
    ("code", METRICS),
    ("md", "### Library composition\n\nRibosomal share, haemoglobin share and the top-20-gene share. Ribosomal "
           "protein genes are housekeeping genes, so a barcode where they make up most of the UMIs deserves a "
           "look; haemoglobin is zero in most cells (its density is a spike at zero, the boil plot below reads it "
           "properly) and flags red-cell contamination, which is expected in blood and liver."),
    ("code", COMPOSITION),
    ("md", "### UMIs vs detected genes\n\nOne dot per barcode, both axes log, colour = mitochondrial share. "
           "Intact cells of one type form a tight diagonal band, because the gene count follows the depth. Bright "
           "dots with few UMIs at the lower left are damaged cells or empty droplets; dots above the band carry "
           "more genes than their depth predicts and may be doublets; dots far below the band have many UMIs from "
           "very few genes (a red blood cell, or a low-complexity library)."),
    ("code", COUNTS_VS_GENES),
    ("md", "## 3. Empty droplets: barcode-rank knee\n\nBarcodes ranked by UMI count: real cells form a plateau, "
           "empty droplets with ambient RNA form a long tail, and the sharp drop between them is the knee. On "
           "log10(rank) vs log10(UMIs) the bend is located automatically and the threshold is placed at the "
           "steepest drop before it, i.e. where the cell plateau ends; barcodes above it are kept.\n\nLook for a "
           "clear cliff: real cells carry 10-100x more RNA than the ambient background, so they separate cleanly. "
           "A gradual slope with no cliff means cells and empties blend (low viability, poor recovery, a clogged "
           "channel) and any threshold will mix them. If the depositors uploaded an already filtered matrix the "
           "tail is gone and the knee is meaningless, so only the plot is shown. Ambient RNA that remains inside "
           "real cells is handled further down."),
    ("code", KNEE),
    ("md", "## 4. Low-quality cells: per-sample MAD filters\n\nFixed thresholds do not transfer between datasets, "
           "so outliers are called within each sample as values more than 5 median absolute deviations from that "
           "sample's median (log UMIs, log genes, top-20 share), plus a hard mitochondrial ceiling that depends "
           "on the modality (20 % for cells, 5 % for nuclei) and a floor of 500 UMIs / 200 genes. A cell is "
           "`low_quality` when any flag fires.\n\nFlagged cells should sit in the tails of the distributions "
           "above. If one sample loses far more cells than the others, inspect it before trusting the rest of its "
           "data: MAD thresholds adapt to each sample, so a sample whose median cell is already damaged is only "
           "caught by the hard ceiling."),
    ("code", LOW_QUALITY),
    ("md", "### QC metrics per sample (boil plot)\n\nUpper panel: one violin per sample over the non-zero values "
           "only, with the individual cells as dots. Lower panel: the share of cells with a non-zero value "
           "(coloured bar) against all cells (grey bar = 100 %). A metric that is zero in most cells (haemoglobin "
           "share, a marker gene) would put almost all of a plain violin's width at zero, so that two samples "
           "with 5 % and 40 % non-zero cells look identical; splitting the two questions (how many cells, and how "
           "much in those cells) keeps both readable. For metrics without zeros the bar is full and the plot "
           "reads as a violin.\n\nLook for similar shapes and bar heights across samples. Much lower UMIs mean "
           "poor capture or shallow sequencing; a mitochondrial distribution shifted up means dissociation stress "
           "or a long delay before loading; two modes in UMIs mean a mixture of debris and cells; a tall "
           "haemoglobin bar means red-cell contamination. Modest shifts between different tissues are biology, "
           "not failure."),
    ("code", BOIL_MAIN),
    ("code", BOIL_COMPOSITION),
    ("md", "### Per-sample summary before filtering\n\nCell numbers, medians and the share flagged `low_quality`, "
           "one row per sample."),
    ("code", SUMMARY_BEFORE),
    ("md", "### Cells on PCA / UMAP before filtering\n\nOn a copy of the raw counts: normalise each cell to "
           "10,000 UMIs, log1p, 2000 highly variable genes, PCA, the number of PCs at the elbow of the variance "
           "curve, a 15-nearest-neighbour graph on those PCs, then UMAP; the counts themselves are not changed. "
           "PCA is linear, so distances along PC1 / PC2 mean something, while UMAP keeps only local "
           "neighbourhoods, so cluster sizes and the gaps between clusters are not interpretable.\n\nFlagged "
           "cells should form their own small islands or sit at the edges of clusters, because damaged cells "
           "group by mitochondrial content and empties by their ambient profile rather than by cell type. If a "
           "whole cluster of otherwise normal cells is flagged, the filter may be cutting a real cell type with "
           "naturally low RNA or high mitochondrial content. Within a cell-type cluster the samples should mix; a "
           "cluster made of one sample is a batch effect or a sample-specific population."),
    ("code", CELLS_BEFORE),
    ("md", "### Samples (pseudobulk) before filtering\n\nRaw counts of all cells of a sample summed per gene, "
           "then CPM and log2, then the same embedding as for bulk data; one dot per sample, coloured by the "
           "share of its cells flagged `low_quality`. A sample far from the others with a high share is dominated "
           "by damaged and empty barcodes, so its summed profile reflects mitochondrial and ambient genes rather "
           "than the tissue."),
    ("code", PSEUDOBULK_BEFORE),
    ("md", "### Remove the low-quality cells and re-check\n\nThe same per-sample densities for the remaining "
           "cells, with the mitochondrial ceiling as a dashed line. Expect no cells to the right of the line, the "
           "low-UMI peak gone, and one hump per sample at a similar position."),
    ("code", DROP_LOW_QUALITY),
    ("md", "### Optional subsampling\n\nThe doublet and ambient steps are the slow ones, and both work per "
           "sample. `max_cells_per_sample` caps every sample with a fixed seed so that a large dataset still runs "
           "in reasonable time; the number of cells kept per sample is printed. Leave it at `0` whenever you can, "
           "because subsampling lowers the power of both methods."),
    ("code", SUBSAMPLE),
    ("md", "## 5. Doublets (Scrublet, per sample)\n\nTwo cells captured in one droplet look like a hybrid cell "
           "type. Scrublet simulates artificial doublets by adding the counts of random pairs of observed cells, "
           "embeds real and simulated cells together and scores each barcode by how enriched simulated doublets "
           "are among its neighbours; the call threshold is placed automatically between the two modes of the "
           "simulated distribution. It runs per sample, because doublets only form within one channel, and on raw "
           "counts; the expected rate is about 0.8 % per 1000 recovered cells, and samples with fewer than 100 "
           "cells are skipped.\n\nExpect a bimodal score histogram and roughly 1-10 % predicted doublets per "
           "sample. A rate far above the expectation for the cell number means an overloaded channel or cell "
           "clumps; a unimodal histogram means the automatic threshold is unreliable and the calls should not be "
           "trusted."),
    ("code", DOUBLETS),
    ("code", DROP_DOUBLETS),
    ("md", "## 6. Ambient RNA (DecontX, per sample)\n\nCells that lyse during dissociation release their RNA into "
           "the suspension; this ambient soup is captured in every droplet, so each cell carries a few percent of "
           "transcripts that are not its own. Each sample is clustered on its own and every cell is modelled as a "
           "mixture of its own cluster's profile and the profiles of the other clusters of that sample; the "
           "fitted weight of the second profile is the estimated contamination, and the corrected counts are "
           "stored in a separate layer. Nothing is removed here: `X` keeps the raw counts and no cell is "
           "dropped.\n\nExpect a peak at a few percent in every sample; solid tissues usually give more ambient "
           "RNA than blood. A density shifted far to the right means many cells lysed before loading (harsh "
           "dissociation, a long wait, a freeze-thaw cycle); its marker genes are blurred and an uncorrected "
           "comparison with clean samples would report the soup genes as differentially expressed.\n\n**Limits.** "
           "The method only sees contamination coming from *other clusters of the same sample*: soup made of the "
           "cell's own type cannot be told from native RNA, so the estimate is a lower bound. The reverse error "
           "also exists, real low-level expression of another cluster's marker gene is removed as if it were "
           "soup, and the result depends on the clustering, so a sample with a single cluster is skipped."),
    ("code", AMBIENT),
    ("md", "### Which genes are the soup?\n\nPer gene, the raw counts, the counts removed by the correction and "
           "their ratio. The top genes should be the abundant transcripts of the dominant or most fragile cell "
           "type of the tissue (haemoglobin in blood, albumin and apolipoproteins in liver, immunoglobulins near "
           "plasma cells). If marker genes of a cell type you care about lose most of their counts inside that "
           "cell type, the clustering split or merged it wrongly and the corrected layer should not be used for "
           "that type."),
    ("code", REMOVED_GENES),
    ("md", "## 7. PCA elbow\n\nExplained variance ratio per principal component; the dashed line marks the "
           "component after which further PCs add little. Use this number for the neighbour graph, UMAP and "
           "clustering in the downstream analysis."),
    ("code", ELBOW),
    ("md", "## 8. Cells and samples after QC\n\nThe same embedding as before filtering, now on the cells that "
           "passed every step and with the elbow number of PCs, coloured by sample, depth, mitochondrial share "
           "and estimated contamination.\n\nExpect compact clusters that match cell types, with every sample "
           "present in each shared type, and the low-UMI / high-mitochondrial islands and doublet bridges gone. A "
           "cluster still driven by mitochondrial share or by one sample needs a closer look: the filters left a "
           "technical population or a batch effect that would later masquerade as a cell type."),
    ("code", CELLS_AFTER),
    ("md", "### Samples (pseudobulk) after QC\n\nOne dot per sample, coloured by the number of cells kept. "
           "Samples should group by biology rather than by library size or processing batch. A pseudobulk made of "
           "few cells is noisy and dominated by the cell types that happened to survive, and pseudobulk profiles "
           "also depend on cell-type composition, so check the cell embedding above before calling a distant "
           "sample an outlier."),
    ("code", PSEUDOBULK_AFTER),
    ("md", "## 9. Cell funnel\n\nCells left after each step and the share of the loaded barcodes they represent. "
           "A step that removes most of the barcodes tells you which failure dominates this dataset."),
    ("code", FUNNEL),
    ("md", "## 10. Output\n\nOne row per sample with the QC metrics of this notebook, written to `out_dir`; every "
           "figure stays inline."),
    ("code", OUTPUTS),
]


def build() -> Path:
    cells = []
    for kind, source in CELLS:
        if kind == "md":
            cells.append(new_markdown_cell(source.strip()))
        elif kind == "params":
            cell = new_code_cell(source.strip())
            cell.metadata["tags"] = ["parameters"]
            cells.append(cell)
        else:
            cells.append(new_code_cell(source.strip()))
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbformat.write(notebook, OUT)
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
