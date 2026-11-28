"""Build `datasets/_templates/bulk_qc.ipynb` (never hand-write the .ipynb JSON).

    uv run python datasets/_templates/build_bulk_qc.py

The notebook is written without outputs; `papermill` replaces the cell tagged `parameters`.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "bulk_qc.ipynb"

TITLE = """# Bulk RNA-seq expression matrix QC

Quality control of one processed bulk expression matrix: matrix sanity, scale, negative values, library size and
gene coverage, per-sample expression distributions, PCA / UMAP outliers and low-correlation samples. The notebook
is executed unchanged on every dataset; only the papermill parameters differ.

**Input contract.** `counts_path` is a genes x samples table (`.tsv`, `.tsv.gz`, `.csv`, `.csv.gz`) whose first
column holds the gene identifier and whose remaining columns are samples. `counts_kind` says what the values are:
`"counts"` (raw integer counts, every check runs) or `"log2tpm"` (already log-scaled abundances, the checks that
need raw counts are skipped and listed). `metadata_path` is an optional sample table whose first column is the
sample id; `group_column` is an optional column of that table used to colour the embeddings.

**Outputs.** One table, `<out_dir>/<dataset>_bulk_qc_summary.tsv`, with one row per sample. Every figure stays
inline.
"""

PARAMETERS = '''dataset = ""  # dataset id, used in titles and in the output file name
counts_path = ""  # genes x samples table (.tsv, .tsv.gz, .csv, .csv.gz); first column = gene
counts_kind = ""  # "counts" (raw counts) or "log2tpm" (already log-scaled)
metadata_path = ""  # optional sample table; first column = sample id
group_column = ""  # optional column of the sample table used to colour the embeddings
out_dir = ""  # directory for the summary table
'''

SETUP = '''from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tls_model.omicsqc import bulk_qc, dimred, io, plotting

COUNTS_KINDS = ("counts", "log2tpm")

missing = [n for n in ("dataset", "counts_path", "counts_kind", "out_dir") if not str(globals()[n]).strip()]
if missing:
    raise ValueError(f"required parameter(s) not set: {', '.join(missing)}")
if counts_kind not in COUNTS_KINDS:
    raise ValueError(f"counts_kind must be one of {COUNTS_KINDS}, got {counts_kind!r}")

out_path = Path(out_dir)
out_path.mkdir(parents=True, exist_ok=True)
is_raw_counts = counts_kind == "counts"
skipped_checks = []
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 100
'''

LOAD = '''expr = io.read_table(counts_path)
annotation = io.read_table(metadata_path) if str(metadata_path).strip() else None
if annotation is not None:
    expr_t, annotation = io.to_common_samples([expr.T, annotation])
    expr = expr_t.T

color = group_column if annotation is not None and group_column in annotation else None
print(f"dataset={dataset} counts_kind={counts_kind} file={counts_path}")
print(f"matrix: {expr.shape[0]} genes x {expr.shape[1]} samples; colour column: {color or '(none)'}")
expr.iloc[:5, :5]
'''

SANITY = '''print("shape (genes, samples):", expr.shape)
print("duplicated gene ids:", int(expr.index.duplicated().sum()))
print("missing values:", int(expr.isna().sum().sum()))
expr = expr[~expr.index.duplicated()].dropna(how="all")
print("after dropping duplicated genes and all-missing rows:", expr.shape)
'''

LOG_SCALING = '''if is_raw_counts:
    log_check = bulk_qc.check_log_scaling(expr)
    print(log_check)
    expr_log = expr if log_check.is_log_scaled else np.log2(expr.clip(lower=0) + 1)
else:
    skipped_checks.append("log-scaling guess (the matrix is declared log2TPM)")
    expr_log = expr
    print("counts_kind='log2tpm': the matrix is used as is, no log transform applied")
'''

NEGATIVES = '''negatives = bulk_qc.count_negative_values(expr)
print(f"samples with at least one negative value: {int((negatives > 0).sum())} / {expr.shape[1]}")
negatives[negatives > 0]
'''

LIBRARY = '''if is_raw_counts:
    lib = bulk_qc.library_stats(expr)
    plotting.library_size_bar(lib)
    plt.show()
    display(lib.describe().round(1))
else:
    lib = None
    skipped_checks.append("library size / detected genes / top-50 share (needs raw counts)")
    print("skipped: library statistics need raw counts, the matrix is log2TPM")
'''

COVERAGE = '''print(f"genes zero in all samples: {bulk_qc.all_zero_gene_fraction(expr):.1f} %")
print(f"genes kept: {expr.shape[0]}")
'''

DISTRIBUTIONS = '''plotting.sample_distributions(expr_log, kind="box")
plt.show()
'''

DENSITIES = '''plotting.sample_distributions(expr_log, kind="kde")
plt.show()
'''

EMBEDDING_BEFORE = '''pca_flags = bulk_qc.pca_outliers(expr_log)
emb_before = dimred.sample_embedding(expr_log)
plotting.sample_embedding_plot(
    emb_before, annotation, color=color, highlight=pca_flags[pca_flags].index, title="Before QC"
)
plt.show()
print(f"PCA outliers: {', '.join(pca_flags[pca_flags].index) or 'none'}")
'''

CORRELATION = '''corr_flags = bulk_qc.low_correlation_samples(expr_log)
plotting.correlation_heatmap(expr_log)
plt.show()
print(f"low-correlation samples: {', '.join(corr_flags[corr_flags].index) or 'none'}")
'''

REPORT = '''report = bulk_qc.bulk_qc_report(expr)
print(f"flagged: {int(report['is_flagged'].sum())} / {len(report)} samples")
report[report["is_flagged"]]
'''

EMBEDDING_AFTER = '''keep = report.index[~report["is_flagged"]]
if len(keep) >= dimred.MIN_SAMPLES_EMBEDDING:
    plotting.sample_embedding_plot(
        dimred.sample_embedding(expr_log[keep]), annotation, color=color, title="After QC"
    )
    plt.show()
else:
    print(f"{len(keep)} sample(s) left: the embedding needs at least {dimred.MIN_SAMPLES_EMBEDDING}")
print(f"kept {len(keep)} / {expr.shape[1]} samples")
'''

OUTPUTS = '''summary = report.copy()
if lib is not None:
    summary = summary.join(lib)
summary.insert(0, "dataset", dataset)
summary.insert(1, "counts_kind", counts_kind)
if annotation is not None and color is not None:
    summary[color] = annotation.reindex(summary.index)[color]
summary.index.name = "sample"

summary_file = out_path / f"{dataset}_bulk_qc_summary.tsv"
summary.to_csv(summary_file, sep="\\t")
print("skipped checks:", "; ".join(skipped_checks) if skipped_checks else "none")
print(f"wrote {summary_file}")
summary.head()
'''

CELLS = [
    ("md", TITLE),
    ("md", "## Parameters\n\nSet by papermill; the defaults below are empty and only document the names. "
           "`dataset`, `counts_path`, `counts_kind` and `out_dir` are required and raise when left empty."),
    ("params", PARAMETERS),
    ("code", SETUP),
    ("md", "## Load the matrix\n\nCheck that the expected number of genes and samples was found. When a sample "
           "table is given, matrix and table are restricted to the samples they share, so a mismatch in sample "
           "ids shows up here as a smaller matrix."),
    ("code", LOAD),
    ("md", "## 1. Matrix sanity\n\nGenes must be in rows and samples in columns; transpose the table if the shape "
           "is the other way round. Duplicated gene ids (only the first is kept) and rows that are missing "
           "everywhere are dropped here, because every later check assumes one row per gene with real values."),
    ("code", SANITY),
    ("md", "## 2. Scale of the values\n\nRaw counts and TPM reach thousands; log2 values stay below about 20. The "
           "check takes the mean of every sample and calls the matrix log-scaled when all of them are small. A "
           "matrix with some samples on one scale and some on the other was stitched together and must be repaired "
           "before anything else: every cross-sample comparison would then measure the scale, not biology. All the "
           "distribution, PCA and correlation checks below run on the log2 matrix."),
    ("code", LOG_SCALING),
    ("md", "## 3. Negative values\n\nCounts and TPM can never be negative. Negative entries prove that the values "
           "were background-subtracted, z-scored or batch-corrected by the depositors; the log2 transform is "
           "undefined for them and such samples cannot be pooled with cohorts that still carry raw values."),
    ("code", NEGATIVES),
    ("md", "## 4. Library size and detected genes\n\nOne bar per sample, bar height = total counts. A sample with "
           "a library several times smaller or larger than the median, with far fewer detected genes, or with a "
           "large share of its reads in the 50 highest genes is a candidate outlier: a tiny library is noisy for "
           "most genes, and a huge or top-gene-dominated one points at PCR over-amplification, rRNA contamination "
           "or a different protocol. The check needs raw counts and is skipped for a log2TPM matrix."),
    ("code", LIBRARY),
    ("md", "## 5. Gene coverage\n\nThe share of genes that are zero in every sample. A high share means a targeted "
           "panel or aggressive filtering by the depositors, so genes you expect to score later may simply be "
           "absent from the table."),
    ("code", COVERAGE),
    ("md", "## 6. Expression distributions per sample\n\nOne boxplot per sample over all genes of the log2 matrix: "
           "box = 25th to 75th percentile, line = median, whiskers = 1.5 x IQR. After one shared normalisation all "
           "boxes should have similar medians and spreads. A box shifted up or down means a different scale or "
           "separate processing; a much narrower box means a failed library with many zeros and few detected "
           "genes."),
    ("code", DISTRIBUTIONS),
    ("md", "### Probability density per sample\n\nThe same values as a kernel density per sample (area under every "
           "curve = 1). The boxplot shows only median and quartiles; the density also shows the shape: the peak at "
           "zero (undetected genes) and the hump of expressed genes. A hump shifted left or right is a scale or "
           "normalisation difference; a taller peak at zero means fewer detected genes, i.e. a shallow or degraded "
           "library."),
    ("code", DENSITIES),
    ("md", "## 7. PCA / UMAP of the samples, PCA outliers\n\nLeft: PCA of the log2 matrix, one dot per sample, "
           "axes PC1 / PC2 with their share of variance. Right: UMAP of the same samples. Red circles mark the "
           "samples flagged by the outlier rule: PCA on all genes, then distance |PC - median| / (1.4826 x MAD) on "
           "each PC; samples beyond 6 MADs are removed and the PCA refitted until no new outlier appears. PCA is "
           "linear, so distances along PC1 / PC2 are meaningful, while UMAP keeps only local neighbourhoods: gaps "
           "and cluster sizes there are not interpretable, so read the PCA panel first. A dot far from every "
           "biological group carries more variance than whole groups of samples and hides the biology; check the "
           "sample table before removing it, because the single sample of a rare tissue also sits alone. Samples "
           "that separate by a technical variable rather than by biology indicate a batch effect."),
    ("code", EMBEDDING_BEFORE),
    ("md", "## 8. Low-correlation samples\n\nSpearman correlation between every pair of samples over all genes, "
           "clustered with average linkage; bright = high correlation. A sample is flagged when it correlates "
           "below 0.6 with at least half of the others. The ranking of genes is largely shared between human "
           "samples (housekeeping genes high, tissue-specific genes low), so a sample that does not share it is a "
           "failed library, a swapped file or another species; in the heatmap it is a dark row and column on a "
           "branch of its own."),
    ("code", CORRELATION),
    ("md", "## 9. Per-sample QC report\n\nThe three sample-level flags joined: any negative value, PCA outlier, "
           "low correlation. `is_flagged` is their OR, because each flag alone makes a sample incomparable with "
           "the rest."),
    ("code", REPORT),
    ("md", "## 10. PCA / UMAP after QC\n\nThe same two panels for the samples that passed. Genes, PCs and UMAP are "
           "refitted on the kept samples, so the axes are not comparable with the panels above. Without the "
           "outliers, PC1 / PC2 should now follow biology; if they still follow a technical variable, plan a batch "
           "correction or treat the batches separately."),
    ("code", EMBEDDING_AFTER),
    ("md", "## 11. Output\n\nOne row per sample with the flags of this notebook and, for raw counts, the library "
           "statistics. Written to `out_dir`; every figure stays inline."),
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
