"""Quality control for bulk and single-cell transcriptomics.

Modules
-------
io
    Readers for count matrices, 10x outputs and GEO series matrices.
sc_metrics
    Per-cell QC metrics and MAD-based low-quality cell flags.
droplets
    Barcode-rank knee and empty-droplet calling.
doublets
    Per-sample Scrublet wrapper.
ambient
    Per-sample ambient RNA estimation with DecontX.
dimred
    PCA elbow, PCA / UMAP of samples (bulk, pseudobulk) and of cells.
tcr
    Single-cell TCR / BCR contig QC (10x Cell Ranger VDJ).
bulk_qc
    Bulk expression matrix QC (log scaling, outliers, correlation).
plotting
    Matplotlib / seaborn figures for every check.
synthetic
    Small synthetic datasets for tests and demos.
"""

from tls_model.omicsqc import (
    ambient,
    bulk_qc,
    dimred,
    doublets,
    droplets,
    io,
    plotting,
    sc_metrics,
    synthetic,
    tcr,
)

__all__ = [
    "ambient",
    "bulk_qc",
    "dimred",
    "doublets",
    "droplets",
    "io",
    "plotting",
    "sc_metrics",
    "synthetic",
    "tcr",
]

__version__ = "0.1.0"
