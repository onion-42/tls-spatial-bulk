# GSE270678 + GSE270679 + GSE270680: gastric cancer, three assays, shared donors

| | |
|---|---|
| Source | GEO series GSE270678 (Visium), GSE270679 (bulk RNA-seq), GSE270680 (scRNA-seq, 10x 5') |
| Size | 72 Visium sections of 20 donors (0.74 GB), 16 bulk samples of 12 donors (0.04 GB), 77 scRNA-seq samples (3.1 GB) |
| Data | Visium: filtered 10x matrices + positions + image; bulk: RSEM per sample; scRNA: filtered 10x matrices (tumour, adjacent normal, lymph node, blood) |
| Label | **none for TLS**. Donor, stage, histological subtype, sampling location (core / in-between / edge), tissue |
| Role here | unlabelled holdout: QC of every assay; agreement of the TLS score between a Visium section and the bulk sample of the same donor |

Notebooks: `01_download.ipynb` (archives), `02_annotations.ipynb` (`annotations.tsv`, one `.h5ad` per section and
per scRNA sample, one bulk count table), `03_qc_spatial.ipynb`, `03_qc_bulk.ipynb`, `03_qc_scrna.ipynb` (executed
copies of the shared templates in `datasets/_templates/`).

Limits: no TLS label, so nothing here measures accuracy; bulk counts are RSEM expected counts rounded to integers;
the scRNA matrices are already filtered by Cell Ranger.
