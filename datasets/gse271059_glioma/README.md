# GSE271059: glioma, bulk RNA-seq

| | |
|---|---|
| Source | GEO series GSE271059 (supplementary files: raw counts, sample table) |
| Size | 64 samples of 62 patients, 2.3 MB |
| Data | bulk RNA-seq, raw gene counts (gene symbols) |
| Label | `TLS_status` per sample, by the authors: TLS 45, control 19. No maturity label. |
| Related | same project as the GeoMx series GSE271255, already a holdout of this model |
| Role here | bulk holdout for the head "any TLS"; never used for the gene filter, HVG or any fit |

Notebooks: `01_download.ipynb` (files), `02_annotations.ipynb` (one row per sample -> `annotations.tsv`),
`03_qc_bulk.ipynb` (executed copy of `datasets/_templates/bulk_qc.ipynb`).

Limits: the label is a sample-level call by the authors of the series, not a pathologist read organised by this
project; `B_cell_aggregation` in the sample table is the same split under another name; two patients have two
samples each, so metrics must resample patients, not samples.
