"""Cell sources of the GSE271059 notebooks (glioma, bulk RNA-seq, TLS status per sample)."""

NAME = "gse271059_glioma"

DOWNLOAD = [
    ("md", """# GSE271059 (glioma, bulk RNA-seq): download

Bulk RNA-seq of glioma samples with a TLS status per sample, from the same project as the GeoMx series GSE271255
that is already a holdout of this model. Two supplementary files of the GEO series: raw counts (genes x samples)
and the sample table. Files go to `data/external/gse271059_glioma/raw/` (not committed). Re-running skips files that
are already complete."""),
    ("md", "## Files"),
    ("code", '''from tls_model import external

NAME = "gse271059_glioma"
RAW = ROOT / "data" / "external" / NAME / "raw"
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271059/suppl/"
FILES = ["GSE271059_raw_counts.csv.gz", "GSE271059_metadata.csv.gz"]

for name in FILES:
    print(external.fetch(BASE + name, RAW / name), name)'''),
    ("md", "## What was downloaded"),
    ("code", '''listing = external.file_listing(RAW)
print(f"{len(listing)} files, {listing['bytes'].sum() / 1e6:.1f} MB")
listing'''),
    ("code", '''counts = pd.read_csv(RAW / "GSE271059_raw_counts.csv.gz", index_col=0)
print("counts:", counts.shape[0], "genes x", counts.shape[1], "samples; integer counts:",
      bool((counts.iloc[:200] % 1 == 0).all().all()))
counts.iloc[:5, :4]'''),
]

ANNOTATIONS = [
    ("md", """# GSE271059 (glioma, bulk RNA-seq): annotations

One label per sample from the authors' sample table: `TLS_status` (TLS / control). The table also carries
`B_cell_aggregation`, which is the same split under another name (checked below). There is no maturity label.
Output: `data/external/gse271059_glioma/annotations.tsv`, one row per sample: `unit` = sample, `label` = the authors'
value, `tls_any` = 1 for TLS and 0 for control, `source`, plus patient and the covariates used by the QC notebook."""),
    ("md", "## Sample table"),
    ("code", '''from tls_model import external

NAME = "gse271059_glioma"
DATA = ROOT / "data" / "external" / NAME
meta = pd.read_csv(DATA / "raw" / "GSE271059_metadata.csv.gz")
print(meta.shape[0], "samples,", meta["Patient"].nunique(), "patients")
meta.drop(columns=["Sample_names", "Patient"]).describe(include="all").T[["count", "unique", "top", "freq"]]'''),
    ("md", "## Label\n\n`TLS_status` against `B_cell_aggregation`: every TLS sample is a B-cell-aggregation sample and the reverse."),
    ("code", '''cross = pd.crosstab(meta["TLS_status"], meta["B_cell_aggregation"])
assert (cross.to_numpy() > 0).sum() == 2, "TLS_status and B_cell_aggregation are no longer the same split"
cross'''),
    ("md", "## Annotation table"),
    ("code", '''LABELS = {"TLS": 1, "control": 0}
unknown = sorted(set(meta["TLS_status"]) - set(LABELS))
assert not unknown, f"unexpected TLS_status values: {unknown}"
annotations = pd.DataFrame({
    "unit": meta["Sample_names"], "label": meta["TLS_status"],
    "source": "authors' sample table, column TLS_status (GEO GSE271059)",
    "tls_any": meta["TLS_status"].map(LABELS), "patient": meta["Patient"], "idh_status": meta["IDH_status"],
    "primary_or_recurrent": meta["Primary_or_Recurrent"], "batch": meta["Batch"].astype(str), "sex": meta["Gender"],
})
counts = pd.read_csv(DATA / "raw" / "GSE271059_raw_counts.csv.gz", index_col=0, nrows=1)
missing = sorted(set(annotations["unit"]) ^ set(counts.columns))
assert not missing, f"samples differ between the count matrix and the sample table: {missing[:5]}"
path = external.write_annotations(DATA / "annotations.tsv", annotations)
print("wrote", path.relative_to(ROOT))'''),
    ("md", "## Counts per label"),
    ("code", '''summary = annotations.groupby("label").agg(samples=("unit", "size"), patients=("patient", "nunique"))
summary.loc["all"] = [len(annotations), annotations["patient"].nunique()]
summary'''),
    ("code", '''pd.crosstab(annotations["label"], annotations["idh_status"]).join(
    pd.crosstab(annotations["label"], annotations["primary_or_recurrent"]))'''),
]

NOTEBOOKS = {"01_download": DOWNLOAD, "02_annotations": ANNOTATIONS}
