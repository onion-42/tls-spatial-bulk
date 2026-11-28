"""Cell sources of the gastric notebooks (GSE270678 Visium, GSE270679 bulk, GSE270680 scRNA-seq; shared donors)."""

DOWNLOAD = [
    ("md", """# Gastric cancer, GSE270678 + GSE270679 + GSE270680: download

Three GEO series of one project with shared donors: 72 Visium sections (GSE270678), 16 bulk RNA-seq samples
(GSE270679) and 77 scRNA-seq samples (GSE270680). Each series is one `_RAW.tar` archive; it is downloaded to
`data/external/gse270678_gastric/raw/` and unpacked into a folder per series (not committed). Re-running skips
what is already complete.

GEO is slow from some networks; the archives can be downloaded on any machine and copied to the same folder."""),
    ("md", "## Archives"),
    ("code", '''from tls_model import external

NAME = "gse270678_gastric"
RAW = ROOT / "data" / "external" / NAME / "raw"
SERIES = {"GSE270678": "Visium", "GSE270679": "bulk RNA-seq", "GSE270680": "scRNA-seq"}

for series, kind in SERIES.items():
    archive = RAW / f"{series}_RAW.tar"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:6]}nnn/{series}/suppl/{series}_RAW.tar"
    print(series, kind, "download:", external.fetch(url, archive), "| unpack:", external.extract(archive, RAW / series))'''),
    ("md", "## What was downloaded"),
    ("code", '''listing = external.file_listing(RAW)
listing["series"] = listing["file"].str.split("/").str[0]
listing["kind"] = listing["file"].str.replace(r"^.*GSM\\d+_[^_]+_", "", regex=True)
listing.loc[listing["file"].str.endswith("_RAW.tar"), "kind"] = "archive"
summary = listing.groupby(["series", "kind"]).agg(files=("file", "size"), megabytes=("bytes", lambda b: round(b.sum() / 1e6, 1)))
print(f"{len(listing)} files, {listing['bytes'].sum() / 1e9:.2f} GB")
summary'''),
    ("md", "## Samples per series\n\nFile names are `<GSM>_<sample>_<file>`; the sample name starts with the donor (`D01`, `D09`, ...)."),
    ("code", '''files = listing[~listing["file"].str.endswith("_RAW.tar")].copy()
files["sample"] = files["file"].str.extract(r"GSM\\d+_([^_]+)_")[0]
files["donor"] = files["sample"].str.extract(r"^(D\\d+)")[0]
per_series = files.groupby("series").agg(samples=("sample", "nunique"), donors=("donor", "nunique"))
per_series["assay"] = per_series.index.map(SERIES)
per_series'''),
]


ANNOTATIONS = [
    ("md", """# Gastric cancer, GSE270678 + GSE270679 + GSE270680: annotations and per-sample files

These series carry **no TLS label**: GEO gives donor, stage, histological subtype and the sampling location in the
tumour (core, in-between, edge). The dataset is used without labels: QC of all three assays and the agreement of the
model's TLS score between a Visium section and the bulk sample of the same donor and location.

This notebook (1) builds `annotations.tsv`, one row per sample of the three series, from the GEO series matrices;
(2) writes one `.h5ad` per Visium section (raw counts of in-tissue spots, pixel coordinates) and one per scRNA-seq
sample, as the shared QC templates expect; (3) joins the bulk files into one genes x samples count table."""),
    ("md", "## Sample tables from the GEO series matrices"),
    ("code", '''import gzip

from tls_model import external

NAME = "gse270678_gastric"
DATA = ROOT / "data" / "external" / NAME
RAW = DATA / "raw"
SERIES = {"GSE270678": "visium", "GSE270679": "bulk", "GSE270680": "scrna"}


def series_samples(series: str) -> pd.DataFrame:
    """One row per GSM of a series matrix: accession, title and every `key: value` characteristic."""
    path = RAW / f"{series}_series_matrix.txt.gz"
    external.fetch(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:6]}nnn/{series}/matrix/{path.name}", path)
    fields: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            key, *values = line.rstrip("\\n").split("\\t")
            values = [v.strip('"') for v in values]
            if key in ("!Sample_geo_accession", "!Sample_title"):
                fields[key.removeprefix("!Sample_")] = values
            elif key == "!Sample_characteristics_ch1":
                name = values[0].split(": ", 1)[0].strip().lower().replace(" ", "_")
                fields[name] = [v.split(": ", 1)[-1] for v in values]
    return pd.DataFrame(fields).assign(series=series, assay=SERIES[series])


samples = pd.concat([series_samples(s) for s in SERIES], ignore_index=True)
samples.groupby("assay").size()'''),
    ("md", "## Sample names\n\nFiles are named `<GSM>_<sample>_<file>`; the sample name (`D01T2`, `D02N`, ...) links a GSM to its files."),
    ("code", '''files = external.file_listing(RAW)
files = files[~files["file"].str.endswith((".tar", ".txt.gz")) | files["file"].str.contains("_B_counts")]
names = files["file"].str.extract(r"(GSM\\d+)_([^_/]+)_")
sample_names = names.dropna().drop_duplicates().set_axis(["geo_accession", "sample"], axis=1)
samples = samples.merge(sample_names, on="geo_accession", how="left", validate="one_to_one")
assert samples["sample"].notna().all(), samples.loc[samples["sample"].isna(), "geo_accession"].tolist()
samples["donor"] = samples["subject_id"].fillna(samples.get("cell_type")).str.replace("Donor ", "D", regex=False)
samples[["series", "geo_accession", "sample", "donor", "title"]].head()'''),
    ("md", "## Annotation table"),
    ("code", '''annotations = pd.DataFrame({
    "unit": samples["assay"] + ":" + samples["sample"], "label": pd.NA,
    "source": "no TLS label; donor, stage, subtype and location from the GEO series matrix",
    "assay": samples["assay"], "sample": samples["sample"], "geo_accession": samples["geo_accession"],
    "donor": samples["donor"], "stage": samples["stage"], "subtype": samples["subtype"],
    "location": samples.get("sampling_location"), "tissue": samples["tissue"],
})
path = external.write_annotations(DATA / "annotations.tsv", annotations)
print("wrote", path.relative_to(ROOT))
pd.crosstab(annotations["donor"], annotations["assay"]).T'''),
    ("md", "Donors with both a Visium section and a bulk sample (the pairs for the agreement check):"),
    ("code", '''by_assay = annotations.groupby("assay")["donor"].apply(set)
paired = sorted(by_assay["visium"] & by_assay["bulk"])
print(len(paired), "donors with Visium and bulk:", paired)'''),
    ("md", "## Visium sections -> one `.h5ad` each\n\nRaw counts of in-tissue spots; `obsm['spatial']` = full-resolution pixel (x, y)."),
    ("code", '''import anndata as ad
import scanpy as sc

H5AD = DATA / "h5ad_visium"
H5AD.mkdir(parents=True, exist_ok=True)
visium = samples[samples["assay"] == "visium"]
built = 0
for row in visium.itertuples():
    out = H5AD / f"{row.sample}.h5ad"
    if out.exists():
        continue
    prefix = RAW / "GSE270678" / f"{row.geo_accession}_{row.sample}"
    adata = sc.read_10x_h5(f"{prefix}_filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()
    positions = pd.read_csv(f"{prefix}_tissue_positions_list.csv.gz", header=None, index_col=0,
                            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
    adata = adata[adata.obs_names.isin(positions.index[positions["in_tissue"] == 1])].copy()
    adata.obsm["spatial"] = positions.loc[adata.obs_names, ["pxl_col", "pxl_row"]].to_numpy(dtype=float)
    adata.obs = adata.obs.assign(section=row.sample, donor=row.donor, location=row.sampling_location)
    adata.write_h5ad(out, compression="gzip")
    built += 1
print(f"built {built}, total {len(list(H5AD.glob('*.h5ad')))} of {len(visium)} sections")'''),
    ("md", "## scRNA-seq samples -> one `.h5ad` each\n\nGEO gives the filtered matrices (cells already called by Cell Ranger), so the empty-droplet step of the QC template has little to remove."),
    ("code", '''H5AD_SC = DATA / "h5ad_scrna"
H5AD_SC.mkdir(parents=True, exist_ok=True)
scrna = samples[samples["assay"] == "scrna"]
built = 0
for row in scrna.itertuples():
    out = H5AD_SC / f"{row.sample}.h5ad"
    if out.exists():
        continue
    prefix = f"{row.geo_accession}_{row.sample}_"
    adata = sc.read_10x_mtx(RAW / "GSE270680", var_names="gene_symbols", prefix=prefix)
    adata.var_names_make_unique()
    adata.write_h5ad(out, compression="gzip")
    built += 1
print(f"built {built}, total {len(list(H5AD_SC.glob('*.h5ad')))} of {len(scrna)} samples")'''),
    ("md", "## Bulk samples -> one count table\n\nRSEM output per sample; `expected_count` is kept (rounded) as the count, the gene symbol is the part of `gene_id` after the Ensembl id."),
    ("code", '''bulk = samples[samples["assay"] == "bulk"]
columns = {}
for row in bulk.itertuples():
    table = pd.read_csv(RAW / "GSE270679" / f"{row.geo_accession}_{row.sample}_B_counts.txt.gz", sep="\\t",
                        usecols=["gene_id", "expected_count"])
    symbol = table["gene_id"].str.split("_", n=1).str[1]
    columns[row.sample] = table.groupby(symbol)["expected_count"].sum().round().astype(int)
counts = pd.DataFrame(columns).fillna(0).astype(int)
counts.index.name = "gene"
counts.to_csv(DATA / "bulk_counts.tsv.gz", sep="\\t")
print(counts.shape[0], "genes x", counts.shape[1], "samples ->", (DATA / "bulk_counts.tsv.gz").relative_to(ROOT))'''),
]

NOTEBOOKS = {"01_download": DOWNLOAD, "02_annotations": ANNOTATIONS}
