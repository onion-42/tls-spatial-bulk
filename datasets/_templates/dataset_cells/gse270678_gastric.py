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

NOTEBOOKS = {"01_download": DOWNLOAD}
