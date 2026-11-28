"""Cell sources of the Zenodo 8135721 notebooks (triple-negative breast cancer, spatial transcriptomics + bulk)."""

DOWNLOAD = [
    ("md", """# Triple-negative breast cancer, Zenodo 8135721: download

Zenodo record "ST TNBC" (concept DOI 10.5281/zenodo.8135721; the files are taken from the version
10.5281/zenodo.14204217). Spatial transcriptomics on the first-generation ST platform (spots of 100 um), H&E images,
pathologist annotation per spot and bulk RNA-seq of the same tumours. The record is open access and names no licence,
so the files stay in `data/external/zenodo8135721_tnbc/raw/` and are not committed.

Downloaded here: `byArray.tar` (counts, spot positions and the annotation per array), `Clinical.tar` (clinical
table, array -> sample link), `bulk_count.RDS`, `PB_count.RDS` (pseudo-bulk) and the record's `README.md`. Not
downloaded: images, clustering, deconvolution, classification and projection results (49 GB, not needed for labels or
counts). Re-running skips what is already complete; sizes are checked against the record."""),
    ("md", "## Files"),
    ("code", '''from tls_model import external

NAME = "zenodo8135721_tnbc"
RAW = ROOT / "data" / "external" / NAME / "raw"
BASE = "https://zenodo.org/api/records/14204217/files/"
FILES = {  # name -> size in bytes, from the record
    "README.md": 8848, "Clinical.tar": 64000, "bulk_count.RDS": 8408855, "PB_count.RDS": 6617464,
    "byArray.tar": 7444531200,
}

for name, size in FILES.items():
    status = external.fetch(f"{BASE}{name}/content", RAW / name, size=size, retries=30)
    unpacked = external.extract(RAW / name, RAW / name.removesuffix(".tar")) if name.endswith(".tar") else "-"
    print(name, "download:", status, "| unpack:", unpacked)'''),
    ("md", "## What was downloaded"),
    ("code", '''listing = external.file_listing(RAW)
listing["top"] = listing["file"].str.split("/").str[0]
print(f"{len(listing)} files, {listing['bytes'].sum() / 1e9:.2f} GB")
listing.groupby("top").agg(files=("file", "size"), megabytes=("bytes", lambda b: round(b.sum() / 1e6, 1)))'''),
    ("md", "## Arrays\n\nOne folder per array (or sub-array) in `byArray/`. The table counts the folders that have each kind of file."),
    ("code", '''arrays = listing[listing["top"] == "byArray"].copy()
parts = arrays["file"].str.split("/")
arrays["array"] = parts.str[-2]
arrays["name"] = parts.str[-1]
arrays["kind"] = arrays["name"].str.replace(r"^.*?(?=[A-Za-z]+\\.[A-Za-z.]+$)", "", regex=True)
print(arrays["array"].nunique(), "array folders")
arrays.groupby("kind").agg(arrays=("array", "nunique"), files=("file", "size"),
                           megabytes=("bytes", lambda b: round(b.sum() / 1e6, 1))).sort_values("arrays", ascending=False).head(25)'''),
    ("code", '''print((RAW / "README.md").read_text(encoding="utf-8")[:2500])'''),
]

NOTEBOOKS = {"01_download": DOWNLOAD}
