"""Cell sources of the OMIX009480 notebooks (head and neck cancer: Visium, scRNA-seq, scTCR / BCR-seq)."""

DOWNLOAD = [
    ("md", """# Head and neck cancer, OMIX009480: download

Open-access record OMIX009480 of the NGDC OMIX repository (BioProject PRJCA025983; Li et al., Nat Commun 2025,
doi:10.1038/s41467-025-59341-w). Three zip archives: `-01` scRNA-seq, `-02` scRNA-seq with TCR and BCR for 13
patients, `-03` ten Visium matrices. They are downloaded to `data/external/omix009480_hnscc/raw/` and unpacked into
a folder per archive (not committed). The server closes long connections, so an interrupted transfer continues where
it stopped; re-running skips what is already complete."""),
    ("md", "## Archives"),
    ("code", '''from tls_model import external

NAME = "omix009480_hnscc"
RAW = ROOT / "data" / "external" / NAME / "raw"
BASE = "https://download.cncb.ac.cn/OMIX/OMIX009480/"
ARCHIVES = {"OMIX009480-01": "scRNA-seq", "OMIX009480-02": "scRNA-seq + TCR + BCR", "OMIX009480-03": "Visium"}

for archive, kind in ARCHIVES.items():
    path = RAW / f"{archive}.zip"
    print(archive, kind, "download:", external.fetch(BASE + path.name, path, retries=30),
          "| unpack:", external.extract(path, RAW / archive))'''),
    ("md", "## What was downloaded"),
    ("code", '''listing = external.file_listing(RAW)
listing["archive"] = listing["file"].str.split("/").str[0]
print(f"{len(listing)} files, {listing['bytes'].sum() / 1e9:.2f} GB")
listing.groupby("archive").agg(files=("file", "size"), megabytes=("bytes", lambda b: round(b.sum() / 1e6, 1)))'''),
    ("code", '''pd.set_option("display.max_rows", 200)
listing[~listing["file"].str.endswith(".zip")].assign(megabytes=lambda t: (t["bytes"] / 1e6).round(1))[["file", "megabytes"]]'''),
]

NOTEBOOKS = {"01_download": DOWNLOAD}
