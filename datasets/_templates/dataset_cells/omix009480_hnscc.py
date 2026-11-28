"""Cell sources of the OMIX009480 notebooks (head and neck cancer: Visium, scRNA-seq, scTCR / BCR-seq)."""

DOWNLOAD = [
    ("md", """# Head and neck cancer, OMIX009480: download

Open-access record OMIX009480 of the NGDC OMIX repository (BioProject PRJCA025983; Li et al., Nat Commun 2025,
doi:10.1038/s41467-025-59341-w). Three zip archives: `-01` scRNA-seq of whole tumour cells (not downloaded, see the code cell), `-02`
scRNA-seq with TCR and BCR of CD45+ cells for 13 patients, `-03` ten Visium matrices. They are downloaded to `data/external/omix009480_hnscc/raw/` and unpacked into
a folder per archive (not committed). The server closes long connections, so an interrupted transfer continues where
it stopped; re-running skips what is already complete."""),
    ("md", "## Archives"),
    ("code", '''from tls_model import external

NAME = "omix009480_hnscc"
RAW = ROOT / "data" / "external" / NAME / "raw"
BASE = "https://download.cncb.ac.cn/OMIX/OMIX009480/"
# name -> (assay, size in bytes from the server). OMIX009480-01 (whole-tumour scRNA-seq of 14 patients, ~2.2 GB) is
# not downloaded: -02 already gives scRNA-seq with TCR / BCR for the QC templates, and the server resets
# connections to -01.
ARCHIVES = {"OMIX009480-02": ("scRNA-seq + TCR + BCR, CD45+ cells", 2062382427), "OMIX009480-03": ("Visium", 150398454)}

for archive, (kind, size) in ARCHIVES.items():
    path = RAW / f"{archive}.zip"
    print(archive, kind, "download:", external.fetch(BASE + path.name, path, size=size, retries=500),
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

# TLS status per patient, read from Supplementary Fig. 1 of Li et al. 2025 (a figure, no table in the supplement).
# Cross-check against the text of the supplement: spatial transcriptomics n = 3 nTLS, 3 imTLS, 4 mTLS.
PATIENT_TABLE = '''patient,tls_status,spatial
P6005,nTLS,yes
P6495,nTLS,yes
P6759,nTLS,no
P7849,nTLS,yes
P5988,imTLS,yes
P6138,imTLS,no
P6560,imTLS,yes
P8352,imTLS,yes
P6121,mTLS,no
P6562,mTLS,yes
P6771,mTLS,no
P7010,mTLS,yes
P7145,mTLS,yes
P7734,mTLS,yes'''

ANNOTATIONS_HEAD = [
    ("md", """# Head and neck cancer, OMIX009480: annotations

The label is the **TLS status of the patient's tumour**, set by the authors on IHC of the resected tumour
(Li et al., Nat Commun 2025, Supplementary Fig. 2): `mTLS` = TLS with a CD23+ follicular dendritic cell network
(germinal centre), `imTLS` = CD20+ B / CD3+ T aggregates without it, `nTLS` = neither. It is one label per patient,
not per spot, and the IHC section is not the Visium section.

The patient table is transcribed from Supplementary Fig. 1 of the paper, which exists only as a figure. Check of the
transcription: the supplement text gives spatial transcriptomics for 3 nTLS, 3 imTLS and 4 mTLS patients.

For this model: `tls_any` = 1 for imTLS and mTLS, 0 for nTLS; `tls_mature` = 1 for mTLS, 0 for imTLS, unknown for
nTLS. Units: `patient:<id>` (the label), `visium:<id>`, `scrna:<id>` (the per-assay files built below)."""),
    ("md", "## Patient table"),
    ("code", f'''import io as _io

from tls_model import external

NAME = "omix009480_hnscc"
DATA = ROOT / "data" / "external" / NAME
RAW = DATA / "raw"
PATIENTS = pd.read_csv(_io.StringIO("""{PATIENT_TABLE}"""))
counts = PATIENTS[PATIENTS["spatial"] == "yes"]["tls_status"].value_counts().to_dict()
assert counts == {{"mTLS": 4, "nTLS": 3, "imTLS": 3}}, counts  # the n of the supplement text
PATIENTS.groupby("tls_status").agg(patients=("patient", "size"), with_visium=("spatial", lambda s: (s == "yes").sum()))'''),
]
