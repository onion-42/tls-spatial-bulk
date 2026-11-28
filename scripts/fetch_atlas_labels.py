"""Label rows from Table S7 of the pan-cancer TLS atlas (Cho et al., Science 2026; PMC13656019): E / P / S-TLS
counts per TCGA patient, read on H&E by HookNet-TLS detection + two YOLOv8 stage classifiers. Logged, idempotent.

    uv run python scripts/fetch_atlas_labels.py [--xlsx data/private/atlas/NIHMS2211024-supplement-Tables_S1_to_S8.xlsx]

Output: data/bulk/labels_atlas_s7.tsv in the archive label layout (+ e_tls, p_tls, s_tls), one row per atlas patient;
`has_expression` is checked against the expression matrices on disk (run scripts/fetch_tcga_xena.py first).
The table is NOT committed: the supplement is an author manuscript without an open licence. PubMed Central does not
serve the file to scripts, so download "Tables S1 to S8" by hand from
https://pmc.ncbi.nlm.nih.gov/articles/PMC13656019/#SD1 and pass it with --xlsx.

These labels are made by a model. They are used as (a) the second source that a HookNet-TLS label must agree with
before it penalises the distillation loss, (b) the only label of TCGA-STAD / TCGA-COAD, and they are never pooled
with pathologist labels in the metrics (see labels.penalty_labels and pipeline.evaluate_split).
"""

from __future__ import annotations

import argparse
import gzip
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import io_bulk  # noqa: E402

SHEET = "Table S7"
HEADER = ("Sample ID", "Cancer type", "E-TLS count", "P-TLS count", "S-TLS count")
COLUMNS = ("patient_id", "cancer_type", "e_tls", "p_tls", "s_tls")
XLSX_DEFAULT = ROOT / "data" / "private" / "atlas" / "NIHMS2211024-supplement-Tables_S1_to_S8.xlsx"
SOURCE_PAGE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13656019/#SD1"
BULK_DIR = ROOT / "data" / "bulk"
log = logging.getLogger(__name__)


def read_s7(xlsx: Path) -> pd.DataFrame:
    """Table S7 -> patient_id, cancer_type, e_tls, p_tls, s_tls (one row per patient)."""
    raw = pd.read_excel(xlsx, sheet_name=SHEET, header=None)
    header_row = next(i for i, value in enumerate(raw[0]) if value == HEADER[0])
    found = tuple(str(v) for v in raw.iloc[header_row, : len(HEADER)])
    if found != HEADER:
        raise ValueError(f"{SHEET}: expected columns {HEADER}, found {found}")
    table = raw.iloc[header_row + 1:, : len(HEADER)].dropna(subset=[0]).set_axis(list(COLUMNS), axis=1)
    counts = table[["e_tls", "p_tls", "s_tls"]].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    table = pd.concat([table[["patient_id", "cancer_type"]].astype(str), counts], axis=1)
    duplicated = int(table["patient_id"].duplicated().sum())
    if duplicated:
        log.warning("%d duplicated patient ids in %s: first row kept", duplicated, SHEET)
    return table.drop_duplicates("patient_id").reset_index(drop=True)


def samples_on_disk() -> dict[str, set[str]]:
    """Expression ids per cohort for every matrix in data/bulk/expressions."""
    out = {}
    for path in sorted((BULK_DIR / "expressions").glob("*__log2TPM.tsv.gz")):
        with gzip.open(path, "rt") as handle:
            handle.readline()
            out[path.name.split("__")[0]] = {line.split("\t", 1)[0] for line in handle}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", type=Path, default=XLSX_DEFAULT)
    parser.add_argument("--force", action="store_true", help="rebuild the table when it exists")
    args = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "results" / "fetch_atlas_labels.log"),
                                  logging.StreamHandler(sys.stdout)])
    dest = BULK_DIR / io_bulk.LABELS_ATLAS
    if dest.exists() and not args.force:
        log.info("SKIP %s (exists; --force rebuilds it)", dest.name)
        return 0
    if not args.xlsx.exists():
        log.error("supplement not found at %s. Download \"Tables S1 to S8\" from %s and pass --xlsx.", args.xlsx,
                  SOURCE_PAGE)
        return 1
    s7 = read_s7(args.xlsx)
    rows = io_bulk.atlas_label_rows(s7, samples_on_disk())
    rows.to_csv(dest, sep="\t", index=False)
    summary = rows.groupby("cohort").agg(patients=("patient_id", "size"), with_expression=("has_expression", "sum"),
                                         tls_positive=("TLS_status", lambda s: int((s == "positive").sum())),
                                         with_s_tls=("s_tls", lambda s: int((s > 0).sum())))
    log.info("wrote %s: %d patients\n%s", dest.name, len(rows), summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
