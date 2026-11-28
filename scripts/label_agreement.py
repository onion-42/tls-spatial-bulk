"""Agreement between the TLS label sources of the TCGA cohorts, per patient: our pathologist, the HookNet-TLS
manual annotation, the HookNet-TLS CNN runs and the pan-cancer atlas (H&E AI). Also the size of the label sets that
penalise the distillation loss.

    uv run python scripts/label_agreement.py

Outputs: results/label_agreement_tcga.tsv (cohort, label, source_a, source_b, n, agree, kappa, pos_a, pos_b) and
results/penalty_labels.tsv (cohort, role, penalty_source, samples, tls_positive, maturity_known, mature).
Needs data/bulk/labels_atlas_s7.tsv (scripts/fetch_atlas_labels.py); without it only the project sources are compared.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import agreement, io_bulk  # noqa: E402
from tls_model.pipeline import load_config  # noqa: E402
from tls_model.splits import split_bulk  # noqa: E402

log = logging.getLogger(__name__)


def agreement_table(long: pd.DataFrame, atlas: pd.DataFrame | None) -> pd.DataFrame:
    any_tls, mature = agreement.source_tables(long, atlas)
    frames = []
    for label, wide in (("any", any_tls), ("mature", mature)):
        for cohort, block in wide.groupby(level="cohort", sort=True):
            pairs = agreement.pairwise_agreement(block.dropna(axis=1, how="all"))
            frames.append(pairs.assign(cohort=cohort, label=label))
    table = pd.concat(frames, ignore_index=True)
    return table[["cohort", "label", *agreement.COLUMNS]]


def penalty_table(cfg: dict, bulk_dir: Path, private_dir: Path | None) -> pd.DataFrame:
    """Samples per cohort, role and penalty source, with the split of the current config."""
    table = io_bulk.load_labels(bulk_dir, private_dir)
    split = split_bulk(table, cfg["cohorts"]["ood"], cfg["split"]["bulk_test_frac"], cfg["split"]["seed"],
                       cfg["split"].get("first_release"))
    role = split.map({"train": "distill", "test": "test", "ood": "holdout"})
    return (table.assign(role=role, penalty_source=table["penalty_source"].replace("", "none"))
            .groupby(["cohort", "role", "penalty_source"])
            .agg(samples=("patient", "size"), tls_positive=("penalty_any", lambda s: int((s == 1).sum())),
                 maturity_known=("penalty_mature", lambda s: int(s.notna().sum())),
                 mature=("penalty_mature", lambda s: int((s == 1).sum())))
            .reset_index())


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    results = ROOT / cfg["paths"]["results"]
    results.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(results / "label_agreement.log"), logging.StreamHandler(sys.stdout)])
    bulk_dir, private_dir = ROOT / cfg["paths"]["bulk_public"], ROOT / cfg["paths"]["bulk_private"]
    private = private_dir if (private_dir / io_bulk.LABELS_PRIMARY).exists() else None
    dirs = [bulk_dir] + ([private] if private else [])
    long = pd.concat([pd.read_csv(d / io_bulk.LABELS_LONG, sep="\t") for d in dirs if (d / io_bulk.LABELS_LONG).exists()])
    long = long[long["cohort"].astype(str).str.startswith("TCGA")]
    atlas = io_bulk.load_atlas(dirs)
    if atlas is None:
        log.warning("no %s: atlas columns are missing from the tables", io_bulk.LABELS_ATLAS)
    counts = None if atlas is None else atlas.set_index("patient_id")[["e_tls", "p_tls", "s_tls"]]
    table = agreement_table(long, counts)
    table.to_csv(results / "label_agreement_tcga.tsv", sep="\t", index=False, float_format="%.3f")
    log.info("label agreement:\n%s", table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    penalty = penalty_table(cfg, bulk_dir, private)
    penalty.to_csv(results / "penalty_labels.tsv", sep="\t", index=False)
    log.info("penalty labels:\n%s", penalty.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
