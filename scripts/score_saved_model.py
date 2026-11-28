"""Reference row `saved_v1`: the model saved before the QC / maturity / penalty work (models/tls_model_base.pkl), scored
without a refit on the unit table of the config in use (run it in the condition `base`, whose features match that model).

    python scripts/score_saved_model.py          # -> <results>/saved_model_metrics.tsv

Only rows that model never saw are scored. Its distill cohorts were the cohorts of `split.first_release`; their test
patients are pinned, so a row of such a cohort counts only when it was in the test split then (`first_release_test`).
This matters for a cohort that is a whole holdout today (TCGA-LUAD): its other patients were distilled on by the saved
model. Cohorts outside `split.first_release` were never fitted. Same blocks, row sets and bootstrap as every other
model (`pipeline.evaluate_variants`).
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import pipeline, prepare  # noqa: E402

SAVED = ROOT / "models" / "tls_model_base.pkl"
SPLITS = ("test", "ood")
log = logging.getLogger("score_saved_model")


def unseen_rows(obs: pd.DataFrame, first_release: list[str]) -> np.ndarray:
    """Test / holdout rows the saved model was never fitted or distilled on."""
    scored = obs["split"].isin(SPLITS).to_numpy()
    was_fitted = obs["cohort"].isin(first_release).to_numpy() & ~obs["first_release_test"].to_numpy(dtype=bool)
    return scored & ~((obs["kind"] == "bulk").to_numpy() & was_fitted)


def main() -> int:
    cfg = pipeline.load_config(pipeline.config_path(ROOT))
    res = ROOT / cfg["paths"]["results"]
    res.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(res / "score_saved_model.log"), logging.StreamHandler(sys.stdout)])
    if not SAVED.exists():
        log.error("no saved model at %s (copy the first-release models/tls_model.pkl there)", SAVED)
        return 1
    with open(SAVED, "rb") as handle:
        saved = pickle.load(handle)
    units, meta = prepare.load_units(cfg, ROOT)
    keep = unseen_rows(units.obs, cfg["split"].get("first_release", []))
    dropped = units.obs.loc[units.obs["split"].isin(SPLITS).to_numpy() & ~keep].groupby("cohort", observed=True).size()
    log.info("scored rows %d; left out (fitted by the saved model): %s", int(keep.sum()), dropped.to_dict())
    units = units[keep].copy()
    probs = pipeline.predict_three_in_chunks(units, meta, saved["variant"], saved)
    obs = units.obs
    del units
    tables = [pipeline.evaluate_variants(obs, probs, split).assign(model="saved_v1") for split in SPLITS]
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(res / "saved_model_metrics.tsv", sep="\t", index=False)
    plain = out[(out["rows"] == "all") & (out["labels"] == "condition")]
    log.info("\n%s", plain[["split", "head", "block", "n", "n_pos", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
