import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import cv_ablations  # noqa: E402


def test_score_rows_accepts_raw_scores_of_the_no_fit_references():
    # the references (CR2 expression, a gene-set score) are not probabilities: values above 1 must still get an AUROC
    rng = np.random.default_rng(0)
    n = 60
    y = np.tile([0.0, 1.0], n // 2)
    obs = pd.DataFrame({"source": "A", "unit": "spot", "patient": np.repeat(np.arange(6), 10),
                        "tls_mature_sfl": y, "tls_mature_legacy": y})
    score = y * 5 + rng.uniform(size=n) * 4  # raw log-expression scale, max above 1

    rows = cv_ablations.score_rows(obs, score, np.ones(n, dtype=bool), {"features": "reference: CR2"})

    assert len(rows) == 2  # definitions sfl and legacy, unit spot
    assert all(0.5 < r["auroc"] <= 1.0 and r["auroc_lo"] <= r["auroc"] <= r["auroc_hi"] for r in rows)
