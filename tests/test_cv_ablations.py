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


def test_score_rows_with_folds_add_the_crossfitted_f1_also_for_raw_scores():
    rng = np.random.default_rng(0)
    n = 120
    y = np.tile([0.0, 0.0, 1.0], n // 3)
    patient = np.repeat(np.arange(6), 20)
    obs = pd.DataFrame({"source": "A", "unit": "spot", "patient": patient, "tls_mature_sfl": y, "tls_mature_legacy": y})
    score = y * 5 + rng.uniform(size=n) * 4  # raw scale: a threshold fitted out of fold still cuts it

    plain = cv_ablations.score_rows(obs, score, np.ones(n, dtype=bool), {"features": "reference: CR2"})
    rows = cv_ablations.score_rows(obs, score, np.ones(n, dtype=bool), {"features": "reference: CR2"}, folds=patient % 3)

    assert "f1" not in plain[0] and len(rows) == len(plain)
    for row, old in zip(rows, plain):
        assert row["auroc"] == old["auroc"]
        assert 0.8 < row["f1"] <= 1.0 and row["f1_lo"] <= row["f1"] <= row["f1_hi"]
        assert np.isclose(row["f1_all_positive"], 2 * (1 / 3) / (1 + 1 / 3))
    # all units in one fold: no other fold to fit a threshold on -> no F1
    one_fold = cv_ablations.score_rows(obs, score, np.ones(n, dtype=bool), {}, folds=np.zeros(n, dtype=int))
    assert np.isnan(one_fold[0]["f1"])


def test_spot_intervals_bootstrap_the_auroc_and_the_weighted_crossfitted_f1():
    rng = np.random.default_rng(1)
    n = 160
    y = np.tile([0.0, 0.0, 0.0, 1.0], n // 4)
    patient = np.repeat(np.arange(8), 20)
    obs = pd.DataFrame({"unit": "spot", "role": "train", "label_source": "pathologist", "patient": patient, "tls_any": y})
    p = np.clip(0.3 * y + rng.uniform(size=n) * 0.7, 0, 1)

    out = cv_ablations.spot_intervals(obs, "any", p, patient % 4, prior=0.1)

    assert set(out) == {"auroc_spot_lo", "auroc_spot_hi", "f1_spot_lo", "f1_spot_hi"}
    assert 0 <= out["f1_spot_lo"] <= out["f1_spot_hi"] <= 1 and 0.5 < out["auroc_spot_lo"] <= out["auroc_spot_hi"] <= 1
