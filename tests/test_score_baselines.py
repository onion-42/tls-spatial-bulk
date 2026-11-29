"""scripts/score_baselines.py: the GC gene set as a maturity reference (head mature and head 3-class)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_baselines  # noqa: E402
from test_pipeline import _units  # noqa: E402

from tls_model import pipeline  # noqa: E402


def _gc_inputs():
    units = _units()
    obs = units.obs.copy()
    obs["tls_mature_sfl"] = np.where(obs["tls_any"] == 1, 1.0 - obs["tls_mature"], np.nan)  # differs from own labels
    mature = (obs["tls_three"] == 2).to_numpy()
    units.X[:, 3] += 3 * mature
    meta = {"genes": list(units.var_names), "spot_prior": {"any": 0.3, "mature": 0.5}}
    score = pipeline.maturity_baseline_scores(units, meta, ["G3", "G4"])[pipeline.GC_BASELINE]
    return obs, score, meta


def test_gc_reference_is_reported_as_head_mature_and_as_the_mature_class_among_all_units():
    obs, score, meta = _gc_inputs()
    cuts = score_baselines.gc_thresholds(obs, score, meta)

    tables = score_baselines.gc_tables(obs, score, "ood", cuts)

    out = pd.concat(tables, ignore_index=True)
    assert set(out["model"]) == {pipeline.GC_BASELINE}
    assert set(zip(out["head"], out["labels"])) == {("mature", "condition"), ("mature", "sfl"),
                                                     ("3-class", "condition"), ("3-class", "sfl")}
    three = out[(out["head"] == "3-class") & (out["labels"] == "condition") & (out["block"] == "visium:spots")
                & (out["rows"] == "all")].iloc[0]
    spots = (obs["split"] == "ood").to_numpy() & (obs["unit"] == "spot").to_numpy()
    assert three["n"] == spots.sum() and three["n_pos"] == int((obs.loc[spots, "tls_three"] == 2).sum())
    assert np.isfinite(three["f1_mature"]) and np.isfinite(three["f1_mature_all_positive"])
    assert out.loc[out["head"] == "3-class", "auroc"].isna().all()
    assert not out["block"].str.startswith("model_label:").any()


def test_gc_thresholds_come_from_training_rows_only():
    obs, score, meta = _gc_inputs()
    shuffled = score.copy()
    held = ~obs["role"].isin(["train", "distill"]).to_numpy()
    shuffled[held] = np.random.default_rng(1).permutation(shuffled[held])

    assert score_baselines.gc_thresholds(obs, score, meta) == score_baselines.gc_thresholds(obs, shuffled, meta)
