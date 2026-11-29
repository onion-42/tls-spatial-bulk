import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import compare_tabpfn  # noqa: E402


def test_paired_delta_is_zero_for_identical_scores_and_positive_for_a_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    good = y + rng.normal(scale=0.5, size=400)
    noise = rng.normal(size=400)

    same = compare_tabpfn.paired_delta(y, good, good, n_boot=100)
    better = compare_tabpfn.paired_delta(y, good, noise, n_boot=100)

    assert same == (0.0, 0.0, 0.0)
    assert better[0] > 0.2 and better[1] > 0  # the whole interval above zero


def test_paired_delta_resamples_whole_groups():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=300)
    a, b = y + rng.normal(scale=1.0, size=300), y + rng.normal(scale=1.0, size=300)
    groups = np.repeat(np.arange(6), 50)

    by_unit = compare_tabpfn.paired_delta(y, a, b, n_boot=200)
    by_group = compare_tabpfn.paired_delta(y, a, b, groups, n_boot=200)

    assert by_unit[0] == by_group[0]            # same point estimate
    assert (by_unit[1], by_unit[2]) != (by_group[1], by_group[2])  # different resampling unit -> different interval


def test_cached_metrics_are_computed_once_and_read_back_unchanged(tmp_path):
    import os
    import pandas as pd

    source = tmp_path / "lgbm_own.npz"
    source.write_bytes(b"x")
    path = tmp_path / "metrics" / "lgbm_own_student_test_b1000.pkl"
    calls = []

    def compute():
        calls.append(1)
        return pd.DataFrame({"block": ["bulk:all"], "auroc": [0.123456789012345678], "confusion": ["1/2/3"]})

    first = compare_tabpfn.cached_metrics(path, [source], compute)
    second = compare_tabpfn.cached_metrics(path, [source], compute)

    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)

    # predictions written after the metrics -> the cached table is stale and is computed again
    later = path.stat().st_mtime + 10
    os.utime(source, (later, later))
    compare_tabpfn.cached_metrics(path, [source], compute)
    assert len(calls) == 2


def _fit_units():
    """The fit rows (train + distill) of the synthetic units, with their features."""
    from tests.test_distill import _features
    from tests.test_pipeline import _units

    units = _units()
    B, names, meta = _features(units)
    keep = units.obs["role"].isin(["train", "distill"]).to_numpy()
    return B[keep], names, units.obs[keep].copy(), meta


CFG = {"features": {"n_panel": 5, "n_pair_genes": 2}, "split": {"cv_folds": 3, "seed": 0}, "distill": {"label_penalty": 0.0}}
SELECTORS = {"any": "corr", "mature": "corr"}


def test_family_thresholds_cover_both_roles_and_come_from_training_rows():
    from tls_model import pipeline

    B, names, obs, meta = _fit_units()
    fitted = compare_tabpfn.fit_family("lgbm", B, names, obs, meta, CFG, SELECTORS, "resample", {})

    thresholds, predictions = compare_tabpfn.family_thresholds("lgbm", B, names, obs, meta, CFG, SELECTORS, "resample", fitted)

    assert set(thresholds) == {"teacher", "student"} and set(thresholds["student"]) == {"any", "mature"}
    assert set(thresholds["teacher"]["any"]) == {"spot", "bulk"}
    assert all(0 < t < 1 for heads in thresholds.values() for kinds in heads.values() for t in kinds.values())
    assert set(obs["role"]) == {"train", "distill"}  # no test or holdout row is in reach of the thresholds
    for key in ("teacher_any", "student_any"):
        assert predictions[key].shape == (len(obs),)
        assert np.isfinite(predictions[key][pipeline.calibration_rows(obs, "any")]).all()
    # the train spots are scored by models that did not fit on them: not the predictions of the full model
    train = pipeline.train_rows(obs, "any")
    in_sample = fitted["teacher"]["any"].predict_proba(B[train], names)
    assert not np.allclose(predictions["teacher_any"][train], in_sample)


def test_units_from_fit_rows_reads_the_train_rows_and_the_first_copy_of_the_distill_rows():
    from tls_model import pipeline

    _, _, obs, _ = _fit_units()
    train, distill = pipeline.train_rows(obs, "any"), pipeline.distill_rows(obs)
    n_train, n_distill = int(train.sum()), int(distill.sum())
    teacher_rows = np.arange(n_train, dtype=float)
    student_rows = np.arange(n_train + 2 * n_distill, dtype=float)  # train rows, then the distill rows once per class

    teacher = compare_tabpfn.units_from_fit_rows(obs, "any", teacher_rows, None)
    student = compare_tabpfn.units_from_fit_rows(obs, "any", student_rows, distill)

    assert np.array_equal(teacher[train], teacher_rows) and np.isnan(teacher[~train]).all()
    assert np.array_equal(student[train], student_rows[:n_train])
    assert np.array_equal(student[distill], student_rows[n_train:n_train + n_distill])


def test_side_files_sit_next_to_the_prediction_cache(tmp_path):
    path = tmp_path / "lgbm_own.npz"

    assert compare_tabpfn.side_file(path, "thresholds.json") == tmp_path / "lgbm_own_thresholds.json"
    assert compare_tabpfn.side_file(path, "oof.npz") == tmp_path / "lgbm_own_oof.npz"
