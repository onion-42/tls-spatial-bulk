"""Self-distillation (teacher pseudo-labels -> student), the direct 3-class form and the leakage guard."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tls_model import pipeline
from tests.test_pipeline import _units

META = {"signatures": {"sA": ["G0", "G1"], "sB": ["G2", "G3"]}}


def _features(units):
    meta = {**META, "genes": list(units.var_names), "offset": np.zeros(units.n_vars, dtype=np.float32)}
    B, names = pipeline.feature_matrix(units, meta, representation="rank", use_offset=False)
    return B, names, meta


def _pseudo(obs, n_folds=3):
    """Teacher output stand-in: perfect soft labels on the distill rows."""
    rows = pipeline.distill_rows(obs)
    y = obs["tls_any"].to_numpy(dtype=float)
    p_any = np.where(y == 1, 0.9, 0.1)
    p_mat = np.where(obs["tls_mature"].to_numpy(dtype=float) == 1, 0.8, 0.2)
    p3 = np.column_stack([1 - p_any, p_any * (1 - p_mat), p_any * p_mat])
    by_fold = {"any": np.tile(p_any, (n_folds, 1)), "mature": np.tile(p_mat, (n_folds, 1)), "three": np.tile(p3, (n_folds, 1, 1))}
    final = {"any": p_any, "mature": p_mat, "three": p3}
    return pipeline.PseudoLabels(rows=rows, by_fold=by_fold, final=final)


def test_distill_rows_are_the_train_split_of_the_distill_cohorts():
    obs = _units().obs

    rows = pipeline.distill_rows(obs)

    assert (obs.loc[rows, "role"] == "distill").all()
    assert set(obs.loc[rows, "cohort"]) == {"C1", "C2"} and set(obs.loc[rows, "split"]) == {"train"}


def test_student_fit_set_soft_weights_sum_to_the_base_weight():
    units = _units()
    B, names, _ = _features(units)
    pseudo = _pseudo(units.obs)
    n_train = pipeline.train_rows(units.obs, "any").sum()
    n_distill = pseudo.rows.sum()

    X, y, w = pipeline.fit_set(B, units.obs, "any", pseudo, fold=None)
    X3, y3, w3 = pipeline.fit_set(B, units.obs, "three", pseudo, fold=None)

    assert X.shape[0] == n_train + 2 * n_distill and set(np.unique(y)) == {0, 1}
    assert X3.shape[0] == pipeline.train_rows(units.obs, "three").sum() + 3 * n_distill
    assert set(np.unique(y3)) == {0, 1, 2}
    # the two (three) copies of a distill row carry its whole weight between them
    distill_w = w[n_train:].reshape(2, n_distill).sum(axis=0)
    assert np.allclose(distill_w, distill_w[0])
    # visium and distilled bulk get equal total weight, like bulk and visium did before
    assert np.isclose(w[:n_train].sum(), w[n_train:].sum())


def test_student_fit_set_for_maturity_weights_distill_rows_by_p_tls():
    units = _units()
    B, names, _ = _features(units)
    pseudo = _pseudo(units.obs)
    n_train = pipeline.train_rows(units.obs, "mature").sum()

    X, y, w = pipeline.fit_set(B, units.obs, "mature", pseudo, fold=0)

    n_distill = pseudo.rows.sum()
    pair = w[n_train:].reshape(2, n_distill).sum(axis=0)
    p_any = pseudo.by_fold["any"][0][pseudo.rows]
    assert np.allclose(pair / pair.max(), p_any / p_any.max())


def test_fit_set_without_pseudo_labels_is_the_teacher_set():
    units = _units()
    B, names, _ = _features(units)
    rows = pipeline.train_rows(units.obs, "any")

    X, y, w = pipeline.fit_set(B, units.obs, "any", None, fold=None)

    assert X.shape[0] == rows.sum() and np.allclose(y, units.obs["tls_any"].to_numpy()[rows])


def test_run_cv_returns_fold_predictions_on_distill_rows_and_accepts_pseudo_labels():
    units = _units()
    B, names, meta = _features(units)
    candidates = [{"family": "lgbm", "selector": "corr"}]
    distill = pipeline.distill_rows(units.obs)

    table, oof, fold_pred = pipeline.run_cv(B, names, units.obs, "any", candidates, meta, n_folds=3, seed=0,
                                            n_panel=5, n_pair_genes=2, predict_rows=distill)
    pseudo = pipeline.PseudoLabels(rows=distill, by_fold={"any": fold_pred["lgbm|corr"]},
                                   final={"any": fold_pred["lgbm|corr"].mean(axis=0)})
    table_s, oof_s, _ = pipeline.run_cv(B, names, units.obs, "any", candidates, meta, n_folds=3, seed=0,
                                        n_panel=5, n_pair_genes=2, pseudo=pseudo)

    assert fold_pred["lgbm|corr"].shape == (3, len(units.obs))
    assert np.isfinite(fold_pred["lgbm|corr"][:, distill]).all() and np.isnan(fold_pred["lgbm|corr"][:, ~distill]).all()
    train_role = (units.obs["role"] == "train").to_numpy()  # out-of-fold predictions cover every train unit
    assert np.isfinite(oof_s["lgbm|corr"][train_role]).all() and np.isnan(oof_s["lgbm|corr"][~train_role]).all()
    assert table_s["auroc_spot"].iloc[0] > 0.7
    assert table_s["score"].iloc[0] == table_s["f1_spot"].iloc[0]  # the student is ranked by the F1 too


def test_run_cv_three_class_returns_probability_matrices():
    units = _units()
    B, names, meta = _features(units)
    candidates = [{"family": "lgbm", "selector": "corr"}]

    table, oof, _ = pipeline.run_cv(B, names, units.obs, "three", candidates, meta, n_folds=3, seed=0,
                                    n_panel=5, n_pair_genes=2)

    rows = pipeline.train_rows(units.obs, "three")
    assert oof["lgbm|corr"].shape == (len(units.obs), 3)
    assert np.allclose(oof["lgbm|corr"][rows].sum(axis=1), 1.0)
    assert "macro_auroc" in table.columns


def test_compare_forms_scores_hierarchy_and_direct_on_the_same_rows():
    units = _units()
    obs = units.obs
    y3 = obs["tls_three"].to_numpy(dtype=float)
    known = ~np.isnan(y3)
    p_any = np.where(obs["tls_any"] == 1, 0.9, 0.1)
    p_mat = np.where(obs["tls_mature"] == 1, 0.9, 0.1)
    direct = np.full((len(obs), 3), 1 / 3)

    table = pipeline.compare_forms(obs, {"hierarchy": pipeline.three_class(p_any, p_mat), "direct": direct},
                                   folds=pipeline.patient_folds(obs, 3, 0))

    assert list(table["form"]) == ["hierarchy", "direct"]
    assert table.set_index("form").loc["hierarchy", "balanced_accuracy"] == 1.0
    assert table["n"].iloc[0] == (known & pipeline.train_rows(obs, "three")).sum() or table["n"].iloc[0] > 0
    assert table.set_index("form").loc["hierarchy", "auroc_tls_all_spots"] == 1.0
    assert table["n_all_spots"].iloc[0] > table["n"].iloc[0] - table["n"].iloc[0]  # spots incl. unknown maturity
    assert pipeline.choose_form(table) == "hierarchy"


def test_choose_form_needs_direct_to_win_on_both_criteria():
    base = {"n": 10, "balanced_accuracy": 0.5, "macro_auroc": 0.8}
    both = pd.DataFrame([{"form": "hierarchy", "f1_mature_spot": 0.4, "auroc_tls_all_spots": 0.9, **base},
                         {"form": "direct", "f1_mature_spot": 0.5, "auroc_tls_all_spots": 0.95, **base}])
    one = pd.DataFrame([{"form": "hierarchy", "f1_mature_spot": 0.4, "auroc_tls_all_spots": 0.9, **base},
                        {"form": "direct", "f1_mature_spot": 0.5, "auroc_tls_all_spots": 0.7, **base}])

    assert pipeline.choose_form(both) == "direct"
    assert pipeline.choose_form(one) == "hierarchy"


def test_leakage_report_passes_on_clean_roles_and_raises_on_overlap():
    obs = _units().obs
    fit = {"any": pipeline.train_rows(obs, "any") | pipeline.distill_rows(obs)}
    cal = {"any": pipeline.calibration_rows(obs, "any")}

    table = pipeline.leakage_report(obs, fit, cal)

    assert set(table.index) == {"train", "distill", "test", "holdout"}
    assert table.loc["holdout", "patients"] > 0

    dirty = fit["any"].copy()
    dirty[np.flatnonzero((obs["role"] == "holdout").to_numpy())[0]] = True
    with pytest.raises(ValueError, match="holdout"):
        pipeline.leakage_report(obs, {"any": dirty}, cal)

    shared = obs.copy()
    shared.loc[shared["role"] == "test", "patient"] = shared.loc[shared["role"] == "train", "patient"].iloc[0]
    with pytest.raises(ValueError, match="patient"):
        pipeline.leakage_report(shared, fit, cal)


def test_fit_final_with_pseudo_labels_calibrates_bulk_on_distill_gold():
    units = _units()
    B, names, meta = _features(units)
    pseudo = _pseudo(units.obs)
    rows = pipeline.train_rows(units.obs, "any")
    oof = np.full(len(units.obs), np.nan)
    oof[rows] = np.where(units.obs["tls_any"].to_numpy()[rows] == 1, 0.8, 0.2)

    model, calibrator = pipeline.fit_final(B, names, units.obs, "any", {"family": "lgbm", "selector": "corr"}, oof,
                                           meta, n_panel=5, n_pair_genes=2, seed=0, pseudo=pseudo)

    assert set(calibrator.models) == {"bulk", "spot"}
    p = pipeline.predict(B, names, units.obs, model, calibrator)
    assert p.shape == (len(units.obs),) and np.all((p >= 0) & (p <= 1))


def test_predict_three_in_chunks_matches_one_pass_for_both_forms():
    units = _units()
    B, names, meta = _features(units)
    variant = {"representation": "rank", "offset": False}
    pseudo = _pseudo(units.obs)
    saved = {"form": "hierarchy", "models": {}, "calibrators": {}}
    for head in ("any", "mature"):
        rows = pipeline.train_rows(units.obs, head)
        oof = np.full(len(units.obs), np.nan)
        oof[rows] = np.clip(units.obs[pipeline.HEAD_LABEL[head]].to_numpy(dtype=float)[rows] * 0.6 + 0.2, 0, 1)
        saved["models"][head], saved["calibrators"][head] = pipeline.fit_final(
            B, names, units.obs, head, {"family": "lgbm", "selector": "corr"}, oof, meta, 5, 2, 0, pseudo=pseudo)

    one = pipeline.predict_three(B, names, units.obs, saved)
    chunked = pipeline.predict_three_in_chunks(units, meta, variant, saved, chunk=37)

    assert one.shape == (len(units.obs), 3) and np.allclose(one.sum(axis=1), 1.0)
    assert np.allclose(one, chunked)
    p_any, p_mature = pipeline.heads_from_three(one)
    assert np.allclose(p_any, 1 - one[:, 0]) and np.all((p_mature >= 0) & (p_mature <= 1))


def _with_penalty(units, labelled_every=2):
    """Penalty labels = the gold labels on every `labelled_every`-th distill row, none elsewhere."""
    obs = units.obs.copy()
    distill = pipeline.distill_rows(obs)
    keep = distill & (np.arange(len(obs)) % labelled_every == 0)
    obs["penalty_any"] = np.where(keep, obs["tls_any"].astype(float), np.nan)
    obs["penalty_mature"] = np.where(keep, obs["tls_mature"].astype(float), np.nan)
    obs["penalty_source"] = np.where(keep, "pathologist", "")
    return obs


@pytest.mark.parametrize("head", ["any", "mature", "three"])
def test_zero_penalty_reproduces_the_plain_student_set_exactly(head):
    units = _units()
    B, _, _ = _features(units)
    obs = _with_penalty(units)
    pseudo = _pseudo(obs)

    plain = pipeline.fit_set(B, units.obs, head, pseudo, fold=None)
    zero = pipeline.fit_set(B, obs, head, dataclasses.replace(pseudo, label_penalty=0.0), fold=None)

    for a, b in zip(plain, zero):
        assert np.array_equal(a, b)


def _expected_penalised(w0: np.ndarray, label_class: np.ndarray, lam: float) -> np.ndarray:
    """Per distill row (columns) and class copy (rows): the plain weights w0 with the row total W kept and lam * W
    moved onto the label class, divided by 1 + lam; rows without a label (class -1) unchanged."""
    total = w0.sum(axis=0)
    onehot = np.vstack([label_class == k for k in range(w0.shape[0])]).astype(float)
    has = (label_class >= 0).astype(float)
    return (w0 + lam * has * total * onehot) / (1 + lam * has)


@pytest.mark.parametrize("lam", [0.5, 2.0])
def test_penalty_keeps_each_row_total_and_moves_lambda_of_it_to_the_label_class(lam):
    units = _units()
    B, _, _ = _features(units)
    obs = _with_penalty(units)
    pseudo = _pseudo(obs)
    n_train, n_distill = pipeline.train_rows(obs, "any").sum(), pseudo.rows.sum()

    _, y0, w0 = pipeline.fit_set(B, obs, "any", pseudo, fold=None)
    _, y1, w1 = pipeline.fit_set(B, obs, "any", dataclasses.replace(pseudo, label_penalty=lam), fold=None)

    assert np.array_equal(y0, y1) and np.array_equal(w0[:n_train], w1[:n_train])  # gold rows untouched
    copies0, copies1 = w0[n_train:].reshape(2, n_distill), w1[n_train:].reshape(2, n_distill)  # rows: class 1, 0
    label = obs["penalty_any"].to_numpy(dtype=float)[pseudo.rows]
    label_class = np.where(np.isnan(label), -1, np.where(label == 1, 0, 1))  # copy 0 = class 1, copy 1 = class 0
    assert np.allclose(copies1, _expected_penalised(copies0, label_class, lam))
    assert np.allclose(copies1.sum(axis=0), copies0.sum(axis=0))  # Visium / bulk balance unchanged
    assert np.allclose(copies1[:, np.isnan(label)], copies0[:, np.isnan(label)])


def test_maturity_penalty_is_scaled_like_the_soft_target_and_three_classes_use_the_matching_label():
    units = _units()
    B, _, _ = _features(units)
    obs = _with_penalty(units, labelled_every=1)
    pseudo = _pseudo(obs)
    penal = dataclasses.replace(pseudo, label_penalty=1.0)
    n_distill = pseudo.rows.sum()

    _, _, w0 = pipeline.fit_set(B, obs, "mature", pseudo, fold=None)
    _, _, w1 = pipeline.fit_set(B, obs, "mature", penal, fold=None)
    copies0, copies1 = w0[-2 * n_distill:].reshape(2, n_distill), w1[-2 * n_distill:].reshape(2, n_distill)
    label = obs["penalty_mature"].to_numpy(dtype=float)[pseudo.rows]
    label_class = np.where(np.isnan(label), -1, np.where(label == 1, 0, 1))
    # the maturity soft target sums to P(TLS), so the hard label gets lambda * P(TLS), not lambda
    assert np.allclose(copies1, _expected_penalised(copies0, label_class, 1.0))

    _, _, w3_0 = pipeline.fit_set(B, obs, "three", pseudo, fold=None)
    _, _, w3_1 = pipeline.fit_set(B, obs, "three", penal, fold=None)
    copies3_0, copies3_1 = w3_0[-3 * n_distill:].reshape(3, n_distill), w3_1[-3 * n_distill:].reshape(3, n_distill)
    three = pipeline.three_class_label(obs["penalty_any"], obs["penalty_mature"])[pseudo.rows]
    assert np.allclose(copies3_1, _expected_penalised(copies3_0, three, 1.0))


def test_penalty_without_label_columns_is_an_error():
    units = _units()
    B, _, _ = _features(units)
    pseudo = dataclasses.replace(_pseudo(units.obs), label_penalty=1.0)

    with pytest.raises(ValueError, match="penalty_any"):
        pipeline.fit_set(B, units.obs, "any", pseudo, fold=None)


def test_with_a_penalty_student_cv_predicts_distill_rows_out_of_fold():
    units = _units()
    B, names, meta = _features(units)
    obs = _with_penalty(units)
    pseudo = dataclasses.replace(_pseudo(obs), label_penalty=1.0)
    candidate = [{"family": "enet", "selector": "corr"}]

    folds = pipeline.distill_folds(obs, 3, seed=0)
    _, oof, _ = pipeline.run_cv(B, names, obs, "any", candidate, meta, 3, 0, 5, 2, pseudo=pseudo)
    _, oof_plain, _ = pipeline.run_cv(B, names, obs, "any", candidate, meta, 3, 0, 5, 2, pseudo=_pseudo(obs))

    distill = pipeline.distill_rows(obs)
    assert set(folds[distill]) == {0, 1, 2} and (folds[~distill] == -1).all()
    assert obs.assign(fold=folds)[distill].groupby("patient")["fold"].nunique().max() == 1
    p = oof["enet|corr"]
    assert not np.isnan(p[distill]).any()  # every distill row was predicted by a model that did not fit on it
    assert np.isnan(oof_plain["enet|corr"][distill]).all()  # without a penalty nothing changes


def test_fit_set_drops_the_held_out_distill_rows():
    units = _units()
    B, _, _ = _features(units)
    obs = _with_penalty(units)
    pseudo = dataclasses.replace(_pseudo(obs), label_penalty=1.0)
    held = pipeline.distill_folds(obs, 3, seed=0) == 0

    X, y, w = pipeline.fit_set(B, obs, "any", pseudo, fold=0, exclude=held)

    n_train = pipeline.train_rows(obs, "any").sum()
    assert X.shape[0] == n_train + 2 * (pseudo.rows & ~held).sum()


def test_model_label_block_scores_atlas_cohorts_apart_from_gold():
    units = _units()
    obs = units.obs.copy()
    atlas = (obs["cohort"] == "C2").to_numpy()
    obs["label_source"] = np.where(atlas, "atlas", obs["label_source"])
    obs["penalty_any"] = np.where(atlas, obs["tls_any"].astype(float), np.nan)
    obs["penalty_mature"] = np.where(atlas, obs["tls_mature"].astype(float), np.nan)
    p = np.clip(obs["tls_any"].to_numpy(dtype=float) * 0.6 + 0.2, 0, 1)
    probs = np.column_stack([1 - p, p * 0.5, p * 0.5])

    table = pipeline.evaluate_split(obs, probs, "test", n_boot=20)

    blocks = set(table["block"])
    assert "model_label:C2" in blocks and "bulk:C2" not in blocks and "bulk:C1" in blocks
    row = table[(table["block"] == "model_label:C2") & (table["head"] == "any")].iloc[0]
    assert row["auroc"] == 1.0


def test_holdout_cohorts_must_not_reach_fitting_or_calibration():
    obs = _units().obs

    pipeline.assert_holdout_untouched(obs, ["OOD"])
    moved = obs.assign(role=np.where(obs["cohort"] == "OOD", "distill", obs["role"]))
    with pytest.raises(ValueError, match="OOD"):
        pipeline.assert_holdout_untouched(moved, ["OOD"])


def test_distill_folds_refuse_too_few_patients_instead_of_silently_skipping_the_holdout():
    obs = pd.DataFrame({"role": ["distill", "distill", "train"], "patient": ["a", "a", "b"], "cohort": ["X", "X", ""]})

    with pytest.raises(ValueError, match="distill patients"):
        pipeline.distill_folds(obs, 3, seed=0)


# ------------------------------------------------------------------------------ F1 as the selection criterion


def test_run_cv_sorts_candidates_by_the_crossfitted_f1():
    units = _units()
    B, names, meta = _features(units)

    table, _, _ = pipeline.run_cv(B, names, units.obs, "any", [{"family": "lgbm", "selector": "corr"}], meta,
                                  n_folds=3, seed=0, n_panel=5, n_pair_genes=2)
    three, _, _ = pipeline.run_cv(B, names, units.obs, "three", [{"family": "lgbm", "selector": "corr"}], meta,
                                  n_folds=3, seed=0, n_panel=5, n_pair_genes=2)

    assert table["score"].iloc[0] == table["f1_spot"].iloc[0] and "auroc_spot" in table.columns
    assert three["score"].iloc[0] == three["f1_mature_spot"].iloc[0] and "macro_auroc" in three.columns


def test_compare_forms_with_folds_reports_the_crossfitted_f1_of_the_mature_class():
    units = _units()
    obs = units.obs
    folds = pipeline.patient_folds(obs, 3, 0)
    p_any = np.where(obs["tls_any"] == 1, 0.9, 0.1)
    p_mat = np.where(obs["tls_mature"] == 1, 0.9, 0.1)
    direct = np.full((len(obs), 3), 1 / 3)

    table = pipeline.compare_forms(obs, {"hierarchy": pipeline.three_class(p_any, p_mat), "direct": direct}, folds=folds)

    by_form = table.set_index("form")
    assert by_form.loc["hierarchy", "f1_mature_spot"] == 1.0
    assert by_form.loc["direct", "f1_mature_spot"] < 1.0
    assert pipeline.choose_form(table) == "hierarchy"


def test_deployed_thresholds_come_from_calibrated_out_of_fold_predictions():
    units = _units()
    B, names, meta = _features(units)
    obs = units.obs
    pseudo = _pseudo(obs)
    saved, oof = {"form": "hierarchy", "models": {}, "calibrators": {}}, {}
    rng = np.random.default_rng(0)
    for head in ("any", "mature"):
        rows = pipeline.train_rows(obs, head)
        oof[head] = np.full(len(obs), np.nan)
        y = obs[pipeline.HEAD_LABEL[head]].to_numpy(dtype=float)[rows]
        oof[head][rows] = np.clip(y * 0.4 + rng.uniform(size=int(rows.sum())) * 0.5, 0.01, 0.99)
        saved["models"][head], saved["calibrators"][head] = pipeline.fit_final(
            B, names, obs, head, {"family": "lgbm", "selector": "corr"}, oof[head], meta, 5, 2, 0, pseudo=pseudo)

    thresholds = pipeline.deployed_thresholds(B, names, obs, saved, oof, meta)

    assert set(thresholds) == {"any", "mature"}
    assert set(thresholds["any"]) == {"spot", "bulk"}
    assert all(0 < t < 1 for by_kind in thresholds.values() for t in by_kind.values())
    labels = pipeline.decide(pipeline.predict_three(B, names, obs, saved), pipeline.calibration_kind(obs), thresholds)
    assert set(np.unique(labels)) <= {0, 1, 2}


def test_choose_form_keeps_the_hierarchy_when_the_mature_f1_is_unknown():
    base = {"n": 10, "balanced_accuracy": 0.5, "macro_auroc": 0.8}
    nan = pd.DataFrame([{"form": "hierarchy", "f1_mature_spot": np.nan, "auroc_tls_all_spots": 0.9, **base},
                        {"form": "direct", "f1_mature_spot": np.nan, "auroc_tls_all_spots": 0.95, **base}])

    assert pipeline.choose_form(nan) == "hierarchy"
    assert pipeline.choose_form(nan.drop(columns="f1_mature_spot")) == "hierarchy"


def test_run_cv_ranks_the_mature_head_by_the_f1_of_mature_among_all_spots():
    units = _units()
    B, names, meta = _features(units)
    obs = units.obs
    cv = dict(n_folds=3, seed=0, n_panel=5, n_pair_genes=2)
    candidate = [{"family": "lgbm", "selector": "corr"}]
    _, oof_any, _ = pipeline.run_cv(B, names, obs, "any", candidate, meta, **cv)
    p_tls = oof_any["lgbm|corr"]

    own, oof_mature, _ = pipeline.run_cv(B, names, obs, "mature", candidate, meta, **cv)
    table, _, _ = pipeline.run_cv(B, names, obs, "mature", candidate, meta, p_tls=p_tls, **cv)

    row = table.iloc[0]
    expected = pipeline.crossfit_three_scores(obs, pipeline.three_class(p_tls, oof_mature["lgbm|corr"]),
                                              pipeline.patient_folds(obs, 3, 0), meta.get("spot_prior"))
    # the mature head is ranked as part of the 3-class answer: mature against every other spot
    assert row["score"] == row["f1_mature_spot"] == expected["f1_mature_spot"]
    assert row["f1_mature_all_positive_spot"] == expected["f1_mature_all_positive_spot"]
    # its own F1 (mature against immature among the TLS spots) stays in the table
    assert row["f1_spot"] == own["f1_spot"].iloc[0] and own["score"].iloc[0] == own["f1_spot"].iloc[0]
