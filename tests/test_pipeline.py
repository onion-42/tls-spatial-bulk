import anndata as ad
import numpy as np
import pandas as pd
import pytest

from tls_model import pipeline


def _units(seed=0):
    """Synthetic units: 3 bulk cohorts (one OOD) + 3 Visium sections (one OOD), label driven by gene G0."""
    rng = np.random.default_rng(seed)
    rows = []
    for cohort, split in (("C1", None), ("C2", None), ("OOD", "ood")):
        for i in range(60):
            rows.append(
                dict(kind="bulk", unit="bulk", group=cohort, cohort=cohort, section="", patient=f"{cohort}:{i}",
                     split=split or ("test" if i % 5 == 0 else "train"), platform="bulk",
                     label_source="cnn" if (cohort == "C1" and i % 7 == 1) else "pathologist",
                     tls_any=int(i % 2), tls_mature=float(i % 4 == 1) if i % 2 else np.nan, k=0, tls_fraction=np.nan)
            )
    for s, split, protocol in (("S1", "train", "frozen"), ("S2", "test", "ffpe"), ("S3", "ood", "ffpe")):
        for i in range(80):
            rows.append(
                dict(kind="visium", unit="spot" if i < 60 else "agg7", group=s, cohort="", section=s,
                     patient=f"P{s}_{i % 4}" if split == "train" else f"P{s}", split=split, platform=f"visium_{protocol}", label_source="pathologist",
                     tls_any=int(i % 3 == 0), tls_mature=float(i % 6 == 0) if i % 3 == 0 else np.nan,
                     k=1 if i < 60 else 7, tls_fraction=float(i % 3 == 0))
            )
    obs = pd.DataFrame(rows)
    obs.index = [f"u{i}" for i in range(len(obs))]
    obs["role"] = pipeline.roles(obs, distill_cohorts=["C1", "C2"])
    obs["tls_three"] = pipeline.three_class_column(obs)
    X = rng.normal(size=(len(obs), 12)).astype(np.float32) + 5
    X[:, 0] += 2 * obs["tls_any"].to_numpy()
    genes = [f"G{i}" for i in range(12)]
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))


def test_training_rows_never_contain_test_or_ood():
    units = _units()

    for head in ("any", "mature", "three"):
        rows = pipeline.train_rows(units.obs, head)
        train = units.obs[rows]

        assert set(train["split"]) == {"train"}
        assert set(train["role"]) == {"train"} and set(train["kind"]) == {"visium"}
        held_out = set(units.obs.loc[units.obs["split"] != "train", "patient"])
        assert not held_out & set(train["patient"])
        assert "PS3" in held_out  # the OOD Visium section is held out like an OOD bulk cohort


def test_roles_layer_on_the_split():
    obs = _units().obs

    assert set(obs.loc[obs["kind"] == "visium", "role"]) == {"train", "test", "holdout"}
    assert (obs.loc[(obs["cohort"] == "C1") & (obs["split"] == "train"), "role"] == "distill").all()
    assert (obs.loc[(obs["cohort"] == "C1") & (obs["split"] == "test"), "role"] == "test").all()
    assert (obs.loc[obs["cohort"] == "OOD", "role"] == "holdout").all()
    with pytest.raises(ValueError, match="C2"):
        pipeline.roles(obs, distill_cohorts=["C1"])


def test_three_class_column_is_nan_for_tls_of_unknown_maturity():
    obs = pd.DataFrame({"tls_any": [0, 1, 1, 1], "tls_mature": [np.nan, np.nan, 0.0, 1.0]})

    out = pipeline.three_class_column(obs)

    assert out.tolist()[0] == 0 and np.isnan(out.tolist()[1]) and out.tolist()[2:] == [1, 2]


def test_mature_head_uses_only_pathologist_or_visium_maturity():
    units = _units()

    train = units.obs[pipeline.train_rows(units.obs, "mature")]

    assert train["tls_mature"].notna().all()
    assert (train["label_source"] == "pathologist").all()


def test_cv_strata_spread_bulk_positives_across_folds_despite_big_spot_groups():
    from tls_model.splits import cv_folds

    rng = np.random.default_rng(0)
    rows = [dict(kind="visium", cohort="", patient=f"S{g}", tls_mature=float(rng.uniform() < 0.45))
            for g in range(6) for _ in range(400)]
    rows += [dict(kind="bulk", cohort="C1", patient=f"B{i}", tls_mature=float(i < 30)) for i in range(200)]
    obs = pd.DataFrame(rows)

    folds = cv_folds(obs["patient"].to_numpy(), pipeline.cv_strata(obs, "mature"), n_splits=5, seed=0)

    bulk_pos = (obs["kind"] == "bulk").to_numpy() & (obs["tls_mature"] == 1).to_numpy()
    per_fold = np.bincount(folds[bulk_pos], minlength=5)
    assert per_fold.min() >= 3, per_fold


def test_oof_scores_bulk_auroc_is_mean_within_cohort():
    obs = pd.DataFrame({
        "kind": ["bulk"] * 8, "unit": ["bulk"] * 8, "label_source": ["pathologist"] * 8,
        "cohort": ["A"] * 4 + ["B"] * 4, "tls_any": [0, 0, 1, 1, 0, 0, 1, 1],
    })
    # perfect inside each cohort, but cohort B is shifted up -> pooled AUROC < 1
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    out = pipeline.oof_scores(obs, "any", p, np.ones(8, dtype=bool))

    assert out["auroc_bulk"] == 1.0
    assert out["auroc_bulk_pooled"] < 1.0


def test_evaluate_split_without_maturity_reports_head_a_only():
    units = _units()
    p_any = np.where(units.obs["tls_any"].to_numpy() == 1, 0.8, 0.2)

    table = pipeline.evaluate_split(units.obs, p_any, "test", n_boot=50)

    assert set(table["head"]) == {"any"}
    assert "bulk:all" in set(table["block"])


def test_evaluate_split_with_three_class_probs_scores_every_block():
    units = _units()
    y3 = units.obs["tls_three"].to_numpy(dtype=float)
    probs = np.full((len(y3), 3), 0.1)
    probs[np.arange(len(y3)), np.nan_to_num(y3, nan=1).astype(int)] = 0.8

    table = pipeline.evaluate_split(units.obs, probs, "test", n_boot=20)

    three = table[table["head"] == "3-class"]
    assert {"bulk:all", "bulk:C1", "visium:spots"} <= set(three["block"])
    assert np.isclose(three.loc[three["block"] == "bulk:all", "balanced_accuracy"].iloc[0], 1.0)
    assert {"any", "mature"} <= set(table["head"])


def test_calibration_rows_are_gold_train_spots_and_distill_pathologist_bulk():
    units = _units()

    rows = pipeline.calibration_rows(units.obs, "any")
    used = units.obs[rows]

    assert set(used["role"]) == {"train", "distill"}
    assert (used["label_source"] == "pathologist").all()
    assert set(used.loc[used["role"] == "train", "unit"]) == {"spot"}
    assert set(used.loc[used["role"] == "distill", "unit"]) == {"bulk"}
    assert set(pipeline.calibration_kind(units.obs)) == {"bulk", "spot"}


def test_feature_matrix_offset_only_touches_frozen_visium():
    units = _units()
    meta = {"genes": list(units.var_names), "signatures": {"sA": ["G0", "G1"], "sB": ["G2", "G3"]},
            "offset": np.full(units.n_vars, 3.0, dtype=np.float32)}

    on, names = pipeline.feature_matrix(units, meta, representation="log", use_offset=True)
    off, _ = pipeline.feature_matrix(units, meta, representation="log", use_offset=False)

    diff = (on[:, names.index("gene:G5")] - off[:, names.index("gene:G5")])
    frozen = (units.obs["platform"] == "visium_frozen").to_numpy()
    assert np.allclose(diff[frozen], 3.0) and np.allclose(diff[~frozen], 0.0)
    assert "sig:sA" in names and "sigpair:sA*sB" in names


def test_run_cv_returns_out_of_fold_scores():
    units = _units()
    meta = {"genes": list(units.var_names), "signatures": {"sA": ["G0", "G1"], "sB": ["G2", "G3"]},
            "offset": np.zeros(units.n_vars, dtype=np.float32)}
    B, names = pipeline.feature_matrix(units, meta, representation="rank", use_offset=False)
    candidates = [{"family": "enet", "selector": "corr"}, {"family": "signature", "selector": None}]

    table, oof, _ = pipeline.run_cv(B, names, units.obs, "any", candidates, meta, n_folds=3, seed=0,
                                    n_panel=5, n_pair_genes=2)

    rows = pipeline.train_rows(units.obs, "any")
    assert len(table) == 2
    assert np.isfinite(oof["enet|corr"][rows]).all()
    assert np.isnan(oof["enet|corr"][~rows]).all()
    best = table.set_index("candidate").loc["enet|corr"]
    assert best["auroc_spot"] > 0.7
    assert best["score"] == best["f1_spot"] and 0 < best["score"] <= 1  # candidates are ranked by the F1


def test_visium_units_fill_genes_missing_from_a_section_with_zeros():
    from tls_model import prepare

    obs = pd.DataFrame(
        {"array_row": [0, 0, 1], "array_col": [0, 2, 1], "tls": [1, 0, 0], "tls_mature": [np.nan] * 3,
         "tls_mature_sfl": [np.nan] * 3, "tls_mature_legacy": [np.nan] * 3, "qc_pass": [True] * 3,
         "excluded": [False] * 3, "section": "S", "patient": "P", "protocol": "ffpe", "platform": "visium_ffpe",
         "source": "GSE351843"},
        index=["b1", "b2", "b3"],
    )
    section = ad.AnnData(X=np.array([[4, 0], [0, 4], [2, 2]], dtype=np.float32), obs=obs,
                         var=pd.DataFrame(index=["G0", "G2"]))
    cfg = {"units": {"ks": [1, 7], "cap_per_scale": 300, "max_positive_per_scale": 150}}

    units = prepare._visium_units(section, "ood", ["G0", "G1", "G2"], cfg, np.random.default_rng(0))

    assert list(units.var_names) == ["G0", "G1", "G2"]
    assert (units.obs["split"] == "ood").all() and set(units.obs["unit"]) == {"spot", "section"}
    assert np.all(units.X[:, 1] == 0)
    assert np.isclose(units.X[0, 0], np.log2(1e6 + 1))


def test_bulk_and_visium_unit_blocks_concat_to_the_kept_genes_only():
    from tls_model import prepare

    genes = ["G0", "G1"]
    bulk_obs = pd.DataFrame({"cohort": ["C"], "patient": ["p"], "split": ["train"], "label_source": ["pathologist"],
                             "tls_any": [1.0], "tls_mature": [np.nan]}, index=["b"])
    bulk = ad.AnnData(X=np.ones((1, 3), dtype=np.float32), obs=bulk_obs, var=pd.DataFrame(index=["G0", "G1", "G9"]))
    obs = pd.DataFrame({"array_row": [0], "array_col": [0], "tls": [0], "tls_mature": [np.nan], "excluded": [False],
                        "tls_mature_sfl": [np.nan], "tls_mature_legacy": [np.nan], "qc_pass": [True],
                        "section": "S", "patient": "P", "protocol": "ffpe", "platform": "visium_ffpe", "source": "X"},
                       index=["s1"])
    section = ad.AnnData(X=np.array([[2, 2]], dtype=np.float32), obs=obs, var=pd.DataFrame(index=genes))
    cfg = {"units": {"ks": [1], "cap_per_scale": 300, "max_positive_per_scale": 150}}

    blocks = [prepare._bulk_units(bulk, genes), prepare._visium_units(section, "ood", genes, cfg, np.random.default_rng(0))]
    units = ad.concat(blocks, join="outer")

    assert list(units.var_names) == genes


def test_predict_in_chunks_equals_one_pass():
    units = _units()
    meta = {"genes": list(units.var_names), "signatures": {"sA": ["G0", "G1"], "sB": ["G2", "G3"]},
            "offset": np.zeros(units.n_vars, dtype=np.float32)}
    B, names = pipeline.feature_matrix(units, meta, representation="rank", use_offset=False)
    rows = pipeline.train_rows(units.obs, "any")
    model = pipeline.make_head({"family": "enet", "selector": "corr"}, meta, 5, 2, 0)
    model.fit(B[rows], names, units.obs["tls_any"].to_numpy(dtype=float)[rows], np.ones(rows.sum()))
    from tls_model.models import PlattCalibrator

    calibrator = PlattCalibrator().fit(model.predict_proba(B[rows], names), units.obs["tls_any"].to_numpy()[rows].astype(int),
                                       pipeline.calibration_kind(units.obs)[rows])
    variant = {"representation": "rank", "offset": False}

    one = pipeline.predict(B, names, units.obs, model, calibrator)
    chunked = pipeline.predict_in_chunks(units, meta, variant, model, calibrator, chunk=37)

    assert np.allclose(one, chunked)


def _with_geomx(units, split="ood"):
    """Append GeoMx ROI units (two sources, three patients each) to the synthetic unit table."""
    rng = np.random.default_rng(1)
    rows, index = [], []
    for source in ("GX1", "GX2"):
        for i in range(30):
            rows.append(dict(kind="geomx", unit="roi", group=source, cohort=source, section="", patient=f"{source}:P{i % 3}",
                             split=split, platform="geomx", label_source="pathologist", tls_any=float(i % 2) if i % 5 else np.nan,
                             tls_mature=np.nan, k=0, tls_fraction=np.nan))
            index.append(f"{source}:roi:{i}")
    obs = pd.DataFrame(rows, index=index)
    obs["role"] = pipeline.roles(obs, distill_cohorts=[])
    obs["tls_three"] = pipeline.three_class_column(obs)
    X = rng.normal(size=(len(obs), units.n_vars)).astype(np.float32) + 5
    extra = ad.AnnData(X=X, obs=obs, var=units.var.copy())
    return ad.concat([units, extra], join="outer")


def test_roles_geomx_units_follow_their_split_like_visium():
    obs = _with_geomx(_units()).obs
    assert (obs.loc[obs["kind"] == "geomx", "role"] == "holdout").all()

    obs_train = _with_geomx(_units(), split="train").obs
    assert (obs_train.loc[obs_train["kind"] == "geomx", "role"] == "train").all()


def test_calibration_kind_roi_stays_uncalibrated_without_gold_train_rois():
    from tls_model.models import PlattCalibrator

    units = _with_geomx(_units())
    kind = pipeline.calibration_kind(units.obs)
    assert set(kind) == {"bulk", "spot", "roi"}
    assert (kind[(units.obs["unit"] == "roi").to_numpy()] == "roi").all()

    p = np.linspace(0.05, 0.95, len(kind))
    y = (p > 0.5).astype(int)
    fitted = np.isin(kind, ["bulk", "spot"])
    cal = PlattCalibrator().fit(p[fitted], y[fitted], kind[fitted])
    out = cal.transform(p, kind)
    assert np.allclose(out[kind == "roi"], p[kind == "roi"])  # no roi model -> raw probability
    assert not np.allclose(out[kind == "spot"], p[kind == "spot"])


def test_calibration_rows_include_gold_train_rois():
    units = _with_geomx(_units(), split="train")
    rows = pipeline.calibration_rows(units.obs, "any")
    used = units.obs[rows]
    assert "roi" in set(used["unit"])
    assert used.loc[used["unit"] == "roi", "tls_any"].notna().all()


def test_evaluate_split_reports_one_block_per_geomx_source():
    units = _with_geomx(_units())
    obs = units.obs
    p_any = np.where(obs["tls_any"].to_numpy() == 1, 0.8, 0.2)

    table = pipeline.evaluate_split(obs, p_any, "ood", n_boot=20)

    blocks = set(table["block"])
    assert {"geomx:GX1", "geomx:GX2"} <= blocks
    assert "bulk:GX1" not in blocks
    assert table.loc[table["block"] == "geomx:GX1", "n"].iloc[0] == 24  # unlabelled ROIs are not scored


def test_leakage_report_counts_rois():
    units = _with_geomx(_units())
    obs = units.obs
    fit = {h: pipeline.train_rows(obs, h) for h in ("any", "mature")}
    cal = {h: pipeline.calibration_rows(obs, h) for h in ("any", "mature")}

    report = pipeline.leakage_report(obs, fit, cal)

    assert report.loc["holdout", "rois"] == 60 and report.loc["train", "rois"] == 0


def test_baseline_scores_dummy_is_constant_per_kind_and_signatures_follow_their_genes():
    units = _with_geomx(_units())
    meta = {"genes": list(units.var_names), "signatures": {"TLS_SKCM": ["G0", "G1"], "TLS_Chem": ["G2", "G3"]},
            "spot_prior": {"any": 0.04}}
    units.X[:, 0] = 20.0  # G0 high everywhere -> the Cabrita score ranks every unit the same way

    scores = pipeline.baseline_scores(units, meta)

    assert set(scores) == {"dummy", "Cabrita (TLS_SKCM)", "12-chemokine (TLS_Chem)", "TLS imprint (Meylan 2022)"}
    kind = pipeline.calibration_kind(units.obs)
    dummy = scores["dummy"]
    for k in ("spot", "bulk", "roi"):
        assert len(np.unique(dummy[kind == k])) == 1
    assert dummy[kind == "spot"][0] == 0.04 and dummy[kind == "roi"][0] == 0.04
    gold_bulk = pipeline.distill_rows(units.obs) & (units.obs["label_source"] == "pathologist").to_numpy()
    assert np.isclose(dummy[kind == "bulk"][0], units.obs.loc[gold_bulk, "tls_any"].mean())
    cabrita = scores["Cabrita (TLS_SKCM)"]
    assert len(cabrita) == units.n_obs and np.isfinite(cabrita).all()
    hi = units.X[:, 1] > np.median(units.X[:, 1])  # G1 is the only varying Cabrita gene
    assert cabrita[hi].mean() > cabrita[~hi].mean()


def test_best_candidate_never_picks_a_comparison_only_family():
    table = pd.DataFrame({"family": ["pca_logreg", "prev_panel", "lgbm"], "selector": [None, None, "shap"],
                          "score": [0.9, 0.8, 0.7]})

    assert pipeline.best_candidate(table) == {"family": "lgbm", "selector": "shap"}


def test_make_head_passes_the_pca_component_count():
    meta = {"signatures": {}, "pca_components": 7}

    head = pipeline.make_head({"family": "pca_logreg", "selector": None}, meta, 5, 2, 0)

    assert head.pca_components == 7


def test_bulk_units_carry_penalty_labels_and_the_first_release_test_flag():
    from tls_model import prepare

    obs = pd.DataFrame({"cohort": ["C", "C"], "patient": ["p", "q"], "split": ["train", "train"],
                        "label_source": ["pathologist", "atlas"], "tls_any": [1.0, 0.0], "tls_mature": [1.0, np.nan],
                        "penalty_any": [1.0, 0.0], "penalty_mature": [1.0, np.nan],
                        "penalty_source": ["pathologist", "atlas"], "first_release_test": [True, False]},
                       index=["a", "b"])
    bulk = ad.AnnData(X=np.ones((2, 2), dtype=np.float32), obs=obs, var=pd.DataFrame(index=["G0", "G1"]))

    units = prepare._bulk_units(bulk, ["G0", "G1"]).obs

    assert units["penalty_any"].tolist() == [1.0, 0.0] and units["penalty_source"].tolist() == ["pathologist", "atlas"]
    assert units["first_release_test"].tolist() == [True, False]
    assert units["qc_pass"].all() and not units["low_depth"].any()


def test_use_local_tmp_points_temporary_files_into_the_repository(tmp_path, monkeypatch):
    import os
    import tempfile

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(tempfile, "tempdir", None)

    path = pipeline.use_local_tmp(tmp_path)

    assert path == tmp_path / "results" / "tmp" / "123" and path.is_dir()
    assert os.environ["TMPDIR"] == str(path) and tempfile.gettempdir() == str(path)


# ------------------------------------------------------------------------- F1: thresholds from training rows


def _spot_obs(n=120):
    """Train spots of 4 patients (one fold each), TLS in a third of them, half of the TLS mature."""
    index = np.arange(n)
    obs = pd.DataFrame({
        "kind": "visium", "unit": "spot", "label_source": "pathologist", "cohort": "", "role": "train",
        "split": "train", "patient": [f"p{i % 4}" for i in index], "tls_any": (index % 3 == 0).astype(int),
        "tls_mature": np.where(index % 3 == 0, (index % 6 == 0).astype(float), np.nan),
    })
    obs["tls_three"] = pipeline.three_class_column(obs)
    return obs, index % 4


def test_oof_scores_with_folds_scores_by_the_crossfitted_f1():
    obs, folds = _spot_obs()
    rng = np.random.default_rng(0)
    p = np.clip(0.2 * obs["tls_any"].to_numpy() + rng.uniform(size=len(obs)) * 0.8, 0, 1)  # classes overlap everywhere
    mask = np.ones(len(obs), dtype=bool)

    plain = pipeline.oof_scores(obs, "any", p, mask)
    out = pipeline.oof_scores(obs, "any", p, mask, folds=folds)

    assert out["auroc_spot"] == plain["auroc_spot"] and plain["score"] == plain["auroc_spot"]
    assert out["score"] == out["f1_spot"] and 0 < out["f1_spot"] < 1
    assert {"precision_spot", "recall_spot", "threshold_spot"} <= set(out)
    # the natural prevalence is lower than the sampled one: false positives weigh more, so the F1 drops
    rare = pipeline.oof_scores(obs, "any", p, mask, folds=folds, prior=0.02)
    assert rare["f1_spot"] < out["f1_spot"] and rare["threshold_spot"] > out["threshold_spot"]


def test_decision_thresholds_use_calibration_rows_only():
    units = _units()
    obs = units.obs
    rng = np.random.default_rng(0)
    p = np.clip(0.2 * obs["tls_any"].to_numpy() + rng.uniform(size=len(obs)) * 0.8, 0, 1)  # classes overlap everywhere

    thresholds = pipeline.decision_thresholds(obs, "any", p, {})

    assert set(thresholds) == {"spot", "bulk"} and all(0 < t < 1 for t in thresholds.values())
    # the labels and the scores of test and holdout rows do not move a threshold
    shuffled, p_other = obs.copy(), p.copy()
    outside = ~pipeline.calibration_rows(obs, "any")
    assert set(obs.loc[~outside, "role"]) <= {"train", "distill"}
    assert {"test", "holdout"} <= set(obs.loc[outside, "role"])
    shuffled.loc[outside, "tls_any"] = 1 - shuffled.loc[outside, "tls_any"]
    p_other[outside] = rng.uniform(size=int(outside.sum()))
    assert pipeline.decision_thresholds(shuffled, "any", p_other, {}) == thresholds
    # the natural spot prevalence moves the spot threshold only
    rare = pipeline.decision_thresholds(obs, "any", p, {"spot_prior": {"any": 0.01}})
    assert rare["spot"] > thresholds["spot"] and rare["bulk"] == thresholds["bulk"]


def test_decide_cuts_every_unit_by_the_thresholds_of_its_kind():
    probs = pipeline.three_class(np.array([0.2, 0.6, 0.6, 0.6, 0.9]), np.array([0.9, 0.3, 0.7, 0.7, 0.9]))
    kind = np.array(["spot", "spot", "spot", "bulk", "roi"])
    thresholds = {"any": {"spot": 0.5, "bulk": 0.7}, "mature": {"spot": 0.5, "bulk": 0.5}}

    labels = pipeline.decide(probs, kind, thresholds)

    # below the `any` cut -> none; above it the `mature` cut splits immature / mature; a kind without a cut -> -1
    assert labels.tolist() == [0, 1, 2, 0, -1]


def test_evaluate_split_with_thresholds_adds_decision_metrics_and_keeps_the_rest():
    units = _units()
    obs = units.obs
    y3 = obs["tls_three"].to_numpy(dtype=float)
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(3), len(obs))
    known = ~np.isnan(y3)
    probs[known, y3[known].astype(int)] += 1.0
    probs /= probs.sum(axis=1, keepdims=True)
    thresholds = {"any": {"spot": 0.5, "bulk": 0.5}, "mature": {"spot": 0.5, "bulk": 0.5}}

    plain = pipeline.evaluate_split(obs, probs, "test", n_boot=20)
    table = pipeline.evaluate_split(obs, probs, "test", n_boot=20, thresholds=thresholds)

    assert "f1" not in plain.columns and len(table) == len(plain)
    pd.testing.assert_frame_equal(table[plain.columns], plain)
    spots = table[table["block"] == "visium:spots"].set_index("head")
    assert 0 <= spots.loc["mature", "f1"] <= 1 and 0 <= spots.loc["any", "recall"] <= 1
    assert 0 < spots.loc["any", "f1_all_positive"] < 1
    assert 0 <= spots.loc["3-class", "f1_mature"] <= 1 and 0 <= spots.loc["3-class", "weighted_f1"] <= 1
    # only the head with thresholds gets them; a 1-D P(TLS) works too
    any_only = pipeline.evaluate_split(obs, 1 - probs[:, 0], "test", n_boot=20, thresholds={"any": {"spot": 0.5}})
    by_block = any_only.set_index("block")
    assert np.isfinite(by_block.loc["visium:spots", "f1"]) and np.isnan(by_block.loc["bulk:all", "f1"])


def test_decide_marks_a_unit_without_a_prediction_as_unknown():
    probs = pipeline.three_class(np.array([0.2, 0.6, 0.9]), np.array([0.9, 0.3, 0.9]))
    probs[1] = np.nan
    thresholds = {"any": {"spot": 0.5}, "mature": {"spot": 0.5}}

    assert pipeline.decide(probs, np.array(["spot"] * 3), thresholds).tolist() == [0, -1, 2]


def test_oof_scores_report_the_all_positive_f1_and_skip_spots_without_a_prediction():
    obs, folds = _spot_obs()
    rng = np.random.default_rng(0)
    p = np.clip(0.2 * obs["tls_any"].to_numpy() + rng.uniform(size=len(obs)) * 0.8, 0, 1)
    mask = np.ones(len(obs), dtype=bool)

    out = pipeline.oof_scores(obs, "any", p, mask, folds=folds)
    rare = pipeline.oof_scores(obs, "any", p, mask, folds=folds, prior=0.02)

    assert np.isclose(out["f1_all_positive_spot"], 2 * (1 / 3) / (1 + 1 / 3))  # a third of the spots carry a TLS
    assert np.isclose(rare["f1_all_positive_spot"], 2 * 0.02 / 1.02)  # at the natural prevalence
    holed = p.copy()
    holed[1] = np.nan  # a non-TLS spot the model could not score
    kept = np.arange(len(obs)) != 1
    expected = pipeline.oof_scores(obs[kept], "any", p[kept], mask[kept], folds=folds[kept])
    assert pipeline.oof_scores(obs, "any", holed, mask, folds=folds) == expected


def test_crossfit_three_scores_without_a_labelled_spot_are_nan_not_missing():
    obs, folds = _spot_obs()
    probs = pipeline.three_class(np.full(len(obs), 0.5), np.full(len(obs), 0.5))

    out = pipeline.crossfit_three_scores(obs.assign(tls_three=np.nan), probs, folds)

    assert {"f1_mature_spot", "macro_f1_spot", "weighted_f1_spot", "f1_mature_all_positive_spot"} <= set(out)
    assert all(np.isnan(value) for value in out.values())
    scored = pipeline.crossfit_three_scores(obs, probs, folds)
    assert np.isclose(scored["f1_mature_all_positive_spot"], 2 * (1 / 6) / (1 + 1 / 6))  # a sixth of the spots is mature


def test_mature_vs_rest_marks_only_mature_tls_positive_and_drops_unknown_maturity():
    obs = _units().obs.copy()
    first_tls = obs.index[(obs["tls_any"] == 1).to_numpy()][0]
    obs.loc[first_tls, "tls_mature"] = np.nan  # a TLS of unknown maturity
    obs["tls_three"] = pipeline.three_class_column(obs)

    rest = pipeline.mature_vs_rest(obs)

    three = obs["tls_three"].to_numpy(dtype=float)
    y = rest["tls_any"].to_numpy(dtype=float)
    known = ~np.isnan(three) & (obs["label_source"] == "pathologist").to_numpy()
    assert np.array_equal(y[known], (three[known] == 2).astype(float))
    assert np.isnan(y[~known]).all() and np.isnan(rest.loc[first_tls, "tls_any"])
    assert obs["tls_any"].notna().all()  # the input is not modified


def test_a_score_evaluated_as_head_mature_is_scored_on_tls_units_under_every_maturity_definition():
    units = _units()
    obs = units.obs.copy()
    obs["tls_mature_sfl"] = np.where(obs["tls_any"] == 1, 1.0 - obs["tls_mature"], np.nan)  # differs from own labels
    raw = units.X[:, 1].astype(float)
    score = (raw - raw.min()) / (raw.max() - raw.min())  # a [0, 1] ranking, as the reference scores are
    thresholds = {"mature": pipeline.decision_thresholds(obs, "mature", score, {"spot_prior": {"mature": 0.4}})}

    table = pipeline.evaluate_variants(obs, score, "ood", n_boot=20, thresholds=thresholds, head="mature")

    assert set(table["head"]) == {"mature"} and set(table["labels"]) == {"condition", "sfl"}
    spots = table[(table["block"] == "visium:spots") & (table["labels"] == "condition") & (table["rows"] == "all")]
    expected = pipeline.scored_rows(obs, "mature", "ood") & (obs["unit"] == "spot").to_numpy()
    assert int(spots["n"].iloc[0]) == int(expected.sum())
    assert int(spots["n_pos"].iloc[0]) == int(obs.loc[expected, "tls_mature"].sum())
    assert spots["f1"].notna().all()


def test_maturity_baseline_score_ranks_by_the_gc_genes_inside_the_panel():
    units = _units()
    mature = (units.obs["tls_mature"] == 1).to_numpy()
    units.X[:, 3] += 3 * mature

    scores = pipeline.maturity_baseline_scores(units, {"genes": list(units.var_names)}, ["G3", "G4", "NOT_IN_PANEL"])

    assert set(scores) == {pipeline.GC_BASELINE}
    gc = scores[pipeline.GC_BASELINE]
    assert len(gc) == units.n_obs and gc.min() == 0 and gc.max() == 1
    assert gc[mature].mean() > gc[~mature].mean()
