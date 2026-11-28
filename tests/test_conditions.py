"""Per-condition configuration, paths and the evaluation variants (row sets and maturity definitions)."""

import numpy as np
import pandas as pd
import pytest
import yaml

from tls_model import conditions, pipeline


def _obs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    any_tls = np.tile([0.0, 1.0], n // 2)
    sfl = np.where(any_tls == 1, np.tile([1.0, 1.0, 0.0, 0.0], n // 4), np.nan)
    legacy = np.where(any_tls == 1, np.tile([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], n // 8), np.nan)
    obs = pd.DataFrame(
        {
            "kind": "visium", "unit": "spot", "cohort": "C", "section": np.repeat([f"s{i}" for i in range(n // 4)], 4),
            "patient": np.repeat([f"p{i}" for i in range(n // 4)], 4), "split": "ood", "label_source": "pathologist",
            "tls_any": any_tls, "tls_mature": legacy, "tls_mature_sfl": sfl, "tls_mature_legacy": legacy,
            "qc_pass": np.tile([True, True, True, False], n // 4), "low_depth": np.repeat([True, False], n // 2),
        },
        index=[f"u{i}" for i in range(n)],
    )
    obs["tls_three"] = pipeline.three_class_label(obs["tls_any"], obs["tls_mature"])
    probs = rng.dirichlet(np.ones(3), size=n)
    return obs, probs


def test_load_config_reads_the_file_named_by_the_environment(tmp_path, monkeypatch):
    (tmp_path / "other.yaml").write_text(yaml.safe_dump({"paths": {"results": "results/x"}}))
    monkeypatch.setenv(pipeline.CONFIG_ENV, str(tmp_path / "other.yaml"))

    assert pipeline.load_config()["paths"]["results"] == "results/x"
    assert pipeline.config_path(tmp_path) == tmp_path / "other.yaml"


def test_config_path_defaults_to_the_repository_config(tmp_path, monkeypatch):
    monkeypatch.delenv(pipeline.CONFIG_ENV, raising=False)

    assert pipeline.config_path(tmp_path) == tmp_path / "config.yaml"


def test_model_file_follows_the_models_path_of_the_config(tmp_path):
    assert pipeline.model_file({"paths": {}}, tmp_path) == tmp_path / "models" / "tls_model.pkl"
    assert pipeline.model_file({"paths": {"models": "models/qc"}}, tmp_path) == tmp_path / "models/qc/tls_model.pkl"


def test_label_penalty_defaults_to_zero():
    assert pipeline.label_penalty({}) == 0.0
    assert pipeline.label_penalty({"distill": {"label_penalty": 1.0}}) == 1.0


def test_condition_config_overrides_settings_and_separates_the_paths():
    base = {"paths": {"processed": "data/processed", "results": "results", "models": "models", "bulk_public": "data/bulk"},
            "qc": {"min_genes": 200, "filter_spots": True}, "labels": {"maturity": "sfl", "aggregate_is_tls": True},
            "features": {"gc_signature": True, "n_hvg": 500, "n_panel": 30}, "distill": {"label_penalty": 1.0}}

    cfg = conditions.condition_config(base, "qc")

    assert cfg["qc"] == {"min_genes": 200, "filter_spots": True}
    assert cfg["labels"] == {"maturity": "legacy", "aggregate_is_tls": True}
    assert cfg["features"] == {"gc_signature": False, "n_hvg": 0, "n_panel": 30}
    assert cfg["distill"]["label_penalty"] == 0.0
    assert cfg["paths"] == {"processed": "data/processed_qc", "results": "results/qc", "models": "models/qc",
                            "bulk_public": "data/bulk"}
    assert base["labels"]["maturity"] == "sfl" and base["paths"]["results"] == "results"  # the input is not mutated


def test_conditions_form_a_chain_that_changes_one_thing_at_a_time():
    assert list(conditions.CONDITIONS) == ["base", "qc", "qc_sfl", "qc_sfl_feat", "qc_sfl_feat_pen"]
    flat = [conditions.CONDITIONS[c] for c in conditions.CONDITIONS]
    changed = [sorted(k for k in a if a[k] != b[k]) for a, b in zip(flat, flat[1:])]

    assert changed == [["qc.filter_spots"], ["labels.maturity"], ["features.gc_signature", "features.n_hvg"],
                       ["distill.label_penalty"]]


def test_unknown_condition_is_an_error():
    with pytest.raises(KeyError, match="unknown condition"):
        conditions.condition_config({"paths": {}}, "nope")


def test_evaluate_variants_adds_qc_and_low_depth_row_sets_and_the_sfl_definition():
    obs, probs = _obs()

    table = pipeline.evaluate_variants(obs, probs, "ood", n_boot=20)

    spots = table[(table["block"] == "visium:spots") & (table["head"] == "any")].set_index(["rows", "labels"])
    assert spots.loc[("all", "condition"), "n"] == 40
    assert spots.loc[("qc_pass", "condition"), "n"] == 30
    assert spots.loc[("no_low_depth", "condition"), "n"] == 20
    mature = table[(table["block"] == "visium:spots") & (table["head"] == "mature")].set_index(["rows", "labels"])
    assert mature.loc[("all", "condition"), "n_pos"] == 15 and mature.loc[("all", "sfl"), "n_pos"] == 10
    # head any does not depend on the maturity definition: it is not repeated under `sfl`
    assert ("all", "sfl") not in spots.index


def test_evaluate_variants_skips_row_sets_that_change_nothing():
    obs, probs = _obs()
    obs = obs.assign(qc_pass=True, low_depth=False, tls_mature=obs["tls_mature_sfl"])
    obs["tls_three"] = pipeline.three_class_label(obs["tls_any"], obs["tls_mature"])

    table = pipeline.evaluate_variants(obs, probs, "ood", n_boot=20)

    assert set(zip(table["rows"], table["labels"])) == {("all", "condition")}
    plain = pipeline.evaluate_split(obs, probs, "ood", n_boot=20)
    assert len(table) == len(plain)
