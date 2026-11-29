"""The condition driver: which commands a step runs, with which config, and what is skipped."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_conditions", ROOT / "scripts" / "run_conditions.py")
run_conditions = importlib.util.module_from_spec(spec)
sys.modules["run_conditions"] = run_conditions
spec.loader.exec_module(run_conditions)

CFG = {"paths": {"processed": "data/processed", "results": "results", "models": "models"}, "qc": {}, "labels": {},
       "features": {}, "distill": {}}


def test_write_config_puts_the_condition_config_into_its_results_folder(tmp_path):
    path = run_conditions.write_config(CFG, "qc_sfl", tmp_path)

    assert path == tmp_path / "results" / "qc_sfl" / "config.yaml"
    written = yaml.safe_load(path.read_text())
    assert written["labels"]["maturity"] == "sfl" and written["paths"]["processed"] == "data/processed_qc_sfl"


def test_every_step_has_a_command_and_notebook_steps_write_an_executed_copy(tmp_path):
    for step in run_conditions.STEPS:
        cmd = run_conditions.step_command(step, "qc", tmp_path)
        assert cmd[0] == sys.executable, step
    train = run_conditions.step_command("train", "qc", tmp_path)
    assert str(tmp_path / "notebooks" / "03_train.ipynb") in train
    assert train[train.index("--output-dir") + 1] == str(tmp_path / "results" / "qc" / "notebooks")
    assert run_conditions.step_command("tabpfn", "qc", tmp_path)[-2:] == ["--families", "tabpfn"]


def test_saved_model_step_belongs_to_the_base_condition_only():
    assert run_conditions.applies("saved", "base") and not run_conditions.applies("saved", "qc")
    assert all(run_conditions.applies(step, "qc") for step in run_conditions.STEPS if step != "saved")


def test_run_condition_skips_done_steps_and_stops_after_a_failure(tmp_path):
    calls = []

    def runner(cmd, env, log_path):
        calls.append(cmd[-1])
        return 0 if "02_load_bulk" in cmd[-1] else 1

    done = tmp_path / "results" / "qc" / ".done"
    failed = run_conditions.run_condition("qc", ["prepare", "train", "holdout"], CFG, tmp_path, runner, force=False)

    assert failed == ["qc:train"] and len(calls) == 2  # holdout is not attempted after the failed train step
    assert (done / "prepare").exists() and not (done / "train").exists()
    calls.clear()
    run_conditions.run_condition("qc", ["prepare"], CFG, tmp_path, runner, force=False)
    assert calls == []  # prepare is done: skipped
    run_conditions.run_condition("qc", ["prepare"], CFG, tmp_path, runner, force=True)
    assert len(calls) == 1


def test_subprocesses_get_the_config_of_their_condition(tmp_path):
    seen = {}

    def runner(cmd, env, log_path):
        seen["config"] = env[run_conditions.pipeline.CONFIG_ENV]
        return 0

    run_conditions.run_condition("base", ["prepare"], CFG, tmp_path, runner, force=False)

    assert seen["config"] == str(tmp_path / "results" / "base" / "config.yaml")


def test_unknown_step_is_rejected():
    with pytest.raises(KeyError):
        run_conditions.step_command("nope", "qc", ROOT)


def test_saved_model_scores_only_rows_it_never_saw():
    import pandas as pd

    spec2 = importlib.util.spec_from_file_location("score_saved_model", ROOT / "scripts" / "score_saved_model.py")
    module = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(module)
    obs = pd.DataFrame({
        "kind": ["bulk", "bulk", "bulk", "bulk", "visium"],
        "cohort": ["TCGA-LUAD", "TCGA-LUAD", "TCGA-STAD", "TCGA-BRCA", "V"],
        "split": ["ood", "ood", "test", "train", "ood"],
        "first_release_test": [True, False, False, False, False],
    })

    keep = module.unseen_rows(obs, ["TCGA-LUAD", "TCGA-BRCA"])

    # LUAD: only its old test patients; STAD: never fitted; BRCA train row: not scored at all; Visium holdout: kept
    assert keep.tolist() == [True, False, True, False, True]


def test_saved_model_step_is_opt_in():
    # the first-release model needs genes (ADIRF) that today's base panel drops; the row is left out (Nadja, 2026-11-29)
    assert "saved" not in run_conditions.DEFAULT_STEPS and "tabpfn" not in run_conditions.DEFAULT_STEPS
