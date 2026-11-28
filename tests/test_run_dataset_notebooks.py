import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_dataset_notebooks as driver  # noqa: E402


def _notebook(path: Path, executed: bool = True) -> Path:
    cell = {"cell_type": "code", "source": "1 + 1", "metadata": {}, "outputs": [],
            "execution_count": 1 if executed else None}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    return path


def _yaml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


QC_YAML = """
qc:
  - template: spatial_qc
    output: 03_qc_spatial.ipynb
    parameters: {dataset: demo, h5ad_dir: data/demo}
"""


@pytest.fixture
def repo(tmp_path):
    _notebook(tmp_path / "datasets" / "_templates" / "spatial_qc.ipynb", executed=False)
    return tmp_path


def test_plan_is_download_then_annotations_then_qc(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "01_download.ipynb")
    _notebook(dataset / "02_annotations.ipynb")
    _yaml(dataset / "dataset.yaml", QC_YAML)

    steps = driver.plan(dataset, repo / "datasets" / "_templates")

    assert [s.kind for s in steps] == ["download", "annotations", "qc"]
    assert [s.name for s in steps] == ["01_download.ipynb", "02_annotations.ipynb", "03_qc_spatial.ipynb"]
    assert steps[2].parameters == {"dataset": "demo", "h5ad_dir": "data/demo"}
    assert steps[2].source == repo / "datasets" / "_templates" / "spatial_qc.ipynb"


def test_plan_skips_missing_notebooks_and_a_missing_yaml(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "02_annotations.ipynb")

    steps = driver.plan(dataset, repo / "datasets" / "_templates")

    assert [s.kind for s in steps] == ["annotations"]


def test_plan_rejects_a_qc_entry_without_a_template_file(repo):
    dataset = repo / "datasets" / "demo"
    _yaml(dataset / "dataset.yaml", QC_YAML.replace("spatial_qc", "nope"))

    with pytest.raises(FileNotFoundError, match="nope"):
        driver.plan(dataset, repo / "datasets" / "_templates")


def test_datasets_come_from_the_folders_and_underscore_folders_are_skipped(repo):
    (repo / "datasets" / "beta").mkdir()
    (repo / "datasets" / "alpha").mkdir()

    assert driver.dataset_dirs(repo / "datasets") == [repo / "datasets" / "alpha", repo / "datasets" / "beta"]


def test_is_done_is_false_for_a_missing_output_and_true_for_a_fresh_one(repo, tmp_path):
    dataset = repo / "datasets" / "demo"
    _yaml(dataset / "dataset.yaml", QC_YAML)
    step = driver.plan(dataset, repo / "datasets" / "_templates")[0]

    assert not driver.is_done(step)
    _notebook(step.output, executed=True)
    assert driver.is_done(step)


def test_an_in_place_notebook_with_an_unexecuted_cell_is_not_done(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "01_download.ipynb", executed=False)
    step = driver.plan(dataset, repo / "datasets" / "_templates")[0]

    assert not driver.is_done(step)
    _notebook(dataset / "01_download.ipynb", executed=True)
    assert driver.is_done(step)


def test_an_output_older_than_its_template_is_not_done(repo):
    dataset = repo / "datasets" / "demo"
    _yaml(dataset / "dataset.yaml", QC_YAML)
    step = driver.plan(dataset, repo / "datasets" / "_templates")[0]
    _notebook(step.output, executed=True)
    import os

    os.utime(step.output, (0, 0))

    assert not driver.is_done(step)


def test_run_executes_every_step_and_returns_no_failure(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "01_download.ipynb", executed=False)
    _yaml(dataset / "dataset.yaml", QC_YAML)
    calls = []

    failed = driver.run_datasets(repo, [dataset], lambda step: calls.append(step.name), force=True)

    assert calls == ["01_download.ipynb", "03_qc_spatial.ipynb"]
    assert failed == []


def test_a_failing_step_stops_only_the_later_steps_of_its_own_dataset(repo):
    for name in ("a_demo", "b_demo"):
        _notebook(repo / "datasets" / name / "01_download.ipynb", executed=False)
        _yaml(repo / "datasets" / name / "dataset.yaml", QC_YAML)
    done = []

    def execute(step):
        done.append(f"{step.dataset}/{step.name}")
        if step.dataset == "a_demo" and step.kind == "download":
            raise RuntimeError("boom")

    failed = driver.run_datasets(repo, driver.dataset_dirs(repo / "datasets"), execute, force=True)

    assert done == ["a_demo/01_download.ipynb", "b_demo/01_download.ipynb", "b_demo/03_qc_spatial.ipynb"]
    assert failed == ["a_demo/01_download.ipynb"]


def test_done_steps_are_skipped_unless_force(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "01_download.ipynb", executed=True)
    calls = []

    assert driver.run_datasets(repo, [dataset], lambda s: calls.append(s.name), force=False) == []
    assert calls == []
    driver.run_datasets(repo, [dataset], lambda s: calls.append(s.name), force=True)
    assert calls == ["01_download.ipynb"]


def test_only_restricts_the_step_kinds(repo):
    dataset = repo / "datasets" / "demo"
    _notebook(dataset / "01_download.ipynb", executed=False)
    _yaml(dataset / "dataset.yaml", QC_YAML)
    calls = []

    driver.run_datasets(repo, [dataset], lambda s: calls.append(s.kind), force=True, only="qc")

    assert calls == ["qc"]


def test_selected_dataset_names_restrict_the_run(repo):
    for name in ("alpha", "beta"):
        (repo / "datasets" / name).mkdir()

    selected = driver.selected_dirs(repo / "datasets", ["beta"])

    assert [p.name for p in selected] == ["beta"]


def test_an_unknown_dataset_name_is_an_error(repo):
    with pytest.raises(ValueError, match="nope"):
        driver.selected_dirs(repo / "datasets", ["nope"])
