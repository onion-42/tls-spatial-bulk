"""Execute the notebooks of every dataset folder (papermill), logged and resumable.

    uv run --with papermill python scripts/run_dataset_notebooks.py               # every dataset
    uv run --with papermill python scripts/run_dataset_notebooks.py demo --force  # one dataset, ignore skip-done
    uv run --with papermill python scripts/run_dataset_notebooks.py --only qc

A dataset folder `datasets/<name>/` (names starting with `_` are skipped) may contain `01_download.ipynb`,
`02_annotations.ipynb` (executed in place) and a `dataset.yaml` listing QC runs of a shared template:

    qc:
      - template: spatial_qc            # datasets/_templates/<template>.ipynb
        output: 03_qc_spatial.ipynb     # executed copy, written into the dataset folder
        parameters: {dataset: demo, h5ad_dir: data/external/demo/h5ad, out_dir: results/datasets/demo}

Every run uses the repository root as working directory, so relative parameter paths are relative to the root.
A failing step stops the later steps of its own dataset only; the log is `results/dataset_notebooks.log`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import pipeline  # noqa: E402

DATASETS_DIR = ROOT / "datasets"
TEMPLATES_DIR = DATASETS_DIR / "_templates"
LOG_PATH = ROOT / "results" / "dataset_notebooks.log"
IN_PLACE_NOTEBOOKS = (("download", "01_download.ipynb"), ("annotations", "02_annotations.ipynb"))
KINDS = ("download", "annotations", "qc")
TIMEOUT_SECONDS = 7200
log = logging.getLogger("run_dataset_notebooks")


@dataclass(frozen=True)
class Step:
    dataset: str
    kind: str  # one of KINDS
    source: Path  # notebook that is executed (template, or the output itself when run in place)
    output: Path  # executed notebook
    parameters: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.output.name

    @property
    def in_place(self) -> bool:
        return self.source == self.output


def dataset_dirs(datasets_dir: Path) -> list[Path]:
    """Every dataset folder, sorted by name; folders starting with `_` are not datasets."""
    if not datasets_dir.is_dir():
        return []
    return sorted((p for p in datasets_dir.iterdir() if p.is_dir() and not p.name.startswith("_")), key=lambda p: p.name)


def selected_dirs(datasets_dir: Path, names: list[str]) -> list[Path]:
    """The dataset folders named on the command line (all of them when `names` is empty)."""
    folders = dataset_dirs(datasets_dir)
    if not names:
        return folders
    by_name = {p.name: p for p in folders}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"unknown dataset(s): {', '.join(unknown)}; available: {', '.join(by_name) or 'none'}")
    return [by_name[n] for n in names]


def plan(dataset_dir: Path, templates_dir: Path) -> list[Step]:
    """The steps of one dataset, in execution order. Pure: it only looks at the file system."""
    steps = [
        Step(dataset_dir.name, kind, dataset_dir / name, dataset_dir / name)
        for kind, name in IN_PLACE_NOTEBOOKS
        if (dataset_dir / name).is_file()
    ]
    config_path = dataset_dir / "dataset.yaml"
    if not config_path.is_file():
        return steps
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for entry in config.get("qc") or []:
        template = templates_dir / f"{entry['template']}.ipynb"
        if not template.is_file():
            raise FileNotFoundError(f"{config_path}: template {entry['template']!r} not found at {template}")
        steps.append(Step(dataset_dir.name, "qc", template, dataset_dir / entry["output"],
                          dict(entry.get("parameters") or {})))
    return steps


def _all_cells_executed(path: Path) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [c for c in notebook.get("cells", []) if c.get("cell_type") == "code"]
    return bool(code_cells) and all(c.get("execution_count") for c in code_cells)


def is_done(step: Step) -> bool:
    """The output exists and is newer than its template; an in-place notebook must also be fully executed."""
    if not step.output.is_file():
        return False
    if step.in_place:
        return _all_cells_executed(step.output)
    return step.output.stat().st_mtime >= step.source.stat().st_mtime


def papermill_executor(root: Path):
    """Executor that runs one step with papermill, with `root` as working directory."""

    def execute(step: Step) -> None:
        import papermill

        step.output.parent.mkdir(parents=True, exist_ok=True)
        papermill.execute_notebook(
            str(step.source), str(step.output), parameters=step.parameters, cwd=str(root),
            progress_bar=False, request_save_on_cell_execute=True, execution_timeout=TIMEOUT_SECONDS,
        )

    return execute


def run_datasets(root: Path, dataset_dirs_: list[Path], execute, force: bool = False, only: str = "") -> list[str]:
    """Execute every planned step; returns the ids (`<dataset>/<notebook>`) of the failed ones."""
    templates_dir = root / "datasets" / "_templates"
    jobs = []
    for dataset_dir in dataset_dirs_:
        steps = [s for s in plan(dataset_dir, templates_dir) if not only or s.kind == only]
        jobs.append((dataset_dir.name, steps))
    total = sum(len(steps) for _, steps in jobs)
    failed: list[str] = []
    index = 0
    for dataset, steps in jobs:
        for step in steps:
            index += 1
            step_id = f"{dataset}/{step.name}"
            if not force and is_done(step):
                log.info("[%d/%d] SKIP %s (up to date)", index, total, step_id)
                continue
            log.info("[%d/%d] START %s", index, total, step_id)
            try:
                execute(step)
            except Exception:
                failed.append(step_id)
                log.error("[%d/%d] FAIL %s\n%s", index, total, step_id, traceback.format_exc())
                log.error("later steps of dataset %s are skipped", dataset)
                break
            log.info("[%d/%d] OK %s", index, total, step_id)
    log.info("SUMMARY steps=%d failed=%d", total, len(failed))
    if failed:
        log.error("FAILED STEPS: %s", ", ".join(failed))
    return failed


def main(argv: list[str] | None = None) -> int:
    pipeline.use_local_tmp(ROOT)  # no temporary files outside the repository
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help="dataset folder names; default: every folder in datasets/")
    parser.add_argument("--force", action="store_true", help="re-execute steps that look up to date")
    parser.add_argument("--only", choices=KINDS, default="", help="run only this kind of step")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (working directory of every run)")
    args = parser.parse_args(argv)

    (args.root / "results").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(args.root / LOG_PATH.relative_to(ROOT)), logging.StreamHandler(sys.stdout)],
    )
    folders = selected_dirs(args.root / "datasets", args.datasets)
    failed = run_datasets(args.root, folders, papermill_executor(args.root), args.force, args.only)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
