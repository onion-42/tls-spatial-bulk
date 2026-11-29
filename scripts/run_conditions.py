"""Run the pipeline in every condition of the "models x conditions" comparison (`tls_model.conditions`): one logged,
idempotent driver. Heavy: run it on a cluster node, one condition per job (see `scripts/slurm/`).

    python scripts/run_conditions.py                         # every condition, every CPU step
    python scripts/run_conditions.py qc qc_sfl               # some conditions
    python scripts/run_conditions.py base --steps tabpfn collect     # the GPU step of one condition, then the tables

Steps of one condition, in order (a failed step stops the later steps of that condition only):
    prepare      notebooks/02_load_bulk.ipynb   unit table -> data/processed_<code>/
    train        notebooks/03_train.ipynb       CV, self-distillation, model -> models/<code>/, test metrics
    holdout      notebooks/04_predict_ood.ipynb holdout metrics
    saved        scripts/score_saved_model.py   the model saved before this work, no refit (condition `base` only;
                 opt-in: that model needs genes, e.g. ADIRF, that today's panel drops, so it is not a default step)
    baselines    scripts/score_baselines.py     dummy + published signatures
    families     scripts/compare_tabpfn.py --families logreg lgbm pca_logreg
    lightautoml  scripts/compare_tabpfn.py --families lightautoml       (own environment, time budget)
    tabpfn       scripts/compare_tabpfn.py --families tabpfn            (needs a GPU; not in the default steps)
    collect      scripts/compare_tabpfn.py --collect                    (tables from every cached family)

Every condition has its own config (results/<code>/config.yaml, passed to the steps through the environment
variable TLS_MODEL_CONFIG), processed data, model and results. Executed notebook copies go to
results/<code>/notebooks/. A finished step leaves a marker in results/<code>/.done/ and is skipped on a re-run
(`--force` repeats it). Needs the section files of notebook 01 (data/visium/h5ad). Log: results/run_conditions.log.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import conditions, pipeline  # noqa: E402

NOTEBOOKS = {"prepare": "02_load_bulk", "train": "03_train", "holdout": "04_predict_ood"}
SCRIPTS = {
    "saved": ["scripts/score_saved_model.py"],
    "baselines": ["scripts/score_baselines.py"],
    "families": ["scripts/compare_tabpfn.py", "--families", "logreg", "lgbm", "pca_logreg"],
    "lightautoml": ["scripts/compare_tabpfn.py", "--families", "lightautoml"],
    "tabpfn": ["scripts/compare_tabpfn.py", "--families", "tabpfn"],
    "collect": ["scripts/compare_tabpfn.py", "--collect"],
}
STEPS = ("prepare", "train", "holdout", "saved", "baselines", "families", "lightautoml", "tabpfn", "collect")
DEFAULT_STEPS = tuple(step for step in STEPS if step not in ("tabpfn", "saved"))  # GPU step; saved: see the docstring
ONLY_IN = {"saved": ("base",)}  # step -> the conditions it belongs to
ALWAYS = ("collect",)  # cheap steps that are repeated on every run (their inputs grow)
log = logging.getLogger("run_conditions")


def applies(step: str, code: str) -> bool:
    return code in ONLY_IN.get(step, (code,))


def write_config(cfg: dict, code: str, root: Path) -> Path:
    """The config of one condition, written next to its results."""
    condition = conditions.condition_config(cfg, code)
    path = Path(root) / condition["paths"]["results"] / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(condition, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def step_command(step: str, code: str, root: Path) -> list[str]:
    root = Path(root)
    if step in NOTEBOOKS:
        out_dir = root / conditions.condition_config({"paths": {}}, code)["paths"]["results"] / "notebooks"
        return [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                "--ExecutePreprocessor.timeout=-1", "--output-dir", str(out_dir),
                str(root / "notebooks" / f"{NOTEBOOKS[step]}.ipynb")]
    script, *arguments = SCRIPTS[step]
    return [sys.executable, str(root / script), *arguments]


def run_subprocess(cmd: list[str], env: dict, log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(cmd)}\n")
        handle.flush()
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode


def run_condition(code: str, steps: list[str], cfg: dict, root: Path, runner=run_subprocess, force: bool = False) -> list[str]:
    """Run the steps of one condition in order; returns the failed step as ["<code>:<step>"] (empty when none)."""
    config = write_config(cfg, code, root)
    done_dir = config.parent / ".done"
    done_dir.mkdir(exist_ok=True)
    (config.parent / "notebooks").mkdir(exist_ok=True)
    env = {**os.environ, pipeline.CONFIG_ENV: str(config)}
    todo = [step for step in steps if applies(step, code)]
    for i, step in enumerate(todo, 1):
        marker = done_dir / step
        if marker.exists() and not force and step not in ALWAYS:
            log.info("%s [%d/%d] SKIP (done) %s", code, i, len(todo), step)
            continue
        log.info("%s [%d/%d] START %s", code, i, len(todo), step)
        start = time.time()
        status = runner(step_command(step, code, root), env, config.parent / f"step_{step}.log")
        minutes = (time.time() - start) / 60
        if status != 0:
            log.error("%s [%d/%d] FAIL %s after %.1f min (exit %s); see %s", code, i, len(todo), step, minutes, status,
                      config.parent / f"step_{step}.log")
            return [f"{code}:{step}"]
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")
        log.info("%s [%d/%d] OK %s in %.1f min", code, i, len(todo), step, minutes)
    return []


def main() -> int:
    pipeline.use_local_tmp(ROOT)  # no temporary files outside the repository
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conditions", nargs="*", default=list(conditions.CONDITIONS), help="condition codes (default: all)")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(DEFAULT_STEPS))
    parser.add_argument("--force", action="store_true", help="repeat steps that are marked done")
    args = parser.parse_args()
    unknown = [code for code in args.conditions if code not in conditions.CONDITIONS]
    if unknown:
        parser.error(f"unknown condition(s) {unknown}; known: {list(conditions.CONDITIONS)}")
    (ROOT / "results").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "results" / "run_conditions.log"), logging.StreamHandler(sys.stdout)])
    cfg = pipeline.load_config(ROOT / "config.yaml")
    steps = [step for step in STEPS if step in args.steps]
    failed: list[str] = []
    for i, code in enumerate(args.conditions, 1):
        log.info("[%d/%d] START condition %s, steps %s", i, len(args.conditions), code, steps)
        try:
            failed += run_condition(code, steps, cfg, ROOT, force=args.force)
        except Exception:  # noqa: BLE001 - one condition must not stop the others
            failed.append(f"{code}:driver")
            log.exception("[%d/%d] FAIL condition %s", i, len(args.conditions), code)
    log.info("SUMMARY conditions=%d failed=%d", len(args.conditions), len(failed))
    if failed:
        log.error("FAILED: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
