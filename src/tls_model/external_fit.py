"""File exchange with a model that cannot live in this environment (LightAutoML: its dependency pins conflict with
ours). The model runs as a stand-alone script with its own dependencies (`uv run --script`); it gets the fit rows as
an .npz file and every matrix to score as an .npy file, and writes one .npy of probabilities per score matrix.
The script never sees a test or holdout label."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def write_fit_input(path: Path, X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray, names: list[str]) -> Path:
    """Fit rows of one head: features, 0 / 1 target, row weights, group of every row (patient) and column names."""
    lengths = {len(X), len(y), len(w), len(groups)}
    if len(lengths) != 1:
        raise ValueError(f"fit input rows differ: X {len(X)}, y {len(y)}, w {len(w)}, groups {len(groups)}")
    if X.shape[1] != len(names):
        raise ValueError(f"{X.shape[1]} feature columns but {len(names)} names")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int8), w=np.asarray(w, dtype=np.float64),
             groups=np.asarray(groups, dtype=str), names=np.asarray(names, dtype=str))
    return path


def command(script: Path, fit_input: Path, scores: list[tuple[Path, Path]], timeout: int, cpu_limit: int,
            seed: int, oof: Path | None = None) -> list[str]:
    """Command line of the stand-alone script; `scores` = (matrix to score, where its probabilities go); `oof` =
    where the out-of-fold predictions of the fit rows go (the model's own cross-validation, grouped by patient)."""
    cmd = ["uv", "run", "--script", str(script), "--input", str(fit_input), "--timeout", str(timeout),
           "--cpu-limit", str(cpu_limit), "--seed", str(seed)]
    if oof is not None:
        cmd += ["--oof", str(oof)]
    for matrix, out in scores:
        cmd += ["--score", f"{matrix}={out}"]
    return cmd


def read_predictions(path: Path, n_rows: int, how_to_run: str) -> np.ndarray:
    """Probabilities written by the script, checked against the number of scored rows."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no predictions at {path}; produce them with: {how_to_run}")
    p = np.load(path, allow_pickle=False)
    if len(p) != n_rows:
        raise ValueError(f"{path.name}: {n_rows} rows expected, {len(p)} found")
    return np.asarray(p, dtype=float)


def fit_predict(script: Path, fit_input: Path, scores: list[tuple[Path, Path, int]], timeout: int, cpu_limit: int,
                seed: int, oof: Path | None = None) -> list[np.ndarray]:
    """Run the script and read its predictions; `scores` = (matrix, output, number of rows). With `oof` the script
    also writes the out-of-fold predictions of the fit rows there (read them with `read_predictions`)."""
    cmd = command(script, fit_input, [(matrix, out) for matrix, out, _ in scores], timeout, cpu_limit, seed, oof)
    log.info("external fit: %s", " ".join(cmd))
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"external fit failed (exit {done.returncode}):\n{done.stderr[-4000:]}")
    log.info("external fit log (tail):\n%s", done.stderr[-1500:])
    return [read_predictions(out, n_rows, " ".join(cmd)) for _, out, n_rows in scores]
