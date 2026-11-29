# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "lightautoml==0.4.2",
# ]
# ///
"""LightAutoML in its own environment: fit one binary head on the rows of an .npz file, score .npy matrices.

LightAutoML pins `statsmodels<=0.14.0`; this project needs `statsmodels>=0.15.0`, so the package cannot be installed
next to it. This script carries its own dependencies (PEP 723) and is run by `scripts/compare_tabpfn.py`:

    uv run --script scripts/lightautoml_fit_predict.py --input fit.npz --score X.npy=p.npy [--score ...]
           [--timeout 1800] [--cpu-limit 16] [--seed 42] [--cv 5]
    uv run --script scripts/lightautoml_fit_predict.py --smoke     # builds the environment, fits a toy problem

Input .npz (written by `tls_model.external_fit.write_fit_input`): X (rows x features, float32), y (0 / 1), w (row
weights; soft pseudo-labels arrive as weighted duplicate rows), groups (patient of every row: the internal
cross-validation never splits a patient), names. Every `--score` matrix is an .npy file read memory-mapped and scored
in chunks; its probabilities P(y = 1) go to the paired .npy file. The script never sees a test or holdout label.

LightAutoML works to a time budget (`--timeout`, seconds), so its result depends on the machine and the number of
cores: timeout, cpu limit, package version, seed, wall time and peak memory are logged. Probabilities are raw.
"""

from __future__ import annotations

import argparse
import logging
import resource
import sys
import time

import numpy as np
import pandas as pd

CHUNK = 20_000
TARGET, WEIGHT, GROUP = "__target__", "__weight__", "__group__"
log = logging.getLogger("lightautoml_fit_predict")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit LightAutoML on one head and score matrices.")
    parser.add_argument("--input", help=".npz with X, y, w, groups, names")
    parser.add_argument("--smoke", action="store_true", help="fit and score a small synthetic problem, then exit")
    parser.add_argument("--score", action="append", default=[], metavar="MATRIX.npy=OUT.npy")
    parser.add_argument("--oof", metavar="OUT.npy", help="write the out-of-fold predictions of the fit rows here")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--cpu-limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if args.smoke:
        return smoke(args)
    if not args.input:
        parser.error("--input is required (or --smoke)")
    return fit_and_score(args)


def smoke(args) -> int:
    """Toy problem (weights, groups, one informative feature): proves the environment and the roles work."""
    import tempfile

    rng = np.random.default_rng(0)
    n, width = 600, 12
    X = rng.normal(size=(n, width)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int8)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(f"{tmp}/fit.npz", X=X, y=y, w=rng.uniform(0.5, 2.0, size=n), groups=np.array([f"p{i % 60}" for i in range(n)]),
                 names=np.array([f"gene:{i}" for i in range(width)]))
        np.save(f"{tmp}/score.npy", X[:100])
        args.input, args.score, args.timeout = f"{tmp}/fit.npz", [f"{tmp}/score.npy={tmp}/p.npy"], min(args.timeout, 120)
        args.oof = f"{tmp}/oof.npy"
        fit_and_score(args)
        p, oof = np.load(f"{tmp}/p.npy"), np.load(f"{tmp}/oof.npy")
    agree = float(((p > 0.5) == (y[:100] == 1)).mean())
    oof_agree = float(((oof > 0.5) == (y == 1))[np.isfinite(oof)].mean())
    log.info("SMOKE OK: %d probabilities in [%.3f, %.3f], agreement with the fit labels %.2f; out-of-fold: %d rows, "
             "%d finite, agreement %.2f", len(p), p.min(), p.max(), agree, len(oof), int(np.isfinite(oof).sum()), oof_agree)
    return 0 if len(p) == 100 and np.isfinite(p).all() and len(oof) == n and np.isfinite(oof).any() else 1


def fit_and_score(args) -> int:

    import lightautoml
    from lightautoml.automl.presets.tabular_presets import TabularAutoML
    from lightautoml.tasks import Task

    data = np.load(args.input, allow_pickle=False)
    X = data["X"]
    columns = [f"f{i}" for i in range(X.shape[1])]  # plain names: the real ones carry ':' and '|'
    frame = pd.DataFrame(X, columns=columns)
    frame[TARGET], frame[WEIGHT], frame[GROUP] = data["y"].astype(int), data["w"].astype(float), data["groups"].astype(str)
    log.info("lightautoml %s | fit rows %d x %d features | positives %d | groups %d | timeout %d s | cpu %d | seed %d",
             lightautoml.__version__, *X.shape, int(frame[TARGET].sum()), frame[GROUP].nunique(), args.timeout,
             args.cpu_limit, args.seed)
    start = time.time()
    automl = TabularAutoML(task=Task("binary"), timeout=args.timeout, cpu_limit=args.cpu_limit,
                           reader_params={"cv": args.cv, "random_state": args.seed, "n_jobs": args.cpu_limit})
    oof = automl.fit_predict(frame, roles={"target": TARGET, "weights": WEIGHT, "group": GROUP}, verbose=1)
    log.info("fit done in %.0f s", time.time() - start)
    if args.oof:
        # One value per fit row, in the order of the input: the prediction of the fold models that did not train on
        # the row's group (patient). NaN where the time budget ended before the row's fold was fitted.
        values = np.asarray(oof.data[:, 0], dtype=np.float64)
        if len(values) != len(frame):
            raise ValueError(f"{len(values)} out-of-fold predictions for {len(frame)} fit rows")
        np.save(args.oof, values)
        log.info("out-of-fold predictions: %d rows, %d finite -> %s", len(values), int(np.isfinite(values).sum()), args.oof)

    for pair in args.score:
        matrix_path, out_path = pair.split("=", 1)
        matrix = np.load(matrix_path, mmap_mode="r")
        if matrix.shape[1] != len(columns):
            raise ValueError(f"{matrix_path}: {matrix.shape[1]} columns, the fit has {len(columns)}")
        p = np.empty(len(matrix), dtype=np.float64)
        for begin in range(0, len(matrix), CHUNK):
            part = pd.DataFrame(np.asarray(matrix[begin:begin + CHUNK]), columns=columns)
            p[begin:begin + CHUNK] = automl.predict(part).data[:, 0]
        np.save(out_path, p)
        log.info("scored %s: %d rows -> %s", matrix_path, len(p), out_path)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    log.info("DONE wall %.0f s, peak memory %.1f GB", time.time() - start, peak_gb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
