"""Side experiment: TabPFN, LightAutoML and the PCA baseline against the existing families, same rows, same blocks
and bootstrap as the model (`pipeline.evaluate_variants`). The deployed model (models/tls_model.pkl) is only read.

Feature selection (`--selection`):
    own      (default) every family selects for itself: lgbm by the deployed selector (its own SHAP), logreg by its
             own elastic-net coefficients (`coef`), tabpfn takes every base column (`all`, no selection)
    shared   one panel per head, chosen by the deployed selector, for all families (first version of the experiment)
Tables and caches of `own` carry the suffix `_own`; `shared` keeps the unsuffixed names.

Models (`--families`): dummy (constant = gold training prevalence), logreg (family enet), lgbm, pca_logreg
(StandardScaler -> PCA -> logistic regression on every gene column), tabpfn, lightautoml; all but dummy as
    teacher   fitted on the gold Visium train rows only
    student   fitted on the Visium train rows + the TCGA distill rows with the soft labels of its own teacher
              (+ the hard-label penalty of the config, `distill.label_penalty`)
LightAutoML lives in its own environment (`scripts/lightautoml_fit_predict.py`, run with `uv run --script`): it
takes every base column, its internal cross-validation is grouped by patient, and it works to a time budget
(`--lightautoml-timeout` seconds per fit, 4 fits), so its numbers depend on the machine and the number of cores.
Heads any and mature are fitted; the 3-class rows are their product (hierarchy form). Raw head probabilities, no
calibration: read AUROC / AUPRC (rank-based), not Brier, across models.

F1, precision and recall need a decision threshold. It is fitted on training rows only, per family, role, head and
unit kind (`family_thresholds`): out-of-fold predictions of the gold train spots (5 folds by patient, the feature
panel selected inside every fold; LightAutoML: its own cross-validation, grouped by patient) and the
pathologist-labelled distill bulk rows. No test or holdout row takes part. The thresholds and the predictions behind
them are saved next to the cache: results/tabpfn/<family>_thresholds.json and <family>_oof.npz. A cache without
thresholds (made before 2026-11-29) gives a table without the F1 columns.

TabPFN and the soft labels: the distill rows enter as weighted duplicates (`pipeline.fit_set`). `--weights resample`
(default) turns the weights into row frequencies by a weighted bootstrap of the fit rows; `--weights native` passes
them to `TabPFNClassifier.fit(sample_weight=...)`, which upstream marks experimental and which raises when the
checkpoint takes no row weights. Either way the student is an approximation of the exact log-loss distillation that
logreg and lgbm get.

    uv sync --group tabpfn                               # needs TABPFN_TOKEN (licence: https://ux.priorlabs.ai) and a GPU
    uv run python scripts/compare_tabpfn.py --pilot      # TabPFN teacher, head any, test split only: time + GPU memory
    uv run python scripts/compare_tabpfn.py              # -> results/tabpfn_comparison_own.tsv, results/tabpfn_deltas_own.tsv
    uv run python scripts/compare_tabpfn.py --families lightautoml   # one family; the table is rebuilt from all caches
    uv run python scripts/compare_tabpfn.py --collect    # no fit: the table from the caches that exist

The table carries the columns `rows` (all / qc_pass / no_low_depth) and `labels` (condition / sfl): see
`pipeline.evaluate_variants`. Paths follow the config in use (`pipeline.config_path`), so a condition of
`scripts/run_conditions.py` writes to its own results folder.

Idempotent: the predictions of a finished family are cached in results/tabpfn/<family>.npz and reused on a re-run;
delete that folder after changing the data, config.yaml or models/tls_model.pkl. The metrics of each family, role and
split are cached in results/tabpfn/metrics/*_v2.pkl (recomputed when the .npz or units.h5ad is newer), so a later step that
rebuilds the table scores only the new families. The bootstrap uses `TLS_N_JOBS` / the Slurm cores (`evaluate.n_jobs`). With `--weights resample` the TabPFN
fit rows are one weighted bootstrap draw (fixed seed): that noise is not part of the reported intervals.
Log: results/compare_tabpfn.log. Needs notebooks 01-03 (data/processed, models/tls_model.pkl).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import external_fit, pipeline, prepare  # noqa: E402
from tls_model.models import TABPFN_WEIGHTS, three_class  # noqa: E402

# label in the tables -> HeadModel family
FAMILIES = {"logreg": "enet", "lgbm": "lgbm", "pca_logreg": "pca_logreg", "tabpfn": "tabpfn"}
EXTERNAL = ("lightautoml",)  # fitted by a stand-alone script in its own environment
DEFAULT_FAMILIES = tuple(FAMILIES)
DELTA_FAMILIES = ("logreg", "lgbm", "tabpfn")
# family -> its own selector; lgbm keeps the deployed one; pca_logreg takes every gene column whatever the selector
OWN_SELECTOR = {"enet": "coef", "tabpfn": "all", "pca_logreg": None}
LIGHTAUTOML_SCRIPT = ROOT / "scripts" / "lightautoml_fit_predict.py"
ROLES = ("teacher", "student")
HEADS = ("any", "mature")
SPLITS = ("test", "ood")
CHUNK = 10_000  # units per feature chunk: the unit table alone is ~7 GB (see scripts/score_baselines.py)
log = logging.getLogger("compare_tabpfn")


def gpu_peak_gb() -> float:
    """Peak GPU memory of this process in GB; NaN without torch / CUDA."""
    try:
        import torch
    except ImportError:
        return float("nan")
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else float("nan")


def cache_file(cache: Path, label: str, weights: str, suffix: str) -> Path:
    return cache / (f"{label}_{weights}{suffix}.npz" if label == "tabpfn" else f"{label}{suffix}.npz")


def side_file(path: Path, name: str) -> Path:
    """A file that belongs to the prediction cache `path`: <stem>_<name> in the same folder."""
    return path.with_name(f"{path.stem}_{name}")


def cached_metrics(path: Path, sources: list[Path], compute) -> pd.DataFrame:
    """The metrics table pickled at `path` when it is newer than every file in `sources` (the predictions and the
    units it was computed from); otherwise `compute()`, saved there. Each family is then scored once per condition,
    not again by every later step that rebuilds the comparison table."""
    if path.exists() and path.stat().st_mtime >= max(source.stat().st_mtime for source in sources):
        return pd.read_pickle(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(path)
    return table


def fit_family(family, B, names, obs, meta, cfg, selectors, weights, panels, heads=HEADS, roles=ROLES, own=True) -> dict:
    """{role: {head: fitted HeadModel}}. `panels` caches the feature panel: it is selected once, on the gold teacher
    rows, and reused by the student. With `own` the cache key is (family, head) and the selector is the family's own
    (`OWN_SELECTOR`); without it the key is the head alone, so every family sees the same columns. The main pipeline
    instead lets a student re-select on its own fit set."""
    fc, seed = cfg["features"], cfg["split"]["seed"]

    def fit_head(role: str, head: str, X, y, w):
        selector = OWN_SELECTOR.get(family, selectors[head]) if own else selectors[head]
        key = (family, head) if own else head
        candidate = {"family": family, "selector": selector, "tabpfn_weights": weights}
        start = time.time()
        model = pipeline.make_head(candidate, meta, fc["n_panel"], fc["n_pair_genes"], seed, panels.get(key))
        model.fit(X, names, y, w)
        panels.setdefault(key, (model.panel, model.pair_genes))
        log.info("fit %s %s %s: %d rows x %d features, %.0f s", family, role, head, len(y), len(model.panel),
                 time.time() - start)
        return model

    out = {"teacher": {head: fit_head("teacher", head, *pipeline.fit_set(B, obs, head, None)) for head in heads}}
    if "student" not in roles:
        return out
    distill = pipeline.distill_rows(obs)
    final = {}
    for head in heads:
        final[head] = np.full(len(obs), np.nan)
        final[head][distill] = out["teacher"][head].predict_proba(B[distill], names)
    pseudo = pipeline.PseudoLabels(rows=distill, by_fold={}, final=final, label_penalty=pipeline.label_penalty(cfg))
    out["student"] = {head: fit_head("student", head, *pipeline.fit_set(B, obs, head, pseudo)) for head in heads}
    return out


def family_thresholds(family, B, names, obs, meta, cfg, selectors, weights, fitted, own=True) -> tuple[dict, dict]:
    """Decision thresholds {role: {head: {calibration kind: t}}} of one family and the predictions they are fitted
    on ({"<role>_<head>": one value per fit unit}). `obs` holds train and distill rows only, so no test or holdout
    row is in reach. Spots: out-of-fold predictions from the patient folds and the student scheme of the main
    pipeline (`pipeline.run_cv`: the fold-f student takes the soft labels of the fold-f teacher; the panel is
    selected inside every fold, while the full student reuses the full teacher's panel). Bulk: the
    pathologist-labelled distill rows, which a teacher never fits on and a student fits on with soft labels (out
    of fold when the label penalty is on, else the full student's own predictions, as in `pipeline.fit_final`)."""
    fc = cfg["features"]
    cv = dict(n_folds=cfg["split"]["cv_folds"], seed=cfg["split"]["seed"], n_panel=fc["n_panel"], n_pair_genes=fc["n_pair_genes"])
    distill = pipeline.distill_rows(obs)
    candidates = {head: {"family": family, "selector": OWN_SELECTOR.get(family, selectors[head]) if own else selectors[head],
                         "tabpfn_weights": weights} for head in HEADS}
    name = {head: pipeline.candidate_name(candidate) for head, candidate in candidates.items()}
    oof, by_fold, final = {}, {}, {}
    for head in HEADS:
        _, out, folds = pipeline.run_cv(B, names, obs, head, [candidates[head]], meta, predict_rows=distill, **cv)
        oof["teacher", head], by_fold[head] = out[name[head]], folds[name[head]]
        final[head] = np.full(len(obs), np.nan)
        final[head][distill] = fitted["teacher"][head].predict_proba(B[distill], names)
    pseudo = pipeline.PseudoLabels(rows=distill, by_fold=by_fold, final=final, label_penalty=pipeline.label_penalty(cfg))
    for head in HEADS:
        _, out, _ = pipeline.run_cv(B, names, obs, head, [candidates[head]], meta, pseudo=pseudo, **cv)
        oof["student", head] = out[name[head]]
    predictions = {(role, head): pipeline.calibration_predictions(B, names, obs, head, fitted[role][head], oof[role, head])
                   for role in ROLES for head in HEADS}
    thresholds = {role: {head: pipeline.decision_thresholds(obs, head, predictions[role, head], meta) for head in HEADS}
                  for role in ROLES}
    return thresholds, {f"{role}_{head}": p for (role, head), p in predictions.items()}


def units_from_fit_rows(obs: pd.DataFrame, head: str, values: np.ndarray, distill: np.ndarray | None) -> np.ndarray:
    """Values of the rows of `pipeline.fit_set`, laid back on the units (NaN elsewhere): the train rows come first,
    then (student, `distill` given) the distill rows once per class. The first copy is read: the copies share
    features and patient, so a patient-grouped cross-validation predicts them alike."""
    train = pipeline.train_rows(obs, head)
    n_train = int(train.sum())
    out = np.full(len(obs), np.nan)
    out[train] = values[:n_train]
    if distill is not None:
        out[distill] = values[n_train : n_train + int(distill.sum())]
    return out


def write_score_matrix(path: Path, units, rows: np.ndarray, meta: dict, variant: dict) -> list[str]:
    """Base features of the scored units as one .npy file, written chunk by chunk (it does not fit in memory twice)."""
    out, names = None, []
    for start in range(0, len(rows), CHUNK):
        B, names = pipeline.feature_matrix(units[rows[start : start + CHUNK]], meta, variant["representation"],
                                           bool(variant["offset"]))
        if out is None:
            out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(rows), B.shape[1]))
        out[start : start + CHUNK] = B
    out.flush()
    return names


def lightautoml_scores(units, rows, B, names, obs, meta, cfg, variant, work: Path, timeout: int,
                       cpu_limit: int) -> tuple[dict, dict, dict]:
    """({role: (len(rows), 3)}, thresholds, predictions behind them) from LightAutoML: teacher and student per head,
    every base column, grouped by patient. The teacher also scores the distill rows: those predictions are the
    student's soft labels. Thresholds as in `family_thresholds`, with LightAutoML's own out-of-fold predictions of
    the fit rows (its cross-validation is grouped by patient); the teacher's bulk threshold rests on its
    predictions of the distill rows, which it never fits on. The student's folds take the soft labels of the full
    teacher, not of a fold teacher: its out-of-fold predictions are a little optimistic on the train spots."""
    work.mkdir(parents=True, exist_ok=True)
    seed = cfg["split"]["seed"]
    distill = pipeline.distill_rows(obs)
    score_path, distill_path = work / "score.npy", work / "distill.npy"
    scored_names = write_score_matrix(score_path, units, rows, meta, variant)
    if scored_names != list(names):
        raise ValueError("fit and score feature columns differ")
    np.save(distill_path, B[distill])

    def run(role: str, head: str, pseudo, scores: list[tuple[Path, Path, int]]) -> tuple[list[np.ndarray], np.ndarray]:
        X, y, w = pipeline.fit_set(B, obs, head, pseudo)
        fit_input = external_fit.write_fit_input(work / f"{role}_{head}_in.npz", X, y, w,
                                                 pipeline.fit_groups(obs, head, pseudo), names)
        oof_path = work / f"{role}_{head}_oof.npy"
        start = time.time()
        out = external_fit.fit_predict(LIGHTAUTOML_SCRIPT, fit_input, scores, timeout, cpu_limit, seed, oof=oof_path)
        log.info("fit lightautoml %s %s: %d rows x %d features, %.0f s", role, head, len(y), X.shape[1], time.time() - start)
        fit_input.unlink()
        oof_rows = external_fit.read_predictions(oof_path, len(y), "the LightAutoML fit logged above")
        return out, units_from_fit_rows(obs, head, oof_rows, None if pseudo is None else distill)

    p, final, oof = {}, {}, {}
    for head in HEADS:
        (pseudo_p, p["teacher", head]), oof["teacher", head] = run("teacher", head, None, [
            (distill_path, work / f"teacher_{head}_distill.npy", int(distill.sum())),
            (score_path, work / f"teacher_{head}_score.npy", len(rows))])
        final[head] = np.full(len(obs), np.nan)
        final[head][distill] = pseudo_p
        oof["teacher", head][distill] = pseudo_p  # the teacher never fits on a distill row
    pseudo = pipeline.PseudoLabels(rows=distill, by_fold={}, final=final, label_penalty=pipeline.label_penalty(cfg))
    for head in HEADS:
        (p["student", head],), oof["student", head] = run("student", head, pseudo, [
            (score_path, work / f"student_{head}_score.npy", len(rows))])
    for path in (score_path, distill_path):
        path.unlink()
    thresholds = {role: {head: pipeline.decision_thresholds(obs, head, oof[role, head], meta) for head in HEADS}
                  for role in ROLES}
    for (role, head), values in oof.items():
        covered = pipeline.calibration_rows(obs, head)
        log.info("lightautoml %s %s: out-of-fold predictions on %d of %d calibration rows, thresholds %s", role, head,
                 int(np.isfinite(values[covered]).sum()), int(covered.sum()), thresholds[role][head])
    scores = {role: three_class(p[role, "any"], p[role, "mature"]) for role in ROLES}
    return scores, thresholds, {f"{role}_{head}": values for (role, head), values in oof.items()}


def score_units(units, rows: np.ndarray, meta: dict, variant: dict, fitted: dict) -> dict[str, np.ndarray]:
    """{role: (len(rows), 3) class probabilities}; with one fitted head only (pilot) {role: P(TLS)}."""
    one_head = any(set(heads) != set(HEADS) for heads in fitted.values())
    out = {role: np.empty(len(rows) if one_head else (len(rows), 3)) for role in fitted}
    for start in range(0, len(rows), CHUNK):
        part = units[rows[start : start + CHUNK]]
        B, names = pipeline.feature_matrix(part, meta, variant["representation"], bool(variant["offset"]))
        for role, heads in fitted.items():
            p_any = heads["any"].predict_proba(B, names)
            out[role][start : start + CHUNK] = p_any if one_head else three_class(p_any, heads["mature"].predict_proba(B, names))
        log.info("scored %d / %d units", min(start + CHUNK, len(rows)), len(rows))
    return out


def paired_delta(y, p_a, p_b, groups=None, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC(a) - AUROC(b) on the same units with a paired percentile 95 % CI (the resampling of
    `evaluate.bootstrap_ci`: whole groups when given, single units otherwise)."""
    y, p_a, p_b = np.asarray(y).astype(int), np.asarray(p_a), np.asarray(p_b)
    point = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    rng = np.random.default_rng(seed)
    if groups is None:
        members = [np.array([i]) for i in range(len(y))]
    else:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) >= 2:
            stats.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    if not stats:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def delta_table(obs: pd.DataFrame, probs: dict[tuple[str, str], np.ndarray], n_boot: int) -> pd.DataFrame:
    """TabPFN minus logreg / lgbm, per split, head, block and role."""
    rows = []
    for role in ROLES:
        heads = {label: dict(zip(HEADS, pipeline.heads_from_three(probs[label, role]))) for label in DELTA_FAMILIES}
        for split in SPLITS:
            for head in HEADS:
                y = obs[pipeline.HEAD_LABEL[head]].to_numpy(dtype=float)
                scored = pipeline.scored_rows(obs, head, split)
                for block, in_block in pipeline._blocks(obs):
                    mask = scored & in_block
                    if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
                        continue
                    groups = pipeline._bootstrap_groups(block, obs, mask)
                    for other in ("logreg", "lgbm"):
                        delta, lo, hi = paired_delta(y[mask], heads["tabpfn"][head][mask], heads[other][head][mask],
                                                     groups, n_boot)
                        rows.append({"split": split, "head": head, "block": block, "role": role, "n": int(mask.sum()),
                                     "n_pos": int(y[mask].sum()), "comparison": f"tabpfn - {other}",
                                     "delta_auroc": delta, "delta_lo": lo, "delta_hi": hi,
                                     "verdict": "better" if lo > 0 else "worse" if hi < 0 else "no difference"})
    return pd.DataFrame(rows)


def pilot(units, meta, cfg, variant, selectors, weights, B, names, fit_obs, own) -> int:
    """TabPFN teacher, head any, scored on the test split: wall time and peak GPU memory before the full run."""
    start = time.time()
    fitted = fit_family("tabpfn", B, names, fit_obs, meta, cfg, selectors, weights, {}, heads=("any",), roles=("teacher",),
                        own=own)
    fit_seconds = time.time() - start
    rows = np.flatnonzero((units.obs["split"] == "test").to_numpy())
    start = time.time()
    p = score_units(units, rows, meta, variant, fitted)["teacher"]
    table = pipeline.evaluate_split(units.obs.iloc[rows], p, "test", n_boot=200)
    log.info("\n%s", table[["block", "n", "n_pos", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string())
    log.info("PILOT fit %.0f s, predict %d units in %.0f s, peak GPU memory %.1f GB", fit_seconds, len(rows),
             time.time() - start, gpu_peak_gb())
    return 0


def main() -> int:
    pipeline.use_local_tmp(ROOT)  # no temporary files outside the repository
    parser = argparse.ArgumentParser(description="TabPFN / LightAutoML / PCA baseline vs dummy, logreg, lgbm on test and holdout.")
    parser.add_argument("--families", nargs="+", choices=(*FAMILIES, *EXTERNAL), default=list(DEFAULT_FAMILIES),
                        help="families to fit in this run; the tables are built from every cached family")
    parser.add_argument("--collect", action="store_true", help="fit nothing: rebuild the tables from the caches")
    parser.add_argument("--weights", choices=TABPFN_WEIGHTS, default="resample", help="how TabPFN gets the sample weights")
    parser.add_argument("--pilot", action="store_true", help="TabPFN teacher, head any, test split only; writes no table")
    parser.add_argument("--selection", choices=("own", "shared"), default="own", help="feature selection per family or one shared panel")
    parser.add_argument("--lightautoml-timeout", type=int, default=1800, help="time budget of one LightAutoML fit, seconds")
    parser.add_argument("--cpu-limit", type=int, default=16, help="cores LightAutoML may use")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    cfg = pipeline.load_config(pipeline.config_path(ROOT))
    res = ROOT / cfg["paths"]["results"]
    cache = res / "tabpfn"
    cache.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(res / "compare_tabpfn.log"), logging.StreamHandler(sys.stdout)])
    units, meta = prepare.load_units(cfg, ROOT)
    pipeline.assert_holdout_untouched(units.obs, cfg["cohorts"]["ood"])
    with open(pipeline.model_file(cfg, ROOT), "rb") as handle:
        saved = pickle.load(handle)
    variant = saved["variant"]
    selectors = {head: saved["best"][head]["selector"] or "corr" for head in HEADS}
    own = args.selection == "own"
    suffix = "_own" if own else ""
    to_fit = [] if args.collect else list(args.families)
    log.info("units %s, variant %s, selectors %s, selection %s, tabpfn weights %s, families %s, label penalty %s",
             units.shape, variant, selectors, args.selection, args.weights, to_fit, pipeline.label_penalty(cfg))

    fit_mask = units.obs["role"].isin(["train", "distill"]).to_numpy()
    fit_obs = units.obs[fit_mask].copy()
    rows = np.flatnonzero(units.obs["split"].isin(SPLITS).to_numpy())
    obs = units.obs.iloc[rows].copy()
    missing = [label for label in to_fit if not cache_file(cache, label, args.weights, suffix).exists()]
    B = names = None
    if missing or args.pilot:
        B, names = pipeline.feature_matrix(units[fit_mask], meta, variant["representation"], bool(variant["offset"]))
    if args.pilot:
        return pilot(units, meta, cfg, variant, selectors, args.weights, B, names, fit_obs, own)

    log.info("fit rows %d, scored rows (test + holdout) %d", int(fit_mask.sum()), len(rows))
    panels: dict = {}
    done, failed = [], []
    for i, label in enumerate(to_fit, 1):
        path = cache_file(cache, label, args.weights, suffix)
        log.info("[%d/%d] START %s", i, len(to_fit), label)
        if path.exists():
            log.info("[%d/%d] SKIP (cached %s) %s", i, len(to_fit), path.name, label)
            continue
        try:
            if label in EXTERNAL:
                scores, thresholds, oof = lightautoml_scores(units, rows, B, names, fit_obs, meta, cfg, variant,
                                                             cache / "lightautoml_work", args.lightautoml_timeout,
                                                             args.cpu_limit)
            else:
                fitted = fit_family(FAMILIES[label], B, names, fit_obs, meta, cfg, selectors, args.weights, panels, own=own)
                thresholds, oof = family_thresholds(FAMILIES[label], B, names, fit_obs, meta, cfg, selectors, args.weights,
                                                    fitted, own)
                scores = score_units(units, rows, meta, variant, fitted)
            log.info("thresholds %s: %s", label, thresholds)
            np.savez_compressed(side_file(path, "oof.npz"), **oof)
            side_file(path, "thresholds.json").write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
            np.savez_compressed(path, **scores)  # last: this file marks the family as done
            done.append(label)
            log.info("[%d/%d] OK %s (peak GPU memory %.1f GB)", i, len(to_fit), label, gpu_peak_gb())
        except Exception:  # one family failing (e.g. GPU out of memory) must not lose the others
            failed.append(label)
            log.exception("[%d/%d] FAIL %s", i, len(to_fit), label)
    dummy = pipeline.dummy_scores(units.obs, meta)[rows]
    del units, B

    probs: dict[tuple[str, str], np.ndarray] = {}
    cuts: dict[str, dict] = {}  # family -> {role: {head: {kind: threshold}}}; absent for a cache without thresholds
    for label in (*FAMILIES, *EXTERNAL):
        path = cache_file(cache, label, args.weights, suffix)
        if path.exists():
            loaded = np.load(path)
            probs.update({(label, role): loaded[role] for role in ROLES})
            if side_file(path, "thresholds.json").exists():
                cuts[label] = json.loads(side_file(path, "thresholds.json").read_text(encoding="utf-8"))
    log.info("families in the table: %s", sorted({label for label, _ in probs}))
    metrics_dir = cache / "metrics"
    units_file = prepare._paths(cfg, ROOT)["processed"] / "units.h5ad"
    tables = [cached_metrics(metrics_dir / f"dummy_{split}_b{args.n_boot}.pkl", [units_file],
                             lambda split=split: pipeline.evaluate_variants(obs, dummy, split, args.n_boot))
              .assign(model="dummy", role="-") for split in SPLITS]
    for (label, role), p in probs.items():
        source = cache_file(cache, label, args.weights, suffix)
        for split in SPLITS:
            log.info("metrics %s %s on %s", label, role, split)
            thresholds = cuts.get(label, {}).get(role)
            table = cached_metrics(
                metrics_dir / f"{source.stem}_{role}_{split}_b{args.n_boot}_v2.pkl", [source, units_file],
                lambda p=p, split=split, thresholds=thresholds: pipeline.evaluate_variants(obs, p, split, args.n_boot, thresholds))
            tables.append(table.assign(model=label, role=role))
    out = pd.concat(tables, ignore_index=True)
    key = ["split", "head", "block", "rows", "labels", "model", "role"]
    out = out[[*key, *[c for c in out.columns if c not in key]]]
    out["tabpfn_weights"] = np.where(out["model"] == "tabpfn", args.weights, "")
    out["selection"] = args.selection
    out.to_csv(res / f"tabpfn_comparison{suffix}.tsv", sep="\t", index=False)
    plain = out[out["head"].isin(HEADS) & (out["rows"] == "all") & (out["labels"] == "condition")]
    pivot = plain.pivot_table(index=["split", "head", "block"], columns=["role", "model"], values="auroc")
    log.info("AUROC\n%s", pivot.round(3).to_string())
    if "f1" in plain:
        f1 = plain.pivot_table(index=["split", "head", "block"], columns=["role", "model"], values="f1")
        log.info("F1 (threshold fitted on training rows)\n%s", f1.round(3).to_string())
    if all((label, role) in probs for label in DELTA_FAMILIES for role in ROLES):
        deltas = delta_table(obs, probs, args.n_boot)
        deltas.to_csv(res / f"tabpfn_deltas{suffix}.tsv", sep="\t", index=False)
        log.info("\n%s", deltas.round(3).to_string())
    log.info("SUMMARY done=%d failed=%d", len(done), len(failed))
    if failed:
        log.error("FAILED: %s (re-run: finished families are cached)", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
