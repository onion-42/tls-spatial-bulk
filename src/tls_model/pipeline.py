"""Training / evaluation orchestration on the unit table built by `prepare.py`.

Units = bulk samples + Visium spots / k-aggregates / whole sections, one row each, X = log2 values on the
kept genes. obs columns used here: kind, unit, group, cohort, section, patient, split, role, platform,
label_source, tls_any, tls_mature, tls_three, tls_fraction.

Roles: `train` (Visium train sections) carries the gold labels the teacher learns from; `distill` (train split of
the TCGA cohorts) contributes expression only — the teacher's soft predictions become the student's targets;
`test` and `holdout` are never fitted on. Heads: `any` = P(TLS), `mature` = P(mature | TLS), `three` = the
direct no TLS / immature / mature classifier compared with the product of the two heads.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tls_model.evaluate import (
    binary_metrics, class_scores, crossfit_f1, f1_threshold, macro_ovr_auroc, multiclass_metrics, prf, prior_weights,
    section_spearman,
)
from tls_model.features import FeatureSpace, ssgsea
from tls_model.labels import three_class_label
from tls_model.models import EPS, PCA_COMPONENTS, HeadModel, PlattCalibrator, auroc, three_class
from tls_model.splits import ROLES, balanced_weights, cv_folds, roles

log = logging.getLogger(__name__)

HEAD_LABEL = {"any": "tls_any", "mature": "tls_mature", "three": "tls_three"}
# Target classes of a head, in the order the soft pseudo-label columns are laid out.
HEAD_CLASSES = {"any": (1, 0), "mature": (1, 0), "three": (0, 1, 2)}
SHARED_SELECTION = ("enet", "lgbm", "tabpfn")  # identical in-fold selection -> computed once per fold
FORMS = ("hierarchy", "direct")

COMPARISON_ONLY = ("prev_panel", "pca_logreg")  # families that are reported but never deployed
PENALTY_COLUMNS = {"any": "penalty_any", "mature": "penalty_mature"}  # hard labels behind the distillation penalty
MODEL_LABEL = "atlas"  # label_source of cohorts scored apart, against labels made by a model

__all__ = ["roles", "ROLES", "three_class_label"]


CONFIG_ENV = "TLS_MODEL_CONFIG"  # path of the config of one condition (scripts/run_conditions.py sets it)
MODEL_FILE = "tls_model.pkl"


def use_local_tmp(root: Path) -> Path:
    """Send temporary files of this process and its children to `<root>/results/tmp/<job id>`: on a shared cluster
    nothing should land in a node's /tmp. Returns the folder."""
    import os
    import tempfile

    path = Path(root) / "results" / "tmp" / os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    path.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(path)
    tempfile.tempdir = str(path)
    return path


def config_path(root: Path = Path(".")) -> Path:
    """The config in use: the file named by the environment variable CONFIG_ENV, else <root>/config.yaml."""
    override = os.environ.get(CONFIG_ENV)
    return Path(override) if override else Path(root) / "config.yaml"


def load_config(path: Path | None = None) -> dict:
    with Path(path if path is not None else config_path()).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def model_file(cfg: dict, root: Path) -> Path:
    """Where the deployed model of this config is saved."""
    return Path(root) / cfg.get("paths", {}).get("models", "models") / MODEL_FILE


def label_penalty(cfg: dict) -> float:
    """lambda of the hard-label penalty in the student loss (0 = plain self-distillation)."""
    return float((cfg.get("distill") or {}).get("label_penalty", 0.0))


def candidate_name(candidate: dict) -> str:
    return f"{candidate['family']}|{candidate['selector'] or '-'}"


def three_class_column(obs: pd.DataFrame) -> np.ndarray:
    """0 / 1 / 2 = no TLS / immature / mature, NaN where unlabelled or maturity unknown."""
    return three_class_label(obs["tls_any"].to_numpy(dtype=float), obs["tls_mature"].to_numpy(dtype=float))


# ----------------------------------------------------------------------------------------------------- rows


def labelled_rows(obs: pd.DataFrame, head: str, split: str) -> np.ndarray:
    """Rows of `split` with a label for `head`. Maturity labels come from pathologists / experts only."""
    mask = (obs["split"] == split) & obs[HEAD_LABEL[head]].notna()
    if head != "any":
        mask &= obs["label_source"] == "pathologist"
    return mask.to_numpy()


def train_rows(obs: pd.DataFrame, head: str) -> np.ndarray:
    """Gold training rows: train-role (Visium) units with a label for `head`."""
    mask = (obs["role"] == "train") & obs[HEAD_LABEL[head]].notna()
    if head != "any":
        mask &= obs["label_source"] == "pathologist"
    return mask.to_numpy()


def distill_rows(obs: pd.DataFrame) -> np.ndarray:
    """Units the teacher pseudo-labels: train split of the distilled bulk cohorts (their gold labels are not used)."""
    return (obs["role"] == "distill").to_numpy()


def scored_rows(obs: pd.DataFrame, head: str, split: str) -> np.ndarray:
    """Rows used for metrics: pathologist labels only (CNN labels are never scored)."""
    return labelled_rows(obs, head, split) & (obs["label_source"] == "pathologist").to_numpy()


def feature_matrix(units, meta: dict, representation: str, use_offset: bool) -> tuple[np.ndarray, list[str]]:
    log_values = np.asarray(units.X, dtype=np.float32).copy()
    if use_offset:
        frozen = (units.obs["platform"] == "visium_frozen").to_numpy()
        log_values[frozen] += np.asarray(meta["offset"], dtype=np.float32)
    space = FeatureSpace(
        genes=tuple(meta["genes"]),
        signatures=tuple((name, tuple(genes)) for name, genes in meta["signatures"].items()),
        representation=representation,
    )
    return space.base(log_values)


def unit_weights(obs: pd.DataFrame) -> np.ndarray:
    return balanced_weights(obs["kind"].to_numpy(), obs["group"].to_numpy())


def make_head(candidate: dict, meta: dict, n_panel: int, n_pair_genes: int, seed: int, preselected=None) -> HeadModel:
    signature_genes = {g for genes in meta["signatures"].values() for g in genes}
    return HeadModel(
        candidate["family"], candidate["selector"], n_panel=n_panel, n_pair_genes=n_pair_genes,
        signature_genes=signature_genes, panel_genes=meta.get("prev_panel_genes"), seed=seed,
        preselected=preselected, tabpfn_weights=candidate.get("tabpfn_weights", "resample"),
        pca_components=meta.get("pca_components", PCA_COMPONENTS),
    )


# -------------------------------------------------------------------------------------- self-distillation


@dataclass(frozen=True)
class PseudoLabels:
    """Teacher predictions on the distill rows.

    by_fold[head][f] = predictions of the teacher fitted without CV fold f (used when the student is itself
    cross-validated, so the gold labels of fold f never reach its distill rows); final[head] = the full teacher.
    Arrays run over all units (NaN outside `rows`); `three` holds (n, 3) matrices.
    label_penalty = lambda of the hard-label penalty in the student loss (config `distill.label_penalty`); 0 = plain
    self-distillation."""

    rows: np.ndarray
    by_fold: dict[str, np.ndarray]
    final: dict[str, np.ndarray]
    label_penalty: float = 0.0

    def at(self, head: str, fold: int | None) -> np.ndarray:
        source = self.final[head] if fold is None else self.by_fold[head][fold]
        return source[self.rows]


def soft_targets(head: str, pseudo: PseudoLabels, fold: int | None) -> tuple[tuple[int, ...], np.ndarray]:
    """Classes of `head` and the weight of every class per distill row (rows × classes).

    any: (P, 1 − P); mature: P(TLS) · (P(mature | TLS), 1 − P(mature | TLS)) — a bulk sample contributes to the
    maturity head in proportion to the teacher's belief that it carries a TLS; three: the 3-class matrix."""
    classes = HEAD_CLASSES[head]
    if head == "three":
        return classes, pseudo.at("three", fold)
    p = pseudo.at(head, fold)
    weights = np.column_stack([p, 1.0 - p])
    if head == "mature":
        weights = weights * pseudo.at("any", fold)[:, None]
    return classes, weights


def penalty_classes(obs: pd.DataFrame, head: str) -> np.ndarray:
    """Hard class of `head` per unit from the penalty label columns (NaN = no label)."""
    missing = [c for c in PENALTY_COLUMNS.values() if c not in obs]
    if missing:
        raise ValueError(f"the label penalty needs the unit columns {missing}; rebuild the unit table (prepare)")
    if head == "three":
        return three_class_label(obs["penalty_any"].to_numpy(dtype=float), obs["penalty_mature"].to_numpy(dtype=float))
    return obs[PENALTY_COLUMNS[head]].to_numpy(dtype=float)


def _fit_rows(obs: pd.DataFrame, head: str, pseudo: PseudoLabels, exclude: np.ndarray | None):
    """(train rows, distill rows, balanced weights of the train rows, of the distill rows) of one student fit."""
    rows = train_rows(obs, head)
    distill = pseudo.rows.copy()
    if exclude is not None:
        rows &= ~exclude
        distill &= ~exclude
    both = np.concatenate([np.flatnonzero(rows), np.flatnonzero(distill)])
    w = balanced_weights(obs["kind"].to_numpy()[both], obs["group"].to_numpy()[both])
    return rows, distill, w[: rows.sum()], w[rows.sum():]


def unit_base_weights(obs: pd.DataFrame, head: str, pseudo: PseudoLabels, exclude: np.ndarray | None = None) -> np.ndarray:
    """Balanced weight of every distill row in a student fit, before the soft targets split it between classes."""
    return _fit_rows(obs, head, pseudo, exclude)[3]


def fit_groups(obs: pd.DataFrame, head: str, pseudo: PseudoLabels | None, exclude: np.ndarray | None = None) -> np.ndarray:
    """Patient of every row of `fit_set` (same order: train rows, then the distill rows once per class), for models
    that run their own grouped cross-validation."""
    patient = obs["patient"].to_numpy()
    if pseudo is None:
        rows = train_rows(obs, head)
        return patient[rows & ~exclude] if exclude is not None else patient[rows]
    rows, distill, _, _ = _fit_rows(obs, head, pseudo, exclude)
    return np.concatenate([patient[rows]] + [patient[distill]] * len(HEAD_CLASSES[head]))


def fit_set(B: np.ndarray, obs: pd.DataFrame, head: str, pseudo: PseudoLabels | None, fold: int | None = None,
            exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, w) a head is fitted on: gold train rows, plus — with pseudo-labels — every distill row repeated once
    per class with weight = base weight × soft target (exact for the log-loss). Visium and distilled bulk get
    equal total weight. `exclude` masks out the CV test fold (train and distill rows alike).

    Label penalty (`pseudo.label_penalty` = lambda > 0): the loss of a distill row with a hard label y becomes
    [CE(soft target, p) + lambda · m · CE(y, p)] / (1 + lambda), m = total of the row's soft target (1; P(TLS) for the
    maturity head). The log-loss is linear in the target, so this only re-splits the row's weight between its class
    copies: the row total stays m (Visium and bulk keep their balance), lambda sets how much of it the hard label
    gets. Rows without a label are unchanged, lambda = 0 changes nothing."""
    if pseudo is None:
        rows = train_rows(obs, head)
        if exclude is not None:
            rows &= ~exclude
        return B[rows], obs[HEAD_LABEL[head]].to_numpy(dtype=float)[rows], unit_weights(obs[rows])
    rows, distill, w_train, w_distill = _fit_rows(obs, head, pseudo, exclude)
    y_train = obs[HEAD_LABEL[head]].to_numpy(dtype=float)[rows]
    classes, soft = soft_targets(head, pseudo, fold)
    soft = soft[distill[pseudo.rows]]
    if pseudo.label_penalty:
        label = penalty_classes(obs, head)[distill]
        onehot = np.column_stack([label == c for c in classes]).astype(float)
        lam = pseudo.label_penalty * onehot.any(axis=1)  # lambda on rows with a label, 0 elsewhere
        # Penalised target (soft + lam * m * onehot) / (1 + lam), m = row sum of the soft target (1, or P(TLS) for the
        # maturity head): the row keeps its total weight m, so the Visium / bulk balance and the P(TLS) scaling of
        # the maturity target hold with the penalty on.
        soft = (soft + lam[:, None] * soft.sum(axis=1, keepdims=True) * onehot) / (1 + lam)[:, None]
    X = np.vstack([B[rows]] + [B[distill]] * len(classes))
    y = np.concatenate([y_train] + [np.full(distill.sum(), c, dtype=float) for c in classes])
    w_all = np.concatenate([w_train] + [w_distill * soft[:, k] for k in range(len(classes))])
    return X, y, w_all


# ------------------------------------------------------------------------------------------- cross-validation


def cv_strata(obs: pd.DataFrame, head: str) -> np.ndarray:
    """Stratify folds by block × label (bulk cohort × y, Visium × y). Stratifying on y alone lets the
    thousands of spot units dominate and can put all bulk positives of a head into one or two folds."""
    y = obs[HEAD_LABEL[head]].astype(float).astype(str)
    block = np.where(obs["kind"] == "bulk", obs["cohort"].astype(str), obs["kind"].astype(str))
    return pd.factorize(pd.Series(block, index=obs.index) + ":" + y)[0]


def patient_folds(obs: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """One patient partition shared by every head (fold id per unit, −1 outside the gold train rows), so a
    fold-f teacher of one head never saw the patients a fold-f student of another head is scored on."""
    rows = train_rows(obs, "any")
    idx = np.flatnonzero(rows)
    patients = obs["patient"].to_numpy()
    n_patients = len(np.unique(patients[idx]))
    if n_patients < 2:
        raise ValueError(f"grouped CV needs at least 2 train patients, found {n_patients}")
    n_folds = min(n_folds, n_patients)
    folds = cv_folds(patients[idx], cv_strata(obs.iloc[idx], "any"), n_folds, seed)
    by_patient = dict(zip(patients[idx], folds))
    return np.array([by_patient.get(p, -1) for p in patients])


def distill_folds(obs: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Patient-grouped fold id of every distill row (−1 elsewhere), stratified by cohort. With a label penalty the
    student fits on the labels of its distill rows, so fold f also leaves the distill rows of fold f out and
    predicts them: their calibration then rests on out-of-fold predictions."""
    folds = np.full(len(obs), -1)
    idx = np.flatnonzero(distill_rows(obs))
    patients = obs["patient"].to_numpy()[idx]
    if len(np.unique(patients)) < n_folds:
        # Without folds the penalised student would see its own calibration labels in sample.
        raise ValueError(f"{len(np.unique(patients))} distill patients, fewer than {n_folds} folds: "
                         "the label penalty needs out-of-fold distill predictions")
    folds[idx] = cv_folds(patients, obs["cohort"].astype(str).to_numpy()[idx], n_folds, seed)
    return folds


def _within_cohort_auroc(cohorts: np.ndarray, y: np.ndarray, p: np.ndarray) -> float:
    """Mean AUROC inside cohorts (a pooled AUROC also rewards telling cancer types with different TLS rates apart)."""
    values = [auroc(y[cohorts == c], p[cohorts == c]) for c in np.unique(cohorts)]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def oof_scores(obs: pd.DataFrame, head: str, p: np.ndarray, mask: np.ndarray, prev_excluded=(), folds=None,
               prior: float | None = None) -> dict:
    """CV scores of one binary head. With `folds` (CV fold of every unit) the selection score is `f1_spot`: the F1
    of the positive class on the train spots (k = 1), where the model has not seen the unit and the threshold has
    not either (`evaluate.crossfit_f1`), weighted back to the natural spot prevalence `prior`; `threshold_spot` is
    the threshold fitted on all train spots. Without `folds` the score is the AUROC: mean of the bulk
    within-cohort AUROC (pathologist rows) and the Visium spot AUROC. Bulk rows are absent from the gold train set
    since the distillation design; the columns stay for the tables."""
    y = obs[HEAD_LABEL[head]].to_numpy(dtype=float)
    cohorts = obs["cohort"].astype(str).to_numpy()
    is_path = (obs["label_source"] == "pathologist").to_numpy()
    bulk = mask & is_path & (obs["kind"] == "bulk").to_numpy()
    spots = mask & (obs["unit"] == "spot").to_numpy() & np.isfinite(p)
    clean = bulk & ~np.isin(cohorts, list(prev_excluded))
    out = {
        "auroc_bulk": _within_cohort_auroc(cohorts[bulk], y[bulk], p[bulk]) if bulk.any() else np.nan,
        "auroc_spot": auroc(y[spots], p[spots]) if spots.any() else np.nan,
        "auroc_bulk_pooled": auroc(y[bulk], p[bulk]) if bulk.any() else np.nan,
        "auroc_bulk_not_prev_cohorts": _within_cohort_auroc(cohorts[clean], y[clean], p[clean]) if clean.any() else np.nan,
    }
    out["score"] = float(np.nanmean([out["auroc_bulk"], out["auroc_spot"]]))
    if folds is not None and len(np.unique(y[spots])) == 2:
        fitted = crossfit_f1(y[spots], p[spots], np.asarray(folds)[spots], prior_weights(y[spots], prior))
        out.update({f"{name}_spot": value for name, value in fitted.items()})
        out["score"] = out["f1_spot"]
    return out


def kind_thresholds(kind: np.ndarray, by_kind: dict[str, float]) -> np.ndarray:
    """Decision threshold of every unit from its calibration kind; NaN for a kind without one."""
    out = np.full(len(kind), np.nan)
    for name, threshold in by_kind.items():
        out[kind == name] = threshold
    return out


def decide(probs: np.ndarray, kind: np.ndarray, thresholds: dict[str, dict[str, float]]) -> np.ndarray:
    """Class per unit from (n, 3) probabilities and the thresholds {head: {calibration kind: t}}: 0 no TLS when
    P(TLS) is below the `any` threshold, else 2 mature when P(mature | TLS) reaches the `mature` threshold, else
    1 immature; -1 where the unit's kind lacks a threshold or the unit has no prediction."""
    probs = np.asarray(probs, dtype=float)
    p_any, p_mature = heads_from_three(probs)
    t_any, t_mature = (kind_thresholds(kind, thresholds.get(head, {})) for head in ("any", "mature"))
    labels = np.where(p_any < t_any, 0, np.where(p_mature >= t_mature, 2, 1))
    labels[np.isnan(t_any) | np.isnan(t_mature) | ~np.isfinite(probs).all(axis=1)] = -1
    return labels


THREE_SPOT_SCORES = ("f1_mature", "precision_mature", "recall_mature", "macro_f1", "weighted_f1", "f1_mature_all_positive")


def crossfit_three_scores(obs: pd.DataFrame, probs: np.ndarray, folds: np.ndarray, priors: dict | None = None,
                          rows: np.ndarray | None = None) -> dict:
    """`evaluate.class_scores` of 3-class probabilities on the gold train spots (keys end in `_spot`), with the
    thresholds out of fold: the `any` and `mature` thresholds of a fold are fitted on the labelled spots of the
    other folds, then `decide` rules. Scored on the spots with a known 3-class label, weighted back to the natural
    TLS prevalence (`priors` = {head: natural prevalence}), plus `f1_mature_all_positive_spot` = the F1 of calling
    every such spot mature. All NaN when no such spot exists."""
    probs, folds, priors = np.asarray(probs, dtype=float), np.asarray(folds), priors or {}
    spots = (obs["unit"] == "spot").to_numpy() & (folds >= 0) & np.isfinite(probs).all(axis=1)
    if rows is not None:
        spots &= rows
    heads = dict(zip(("any", "mature"), heads_from_three(probs)))
    called = {head: np.zeros(len(obs), dtype=bool) for head in heads}
    for head, p in heads.items():
        y = obs[HEAD_LABEL[head]].to_numpy(dtype=float)
        labelled = spots & train_rows(obs, head)
        for fold in np.unique(folds[spots]):
            rest, held = labelled & (folds != fold), spots & (folds == fold)
            if (y[rest] == 1).any():
                called[head][held] = p[held] >= f1_threshold(y[rest], p[rest], prior_weights(y[rest], priors.get(head)))
    labels = np.where(~called["any"], 0, np.where(called["mature"], 2, 1))
    y3 = obs["tls_three"].to_numpy(dtype=float)
    known = spots & ~np.isnan(y3)
    if not known.any():
        return {f"{name}_spot": np.nan for name in THREE_SPOT_SCORES}
    weights = prior_weights(y3[known] > 0, priors.get("any"))
    scores = class_scores(y3[known], labels[known], weights)
    scores["f1_mature_all_positive"] = prf(y3[known] == 2, np.ones(int(known.sum()), dtype=bool), weights)[2]
    return {f"{name}_spot": scores[name] for name in THREE_SPOT_SCORES}


def oof_scores_three(obs: pd.DataFrame, probs: np.ndarray, mask: np.ndarray, folds=None, priors: dict | None = None) -> dict:
    """CV scores of the direct 3-class form on train spots (k = 1). With `folds` the selection score is
    `f1_mature_spot` (`crossfit_three_scores`); without them the macro one-vs-rest AUROC."""
    y3 = obs["tls_three"].to_numpy(dtype=float)
    spots = mask & (obs["unit"] == "spot").to_numpy() & ~np.isnan(y3)
    metrics = multiclass_metrics(y3[spots], probs[spots], n_boot=0)
    out = {"macro_auroc": metrics.get("macro_auroc", np.nan), "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
           "auroc_mature_vs_rest": metrics.get("auroc_mature_vs_rest", np.nan)}
    out["score"] = out["macro_auroc"]
    if folds is not None:
        out.update(crossfit_three_scores(obs, probs, folds, priors))
        out["score"] = out.get("f1_mature_spot", np.nan)
    return out


def run_cv(B, names, obs, head, candidates, meta, n_folds, seed, n_panel, n_pair_genes, prev_excluded=(),
           predict_rows: np.ndarray | None = None, pseudo: PseudoLabels | None = None, p_tls: np.ndarray | None = None):
    """Grouped CV over train patients.

    Returns (table sorted by score, {candidate: out-of-fold p}, {candidate: fold predictions}). The score is an F1
    with thresholds fitted out of fold (`oof_scores`, `oof_scores_three`), at the natural spot prevalence
    `meta["spot_prior"]`. With `p_tls` (out-of-fold P(TLS) of the chosen `any` head, same folds) the `mature` head
    is ranked by the F1 of mature TLS among all train spots (`f1_mature_spot`, `crossfit_three_scores` of the
    hierarchy): among the TLS spots about a third is mature, so its own F1 is close to that of calling every TLS
    mature and hardly separates the candidates. `predict_rows`
    (e.g. the distill rows) are scored by every fold model -> fold predictions of shape (n_folds, n[, 3]), NaN
    elsewhere; None when not requested. `pseudo` adds the distill rows to every fold's fit set (student CV)."""
    rows = train_rows(obs, head)
    idx = np.flatnonzero(rows)
    folds_all = patient_folds(obs, n_folds, seed)
    folds = folds_all[idx]
    n_folds = int(folds.max()) + 1
    penalised = pseudo is not None and pseudo.label_penalty > 0
    distill_fold = distill_folds(obs, n_folds, seed) if penalised else np.full(len(obs), -1)
    n_classes = len(HEAD_CLASSES[head])
    shape = (len(obs),) if n_classes == 2 else (len(obs), n_classes)
    priors = meta.get("spot_prior", {})
    selections: dict[tuple, tuple] = {}
    table, oof, fold_pred = [], {}, {}
    for candidate in candidates:
        name = candidate_name(candidate)
        if candidate["family"] == "prev_panel" and not meta.get("prev_panel_genes"):
            log.info("skip %s: no previous-model panel available", name)
            continue
        start, p = time.time(), np.full(shape, np.nan)
        fp = np.full((n_folds, *shape), np.nan) if predict_rows is not None else None
        for fold in range(n_folds):
            if not (folds == fold).any():
                continue
            # Out-of-fold predictions for every train unit of the fold, labelled for this head or not, so the heads
            # can be combined into 3-class probabilities on the same units.
            held = (folds_all == fold) | (distill_fold == fold)
            X, y, w = fit_set(B, obs, head, pseudo, fold, exclude=held)
            key = (fold, candidate["selector"]) if candidate["family"] in SHARED_SELECTION else None
            model = make_head(candidate, meta, n_panel, n_pair_genes, seed, preselected=selections.get(key))
            model.fit(X, names, y, w)
            if key is not None:
                selections[key] = (model.panel, model.pair_genes)
            p[held] = model.predict_proba(B[held], names)
            if fp is not None:
                fp[fold][predict_rows] = model.predict_proba(B[predict_rows], names)
        oof[name], fold_pred[name] = p, fp
        scores = (oof_scores_three(obs, p, rows, folds_all, priors) if head == "three"
                  else oof_scores(obs, head, p, rows, prev_excluded, folds_all, priors.get(head)))
        if head == "mature" and p_tls is not None:
            scores.update(crossfit_three_scores(obs, three_class(p_tls, p), folds_all, priors))
            if np.isfinite(scores["f1_mature_spot"]):
                scores["score"] = scores["f1_mature_spot"]
        row = {"candidate": name, **candidate, **scores, "seconds": round(time.time() - start, 1)}
        log.info("CV %s %s: %s", head, name, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
        table.append(row)
    return pd.DataFrame(table).sort_values("score", ascending=False).reset_index(drop=True), oof, fold_pred


def best_candidate(table: pd.DataFrame) -> dict:
    """Best by CV score; the previous-model panel and the PCA baseline are comparison rows only."""
    row = table[~table["family"].isin(COMPARISON_ONLY)].iloc[0]
    return {"family": row["family"], "selector": None if row["selector"] in (None, "-") or pd.isna(row["selector"]) else row["selector"]}


def compare_forms(obs: pd.DataFrame, forms: dict[str, np.ndarray], n_boot: int = 200, folds=None,
                  priors: dict | None = None) -> pd.DataFrame:
    """Out-of-fold comparison of the forms (hierarchy = product of the two heads, direct = 3-class model). With
    `folds` (CV fold of every unit) also `crossfit_three_scores` on the train spots every form has predictions for.

    3-class metrics on the gold train units with a known 3-class label, plus `auroc_tls_all_spots` = AUROC of
    P(TLS) = 1 − P(no TLS) on every train spot, maturity known or not (the units with a known 3-class label leave
    out the GSE175540 TLS spots, which only the hierarchy learns from)."""
    y3 = obs["tls_three"].to_numpy(dtype=float)
    y_any = obs["tls_any"].to_numpy(dtype=float)
    mask = train_rows(obs, "three")
    spots = train_rows(obs, "any") & (obs["unit"] == "spot").to_numpy()
    for probs in forms.values():
        finite = np.isfinite(probs).all(axis=1)
        mask &= finite
        spots &= finite
    groups = obs["patient"].to_numpy()[mask]
    rows = [{"form": name, **multiclass_metrics(y3[mask], probs[mask], groups, n_boot),
             "auroc_tls_all_spots": auroc(y_any[spots], 1.0 - probs[spots, 0]), "n_all_spots": int(spots.sum()),
             **(crossfit_three_scores(obs, probs, folds, priors, rows=spots) if folds is not None else {})}
            for name, probs in forms.items()]
    return pd.DataFrame(rows)


def choose_form(forms: pd.DataFrame) -> str:
    """Deployed form: the hierarchy (calibrated heads, learns from every TLS spot) unless the direct 3-class model
    beats it on both the F1 of the mature class (`f1_mature_spot`, thresholds out of fold) and P(TLS) on all train
    spots."""
    by_form = forms.set_index("form")
    if "direct" not in by_form.index or "hierarchy" not in by_form.index:
        return "hierarchy"
    direct, hierarchy = by_form.loc["direct"], by_form.loc["hierarchy"]
    if "f1_mature_spot" not in by_form:  # no fold assignment given: nothing to compare the forms on
        return "hierarchy"
    # an unknown F1 (NaN: no train spot with a 3-class label) compares False, so the hierarchy stays
    wins_both = (direct["f1_mature_spot"] > hierarchy["f1_mature_spot"]) and (direct["auroc_tls_all_spots"] > hierarchy["auroc_tls_all_spots"])
    return "direct" if wins_both else "hierarchy"


# --------------------------------------------------------------------------------------- final fit / predict


def calibration_kind(obs: pd.DataFrame) -> np.ndarray:
    """'spot' for spots and spot aggregates; 'roi' for GeoMx regions; 'bulk' for bulk samples and whole-section
    pseudo-bulks. A kind without gold calibration rows (roi, while every GeoMx series is held out) keeps the raw
    model probability: the Platt calibrator leaves unfitted kinds untouched (ranking metrics are unaffected)."""
    kind = np.where(obs["unit"].isin(["spot", "agg7", "agg19"]), "spot", "bulk")
    return np.where(obs["unit"] == "roi", "roi", kind)


def calibration_rows(obs: pd.DataFrame, head: str) -> np.ndarray:
    """Gold-labelled rows of the unit types the model is scored on: train spots (k = 1), train ROIs (when a GeoMx
    series is a training source) and the pathologist-labelled bulk samples of the distill cohorts (two Platt
    parameters per kind; the student never fits on those labels)."""
    spots = train_rows(obs, head) & obs["unit"].isin(["spot", "roi"]).to_numpy()
    bulk = distill_rows(obs) & (obs["label_source"] == "pathologist").to_numpy() & obs[HEAD_LABEL[head]].notna().to_numpy()
    return spots | bulk


def calibration_predictions(B, names, obs, head, model, oof_p) -> np.ndarray:
    """Predictions the calibrator and the decision thresholds are fitted on: out-of-fold where `oof_p` has them,
    the fitted model's own on the other calibration rows (rows whose hard label the model never fitted on)."""
    p = np.asarray(oof_p, dtype=float).copy()
    in_sample = calibration_rows(obs, head) & np.isnan(p)
    if in_sample.any():
        p[in_sample] = model.predict_proba(B[in_sample], names)
    return p


def decision_thresholds(obs: pd.DataFrame, head: str, p: np.ndarray, meta: dict) -> dict[str, float]:
    """{calibration kind: threshold of `p >= t` with the highest F1} for one head, fitted on the calibration rows
    only: gold train spots and the pathologist-labelled distill bulk rows, never a test or holdout row. Spot rows
    are weighted back to the natural prevalence (`meta["spot_prior"]`), as the calibrator shifts its prior. A kind
    that lacks one of the classes gets no threshold."""
    p = np.asarray(p, dtype=float)
    rows = calibration_rows(obs, head) & np.isfinite(p)
    kind = calibration_kind(obs)
    y = obs[HEAD_LABEL[head]].to_numpy(dtype=float)
    prior = meta.get("spot_prior", {}).get(head)
    out = {}
    for name in np.unique(kind[rows]):
        fit = rows & (kind == name)
        if len(np.unique(y[fit])) == 2:
            out[str(name)] = f1_threshold(y[fit], p[fit], prior_weights(y[fit], prior if name == "spot" else None))
    return out


def deployed_thresholds(B, names, obs: pd.DataFrame, saved: dict, oof: dict, meta: dict) -> dict[str, dict[str, float]]:
    """{head: {calibration kind: threshold}} of a saved model, on the probabilities it will emit: the calibrated
    `calibration_predictions` of each head (hierarchy), or the heads derived from the out-of-fold 3-class
    probabilities (direct). `oof` = {head: out-of-fold predictions of the deployed candidate}."""
    kind = calibration_kind(obs)
    heads = {head: np.full(len(obs), np.nan) for head in ("any", "mature")}
    if saved["form"] == "direct":
        probs = np.asarray(oof["three"], dtype=float).copy()
        rows = calibration_rows(obs, "any") | calibration_rows(obs, "mature")
        in_sample = rows & ~np.isfinite(probs).all(axis=1)
        if in_sample.any():
            probs[in_sample] = saved["models"]["three"].predict_proba(B[in_sample], names)
        heads["any"][rows], heads["mature"][rows] = heads_from_three(probs[rows])
    else:
        for head in heads:
            rows = calibration_rows(obs, head)
            raw = calibration_predictions(B, names, obs, head, saved["models"][head], oof[head])
            heads[head][rows] = saved["calibrators"][head].transform(raw[rows], kind[rows])
    return {head: decision_thresholds(obs, head, p, meta) for head, p in heads.items()}


def fit_final(B, names, obs, head, candidate, oof_p, meta, n_panel, n_pair_genes, seed, pseudo: PseudoLabels | None = None):
    """Model refit on all train rows (+ distill rows when pseudo-labels are given); Platt calibrator from
    out-of-fold predictions on train spots and on the gold distill bulk rows that `oof_p` covers (student CV with a
    label penalty), in-sample predictions on the others (+ prior shift for class-enriched spot sampling). The
    3-class form has no calibrator."""
    model = make_head(candidate, meta, n_panel, n_pair_genes, seed)
    X, y, w = fit_set(B, obs, head, pseudo)
    model.fit(X, names, y, w)
    if head == "three":
        return model, None
    cal = calibration_rows(obs, head)
    p_cal = calibration_predictions(B, names, obs, head, model, oof_p)
    labels = obs[HEAD_LABEL[head]].to_numpy(dtype=float)
    prior = meta.get("spot_prior", {}).get(head)
    calibrator = PlattCalibrator().fit(p_cal[cal], labels[cal].astype(int), calibration_kind(obs)[cal],
                                       prior={"spot": prior} if prior else None)
    return model, calibrator


def predict(B, names, obs, model, calibrator) -> np.ndarray:
    return calibrator.transform(model.predict_proba(B, names), calibration_kind(obs))


def predict_three(B, names, obs, saved: dict) -> np.ndarray:
    """(n, 3) probabilities [no TLS, immature, mature] of the saved model (`form` = hierarchy | direct)."""
    if saved["form"] == "direct":
        return saved["models"]["three"].predict_proba(B, names)
    p_any = predict(B, names, obs, saved["models"]["any"], saved["calibrators"]["any"])
    p_mature = predict(B, names, obs, saved["models"]["mature"], saved["calibrators"]["mature"])
    return three_class(p_any, p_mature)


def heads_from_three(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(TLS) and P(mature | TLS) implied by a 3-class matrix."""
    p_any = 1.0 - probs[:, 0]
    p_mature = np.clip(probs[:, 2] / np.clip(p_any, EPS, None), 0.0, 1.0)
    return p_any, p_mature


PREDICT_CHUNK = 50_000


def _in_chunks(units, meta: dict, variant: dict, score, width: int, chunk: int) -> np.ndarray:
    """Features built `chunk` rows at a time. Every feature is single-sample, so the result equals one pass;
    memory stays bounded for hundreds of thousands of spots (ssGSEA ranks are float64)."""
    out = np.empty((units.n_obs, width) if width > 1 else units.n_obs, dtype=np.float64)
    for start in range(0, units.n_obs, chunk):
        part = units[start : start + chunk]
        B, names = feature_matrix(part, meta, variant["representation"], bool(variant["offset"]))
        out[start : start + chunk] = score(B, names, part.obs)
    return out


def predict_in_chunks(units, meta: dict, variant: dict, model, calibrator, chunk: int = PREDICT_CHUNK) -> np.ndarray:
    """Calibrated P of one binary head for all units."""
    return _in_chunks(units, meta, variant, lambda B, names, obs: predict(B, names, obs, model, calibrator), 1, chunk)


def predict_three_in_chunks(units, meta: dict, variant: dict, saved: dict, chunk: int = PREDICT_CHUNK) -> np.ndarray:
    """(n, 3) class probabilities for all units."""
    return _in_chunks(units, meta, variant, lambda B, names, obs: predict_three(B, names, obs, saved), 3, chunk)


# ------------------------------------------------------------------------------------------------- baselines


BASELINE_SIGNATURES = {"Cabrita (TLS_SKCM)": "TLS_SKCM", "12-chemokine (TLS_Chem)": "TLS_Chem"}
GC_BASELINE = "GC gene set (GC_maturity)"  # maturity reference without training (`maturity_baseline_scores`)
TLS_IMPRINT = (  # Meylan et al., Immunity 2022 (29 genes as listed in Nat Commun 2025, PMC12059173)
    "IGHA1", "IGHG1", "IGHG2", "IGHG3", "IGHG4", "IGHGP", "IGHM", "IGKC", "IGLC1", "IGLC2", "IGLC3", "JCHAIN",
    "CD79A", "FCRL5", "MZB1", "SSR4", "XBP1", "TRBC2", "IL7R", "CXCL12", "LUM", "C1QA", "C7", "CD52", "APOE",
    "PTLP", "PTGDS", "PIM2", "DERL3",
)


def dummy_scores(obs: pd.DataFrame, meta: dict) -> np.ndarray:
    """Constant prediction per calibration kind = the TLS prevalence of the gold training data: the natural train-spot
    prevalence for spots and ROIs, the pathologist prevalence of the distill bulk rows for bulk samples."""
    gold_bulk = distill_rows(obs) & (obs["label_source"] == "pathologist").to_numpy() & obs["tls_any"].notna().to_numpy()
    bulk_prior = float(obs.loc[gold_bulk, "tls_any"].mean()) if gold_bulk.any() else float("nan")
    spot_prior = float(meta["spot_prior"]["any"])
    return np.where(calibration_kind(obs) == "bulk", bulk_prior, spot_prior)


def baseline_scores(units, meta: dict, chunk: int = PREDICT_CHUNK) -> dict[str, np.ndarray]:
    """Reference scores for every unit: the dummy and the three published TLS signatures (ssGSEA on the kept genes,
    the same implementation as the model features; genes outside the panel are skipped). Signature scores are
    min-max scaled to [0, 1]: they rank units but are not probabilities."""
    signatures = {label: meta["signatures"][name] for label, name in BASELINE_SIGNATURES.items()}
    signatures["TLS imprint (Meylan 2022)"] = [g for g in TLS_IMPRINT if g in set(meta["genes"])]
    return {"dummy": dummy_scores(units.obs, meta), **_signature_scores(units, list(meta["genes"]), signatures, chunk)}


def maturity_baseline_scores(units, meta: dict, gc_genes, chunk: int = PREDICT_CHUNK) -> dict[str, np.ndarray]:
    """Reference score of maturity without training: ssGSEA of the germinal-centre gene set (`GC_maturity` of
    signatures.tsv, passed in so that it exists in every condition, also where it is not a model feature), on the
    genes of the panel; scaled to [0, 1] like `baseline_scores`."""
    genes = list(meta["genes"])
    kept = [g for g in gc_genes if g in set(genes)]
    return _signature_scores(units, genes, {GC_BASELINE: kept}, chunk)


def _signature_scores(units, genes: list[str], signatures: dict[str, list[str]], chunk: int) -> dict[str, np.ndarray]:
    values = np.empty((units.n_obs, len(signatures)), dtype=np.float32)
    for start in range(0, units.n_obs, chunk):
        values[start : start + chunk] = ssgsea(np.asarray(units.X[start : start + chunk], dtype=np.float32), genes, signatures)
    out = {}
    for i, label in enumerate(signatures):
        score = values[:, i].astype(float)  # min-max to [0, 1]: a ranking, not a probability (metrics that need one apply)
        out[label] = (score - score.min()) / max(score.max() - score.min(), EPS)
    return out


def mature_vs_rest(obs: pd.DataFrame) -> pd.DataFrame:
    """A copy of `obs` whose `tls_any` is the label of the main metric, mature TLS against every other unit: 1 for a
    mature TLS, 0 for no TLS or an immature one, NaN where the 3-class label is unknown or not a pathologist's. A
    one-score reference evaluated as head any on this copy gives the F1 of the mature class among all units."""
    three = three_class_column(obs)
    y = np.where(np.isnan(three), np.nan, (three == 2).astype(float))
    y[(obs["label_source"] != "pathologist").to_numpy()] = np.nan
    return obs.assign(tls_any=y)


# ------------------------------------------------------------------------------------------------ evaluation


def _blocks(obs: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    bulk = (obs["kind"] == "bulk").to_numpy()
    geomx = (obs["kind"] == "geomx").to_numpy()
    cohorts = sorted(obs.loc[bulk, "cohort"].unique())
    blocks = [(f"bulk:{c}", bulk & (obs["cohort"] == c).to_numpy()) for c in cohorts]
    blocks += [("bulk:all", bulk), ("visium:spots", (obs["unit"] == "spot").to_numpy()),
               ("visium:sections", (obs["unit"] == "section").to_numpy())]
    # GeoMx units carry their series in `cohort` (one block per series).
    return blocks + [(f"geomx:{s}", geomx & (obs["cohort"] == s).to_numpy()) for s in sorted(obs.loc[geomx, "cohort"].unique())]


def _bootstrap_groups(block: str, obs: pd.DataFrame, mask: np.ndarray) -> np.ndarray | None:
    """Spots are resampled by section, GeoMx ROIs by patient, bulk samples one by one."""
    if block == "visium:spots":
        return obs["section"].to_numpy()[mask]
    if block.startswith("geomx:"):
        return obs["patient"].to_numpy()[mask]
    return None


def evaluate_split(obs: pd.DataFrame, probs: np.ndarray, split: str, n_boot: int = 1000,
                   thresholds: dict[str, dict[str, float]] | None = None, head: str = "any") -> pd.DataFrame:
    """Metrics per cohort / data block for one split; spot metrics bootstrap whole sections.
    probs: (n, 3) class probabilities -> heads any + mature and 3-class rows; a 1-D score -> the single head `head`
    (any = P(TLS), mature = a maturity score scored on the units with a TLS).
    thresholds: {head: {calibration kind: t}} fitted on training rows (`decision_thresholds`) -> F1, precision and
    recall of every head and, for 3-class rows, of the classes ruled by `decide`. A block that holds a unit whose
    kind has no threshold (e.g. GeoMx regions) gets no decision metric."""
    probs = np.asarray(probs, dtype=float)
    thresholds = thresholds or {}
    kind = calibration_kind(obs)
    if probs.ndim == 1:
        heads, three = [(head, probs)], None
    else:
        p_any, p_mature = heads_from_three(probs)
        heads, three = [("any", p_any), ("mature", p_mature)], probs
    rows = []
    blocks = _blocks(obs)
    sections = obs["section"].to_numpy()
    for head, p in heads:
        scored = scored_rows(obs, head, split)
        cut = kind_thresholds(kind, thresholds.get(head, {}))
        for block, in_block in blocks:
            mask = scored & in_block
            if mask.sum() < 2:
                continue
            groups = _bootstrap_groups(block, obs, mask)
            y = obs[HEAD_LABEL[head]].to_numpy(dtype=float)[mask]
            decisions = p[mask] >= cut[mask] if np.isfinite(cut[mask]).all() and np.isfinite(p[mask]).all() else None
            rows.append({"split": split, "head": head, "block": block,
                         **binary_metrics(y, p[mask], groups, n_boot, decisions=decisions)})
    if three is not None:
        labels = decide(three, kind, thresholds)
        y3 = obs["tls_three"].to_numpy(dtype=float)
        known = (obs["split"] == split).to_numpy() & (obs["label_source"] == "pathologist").to_numpy() & ~np.isnan(y3)
        for block, in_block in blocks:
            mask = known & in_block
            if mask.sum() < 2 or len(np.unique(y3[mask])) < 2:
                continue
            groups = _bootstrap_groups(block, obs, mask)
            decisions = labels[mask] if (labels[mask] >= 0).all() else None
            rows.append({"split": split, "head": "3-class", "block": block,
                         **multiclass_metrics(y3[mask], three[mask], groups, n_boot, decisions=decisions)})
    rows += _model_label_rows(obs, heads, split, n_boot)
    spots = (obs["split"] == split).to_numpy() & (obs["unit"] == "spot").to_numpy()
    if heads[0][0] == "any" and spots.any() and obs.loc[spots, "section"].nunique() > 2:
        rows.append({"split": split, "head": "any", "block": "visium:section_spearman",
                     "spearman": section_spearman(sections[spots], heads[0][1][spots],
                                                  obs["tls_any"].to_numpy(dtype=float)[spots])})
    return pd.DataFrame(rows)


MATURITY_LABELS = {"sfl": "tls_mature_sfl"}  # maturity definitions every condition is also scored with
ROW_SETS = ("all", "qc_pass", "no_low_depth")


def _row_sets(obs: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row sets of the evaluation: all units, the units that pass spot QC, the units outside low-depth sections.
    A set that removes nothing is left out."""
    sets = {"all": np.ones(len(obs), dtype=bool)}
    if "qc_pass" in obs:
        sets["qc_pass"] = obs["qc_pass"].to_numpy(dtype=bool)
    if "low_depth" in obs:
        sets["no_low_depth"] = ~obs["low_depth"].to_numpy(dtype=bool)
    return {name: keep for name, keep in sets.items() if name == "all" or not keep.all()}


def evaluate_variants(obs: pd.DataFrame, probs: np.ndarray, split: str, n_boot: int = 1000,
                      thresholds: dict[str, dict[str, float]] | None = None, head: str = "any") -> pd.DataFrame:
    """`evaluate_split` on every row set (column `rows`) and maturity definition (column `labels`): `condition` =
    the labels of this run, `sfl` = mature is a secondary follicle-like TLS. Under `sfl` only the rows that depend on
    maturity are reported (heads mature and 3-class), and only when the definition differs from the run's own.
    `thresholds` are passed on to `evaluate_split`: under `sfl` the cuts stay the ones fitted on the run's own
    training labels, only the labels they are scored against change. `head`: the head of a 1-D score."""
    probs = np.asarray(probs, dtype=float)
    own = obs["tls_mature"].to_numpy(dtype=float)
    frames = []
    for rows_name, keep in _row_sets(obs).items():
        view, p = obs[keep], probs[keep]
        frames.append(evaluate_split(view, p, split, n_boot, thresholds, head).assign(rows=rows_name, labels="condition"))
        for labels_name, column in MATURITY_LABELS.items():
            if column not in obs or (probs.ndim == 1 and head == "any"):
                continue
            other = obs[column].to_numpy(dtype=float)
            if np.array_equal(own[keep], other[keep], equal_nan=True):
                continue
            relabelled = view.assign(tls_mature=other[keep], tls_three=three_class_label(view["tls_any"], other[keep]))
            table = evaluate_split(relabelled, p, split, n_boot, thresholds, head)
            frames.append(table[table["head"].isin(["mature", "3-class"])].assign(rows=rows_name, labels=labels_name))
    return pd.concat(frames, ignore_index=True)


def _model_label_rows(obs: pd.DataFrame, heads, split: str, n_boot: int) -> list[dict]:
    """Blocks `model_label:<cohort>`: cohorts whose only labels were made by a model (atlas H&E AI, or its agreement
    with HookNet-TLS), scored against those labels and never pooled with the pathologist-labelled blocks."""
    if not set(PENALTY_COLUMNS.values()) <= set(obs.columns):
        return []
    in_split = (obs["split"] == split).to_numpy() & (obs["label_source"] == MODEL_LABEL).to_numpy()
    rows = []
    for cohort in sorted(obs.loc[in_split, "cohort"].astype(str).unique()):
        for head, p in heads:
            y = obs[PENALTY_COLUMNS[head]].to_numpy(dtype=float)
            mask = in_split & (obs["cohort"] == cohort).to_numpy() & ~np.isnan(y)
            if mask.sum() >= 2:
                rows.append({"split": split, "head": head, "block": f"model_label:{cohort}",
                             **binary_metrics(y[mask], p[mask], None, n_boot)})
    return rows


def assert_holdout_untouched(obs: pd.DataFrame, holdout_cohorts) -> None:
    """Every unit of a holdout cohort must have the role `holdout`: it may reach neither the gene filter, nor a fit,
    nor the calibration (all of them read train / distill roles only). Raises ValueError otherwise."""
    in_cohort = obs["cohort"].isin(list(holdout_cohorts)).to_numpy()
    bad = in_cohort & (obs["role"].astype(str) != "holdout").to_numpy()
    if bad.any():
        found = obs.loc[bad].groupby("cohort", observed=True)["role"].agg(lambda r: sorted(set(r.astype(str)))).to_dict()
        raise ValueError(f"{bad.sum()} unit(s) of holdout cohorts carry another role: {found}")


def leakage_report(obs: pd.DataFrame, fit_rows: dict[str, np.ndarray], calibration: dict[str, np.ndarray]) -> pd.DataFrame:
    """Patients / units / gold labels per role, and hard checks: no patient in both training (train ∪ distill) and
    test or holdout, none in both test and holdout; every fitted row is a train or distill unit; every calibration
    row is a pathologist-labelled train or distill unit. Raises ValueError on the first violation."""
    role = obs["role"].astype(str)
    patients = {r: set(obs.loc[(role == r).to_numpy(), "patient"]) for r in ROLES}
    fitted = patients["train"] | patients["distill"]
    for held in ("test", "holdout"):
        shared = fitted & patients[held]
        if shared:
            raise ValueError(f"{len(shared)} patient(s) in both training and {held}: {sorted(shared)[:5]}")
    shared = patients["test"] & patients["holdout"]
    if shared:
        raise ValueError(f"{len(shared)} patient(s) in both test and holdout: {sorted(shared)[:5]}")
    may_fit = role.isin(["train", "distill"]).to_numpy()
    gold = may_fit & (obs["label_source"] == "pathologist").to_numpy()
    for head, rows in fit_rows.items():
        bad = np.asarray(rows, dtype=bool) & ~may_fit
        if bad.any():
            raise ValueError(f"head {head}: {bad.sum()} fitted unit(s) from role(s) {sorted(set(role[bad]))}")
    for head, rows in calibration.items():
        bad = np.asarray(rows, dtype=bool) & ~gold
        if bad.any():
            raise ValueError(f"head {head}: {bad.sum()} calibration unit(s) without a gold label or from role(s) "
                             f"{sorted(set(role[bad]))}")
    is_path = (obs["label_source"] == "pathologist").to_numpy()
    table = pd.DataFrame({"role": role, "patient": obs["patient"].to_numpy(), "bulk": (obs["kind"] == "bulk").to_numpy(),
                          "spot": (obs["unit"] == "spot").to_numpy(), "roi": (obs["unit"] == "roi").to_numpy(),
                          "gold_any": is_path & obs["tls_any"].notna().to_numpy(),
                          "gold_maturity": is_path & obs["tls_mature"].notna().to_numpy()})
    summary = table.groupby("role").agg(patients=("patient", "nunique"), units=("patient", "size"), bulk=("bulk", "sum"),
                                        spots=("spot", "sum"), rois=("roi", "sum"), gold_any=("gold_any", "sum"),
                                        gold_maturity=("gold_maturity", "sum"))
    return summary.reindex(ROLES).fillna(0).astype(int)


def label_ceiling(long_table: pd.DataFrame, cohort: str = "TCGA-LUAD") -> pd.DataFrame:
    """Agreement (Cohen's kappa) of TLS +/- between label sources on the same samples."""
    from sklearn.metrics import cohen_kappa_score

    table = long_table[(long_table["cohort"] == cohort) & long_table["TLS_status"].isin(["positive", "negative"])]
    table = table.assign(label_source=table["method"] + "#" + table["priority"].astype(str))
    wide = table.pivot_table(index="sample_id", columns="label_source", values="TLS_status", aggfunc="first")
    out = []
    sources = list(wide.columns)
    for i, a in enumerate(sources):
        for b in sources[i + 1 :]:
            both = wide[[a, b]].dropna()
            if len(both) >= 10:
                out.append({"source_a": a, "source_b": b, "n": len(both),
                            "agreement": float((both[a] == both[b]).mean()),
                            "kappa": float(cohen_kappa_score(both[a], both[b]))})
    return pd.DataFrame(out)
