"""Metrics with bootstrap 95% CIs, 3-class metrics (no TLS / immature / mature), decision metrics (F1, precision,
recall at a threshold fitted on training rows only), reliability curves, SHAP plots."""

from __future__ import annotations

import os
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score,
)

from tls_model.labels import three_class_label

N_BOOT = 1000
METRICS = {
    "auroc": roc_auc_score,
    "auprc": average_precision_score,
    "brier": brier_score_loss,
}
CLASS_NAMES = ("none", "immature", "mature")


PARALLEL_MIN_UNITS = 20_000  # smaller blocks are bootstrapped in this process: worker start-up would cost more


def n_jobs() -> int:
    """Worker processes for the bootstrap: env TLS_N_JOBS, else the Slurm allocation, else 1 (serial)."""
    return max(1, int(os.environ.get("TLS_N_JOBS") or os.environ.get("SLURM_CPUS_PER_TASK") or 1))


def _draw_stats(metrics: tuple, y, p, members, draws) -> list[tuple]:
    """Metric values on the given draws (lists of member indices), in the order of the draws."""
    out = []
    for draw in draws:
        idx = draw if members is None else np.concatenate([members[i] for i in draw])
        out.append(tuple(metric(y[idx], p[idx]) for metric in metrics))
    return out


def _bootstrap(metrics: dict, y, p, groups=None, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """{name: (point, lo, hi)} with percentile 95% CIs; with `groups`, whole groups (e.g. Visium sections) are
    resampled. Every metric sees the same draws, so the numbers equal one `bootstrap_ci` call per metric: one
    `default_rng(seed)` stream, draws holding a single class of `y` skipped, percentiles over the kept draws. Draws
    are made here; on blocks of at least PARALLEL_MIN_UNITS units the metrics run in `n_jobs()` processes, in
    contiguous chunks of the draws, so the order and the numbers do not depend on the number of workers."""
    y, p = np.asarray(y), np.asarray(p)
    points = {name: float(metric(y, p)) for name, metric in metrics.items()}
    if groups is None:
        members, member_of = None, np.arange(len(y))
    else:
        codes, member_of = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(member_of == g) for g in range(len(codes))]
    n_members = len(y) if members is None else len(members)
    # Units of every class of y per member: a draw holds two classes iff no class holds all of its units.
    _, y_code = np.unique(y, return_inverse=True)
    class_counts = np.zeros((n_members, int(y_code.max()) + 1), dtype=np.int64)
    np.add.at(class_counts, (member_of, y_code), 1)
    sizes = class_counts.sum(axis=1)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_members, n_members)
        if class_counts[draw].sum(axis=0).max() < sizes[draw].sum():
            draws.append(draw)
    funcs = tuple(metrics.values())
    workers = n_jobs()
    if workers > 1 and len(y) >= PARALLEL_MIN_UNITS and len(draws) > 1:
        chunks = [chunk for chunk in np.array_split(np.arange(len(draws)), workers) if len(chunk)]
        parts = Parallel(n_jobs=len(chunks))(
            delayed(_draw_stats)(funcs, y, p, members, [draws[i] for i in chunk]) for chunk in chunks)
        stats = [row for part in parts for row in part]
    else:
        stats = _draw_stats(funcs, y, p, members, draws)
    out = {}
    for k, name in enumerate(metrics):
        if not stats:
            out[name] = (points[name], float("nan"), float("nan"))
            continue
        lo, hi = np.percentile([row[k] for row in stats], [2.5, 97.5])
        out[name] = (points[name], float(lo), float(hi))
    return out


def bootstrap_ci(metric, y, p, groups=None, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile 95% CI. With `groups`, whole groups (e.g. Visium sections) are resampled."""
    return _bootstrap({"metric": metric}, y, p, groups, n_boot, seed)["metric"]


# ------------------------------------------------------------------------------------------ decision metrics


def prior_weights(y, prior: float | None) -> np.ndarray:
    """Row weights that give the positive class of `y` the share `prior` (its natural prevalence) in a
    class-enriched sample, e.g. the sampled Visium train spots; ones without a prior or with one class only."""
    y = np.asarray(y).astype(bool)
    weights = np.ones(len(y))
    sampled = float(y.mean()) if len(y) else 0.0
    if prior is None or not 0.0 < sampled < 1.0:
        return weights
    weights[y] = prior / sampled
    weights[~y] = (1.0 - prior) / (1.0 - sampled)
    return weights


def prf(y, decisions, weights=None) -> tuple[float, float, float]:
    """(precision, recall, F1) of the positive class; 0 where the denominator is 0 (nothing called positive)."""
    y, decisions = np.asarray(y).astype(bool), np.asarray(decisions).astype(bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    tp, predicted, positive = float(w[y & decisions].sum()), float(w[decisions].sum()), float(w[y].sum())
    precision = tp / predicted if predicted else 0.0
    recall = tp / positive if positive else 0.0
    return precision, recall, 2 * tp / (predicted + positive) if predicted + positive else 0.0


def f1_threshold(y, p, weights=None) -> float:
    """Threshold t with the highest F1 of the positive class for the rule `p >= t`. It lies halfway between the
    lowest score called positive and the next score below it. Fit it on training rows only: on the rows it is
    scored on it would be tuned to their labels."""
    y, p = np.asarray(y).astype(bool), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(-p, kind="stable")
    p, y, w = p[order], y[order], w[order]
    tp, predicted = np.cumsum(w * y), np.cumsum(w)
    last = np.flatnonzero(np.r_[p[1:] != p[:-1], True])  # the last unit of every distinct score
    f1 = 2 * tp[last] / (predicted[last] + tp[-1])  # 2 tp / (called positive + positive)
    best = last[int(np.argmax(f1))]
    below = p[best + 1] if best + 1 < len(p) else p[best]
    return float((p[best] + below) / 2)


def crossfit_decisions(y, p, folds, weights=None) -> np.ndarray:
    """0 / 1 decision per unit where the threshold of a fold is fitted on the other folds, so no unit is cut by a
    threshold that saw its own label. A fold whose other folds hold no positive is called negative."""
    y, p, folds = np.asarray(y).astype(bool), np.asarray(p, dtype=float), np.asarray(folds)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    out = np.zeros(len(y), dtype=bool)
    for fold in np.unique(folds):
        held = folds == fold
        if y[~held].any():
            out[held] = p[held] >= f1_threshold(y[~held], p[~held], w[~held])
    return out


def crossfit_f1(y, p, folds, weights=None) -> dict:
    """Precision, recall and F1 of `crossfit_decisions`, pooled over the folds (weighted when `weights` are given),
    `threshold` = the one fitted on all units (the threshold a final model would use) and `f1_all_positive` = the
    F1 of calling every unit positive (the level the F1 has to beat)."""
    y = np.asarray(y).astype(bool)
    precision, recall, f1 = prf(y, crossfit_decisions(y, p, folds, weights), weights)
    threshold = f1_threshold(y, p, weights) if y.any() else float("nan")
    return {"f1": f1, "precision": precision, "recall": recall, "threshold": threshold,
            "f1_all_positive": prf(y, np.ones(len(y), dtype=bool), weights)[2]}


def _weighted_f1(y, columns) -> float:
    return prf(y, columns[:, 0], columns[:, 1])[2]


def weighted_f1_ci(y, decisions, weights, groups=None, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """F1 of the positive class with row weights (e.g. `prior_weights`: the F1 at the natural prevalence of a
    class-enriched sample) and its percentile 95 % CI, on the draws of `bootstrap_ci`."""
    columns = np.column_stack([np.asarray(decisions, dtype=float), np.asarray(weights, dtype=float)])
    return _bootstrap({"f1": _weighted_f1}, np.asarray(y).astype(int), columns, groups, n_boot, seed)["f1"]


def _decision_metric(y, decisions, index: int) -> float:
    return prf(y, decisions)[index]


DECISION_METRICS = {"f1": partial(_decision_metric, index=2), "precision": partial(_decision_metric, index=0),
                    "recall": partial(_decision_metric, index=1)}


def binary_metrics(y, p, groups=None, n_boot: int = N_BOOT, seed: int = 0, decisions=None) -> dict:
    """AUROC, AUPRC and Brier with bootstrap CIs. With `decisions` (0 / 1 per unit, from a threshold fitted on
    training rows) also F1, precision and recall on the same draws, and `f1_all_positive` = the F1 of calling
    every unit positive, 2 * prevalence / (1 + prevalence): the level a useful F1 has to beat."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": len(y), "n_pos": int(y.sum())}
    if len(np.unique(y)) < 2:
        return out
    for name, (point, lo, hi) in _bootstrap(METRICS, y, p, groups, n_boot, seed).items():
        out.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
    if decisions is not None:
        share = out["n_pos"] / out["n"]
        out["f1_all_positive"] = 2 * share / (1 + share)
        for name, (point, lo, hi) in _bootstrap(DECISION_METRICS, y, np.asarray(decisions).astype(int), groups, n_boot, seed).items():
            out.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
    return out


def three_class_labels(y_any: np.ndarray, y_mature: np.ndarray) -> np.ndarray:
    """0 = no TLS, 1 = immature, 2 = mature, -1 = TLS with unknown maturity or no label (not scored)."""
    labels = three_class_label(np.asarray(y_any, dtype=float), np.asarray(y_mature, dtype=float))
    return np.where(np.isnan(labels), -1, labels).astype(int)


def three_class_balanced_accuracy(y_any, y_mature, probs: np.ndarray) -> float:
    labels = three_class_labels(y_any, y_mature)
    known = labels >= 0
    return float(balanced_accuracy_score(labels[known], probs[known].argmax(axis=1)))


def macro_ovr_auroc(y3: np.ndarray, probs: np.ndarray) -> float:
    """Mean one-vs-rest AUROC over the classes present in y3 (a class absent from y3 is skipped, not an error)."""
    y3 = np.asarray(y3)
    values = []
    for c in range(probs.shape[1]):
        positive = y3 == c
        if positive.any() and (~positive).any():
            values.append(roc_auc_score(positive, probs[:, c]))
    return float(np.mean(values)) if values else float("nan")


def _argmax_balanced_accuracy(y3: np.ndarray, probs: np.ndarray) -> float:
    return float(balanced_accuracy_score(y3, probs.argmax(axis=1)))


MULTICLASS_METRICS = {"balanced_accuracy": _argmax_balanced_accuracy, "macro_auroc": macro_ovr_auroc}


def _confusion(y3, decisions, weights=None) -> np.ndarray:
    """(true class, decided class) counts, or sums of `weights`."""
    n = len(CLASS_NAMES)
    cells = np.asarray(y3).astype(int) * n + np.asarray(decisions).astype(int)
    return np.bincount(cells, weights=weights, minlength=n * n).reshape(n, n).astype(float)


def class_scores(y3, decisions, weights=None) -> dict:
    """Decision metrics of 3-class answers (0 none, 1 immature, 2 mature): F1, precision and recall of the mature
    class, macro F1 (mean over the classes present in y3) and weighted F1 (mean weighted by class size: the
    largest class, no TLS, drives it). A class nothing was assigned to scores 0."""
    matrix = _confusion(y3, decisions, weights)
    tp, support, predicted = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=support + predicted > 0)
    mature = CLASS_NAMES.index("mature")
    return {"f1_mature": float(f1[mature]), "precision_mature": float(precision[mature]),
            "recall_mature": float(recall[mature]), "macro_f1": float(f1[support > 0].mean()),
            "weighted_f1": float((support * f1).sum() / support.sum())}


def _class_metric(y3, decisions, name: str) -> float:
    return class_scores(y3, decisions)[name]


MULTICLASS_DECISION_METRICS = {name: partial(_class_metric, name=name)
                               for name in ("f1_mature", "precision_mature", "recall_mature", "macro_f1", "weighted_f1")}


def multiclass_metrics(y3, probs, groups=None, n_boot: int = N_BOOT, seed: int = 0, decisions=None) -> dict:
    """3-class metrics (y3 in {0, 1, 2}, probs (n, 3)): balanced accuracy and macro one-vs-rest AUROC with
    bootstrap CIs, per-class one-vs-rest AUROCs, and the confusion matrix as 'none immature mature' rows.
    With `decisions` (class per unit, from thresholds fitted on training rows) also `class_scores` on the same
    draws, `f1_mature_all_positive` (every unit called mature) and the confusion matrix of the decisions. A
    negative decision = a unit without one (`pipeline.decide`): the block then gets no decision score at all."""
    y3, probs = np.asarray(y3).astype(int), np.asarray(probs, dtype=float)
    out = {"n": len(y3), **{f"n_{name}": int((y3 == c).sum()) for c, name in enumerate(CLASS_NAMES)}}
    if len(np.unique(y3)) < 2:
        return out
    for name, (point, lo, hi) in _bootstrap(MULTICLASS_METRICS, y3, probs, groups, n_boot, seed).items():
        out.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
    for c, name in ((2, "mature"), (1, "immature")):
        positive = y3 == c
        out[f"auroc_{name}_vs_rest"] = float(roc_auc_score(positive, probs[:, c])) if 0 < positive.sum() < len(y3) else float("nan")
    tls = y3 > 0
    out["auroc_tls_vs_none"] = float(roc_auc_score(tls, 1 - probs[:, 0])) if 0 < tls.sum() < len(y3) else float("nan")
    matrix = confusion_matrix(y3, probs.argmax(axis=1), labels=[0, 1, 2])
    out["confusion"] = " ".join("/".join(str(v) for v in row) for row in matrix)
    if decisions is not None and (np.asarray(decisions) >= 0).all():
        decisions = np.asarray(decisions).astype(int)
        share = out["n_mature"] / out["n"]
        out["f1_mature_all_positive"] = 2 * share / (1 + share)
        for name, (point, lo, hi) in _bootstrap(MULTICLASS_DECISION_METRICS, y3, decisions, groups, n_boot, seed).items():
            out.update({name: point, f"{name}_lo": lo, f"{name}_hi": hi})
        out["confusion_decisions"] = " ".join("/".join(str(int(v)) for v in row) for row in _confusion(y3, decisions))
    return out


def section_spearman(sections, p, true_fraction) -> float:
    frame = pd.DataFrame({"s": sections, "p": p, "f": true_fraction}).groupby("s").mean()
    return float(spearmanr(frame["p"], frame["f"]).statistic)


def metrics_table(rows: list[dict]) -> pd.DataFrame:
    """Rows -> table with 'point [lo, hi]' strings for display."""
    table = pd.DataFrame(rows)
    for name in (*METRICS, *MULTICLASS_METRICS, *DECISION_METRICS, *MULTICLASS_DECISION_METRICS):
        if name in table and f"{name}_lo" in table:
            table[name] = [
                f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if pd.notna(v) else ""
                for v, lo, hi in zip(table[name], table[f"{name}_lo"], table[f"{name}_hi"])
            ]
            table = table.drop(columns=[f"{name}_lo", f"{name}_hi"])
    return table


def reliability_curve(ax, y, p, label: str, n_bins: int = 10) -> None:
    bins = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    frame = pd.DataFrame({"bin": bins, "y": y, "p": p}).groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.plot(frame["p"], frame["y"], marker="o", label=f"{label} (n={len(y)})")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend(fontsize=8)


def shap_summary(values: np.ndarray, columns: list[str], X: np.ndarray, title: str, top: int = 20):
    """Bar (mean |SHAP|) + beeswarm-style dot plot of the top features. Returns the figure and the ranking."""
    import matplotlib.pyplot as plt

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(-importance)[:top][::-1]
    fig, (ax_bar, ax_dot) = plt.subplots(1, 2, figsize=(13, 0.35 * len(order) + 1.5), sharey=True)
    labels = [columns[i] for i in order]
    ax_bar.barh(range(len(order)), importance[order], color="#4C72B0")
    ax_bar.set_yticks(range(len(order)), labels, fontsize=8)
    ax_bar.set_xlabel("mean |SHAP| (log-odds)")
    rng = np.random.default_rng(0)
    for row, i in enumerate(order):
        x = X[:, i]
        span = np.ptp(x) or 1.0
        colour = (x - x.min()) / span
        jitter = rng.uniform(-0.3, 0.3, len(x))
        ax_dot.scatter(values[:, i], row + jitter, c=colour, cmap="coolwarm", s=4, alpha=0.6, rasterized=True)
    ax_dot.axvline(0, c="grey", lw=1)
    ax_dot.set_xlabel("SHAP value (colour = feature value, low → high)")
    fig.suptitle(title)
    fig.tight_layout()
    ranking = pd.DataFrame({"feature": columns, "mean_abs_shap": importance}).sort_values("mean_abs_shap", ascending=False)
    return fig, ranking.reset_index(drop=True)
