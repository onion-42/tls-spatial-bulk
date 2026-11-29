"""Train-only ablations (gold Visium train units, CV grouped by patient, one fixed model `lgbm|corr`). Heavy: run it
as a cluster job after the conditions `qc_sfl` and `qc_sfl_feat` have their unit tables (step `prepare`) and the
condition `qc_sfl_feat` has `cv_stage_a.tsv` (step `train`).

    python scripts/cv_ablations.py      # -> results/cv_maturity_labels.tsv, results/cv_feature_ablation.tsv

1. Maturity labels (`cv_maturity_labels.tsv`), head mature, the same folds for every row:
   train labels  legacy (as before 2026-11: the cohorts that had labels then)
                 sfl_same_cohorts (the new definition on those cohorts only)
                 sfl (the new definition + the CD21 / CD23 re-annotation: every train cohort with labels)
   scored out-of-fold on each cohort, against either definition, per unit size (spot, 7-spot and 19-spot
   aggregates). Plus `transfer:<A>-><B>`: fitted on cohort A, scored on cohort B (does maturity transfer?), and two
   references without any fit: the expression of CR2 and the score of the germinal-centre gene set.
   Feature sets: `none` (labels only) and `gc` (labels + the germinal-centre gene set).
   Columns: AUROC and F1 with 95 % CIs (patients resampled). The F1 threshold of a fold is fitted on the other
   folds of the same row set, against the labels the row is scored with (`evaluate.crossfit_decisions`): every
   row gets its best cut for the target, none sees the label of a unit it cuts.
2. New features (`cv_feature_ablation.tsv`), heads any and mature (labels sfl): none / gc / hvg / both.
   Columns: the CV scores of `pipeline.run_cv` (`f1_spot`, model and threshold out of fold, at the natural spot
   prevalence; `auroc_spot`) with 95 % CIs (patients resampled). Head mature also carries `f1_mature_spot`, its
   selection score: the F1 of mature TLS among all train spots, combined with the head-any P(TLS) of the variant.

Every feature set is a column subset of the unit table of `qc_sfl_feat`; signature scores are computed once on its
gene set, so `none` approximates the condition `qc_sfl` (it is not a separate prepare run).
Log: results/cv_ablations.log.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import ablation, conditions, pipeline, prepare  # noqa: E402
from tls_model.evaluate import (  # noqa: E402
    DECISION_METRICS, METRICS, bootstrap_ci, crossfit_decisions, prf, prior_weights, weighted_f1_ci,
)
from tls_model.features import GC_SIGNATURE  # noqa: E402

FULL, PLAIN = "qc_sfl_feat", "qc_sfl"  # conditions: every new feature / none of them
CANDIDATE = {"family": "lgbm", "selector": "corr"}
UNITS = ("spot", "agg7", "agg19")
DEFINITIONS = ("sfl", "legacy")
REFERENCES = {"reference: CR2": "gene:CR2", "reference: GC gene set": f"sig:{GC_SIGNATURE}"}
N_BOOT = 300
log = logging.getLogger("cv_ablations")


def score_rows(obs: pd.DataFrame, p: np.ndarray, rows: np.ndarray, base: dict, folds: np.ndarray | None = None) -> list[dict]:
    """AUROC of `p` on `rows`, per source, label definition and unit size (patients resampled). No Brier: the
    no-fit references pass raw scores (CR2 expression, a gene-set score), not probabilities, and Brier would reject
    them. Same seed and draws as `binary_metrics`, so the AUROC values are the same. With `folds` (CV fold of every
    unit) also F1, precision and recall: the threshold of a fold is fitted on the other folds of the same row set
    (NaN when the row set lies in one fold), and `f1_all_positive` = the F1 of calling every unit mature."""
    out = []
    patient = obs["patient"].to_numpy()
    for source in sorted(obs.loc[rows, "source"].astype(str).unique()):
        for definition in DEFINITIONS:
            y = obs[f"tls_mature_{definition}"].to_numpy(dtype=float)
            for unit in UNITS:
                mask = rows & (obs["source"] == source).to_numpy() & (obs["unit"] == unit).to_numpy() & ~np.isnan(y) & ~np.isnan(p)
                if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
                    continue
                labels = y[mask].astype(int)
                auroc, lo, hi = bootstrap_ci(METRICS["auroc"], labels, p[mask], patient[mask], N_BOOT)
                row = {**base, "eval_source": source, "eval_labels": definition, "unit": unit,
                       "n": int(mask.sum()), "n_pos": int(labels.sum()), "auroc": auroc, "auroc_lo": lo, "auroc_hi": hi}
                if folds is not None:
                    row.update(dict.fromkeys(("f1", "f1_lo", "f1_hi", "precision", "recall"), float("nan")))
                    row["f1_all_positive"] = 2 * labels.mean() / (1 + labels.mean())
                    if len(np.unique(folds[mask])) > 1:
                        decisions = crossfit_decisions(labels, p[mask], folds[mask])
                        row["f1"], row["f1_lo"], row["f1_hi"] = bootstrap_ci(DECISION_METRICS["f1"], labels, decisions.astype(int),
                                                                             patient[mask], N_BOOT)
                        row["precision"], row["recall"], _ = prf(labels, decisions)
                out.append(row)
    return out


def spot_intervals(obs: pd.DataFrame, head: str, p: np.ndarray, folds: np.ndarray, prior: float | None) -> dict:
    """95 % CIs (patients resampled) of the two CV scores of `pipeline.oof_scores` on the train spots: `auroc_spot`
    and `f1_spot` (threshold out of fold, rows weighted back to the natural prevalence `prior`)."""
    spots = pipeline.train_rows(obs, head) & (obs["unit"] == "spot").to_numpy() & np.isfinite(p)
    y = obs[pipeline.HEAD_LABEL[head]].to_numpy(dtype=float)[spots].astype(int)
    patient, weights = obs["patient"].to_numpy()[spots], prior_weights(y, prior)
    _, auroc_lo, auroc_hi = bootstrap_ci(METRICS["auroc"], y, p[spots], patient, N_BOOT)
    decisions = crossfit_decisions(y, p[spots], folds[spots], weights)
    _, f1_lo, f1_hi = weighted_f1_ci(y, decisions, weights, patient, N_BOOT)
    return {"auroc_spot_lo": auroc_lo, "auroc_spot_hi": auroc_hi, "f1_spot_lo": f1_lo, "f1_spot_hi": f1_hi}


def maturity_table(B, names, obs, meta, cv, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    train = (obs["role"] == "train").to_numpy()
    legacy_sources = ablation.sources_with_labels(obs[train], "legacy")
    label_sets = {"legacy": ("legacy", None), "sfl_same_cohorts": ("sfl", legacy_sources), "sfl": ("sfl", None)}
    name = pipeline.candidate_name(CANDIDATE)
    folds = pipeline.patient_folds(obs, cv["n_folds"], cv["seed"])  # the folds of run_cv, the same for every label set
    rows = []
    for features in ("none", "gc"):
        keep = columns[features]
        Bf, names_f = B[:, keep], [n for n, k in zip(names, keep) if k]
        for label_set, (definition, sources) in label_sets.items():
            view = ablation.maturity_view(obs, definition, sources)
            log.info("maturity CV: features %s, train labels %s (%d labelled train units)", features, label_set,
                     int(pipeline.train_rows(view, "mature").sum()))
            _, oof, _ = pipeline.run_cv(Bf, names_f, view, "mature", [CANDIDATE], meta, **cv)
            rows += score_rows(obs, oof[name], train, {"features": features, "train_labels": label_set, "protocol": "cv"}, folds)
        view = ablation.maturity_view(obs, "sfl")
        labelled = pipeline.train_rows(view, "mature")
        sources = sorted(obs.loc[labelled, "source"].astype(str).unique())
        for fit_source in sources:
            other = train & (obs["source"] != fit_source).to_numpy()
            X, y, w = pipeline.fit_set(Bf, view, "mature", None, exclude=(obs["source"] != fit_source).to_numpy())
            if len(np.unique(y)) < 2:
                continue
            model = pipeline.make_head(CANDIDATE, meta, cv["n_panel"], cv["n_pair_genes"], cv["seed"])
            model.fit(X, names_f, y, w)
            p = np.full(len(obs), np.nan)
            p[other] = model.predict_proba(Bf[other], names_f)
            rows += score_rows(obs, p, other, {"features": features, "train_labels": "sfl", "protocol": f"transfer:{fit_source}"}, folds)
    for label, column in REFERENCES.items():
        if column in names:
            rows += score_rows(obs, B[:, names.index(column)].astype(float), train,
                               {"features": label, "train_labels": "-", "protocol": "no fit"}, folds)
        else:
            log.warning("%s: column %s is not in the feature matrix", label, column)
    return pd.DataFrame(rows)


def feature_table(B, names, obs, meta, cv, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    view = ablation.maturity_view(obs, "sfl")
    name = pipeline.candidate_name(CANDIDATE)
    folds = pipeline.patient_folds(view, cv["n_folds"], cv["seed"])  # the folds of run_cv
    rows = []
    for variant in ablation.VARIANTS:
        keep = columns[variant]
        Bf, names_f = B[:, keep], [n for n, k in zip(names, keep) if k]
        p_tls = None
        for head in ("any", "mature"):  # `any` first: its P(TLS) scores `mature` as part of the 3-class answer
            log.info("feature CV: %s, head %s, %d columns", variant, head, int(keep.sum()))
            table, oof, _ = pipeline.run_cv(Bf, names_f, view, head, [CANDIDATE], meta, p_tls=p_tls, **cv)
            p_tls = oof[name] if head == "any" else p_tls
            rows.append({"features": variant, "head": head, "columns": int(keep.sum()),
                         "genes": int(sum(n.startswith("gene:") for n in names_f)),
                         **table.iloc[0].drop(["family", "selector"]).to_dict(),
                         **spot_intervals(view, head, oof[name], folds, meta.get("spot_prior", {}).get(head))})
    return pd.DataFrame(rows)


def main() -> int:
    pipeline.use_local_tmp(ROOT)  # no temporary files outside the repository
    results = ROOT / "results"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(results / "cv_ablations.log"), logging.StreamHandler(sys.stdout)])
    cfg = yaml.safe_load((results / FULL / "config.yaml").read_text(encoding="utf-8"))
    plain = conditions.condition_config(pipeline.load_config(ROOT / "config.yaml"), PLAIN)
    base_genes = json.loads((ROOT / plain["paths"]["processed"] / "meta.json").read_text(encoding="utf-8"))["genes"]
    units, meta = prepare.load_units(cfg, ROOT)
    units = units[(units.obs["role"] == "train").to_numpy()].copy()
    obs = units.obs
    variant = pd.read_csv(results / FULL / "cv_stage_a.tsv", sep="\t").iloc[0]
    B, names = pipeline.feature_matrix(units, meta, variant["representation"], bool(variant["offset"]))
    del units
    fc = cfg["features"]
    cv = dict(n_folds=cfg["split"]["cv_folds"], seed=cfg["split"]["seed"], n_panel=fc["n_panel"], n_pair_genes=fc["n_pair_genes"])
    gc_genes = meta["signatures"].get(GC_SIGNATURE, [])
    columns = {v: ablation.variant_columns(names, base_genes, meta.get("hvg_genes", []), gc_genes, v) for v in ablation.VARIANTS}
    log.info("train units %d, columns %s, GC genes in the matrix %s", len(obs), {v: int(m.sum()) for v, m in columns.items()}, gc_genes)
    done, failed = [], []
    for name, build in (("cv_maturity_labels", maturity_table), ("cv_feature_ablation", feature_table)):
        path = results / f"{name}.tsv"
        if path.exists():
            log.info("SKIP %s (exists)", path.name)
            continue
        try:
            table = build(B, names, obs, meta, cv, columns)
            table.to_csv(path, sep="\t", index=False, float_format="%.4f")
            done.append(name)
            log.info("OK %s: %d rows\n%s", path.name, len(table), table.round(3).to_string(index=False))
        except Exception:  # noqa: BLE001 - the second table must not be lost with the first
            failed.append(name)
            log.exception("FAIL %s", name)
    log.info("SUMMARY done=%d failed=%d", len(done), len(failed))
    if failed:
        log.error("FAILED: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
