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
2. New features (`cv_feature_ablation.tsv`), heads any and mature (labels sfl): none / gc / hvg / both.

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
from tls_model.evaluate import METRICS, bootstrap_ci  # noqa: E402
from tls_model.features import GC_SIGNATURE  # noqa: E402

FULL, PLAIN = "qc_sfl_feat", "qc_sfl"  # conditions: every new feature / none of them
CANDIDATE = {"family": "lgbm", "selector": "corr"}
UNITS = ("spot", "agg7", "agg19")
DEFINITIONS = ("sfl", "legacy")
REFERENCES = {"reference: CR2": "gene:CR2", "reference: GC gene set": f"sig:{GC_SIGNATURE}"}
N_BOOT = 300
log = logging.getLogger("cv_ablations")


def score_rows(obs: pd.DataFrame, p: np.ndarray, rows: np.ndarray, base: dict) -> list[dict]:
    """AUROC of `p` on `rows`, per source, label definition and unit size (patients resampled). AUROC only, as it
    is rank-based: the no-fit references pass raw scores (CR2 expression, a gene-set score), not probabilities, and
    Brier would reject them. Same seed and draws as `binary_metrics`, so the AUROC values are the same."""
    out = []
    for source in sorted(obs.loc[rows, "source"].astype(str).unique()):
        for definition in DEFINITIONS:
            y = obs[f"tls_mature_{definition}"].to_numpy(dtype=float)
            for unit in UNITS:
                mask = rows & (obs["source"] == source).to_numpy() & (obs["unit"] == unit).to_numpy() & ~np.isnan(y) & ~np.isnan(p)
                if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
                    continue
                auroc, lo, hi = bootstrap_ci(METRICS["auroc"], y[mask].astype(int), p[mask],
                                             obs["patient"].to_numpy()[mask], N_BOOT)
                out.append({**base, "eval_source": source, "eval_labels": definition, "unit": unit,
                            "n": int(mask.sum()), "n_pos": int(y[mask].sum()), "auroc": auroc, "auroc_lo": lo, "auroc_hi": hi})
    return out


def maturity_table(B, names, obs, meta, cv, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    train = (obs["role"] == "train").to_numpy()
    legacy_sources = ablation.sources_with_labels(obs[train], "legacy")
    label_sets = {"legacy": ("legacy", None), "sfl_same_cohorts": ("sfl", legacy_sources), "sfl": ("sfl", None)}
    name = pipeline.candidate_name(CANDIDATE)
    rows = []
    for features in ("none", "gc"):
        keep = columns[features]
        Bf, names_f = B[:, keep], [n for n, k in zip(names, keep) if k]
        for label_set, (definition, sources) in label_sets.items():
            view = ablation.maturity_view(obs, definition, sources)
            log.info("maturity CV: features %s, train labels %s (%d labelled train units)", features, label_set,
                     int(pipeline.train_rows(view, "mature").sum()))
            _, oof, _ = pipeline.run_cv(Bf, names_f, view, "mature", [CANDIDATE], meta, **cv)
            rows += score_rows(obs, oof[name], train, {"features": features, "train_labels": label_set, "protocol": "cv"})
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
            rows += score_rows(obs, p, other, {"features": features, "train_labels": "sfl", "protocol": f"transfer:{fit_source}"})
    for label, column in REFERENCES.items():
        if column in names:
            rows += score_rows(obs, B[:, names.index(column)].astype(float), train,
                               {"features": label, "train_labels": "-", "protocol": "no fit"})
        else:
            log.warning("%s: column %s is not in the feature matrix", label, column)
    return pd.DataFrame(rows)


def feature_table(B, names, obs, meta, cv, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    view = ablation.maturity_view(obs, "sfl")
    rows = []
    for variant in ablation.VARIANTS:
        keep = columns[variant]
        Bf, names_f = B[:, keep], [n for n, k in zip(names, keep) if k]
        for head in ("any", "mature"):
            log.info("feature CV: %s, head %s, %d columns", variant, head, int(keep.sum()))
            table, _, _ = pipeline.run_cv(Bf, names_f, view, head, [CANDIDATE], meta, **cv)
            rows.append({"features": variant, "head": head, "columns": int(keep.sum()),
                         "genes": int(sum(n.startswith("gene:") for n in names_f)), **table.iloc[0].drop(["family", "selector"]).to_dict()})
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
