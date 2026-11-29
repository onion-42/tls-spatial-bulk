"""Reference scores on the test and holdout splits: a dummy (constant = gold training prevalence per unit kind) and the
three published TLS signatures (ssGSEA on the model genes), scored with the same blocks and bootstrap as the model
(`pipeline.evaluate_variants`: columns `rows` and `labels`); for maturity, the germinal-centre gene set `GC_maturity`
without training, as head mature (mature against immature among the units with a TLS) and as head 3-class (the
mature class against every other unit, the main metric). Our model's rows are taken from results/test_metrics.tsv and results/ood_metrics.tsv
(head any), so notebooks 03 / 04 must have run. Output: results/baselines.tsv (split, model, head, block, metrics; Brier is
left out for signatures, which are rankings, not probabilities). Log: results/score_baselines.log.

    uv run python scripts/score_baselines.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import io_bulk, pipeline, prepare  # noqa: E402
from tls_model.features import GC_SIGNATURE  # noqa: E402

OURS = "ours (P(TLS))"
SPLIT_FILES = {"test": "test_metrics.tsv", "ood": "ood_metrics.tsv"}
BRIER = ("brier", "brier_lo", "brier_hi")
CHUNK = 10_000
# Head 3-class rows of the GC score: its binary decision metrics against "mature vs rest" are those of the mature
# class (the columns the matrix reads for head 3-class); its AUROC / AUPRC / Brier have no 3-class meaning.
AS_THREE_CLASS = {"f1": "f1_mature", "f1_lo": "f1_mature_lo", "f1_hi": "f1_mature_hi",
                  "f1_all_positive": "f1_mature_all_positive", "precision": "precision_mature", "recall": "recall_mature"}
NOT_THREE_CLASS = ("auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", *BRIER)
log = logging.getLogger(__name__)


def gc_thresholds(obs: pd.DataFrame, score: np.ndarray, meta: dict) -> dict[str, dict[str, dict[str, float]]]:
    """Cuts of the GC score, fitted on training rows only (`pipeline.decision_thresholds`): head mature on the units
    with a TLS, head 3-class on mature vs rest with spots weighted to the natural share of mature TLS spots."""
    prior = meta["spot_prior"]
    rest_meta = {"spot_prior": {"any": prior["any"] * prior["mature"]}}
    return {"mature": {"mature": pipeline.decision_thresholds(obs, "mature", score, meta)},
            "3-class": {"any": pipeline.decision_thresholds(pipeline.mature_vs_rest(obs), "any", score, rest_meta)}}


def gc_tables(obs: pd.DataFrame, score: np.ndarray, split: str, thresholds: dict) -> list[pd.DataFrame]:
    """The GC score as head mature and as head 3-class (mature vs rest), under the run's own maturity labels and
    every other definition (`pipeline.MATURITY_LABELS`) that differs from them."""
    tables = [pipeline.evaluate_variants(obs, score, split, thresholds=thresholds["mature"], head="mature")]
    own = obs["tls_mature"].to_numpy(dtype=float)
    for labels, column in {"condition": "tls_mature", **pipeline.MATURITY_LABELS}.items():
        if column not in obs:
            continue
        other = obs[column].to_numpy(dtype=float)
        if labels != "condition" and np.array_equal(own, other, equal_nan=True):
            continue
        rest = pipeline.mature_vs_rest(obs.assign(tls_mature=other))
        table = pipeline.evaluate_variants(rest, score, split, thresholds=thresholds["3-class"])
        table = table[~table["block"].str.startswith(("model_label:", "visium:section_spearman"))]
        table = table.drop(columns=[c for c in NOT_THREE_CLASS if c in table]).rename(columns=AS_THREE_CLASS)
        tables.append(table.assign(head="3-class", labels=labels))
    return [table.assign(model=pipeline.GC_BASELINE) for table in tables]


def main() -> int:
    cfg = pipeline.load_config(pipeline.config_path(ROOT))
    res = ROOT / cfg["paths"]["results"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(res / "score_baselines.log"), logging.StreamHandler(sys.stdout)])
    units, meta = prepare.load_units(cfg, ROOT)
    keep = units.obs["split"].isin(list(SPLIT_FILES)).to_numpy()
    log.info("units on test + holdout: %d of %d", int(keep.sum()), units.n_obs)
    # Score the whole table in small chunks (no subset copy of X) and drop X before the bootstraps: the unit table
    # alone is ~7 GB, a subset copy plus the ssGSEA temporaries exhausted 25 GB.
    scores = pipeline.baseline_scores(units, meta, chunk=CHUNK)
    gc_genes = io_bulk.load_signatures(ROOT / cfg["paths"]["bulk_public"])[GC_SIGNATURE]
    gc = pipeline.maturity_baseline_scores(units, meta, gc_genes, chunk=CHUNK)[pipeline.GC_BASELINE]
    log.info("GC gene set: %d of %d genes in the panel", len(set(gc_genes) & set(meta["genes"])), len(gc_genes))
    # Decision thresholds behind F1 / precision / recall: fitted on the training rows of the unit table (gold train
    # spots, pathologist-labelled distill bulk), never on a test or holdout row.
    thresholds = {name: {"any": pipeline.decision_thresholds(units.obs, "any", score, meta)} for name, score in scores.items()}
    gc_cuts = gc_thresholds(units.obs, gc, meta)
    log.info("thresholds: %s; GC gene set: %s", thresholds, gc_cuts)
    scores = {name: score[keep] for name, score in scores.items()}
    gc = gc[keep]
    obs = units.obs[keep].copy()
    del units
    tables = []
    for split, name in SPLIT_FILES.items():
        ours = pd.read_csv(res / name, sep="\t")
        tables.append(ours[ours["head"] == "any"].assign(model=OURS, rows="all", labels="condition"))
        for i, (model, score) in enumerate(scores.items(), 1):
            log.info("[%d/%d] %s on %s", i, len(scores), model, split)
            table = pipeline.evaluate_variants(obs, score, split, thresholds=thresholds[model]).assign(model=model)
            if model != "dummy":
                table[[c for c in BRIER if c in table.columns]] = np.nan
            tables.append(table)
        log.info("GC gene set on %s", split)
        for table in gc_tables(obs, gc, split, gc_cuts):
            table[[c for c in BRIER if c in table.columns]] = np.nan
            tables.append(table)
    out = pd.concat(tables, ignore_index=True)
    key = ["split", "model", "head", "block", "rows", "labels"]
    out = out[[*key, *[c for c in out.columns if c not in key]]]
    out.to_csv(res / "baselines.tsv", sep="\t", index=False)
    log.info("\n%s", out[(out["rows"] == "all") & (out["head"] == "any")].pivot_table(index=["split", "block"], columns="model", values="auroc").round(3).to_string())
    log.info("SUMMARY done: %d rows", len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
