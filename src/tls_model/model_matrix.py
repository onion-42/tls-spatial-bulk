"""The "models x conditions" matrix: every model's metrics in every condition as one long table
(results/model_matrix.tsv), and the wide Markdown view of it for the README and the report.

Rows of the long table: condition, model, head (any / mature / 3-class), split (cv / test / ood), block, rows
(all / qc_pass / no_low_depth), labels (condition = the run's own maturity labels, sfl = mature is a secondary
follicle-like TLS), n, n_pos, then the metrics with their 95 % CI where one exists: auroc (macro one-vs-rest AUROC
for the 3-class head), auprc, f1 / precision / recall (binary heads: the positive class; 3-class head: the mature
class), f1_all_positive (the F1 of calling every unit positive: the level an F1 has to beat), macro_f1 and
weighted_f1 (3-class head only). F1, precision and recall rest on decision thresholds fitted on training rows
(`pipeline.decision_thresholds`); CV rows carry the F1 with model and threshold both out of fold.

Two views exist in every condition so that the columns of one table are comparable: a condition whose own maturity
definition is SFL repeats its maturity rows under labels = sfl, and a condition that filters spots repeats its rows
under rows = qc_pass (all of its units passed QC). Conditions without the filter / with the old labels carry those
views from a real second evaluation (`pipeline.evaluate_variants`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

KEY = ["model", "head", "split", "block", "rows", "labels"]
VALUES = ["auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "f1", "f1_lo", "f1_hi", "precision", "recall",
          "f1_all_positive", "macro_f1", "weighted_f1"]
COLUMNS = ["condition", *KEY, "n", "n_pos", *VALUES]
# 3-class head: column of the matrix <- column of the evaluation table
THREE_CLASS = {"auroc": "macro_auroc", "auroc_lo": "macro_auroc_lo", "auroc_hi": "macro_auroc_hi",
               "f1": "f1_mature", "f1_lo": "f1_mature_lo", "f1_hi": "f1_mature_hi", "precision": "precision_mature",
               "recall": "recall_mature", "f1_all_positive": "f1_mature_all_positive"}
CV_BLOCK = "cv:train_spots"
_CV_BINARY = {"auroc": "auroc_spot", "f1": "f1_spot", "precision": "precision_spot", "recall": "recall_spot",
              "f1_all_positive": "f1_all_positive_spot"}
# head -> (CV table, column of the matrix <- column of the CV table)
CV_FILES = {"any": ("cv_stage_b_any.tsv", _CV_BINARY), "mature": ("cv_stage_b_mature.tsv", _CV_BINARY),
            "3-class": ("cv_stage_b_three.tsv", {"auroc": "macro_auroc", "f1": "f1_mature_spot",
                                                 "precision": "precision_mature_spot", "recall": "recall_mature_spot",
                                                 "f1_all_positive": "f1_mature_all_positive_spot",
                                                 "macro_f1": "macro_f1_spot", "weighted_f1": "weighted_f1_spot"})}
ALL_POSITIVE = "every unit called positive"  # reference row of the F1 tables
SPLIT_FILES = ("test_metrics_variants.tsv", "ood_metrics_variants.tsv")
COMPARISON = "tabpfn_comparison_own.tsv"
BASELINES = "baselines.tsv"
SAVED = "saved_model_metrics.tsv"
OWN_MODEL = "ours (P(TLS))"  # the deployed model inside baselines.tsv: already present as `deployed`
MATURITY_HEADS = ("mature", "3-class")
ROLES = ("teacher", "student")


def _metric_rows(table: pd.DataFrame, model) -> pd.DataFrame:
    """Rows of an evaluation table in the matrix layout; the 3-class head reports its macro AUROC and the F1,
    precision and recall of the mature class (`THREE_CLASS`)."""
    table = table[table["head"].isin(["any", "mature", "3-class"])].copy()
    three = (table["head"] == "3-class").to_numpy()
    for column, source in THREE_CLASS.items():
        if column not in table:
            table[column] = np.nan
        table.loc[three, column] = table.loc[three, source] if source in table else np.nan
    if {"n_none", "n_immature", "n_mature"} <= set(table.columns):
        table.loc[three, "n"] = table.loc[three, ["n_none", "n_immature", "n_mature"]].sum(axis=1)
        table.loc[three, "n_pos"] = table.loc[three, "n_mature"]
    table["model"] = model
    for column in ("rows", "labels"):
        if column not in table:
            table[column] = "all" if column == "rows" else "condition"
    return table.reindex(columns=COLUMNS[1:])


def _cv_rows(res: Path) -> pd.DataFrame:
    frames = []
    for head, (name, metrics) in CV_FILES.items():
        if not (res / name).exists():
            continue
        cv = pd.read_csv(res / name, sep="\t")
        frames.append(pd.DataFrame({"model": "cv: " + cv["candidate"].astype(str), "head": head, "split": "cv",
                                    "block": CV_BLOCK, "rows": "all", "labels": "condition",
                                    **{column: cv[source] for column, source in metrics.items() if source in cv}}))
    return pd.concat(frames, ignore_index=True).reindex(columns=COLUMNS[1:]) if frames else pd.DataFrame(columns=COLUMNS[1:])


def _comparable_views(table: pd.DataFrame, own_maturity: str, filter_spots: bool) -> pd.DataFrame:
    """Repeat rows under the view they already are (see the module docstring); never overwrite an evaluated row."""
    def add(source: pd.DataFrame, changes: dict, current: pd.DataFrame) -> pd.DataFrame:
        extra = source.assign(**changes)
        present = set(map(tuple, current[KEY].to_numpy()))
        extra = extra[[tuple(row) not in present for row in extra[KEY].to_numpy()]]
        return pd.concat([current, extra], ignore_index=True)

    scored = table["split"] != "cv"
    if own_maturity == "sfl":
        own = table[scored & (table["labels"] == "condition") & table["head"].isin(MATURITY_HEADS)]
        table = add(own, {"labels": "sfl"}, table)
        scored = table["split"] != "cv"
    if filter_spots:
        table = add(table[scored & (table["rows"] == "all")], {"rows": "qc_pass"}, table)
    return table


def condition_rows(res: Path, code: str) -> pd.DataFrame:
    """Every model of one condition from the result files of its folder."""
    res = Path(res)
    cfg = yaml.safe_load((res / "config.yaml").read_text(encoding="utf-8")) if (res / "config.yaml").exists() else {}
    frames = [_cv_rows(res)]
    for name in SPLIT_FILES:
        if (res / name).exists():
            frames.append(_metric_rows(pd.read_csv(res / name, sep="\t"), "deployed"))
    if (res / COMPARISON).exists():
        comparison = pd.read_csv(res / COMPARISON, sep="\t")
        label = np.where(comparison["role"].isin(ROLES), comparison["model"] + " (" + comparison["role"] + ")", comparison["model"])
        frames.append(_metric_rows(comparison, label))
    if (res / BASELINES).exists():
        baselines = pd.read_csv(res / BASELINES, sep="\t")
        baselines = baselines[~baselines["model"].isin([OWN_MODEL, "dummy"])]
        if "head" not in baselines:  # files written before the maturity reference carry head any only
            baselines = baselines.assign(head="any")
        frames.append(_metric_rows(baselines, baselines["model"].to_numpy()))
    if (res / SAVED).exists():
        frames.append(_metric_rows(pd.read_csv(res / SAVED, sep="\t"), "saved_v1"))
    frames = [f for f in frames if len(f)]
    if not frames:  # the folder exists (config written) but no step has produced a table yet
        return pd.DataFrame(columns=COLUMNS)
    table = pd.concat(frames, ignore_index=True)
    table = _comparable_views(table, (cfg.get("labels") or {}).get("maturity", ""), bool((cfg.get("qc") or {}).get("filter_spots")))
    table.insert(0, "condition", code)
    return table[COLUMNS]


def expected_models(families) -> list[str]:
    return ["deployed", "dummy", *[f"{family} ({role})" for family in families for role in ROLES]]


def build(results: Path, codes, families, allow_missing: bool = False) -> pd.DataFrame:
    """The whole matrix. A (condition, model) pair without rows is an error that names the pair."""
    tables, missing = [], []
    for code in codes:
        folder = Path(results) / code
        table = condition_rows(folder, code) if folder.exists() else pd.DataFrame(columns=COLUMNS)
        missing += [f"{code}: {model}" for model in expected_models(families) if model not in set(table["model"])]
        tables.append(table)
    if missing and not allow_missing:
        raise ValueError(f"model matrix is incomplete, no rows for: {missing}")
    return pd.concat(tables, ignore_index=True)


# README / report tables: (title, head, split, block, rows, labels, metric). The F1 of mature TLS is the main
# metric and comes first; `mature among 3 classes` = mature against everything else, `head mature` = mature against
# immature among the units with a TLS.
VIEWS = (
    ("F1, mature among 3 classes (mature = SFL), test: Visium spots", "3-class", "test", "visium:spots", "qc_pass", "sfl", "f1"),
    ("F1, mature among 3 classes (mature = SFL), holdout: Visium spots", "3-class", "ood", "visium:spots", "qc_pass", "sfl", "f1"),
    ("F1, mature among 3 classes, holdout: bulk", "3-class", "ood", "bulk:all", "all", "condition", "f1"),
    ("F1, head mature, CV on train spots (each condition's own labels)", "mature", "cv", CV_BLOCK, "all", "condition", "f1"),
    ("F1, head mature (mature = SFL), holdout: Visium spots", "mature", "ood", "visium:spots", "qc_pass", "sfl", "f1"),
    ("F1, head mature, holdout: bulk", "mature", "ood", "bulk:all", "all", "condition", "f1"),
    ("F1, head any, CV on train spots", "any", "cv", CV_BLOCK, "all", "condition", "f1"),
    ("F1, head any, holdout: Visium spots", "any", "ood", "visium:spots", "qc_pass", "condition", "f1"),
    ("F1, head any, holdout: bulk", "any", "ood", "bulk:all", "all", "condition", "f1"),
    ("AUPRC, head mature (mature = SFL), holdout: Visium spots", "mature", "ood", "visium:spots", "qc_pass", "sfl", "auprc"),
    ("AUROC, head any, CV on train spots", "any", "cv", CV_BLOCK, "all", "condition", "auroc"),
    ("AUROC, head any, test: Visium spots", "any", "test", "visium:spots", "qc_pass", "condition", "auroc"),
    ("AUROC, head any, test: bulk TCGA (pathologist labels)", "any", "test", "bulk:all", "all", "condition", "auroc"),
    ("AUROC, head any, holdout: Visium spots", "any", "ood", "visium:spots", "qc_pass", "condition", "auroc"),
    ("AUROC, head any, holdout: bulk", "any", "ood", "bulk:all", "all", "condition", "auroc"),
    ("AUROC, head mature, CV on train spots (each condition's own labels)", "mature", "cv", CV_BLOCK, "all", "condition", "auroc"),
    ("AUROC, head mature (mature = SFL), test: Visium spots", "mature", "test", "visium:spots", "qc_pass", "sfl", "auroc"),
    ("AUROC, head mature (mature = SFL), holdout: Visium spots", "mature", "ood", "visium:spots", "qc_pass", "sfl", "auroc"),
    ("AUROC, head mature, holdout: bulk", "mature", "ood", "bulk:all", "all", "condition", "auroc"),
)


def wide(matrix: pd.DataFrame, head: str, split: str, block: str, rows: str = "all", labels: str = "condition",
         conditions=None, metric: str = "auroc") -> pd.DataFrame:
    """One row per model, one column per condition, cell = `metric` [95 % CI] as text; — = no number. An F1 table
    opens with the row `ALL_POSITIVE`: the F1 of calling every unit of the block positive."""
    conditions = list(conditions) if conditions is not None else list(dict.fromkeys(matrix["condition"]))
    view = matrix[(matrix["head"] == head) & (matrix["split"] == split) & (matrix["block"] == block)
                  & (matrix["rows"] == rows) & (matrix["labels"] == labels)]

    def cell(row) -> str:
        value, lo, hi = (row.get(name, np.nan) for name in (metric, f"{metric}_lo", f"{metric}_hi"))
        if pd.isna(value):
            return "—"
        if pd.isna(lo):
            return f"{value:.3f}"
        return f"{value:.3f} [{lo:.3f}, {hi:.3f}]"

    cells = {(row["model"], row["condition"]): cell(row) for _, row in view.iterrows()}
    records = [{"model": model, **{code: cells.get((model, code), "—") for code in conditions}}
               for model in dict.fromkeys(view["model"])]
    if metric == "f1" and "f1_all_positive" in view and view["f1_all_positive"].notna().any():
        level = view.dropna(subset=["f1_all_positive"]).groupby("condition")["f1_all_positive"].first()
        records.insert(0, {"model": ALL_POSITIVE, **{code: f"{level[code]:.3f}" if code in level else "—" for code in conditions}})
    return pd.DataFrame(records, columns=["model", *conditions])


def markdown(matrix: pd.DataFrame, head: str, split: str, block: str, rows: str = "all", labels: str = "condition",
             conditions=None, metric: str = "auroc") -> str:
    """`wide` as a Markdown table."""
    table = wide(matrix, head, split, block, rows, labels, conditions, metric)
    lines = ["| " + " | ".join(table.columns) + " |", "|---|" + "---|" * (table.shape[1] - 1)]
    lines += ["| " + " | ".join(row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def frame_markdown(frame: pd.DataFrame) -> str:
    """A data frame as a Markdown table; missing values are shown as —, whole floats without a decimal part."""
    def cell(value) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)
