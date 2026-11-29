"""results/model_matrix.tsv: one long table over conditions, models, heads and blocks."""

import numpy as np
import pandas as pd
import pytest

from tls_model import model_matrix


def _metrics(model_rows, rows=("all",), labels=("condition",), heads=("any", "mature")):
    out = []
    for r in rows:
        for lab in labels:
            for head in heads:
                if lab == "sfl" and head == "any":
                    continue
                out.append({"split": "ood", "head": head, "block": "visium:spots", "rows": r, "labels": lab, "n": 100,
                            "n_pos": 10, "auroc": 0.8, "auroc_lo": 0.7, "auroc_hi": 0.9, **model_rows})
    return pd.DataFrame(out)


def _write_condition(root, code, maturity="sfl", filter_spots=True, families=("logreg", "lgbm"), rows=("all",),
                     labels=("condition",)):
    res = root / "results" / code
    res.mkdir(parents=True)
    (res / "config.yaml").write_text(f"labels: {{maturity: {maturity}}}\nqc: {{filter_spots: {str(filter_spots).lower()}}}\n")
    for head, metric in (("any", "auroc_spot"), ("mature", "auroc_spot"), ("three", "macro_auroc")):
        pd.DataFrame({"candidate": ["lgbm|shap", "pca_logreg|-"], "family": ["lgbm", "pca_logreg"], metric: [0.9, 0.7],
                      "score": [0.9, 0.7]}).to_csv(res / f"cv_stage_b_{head}.tsv", sep="\t", index=False)
    for split in ("test", "ood"):
        _metrics({}, rows, labels).assign(split=split).to_csv(res / f"{split}_metrics_variants.tsv", sep="\t", index=False)
    comparison = pd.concat([_metrics({"model": "dummy", "role": "-"}, rows, labels)] +
                           [_metrics({"model": f, "role": role}, rows, labels) for f in families for role in ("teacher", "student")])
    comparison.to_csv(res / "tabpfn_comparison_own.tsv", sep="\t", index=False)
    baseline = _metrics({"model": "Cabrita (TLS_SKCM)"}, rows, heads=("any",)).drop(columns="head")
    baseline.to_csv(res / "baselines.tsv", sep="\t", index=False)
    return res


def test_condition_rows_cover_cv_deployed_families_and_baselines(tmp_path):
    res = _write_condition(tmp_path, "qc_sfl")

    table = model_matrix.condition_rows(res, "qc_sfl")

    assert list(table.columns) == model_matrix.COLUMNS
    assert set(table["model"]) == {"cv: lgbm|shap", "cv: pca_logreg|-", "deployed", "dummy", "logreg (teacher)",
                                   "logreg (student)", "lgbm (teacher)", "lgbm (student)", "Cabrita (TLS_SKCM)"}
    cv = table[table["model"] == "cv: lgbm|shap"]
    assert set(cv["block"]) == {"cv:train_spots"} and set(cv["head"]) == {"any", "mature", "3-class"}
    assert (table["condition"] == "qc_sfl").all()


def test_an_sfl_condition_repeats_its_maturity_rows_under_the_sfl_label_and_a_filtered_one_under_qc_pass(tmp_path):
    res = _write_condition(tmp_path, "qc_sfl", maturity="sfl", filter_spots=True)

    table = model_matrix.condition_rows(res, "qc_sfl")
    deployed = table[(table["model"] == "deployed") & (table["split"] == "ood")]

    # the run's own labels are SFL and its rows are QC-passed: both views exist without a second evaluation
    assert set(zip(deployed["rows"], deployed["labels"], deployed["head"])) >= {
        ("all", "sfl", "mature"), ("qc_pass", "condition", "any"), ("qc_pass", "sfl", "mature")}
    assert not ((deployed["labels"] == "sfl") & (deployed["head"] == "any")).any()


def test_a_legacy_unfiltered_condition_keeps_only_what_was_evaluated(tmp_path):
    res = _write_condition(tmp_path, "base", maturity="legacy", filter_spots=False, rows=("all", "qc_pass"),
                           labels=("condition", "sfl"))

    table = model_matrix.condition_rows(res, "base")
    deployed = table[(table["model"] == "deployed") & (table["split"] == "ood") & (table["head"] == "mature")]

    assert len(deployed) == 4 and not deployed.duplicated(["rows", "labels"]).any()


def test_missing_model_is_named_and_can_be_allowed(tmp_path):
    _write_condition(tmp_path, "qc", families=("logreg",))

    with pytest.raises(ValueError, match=r"qc: lgbm \(student\)"):
        model_matrix.build(tmp_path / "results", ["qc"], families=("logreg", "lgbm"))
    table = model_matrix.build(tmp_path / "results", ["qc"], families=("logreg", "lgbm"), allow_missing=True)
    assert "logreg (student)" in set(table["model"])


def test_markdown_table_has_one_row_per_model_and_one_column_per_condition(tmp_path):
    for code in ("qc", "qc_sfl"):
        _write_condition(tmp_path, code)
    table = model_matrix.build(tmp_path / "results", ["qc", "qc_sfl"], families=("logreg", "lgbm"))

    text = model_matrix.markdown(table, head="mature", split="ood", block="visium:spots", rows="qc_pass", labels="sfl")

    lines = text.splitlines()
    assert lines[0] == "| model | qc | qc_sfl |"
    assert "| deployed | 0.800 [0.700, 0.900] | 0.800 [0.700, 0.900] |" in lines
    assert not any(line.startswith("| cv:") for line in lines)  # CV rows belong to their own block


def test_markdown_marks_a_cell_without_a_number():
    table = pd.DataFrame([{"condition": "qc", "model": "deployed", "head": "any", "split": "ood", "block": "b",
                           "rows": "all", "labels": "condition", "n": 5, "n_pos": 1, "auroc": 0.5, "auroc_lo": np.nan,
                           "auroc_hi": np.nan}])

    text = model_matrix.markdown(table, head="any", split="ood", block="b", conditions=["base", "qc"])

    assert "| deployed | — | 0.500 |" in text


def test_frame_markdown_renders_a_plain_table():
    frame = pd.DataFrame({"condition": ["base", "qc"], "genes": [5000, None], "filter_spots": [False, True]})

    assert model_matrix.frame_markdown(frame).splitlines() == [
        "| condition | genes | filter_spots |", "|---|---|---|", "| base | 5000 | False |", "| qc | — | True |"]


def test_wide_gives_the_same_cells_as_the_markdown_table_as_a_frame():
    table = pd.DataFrame([{"condition": "qc", "model": "deployed", "head": "any", "split": "ood", "block": "b",
                           "rows": "all", "labels": "condition", "n": 5, "n_pos": 1, "auroc": 0.5, "auroc_lo": 0.4,
                           "auroc_hi": 0.6}])

    wide = model_matrix.wide(table, head="any", split="ood", block="b", conditions=["base", "qc"])

    assert wide.to_dict("records") == [{"model": "deployed", "base": "—", "qc": "0.500 [0.400, 0.600]"}]


def test_views_name_existing_heads_and_splits():
    assert {view[1] for view in model_matrix.VIEWS} <= {"any", "mature", "3-class"}
    assert {view[2] for view in model_matrix.VIEWS} <= {"cv", "test", "ood"}
    assert {view[6] for view in model_matrix.VIEWS} <= {"f1", "auprc", "auroc"}
    assert model_matrix.VIEWS[0][1] == "3-class" and model_matrix.VIEWS[0][6] == "f1"  # the F1 of mature TLS comes first


def test_matrix_carries_the_f1_of_every_head_and_the_cv_f1(tmp_path):
    res = tmp_path / "results" / "qc_sfl"
    res.mkdir(parents=True)
    (res / "config.yaml").write_text("labels: {maturity: sfl}\nqc: {filter_spots: true}\n")
    pd.DataFrame({"candidate": ["lgbm|shap"], "family": ["lgbm"], "auroc_spot": [0.9], "f1_spot": [0.41],
                  "precision_spot": [0.3], "recall_spot": [0.6], "f1_all_positive_spot": [0.2], "score": [0.41]}).to_csv(res / "cv_stage_b_mature.tsv", sep="\t", index=False)
    base = {"split": "ood", "block": "visium:spots", "rows": "all", "labels": "condition"}
    pd.DataFrame([
        {**base, "head": "mature", "n": 100, "n_pos": 10, "auroc": 0.8, "auroc_lo": 0.7, "auroc_hi": 0.9, "auprc": 0.3,
         "auprc_lo": 0.2, "auprc_hi": 0.4, "f1": 0.5, "f1_lo": 0.4, "f1_hi": 0.6, "precision": 0.45, "recall": 0.55,
         "f1_all_positive": 0.18},
        {**base, "head": "3-class", "n_none": 80, "n_immature": 12, "n_mature": 8, "macro_auroc": 0.75, "macro_auroc_lo": 0.7,
         "macro_auroc_hi": 0.8, "f1_mature": 0.25, "f1_mature_lo": 0.1, "f1_mature_hi": 0.4, "precision_mature": 0.2,
         "recall_mature": 0.33, "f1_mature_all_positive": 0.15, "macro_f1": 0.5, "weighted_f1": 0.9},
    ]).to_csv(res / "ood_metrics_variants.tsv", sep="\t", index=False)

    table = model_matrix.condition_rows(res, "qc_sfl")

    assert list(table.columns) == model_matrix.COLUMNS
    rows = table[(table["rows"] == "all") & (table["labels"] == "condition")].set_index(["model", "head"])
    mature, three, cv = rows.loc[("deployed", "mature")], rows.loc[("deployed", "3-class")], rows.loc[("cv: lgbm|shap", "mature")]
    assert (mature["f1"], mature["f1_lo"], mature["f1_hi"], mature["f1_all_positive"], mature["auprc"]) == (0.5, 0.4, 0.6, 0.18, 0.3)
    # the 3-class head reports the F1 of the mature class, next to its macro and weighted F1
    assert (three["f1"], three["f1_lo"], three["precision"], three["recall"], three["f1_all_positive"]) == (0.25, 0.1, 0.2, 0.33, 0.15)
    assert (three["macro_f1"], three["weighted_f1"], three["auroc"], three["n_pos"]) == (0.5, 0.9, 0.75, 8)
    assert (cv["f1"], cv["precision"], cv["recall"], cv["auroc"]) == (0.41, 0.3, 0.6, 0.9) and np.isnan(cv["f1_lo"])
    assert cv["f1_all_positive"] == 0.2  # the CV F1 tables get their reference row too


def test_wide_shows_the_chosen_metric_and_the_all_positive_level_for_f1():
    row = {"head": "mature", "split": "ood", "block": "b", "rows": "all", "labels": "condition", "n": 50, "n_pos": 5,
           "auroc": 0.7, "auroc_lo": 0.6, "auroc_hi": 0.8, "f1_all_positive": 0.18}
    table = pd.DataFrame([{**row, "condition": "qc", "model": "deployed", "f1": 0.5, "f1_lo": 0.4, "f1_hi": 0.6},
                          {**row, "condition": "qc", "model": "dummy", "f1": np.nan, "f1_lo": np.nan, "f1_hi": np.nan}])

    f1 = model_matrix.wide(table, head="mature", split="ood", block="b", conditions=["qc"], metric="f1")
    auroc = model_matrix.wide(table, head="mature", split="ood", block="b", conditions=["qc"])

    assert f1.to_dict("records") == [{"model": model_matrix.ALL_POSITIVE, "qc": "0.180"},
                                     {"model": "deployed", "qc": "0.500 [0.400, 0.600]"}, {"model": "dummy", "qc": "—"}]
    assert auroc.to_dict("records")[0] == {"model": "deployed", "qc": "0.700 [0.600, 0.800]"}
    # a matrix written before the F1 columns existed gives an empty F1 view, not an error
    old = model_matrix.wide(table.drop(columns=["f1", "f1_lo", "f1_hi", "f1_all_positive"]), head="mature", split="ood",
                            block="b", conditions=["qc"], metric="f1")
    assert set(old["qc"]) == {"—"}


def test_a_condition_folder_without_result_files_gives_no_rows(tmp_path):
    (tmp_path / "results" / "qc").mkdir(parents=True)

    rows = model_matrix.condition_rows(tmp_path / "results" / "qc", "qc")

    assert len(rows) == 0


def test_baseline_rows_keep_their_head_and_a_three_class_row_reads_the_mature_class(tmp_path):
    res = _write_condition(tmp_path, "qc_sfl")
    gc = "GC gene set (GC_maturity)"
    extra = pd.DataFrame([
        {"split": "ood", "model": gc, "head": "mature", "block": "visium:spots", "rows": "all", "labels": "condition",
         "n": 50, "n_pos": 20, "auroc": 0.64, "f1": 0.5},
        {"split": "ood", "model": gc, "head": "3-class", "block": "visium:spots", "rows": "all", "labels": "condition",
         "n": 500, "n_pos": 20, "f1_mature": 0.1, "f1_mature_all_positive": 0.08},
    ])
    old = pd.read_csv(res / "baselines.tsv", sep="\t").assign(head="any")
    pd.concat([old, extra]).to_csv(res / "baselines.tsv", sep="\t", index=False)

    table = model_matrix.condition_rows(res, "qc_sfl")

    rows = table[(table["model"] == gc) & (table["rows"] == "all") & (table["labels"] == "condition")]
    assert set(rows["head"]) == {"mature", "3-class"}
    three = rows[rows["head"] == "3-class"].iloc[0]
    assert three["f1"] == 0.1 and three["f1_all_positive"] == 0.08 and np.isnan(three["auroc"])
    assert set(table.loc[table["model"] == "Cabrita (TLS_SKCM)", "head"]) == {"any"}
