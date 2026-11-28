import gzip

import pandas as pd

from tls_model import io_bulk

# A cohort name the repo has never seen (e.g. an archive-side name): must land in private.
UNKNOWN_COHORT = "Archive_lung"


def _label_table():
    return pd.DataFrame(
        {
            "cohort": ["TCGA-LUAD", UNKNOWN_COHORT, "MGH_LUAD_DagogoJack", "TCGA-KIRC/KIRP/KICH"],
            "sample_id": ["T1-01", "INT000001", "MGH1", "K1-01"],
            "patient_id": ["T1", "INTP1", "MGHP1", "K1"],
            "expression_id": ["T1-01", "INT000001", "MGH1", "K1-01"],
            "has_expression": [True, True, True, False],
            "method": ["pathologist_HE", "HookNet-TLS_b", "pathologist_HE", "pathologist_HE"],
            "source": ["internal/projects/x.tsv"] * 4,
            "notes": ["EXCLUDED by pathologist: yes; pathologist: DS", "pathologist: AG", None, None],
            "expression_file": ["expressions/a.tsv.gz"] * 4,
            "TLS_status": ["positive", "negative", "positive", "negative"],
            "maturity_status": ["unknown"] * 4,
        }
    )


def test_sanitize_labels_splits_private_and_drops_internal_columns():
    public, private = io_bulk.sanitize_labels(_label_table())

    assert set(public["cohort"]) == {"TCGA-LUAD", "TCGA-KIRC/KIRP/KICH"}
    assert set(private["cohort"]) == {UNKNOWN_COHORT, "MGH_LUAD_DagogoJack"}
    for table in (public, private):
        assert not {"source", "notes", "expression_file"} & set(table.columns)
    assert public.set_index("sample_id")["excluded"].to_dict() == {"T1-01": True, "K1-01": False}


def test_only_listed_public_cohorts_are_public():
    assert io_bulk.is_public_cohort("TCGA-KIRC/KIRP/KICH") and io_bulk.is_public_cohort("TCGA-KIRC_KIRP_KICH")
    assert not io_bulk.is_public_cohort(UNKNOWN_COHORT)
    assert not io_bulk.is_public_cohort("MGH_LUAD_DagogoJack")


def test_split_signatures_keeps_only_paper_and_chess_public(tmp_path):
    path = tmp_path / "sig.tsv"
    path.write_text(
        "name\tpriority\tinternal, CHESS or paper?\tpaper\thow\twhat\tprog\tspec\tGMT\t\t\n"
        "TLS_NL\t1\tinternal\t-\t-\t-\t-\t-\tCD86\tSELL\t\n"
        "TLS_Chem\t1\tpaper\thttps://doi.org/x\t-\t-\t-\t-\tCCL19\tCCL21\tCXCL13\n"
        "Treg\t0\tCHESS\t-\t-\t-\t-\t-\tFOXP3\t\t\n"
        "Breg\t\t\t-\t-\t-\t-\t-\tIL10\t\t\n",
        encoding="utf-8",
    )

    public, private = io_bulk.split_signatures(path)

    assert public["name"].tolist() == ["TLS_Chem", "Treg"]
    assert public.set_index("name").loc["TLS_Chem", "genes"] == "CCL19 CCL21 CXCL13"
    assert private["name"].tolist() == ["TLS_NL", "Breg"]


def test_cohort_stem_is_filename_safe():
    assert io_bulk.cohort_stem("TCGA-KIRC/KIRP/KICH") == "TCGA-KIRC_KIRP_KICH"


def _write_matrix(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, index=["G1", "G2"]).T
    with gzip.open(path, "wt") as handle:
        frame.to_csv(handle, sep="\t")


def test_load_bulk_joins_labels_drops_excluded_and_unexpressed(tmp_path):
    public_dir, private_dir = tmp_path / "bulk", tmp_path / "private"
    public, private = io_bulk.sanitize_labels(_label_table())
    (public_dir).mkdir()
    (private_dir).mkdir()
    public.to_csv(public_dir / io_bulk.LABELS_PRIMARY, sep="\t", index=False)
    private.to_csv(private_dir / io_bulk.LABELS_PRIMARY, sep="\t", index=False)
    _write_matrix(public_dir / "expressions" / "TCGA-LUAD__log2TPM.tsv.gz", {"T1-01": [1.0, 2.0]})
    _write_matrix(private_dir / "expressions" / f"{UNKNOWN_COHORT}__log2TPM.tsv.gz", {"INT000001": [3.0, 4.0]})
    _write_matrix(private_dir / "expressions" / "MGH_LUAD_DagogoJack__log2TPM.tsv.gz", {"MGH1": [5.0, 6.0]})

    adata = io_bulk.load_bulk(public_dir, private_dir)

    # T1-01 is EXCLUDED, K1-01 has no expression
    assert sorted(adata.obs_names) == ["INT000001", "MGH1"]
    assert list(adata.var_names) == ["G1", "G2"]
    assert adata["MGH1"].X.tolist() == [[5.0, 6.0]]
    assert adata.obs.loc["MGH1", "tls_any"] == 1
    assert adata.obs.loc["MGH1", "patient"] == "MGH_LUAD_DagogoJack:MGHP1"


def _archive_rows(rows):
    base = {"has_expression": True, "excluded": False, "maturity_status": "unknown"}
    return pd.DataFrame([{**base, **r, "expression_id": r["sample_id"]} for r in rows])


def _bulk_with_atlas(tmp_path):
    public_dir = tmp_path / "bulk"
    public_dir.mkdir()
    primary = _archive_rows([
        {"cohort": "TCGA-KIRC/KIRP/KICH", "sample_id": "K1", "patient_id": "K1", "method": "pathologist_HE",
         "TLS_status": "negative"},
        {"cohort": "TCGA-LUSC", "sample_id": "L1", "patient_id": "L1", "method": "HookNet-TLS_manual",
         "TLS_status": "positive", "maturity_status": "immature only (LA1, no GC)"},
    ])
    long = pd.concat([primary, _archive_rows([
        {"cohort": "TCGA-KIRC/KIRP/KICH", "sample_id": "K1", "patient_id": "K1", "method": "HookNet-TLS_manual",
         "TLS_status": "positive"},
        {"cohort": "TCGA-KIRC/KIRP/KICH", "sample_id": "K2", "patient_id": "K2", "method": "HookNet-TLS_manual",
         "TLS_status": "positive", "maturity_status": "mature (LA2 / GC+)", "has_expression": False},
    ])])
    atlas = _archive_rows([
        {"cohort": "TCGA-STAD", "sample_id": "S1", "patient_id": "S1", "method": "atlas_S7", "TLS_status": "positive"},
        {"cohort": "TCGA-STAD", "sample_id": "S2", "patient_id": "S2", "method": "atlas_S7", "TLS_status": "negative",
         "has_expression": False},
        {"cohort": "TCGA-KIRC", "sample_id": "K1", "patient_id": "K1", "method": "atlas_S7", "TLS_status": "positive"},
        {"cohort": "TCGA-KIRC", "sample_id": "K2", "patient_id": "K2", "method": "atlas_S7", "TLS_status": "positive"},
        {"cohort": "TCGA-LUSC", "sample_id": "L1", "patient_id": "L1", "method": "atlas_S7", "TLS_status": "positive"},
        {"cohort": "TCGA-LUSC", "sample_id": "L2", "patient_id": "L2", "method": "atlas_S7", "TLS_status": "positive"},
    ]).assign(e_tls=[1, 0, 1, 2, 4, 1], p_tls=[0] * 6, s_tls=[1, 0, 0, 3, 0, 0])
    primary.to_csv(public_dir / io_bulk.LABELS_PRIMARY, sep="\t", index=False)
    long.to_csv(public_dir / io_bulk.LABELS_LONG, sep="\t", index=False)
    atlas.to_csv(public_dir / io_bulk.LABELS_ATLAS, sep="\t", index=False)
    return public_dir


def test_load_labels_adds_atlas_cohort_rows_and_penalty_labels(tmp_path):
    table = io_bulk.load_labels(_bulk_with_atlas(tmp_path)).set_index("sample_id")

    # S2 has no expression; K1 keeps its pathologist row only; L2 is not a row of an atlas-row cohort
    assert sorted(table.index) == ["K1", "K2", "L1", "S1"]
    assert table.loc["K1", "cohort"] == "TCGA-KIRC/KIRP/KICH" and table.loc["K1", "penalty_source"] == "pathologist"
    # K2: Xena cohort row; HookNet manual (mature) and the atlas (S-TLS) agree
    assert table.loc["K2", ["cohort", "label_source", "penalty_source"]].tolist() == ["TCGA-KIRC", "atlas", "concordant"]
    assert table.loc["K2", ["penalty_any", "penalty_mature"]].tolist() == [1, 1]
    assert table.loc["S1", ["label_source", "penalty_source", "patient"]].tolist() == ["atlas", "atlas", "TCGA-STAD:S1"]
    # L1: HookNet manual row of a project cohort, concordant with the atlas (TLS, no GC, no S-TLS)
    assert table.loc["L1", ["penalty_source", "penalty_any", "penalty_mature"]].tolist() == ["concordant", 1, 0]


def test_load_labels_without_an_atlas_table_is_unchanged(tmp_path):
    public_dir = _bulk_with_atlas(tmp_path)
    (public_dir / io_bulk.LABELS_ATLAS).unlink()

    table = io_bulk.load_labels(public_dir)

    assert table["sample_id"].tolist() == ["K1", "L1"] and table["penalty_source"].tolist() == ["pathologist", ""]


def test_atlas_table_rows_are_built_in_the_archive_layout():
    s7 = pd.DataFrame({"patient_id": ["TCGA-AA-0001", "TCGA-BB-0002", "TCGA-CC-0003"], "cancer_type": ["STAD", "KIRC", "ZZZ"],
                       "e_tls": [2, 0, 1], "p_tls": [0, 0, 0], "s_tls": [1, 0, 0]})
    samples = {"TCGA-STAD": {"TCGA-AA-0001-01"}, "TCGA-KIRC": {"TCGA-BB-0002"}}

    rows = io_bulk.atlas_label_rows(s7, samples).set_index("patient_id")

    assert rows.loc["TCGA-AA-0001", ["cohort", "expression_id", "TLS_status", "maturity_status"]].tolist() == [
        "TCGA-STAD", "TCGA-AA-0001-01", "positive", "mature (LA2 / GC+)"]
    assert rows.loc["TCGA-BB-0002", ["cohort", "expression_id", "TLS_status"]].tolist() == [
        "TCGA-KIRC", "TCGA-BB-0002", "negative"]
    assert rows.loc["TCGA-BB-0002", "has_expression"] and not rows.loc["TCGA-CC-0003", "has_expression"]
    assert (rows["method"] == "atlas_S7").all() and rows.loc["TCGA-CC-0003", "cohort"] == "TCGA-ZZZ"
