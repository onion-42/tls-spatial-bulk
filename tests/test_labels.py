import numpy as np
import pandas as pd

from tls_model import labels


def _primary_rows():
    return pd.DataFrame(
        {
            "method": ["pathologist_HE", "pathologist_HE", "pathologist_HE", "HookNet-TLS_a", "HookNet-TLS_b", "pathologist_IHC"],
            "TLS_status": ["positive", "positive", "negative", "positive", "negative", "negative"],
            "maturity_status": [
                "mature (LA2 / GC+)",
                "immature only (LA1, no GC)",
                "lymphoid aggregates only (LA0)",
                "mature (LA2 / GC+)",
                "unknown",
                "no TLS",
            ],
        }
    )


def test_bulk_labels_any_tls_and_la0_is_negative():
    out = labels.bulk_labels(_primary_rows())

    assert out["tls_any"].tolist() == [1, 1, 0, 1, 0, 0]


def test_bulk_labels_maturity_only_from_pathologists_with_tls():
    out = labels.bulk_labels(_primary_rows())

    assert out["tls_mature"].iloc[0] == 1
    assert out["tls_mature"].iloc[1] == 0
    assert np.isnan(out["tls_mature"].iloc[2])  # LA0 only: no TLS -> no maturity
    assert np.isnan(out["tls_mature"].iloc[3])  # HookNet GC is not a pathologist LA2
    assert out["label_source"].tolist() == ["pathologist"] * 3 + ["cnn", "cnn", "pathologist"]


def test_bulk_labels_unknown_status_is_missing_not_negative():
    rows = pd.DataFrame(
        {"method": ["pathologist_HE"] * 3, "TLS_status": ["positive", "not evaluable", None], "maturity_status": ["unknown"] * 3}
    )

    out = labels.bulk_labels(rows)

    assert out["tls_any"].iloc[0] == 1
    assert out["tls_any"].iloc[1:].isna().all()


def test_spot_labels_reject_unknown_strings():
    import pytest

    with pytest.raises(ValueError, match="Mtls"):
        labels.spot_labels(pd.Series(["TLS", "Mtls"]))


def test_spot_labels_tls_maturity_and_exclusions():
    raw = pd.Series(["TLS", "NO_TLS", "", None, "T_agg", "INFL", " TLS ", "ETLS", "MTLS", "GC", "LN", "TUM"])

    out = labels.spot_labels(raw)

    assert out["tls"].tolist() == [1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    mature = out["tls_mature"].tolist()
    assert mature[7:10] == [0, 1, 1]
    assert all(np.isnan(m) for m in mature[:7] + mature[10:])
    assert out["excluded"].tolist() == [False] * 10 + [True, False]


def test_spot_labels_new_cohorts_fridman_and_breast():
    raw = pd.Series(["TLS_SFL", "TLS_immature", "tls", "aggregate", "lymphocytes_present", "NO_TLS",
                     "TLS_PFL", "TLS_CD21NA_CD23neg", "TLS_CD21NA_CD23NA", "TLS_NA", "TLS_sain", "Folded area"])

    out = labels.spot_labels(raw)

    assert out["tls"].tolist() == [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0]
    assert out["tls_mature"].tolist()[:4] == [1, 0, 1, 0]
    # mature = secondary follicle-like only: PFL (CD23-) and CD23-negative TLS are immature
    assert out["tls_mature"].iloc[6] == 0 and out["tls_mature"].iloc[7] == 0
    assert out["tls_mature"].iloc[8:].isna().all()
    assert out["excluded"].tolist() == [False] * 11 + [True]


def test_spot_labels_aggregate_can_be_excluded_instead():
    raw = pd.Series(["aggregate", "tls", "lymphocytes_present"])

    out = labels.spot_labels(raw, aggregate_is_tls=False)

    assert out["tls"].tolist() == [0, 1, 0]
    assert out["excluded"].tolist() == [True, False, False]
    assert np.isnan(out["tls_mature"].iloc[0])


def test_spot_labels_legacy_maturity_keeps_pfl_mature_and_cd23neg_unknown():
    raw = pd.Series(["TLS_SFL", "TLS_PFL", "TLS_CD21NA_CD23neg", "TLS_immature", "MTLS", "ETLS"])

    out = labels.spot_labels(raw, maturity="legacy")

    assert out["tls_mature"].tolist()[:2] == [1, 1]
    assert np.isnan(out["tls_mature"].iloc[2])
    assert out["tls_mature"].tolist()[3:] == [0, 1, 0]


def _old(raw):
    return labels.spot_labels(pd.Series(raw, index=[f"b{i}" for i in range(len(raw))]))


def test_overlay_gives_maturity_to_old_tls_spots_only():
    old = _old(["TLS", "TLS", "TLS", "TLS", "TLS", "NO_TLS"])
    new = pd.Series(["TLS_SFL", "TLS_immature", "TLS_CD21NA_CD23neg", "NO_TLS", "TLS_NA", "TLS_SFL"], index=old.index)

    out = labels.overlay_maturity(old, new)

    assert out["tls"].tolist() == [1, 1, 1, 1, 1, 0]  # head `any` is untouched
    assert out["tls_mature"].tolist()[:3] == [1, 0, 0]
    assert out["tls_mature"].iloc[3:].isna().all()  # NO_TLS / TLS_NA carry no maturity; old NO_TLS stays negative
    assert out["excluded"].tolist() == old["excluded"].tolist()


def test_overlay_pfl_is_immature_and_missing_barcodes_stay_unknown():
    old = _old(["TLS", "TLS", "TLS"])
    new = pd.Series(["TLS_PFL", "Folded area"], index=["b0", "b2"])  # b1 is not in the re-annotation

    out = labels.overlay_maturity(old, new)

    assert out["tls_mature"].iloc[0] == 0
    assert out["tls_mature"].iloc[1:].isna().all()


def test_overlay_never_overwrites_a_known_maturity_and_returns_a_new_table():
    old = _old(["MTLS", "ETLS", "TLS"])
    new = pd.Series(["TLS_immature", "TLS_SFL", "TLS_SFL"], index=old.index)
    before = old.copy()

    out = labels.overlay_maturity(old, new)

    assert out["tls_mature"].tolist() == [1, 0, 1]
    pd.testing.assert_frame_equal(old, before)  # input is not mutated


def test_overlay_without_a_reannotation_changes_nothing():
    old = _old(["TLS", "NO_TLS"])

    out = labels.overlay_maturity(old, pd.Series(dtype=str))

    pd.testing.assert_frame_equal(out, old)


def test_overlay_rejects_unknown_reannotation_labels():
    import pytest

    old = _old(["TLS"])

    with pytest.raises(ValueError, match="TLS_new_kind"):
        labels.overlay_maturity(old, pd.Series(["TLS_new_kind"], index=old.index))


def test_label_source_separates_atlas_rows_from_gold_and_cnn():
    method = pd.Series(["pathologist_HE", "HookNet-TLS_manual", "HookNet-TLS_b", "atlas_S7"])

    assert list(labels.label_source(method)) == ["pathologist", "pathologist", "cnn", "atlas"]


def _penalty_rows():
    return pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "H1", "H2", "H3", "H4", "H5", "A1", "A2", "A3", "B1"],
            "method": ["pathologist_HE"] * 2 + ["HookNet-TLS_manual"] * 5 + ["atlas_S7"] * 3 + ["HookNet-TLS_b"],
            "TLS_status": ["positive", "negative", "positive", "positive", "positive", "negative", "positive",
                           "positive", "positive", "negative", "positive"],
            "maturity_status": [labels.MATURE, "no TLS", labels.MATURE, labels.IMMATURE, labels.MATURE, "unknown",
                                labels.IMMATURE, "unknown", "unknown", "unknown", "unknown"],
        }
    )


def _atlas():
    # e_tls, p_tls, s_tls per patient; P1 is in the atlas too (ignored: the pathologist decides), B1 is not
    return pd.DataFrame(
        {"e_tls": [0, 3, 2, 1, 0, 4, 2, 5, 0], "p_tls": [0, 1, 0, 0, 0, 0, 1, 0, 0], "s_tls": [0, 2, 0, 0, 0, 1, 3, 0, 0]},
        index=["P1", "H1", "H2", "H3", "H4", "H5", "A1", "A2", "A3"],
    )


def test_penalty_labels_pathologist_rows_keep_their_own_label():
    out = labels.penalty_labels(pd.concat([_penalty_rows(), labels.bulk_labels(_penalty_rows())], axis=1), _atlas())

    assert out["penalty_source"].iloc[:2].tolist() == ["pathologist", "pathologist"]
    assert out["penalty_any"].iloc[:2].tolist() == [1, 0]
    assert out["penalty_mature"].iloc[0] == 1 and np.isnan(out["penalty_mature"].iloc[1])


def test_penalty_labels_other_sources_need_agreement_with_the_atlas():
    table = pd.concat([_penalty_rows(), labels.bulk_labels(_penalty_rows())], axis=1)

    out = labels.penalty_labels(table, _atlas()).set_index(table["patient_id"])

    # H1: both TLS+, GC and S-TLS -> mature. H2: both TLS+, no GC and no S-TLS -> immature.
    assert out.loc["H1", ["penalty_any", "penalty_mature"]].tolist() == [1, 1]
    assert out.loc["H2", ["penalty_any", "penalty_mature"]].tolist() == [1, 0]
    # H3: any-TLS agrees, maturity does not (GC but no S-TLS) -> any only
    assert out.loc["H3", "penalty_any"] == 1 and np.isnan(out.loc["H3", "penalty_mature"])
    # H4: both negative -> concordant negative, no maturity
    assert out.loc["H4", "penalty_any"] == 0 and np.isnan(out.loc["H4", "penalty_mature"])
    # H5: any-TLS agrees; immature vs S-TLS disagrees -> any only
    assert out.loc["H5", "penalty_any"] == 1 and np.isnan(out.loc["H5", "penalty_mature"])
    assert set(out.loc[["H1", "H2", "H3", "H4", "H5"], "penalty_source"]) == {"concordant"}
    # B1: HookNet CNN label, patient not in the atlas -> no second source, no penalty
    assert np.isnan(out.loc["B1", "penalty_any"]) and out.loc["B1", "penalty_source"] == ""


def test_penalty_labels_disagreement_on_any_tls_gives_no_label():
    rows = pd.DataFrame({"patient_id": ["X"], "method": ["HookNet-TLS_manual"], "TLS_status": ["negative"],
                         "maturity_status": ["unknown"]})
    atlas = pd.DataFrame({"e_tls": [2], "p_tls": [0], "s_tls": [0]}, index=["X"])

    out = labels.penalty_labels(pd.concat([rows, labels.bulk_labels(rows)], axis=1), atlas)

    assert np.isnan(out["penalty_any"].iloc[0]) and out["penalty_source"].iloc[0] == ""


def test_penalty_labels_atlas_only_rows_take_the_atlas_label():
    table = pd.concat([_penalty_rows(), labels.bulk_labels(_penalty_rows())], axis=1)

    out = labels.penalty_labels(table, _atlas()).set_index(table["patient_id"])

    assert out.loc[["A1", "A2", "A3"], "penalty_source"].tolist() == ["atlas"] * 3
    assert out.loc[["A1", "A2", "A3"], "penalty_any"].tolist() == [1, 1, 0]
    assert out.loc["A1", "penalty_mature"] == 1 and out.loc["A2", "penalty_mature"] == 0
    assert np.isnan(out.loc["A3", "penalty_mature"])


def test_penalty_labels_without_an_atlas_keep_only_pathologist_rows():
    table = pd.concat([_penalty_rows(), labels.bulk_labels(_penalty_rows())], axis=1)

    out = labels.penalty_labels(table, None)

    assert out["penalty_source"].tolist() == ["pathologist"] * 2 + [""] * 9


def test_penalty_labels_atlas_row_with_a_hooknet_label_needs_agreement():
    rows = pd.DataFrame({"patient_id": ["K1", "K2", "K3"], "method": ["atlas_S7"] * 3, "TLS_status": ["positive"] * 3,
                         "maturity_status": ["unknown"] * 3})
    atlas = pd.DataFrame({"e_tls": [1, 1, 1], "p_tls": [0, 0, 0], "s_tls": [2, 0, 0]}, index=["K1", "K2", "K3"])
    hooknet = pd.DataFrame({"TLS_status": ["positive", "negative"], "maturity_status": [labels.MATURE, "unknown"]},
                           index=["K1", "K2"])

    out = labels.penalty_labels(pd.concat([rows, labels.bulk_labels(rows)], axis=1), atlas, hooknet)

    assert out["penalty_source"].tolist() == ["concordant", "", "atlas"]  # K2: sources disagree; K3: atlas alone
    assert out["penalty_any"].tolist()[0] == 1 and np.isnan(out["penalty_any"].iloc[1])
    assert out["penalty_mature"].iloc[0] == 1 and out["penalty_mature"].iloc[2] == 0
