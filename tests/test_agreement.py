import numpy as np
import pandas as pd

from tls_model import agreement


def test_pairwise_agreement_counts_shared_patients_and_kappa():
    wide = pd.DataFrame(
        {"a": [1, 1, 0, 0, 1, np.nan], "b": [1, 1, 0, 0, 0, 1], "c": [np.nan] * 6},
        index=[f"p{i}" for i in range(6)],
    )

    table = agreement.pairwise_agreement(wide, min_n=2)

    assert table[["source_a", "source_b"]].values.tolist() == [["a", "b"]]  # `c` shares no patient with anyone
    row = table.iloc[0]
    assert row["n"] == 5 and np.isclose(row["agree"], 0.8) and row["pos_a"] == 3 and row["pos_b"] == 2
    assert np.isclose(row["kappa"], (0.8 - 0.48) / (1 - 0.48))


def test_kappa_is_nan_when_a_source_is_constant():
    wide = pd.DataFrame({"a": [1, 1, 1], "b": [1, 0, 1]})

    row = agreement.pairwise_agreement(wide, min_n=2).iloc[0]

    assert np.isnan(row["kappa"]) and np.isclose(row["agree"], 2 / 3)


def test_source_table_puts_every_label_source_of_a_patient_side_by_side():
    long = pd.DataFrame(
        {
            "cohort": ["C"] * 4, "patient_id": ["p1", "p1", "p2", "p3"],
            "method": ["pathologist_HE", "HookNet-TLS_manual", "HookNet-TLS_manual", "pathologist_HE"],
            "TLS_status": ["positive", "positive", "negative", "not evaluable"],
            "maturity_status": ["mature (LA2 / GC+)", "immature only (LA1, no GC)", "unknown", "unknown"],
            "excluded": [False] * 4,
        }
    )
    atlas = pd.DataFrame({"e_tls": [1, 0], "p_tls": [0, 0], "s_tls": [1, 0]}, index=["p1", "p2"])

    any_tls, mature = agreement.source_tables(long, atlas)

    assert any_tls.loc[("C", "p1")].to_dict() == {"HookNet-TLS_manual": 1.0, "pathologist_HE": 1.0, "atlas_S7": 1.0}
    assert any_tls.loc[("C", "p2"), "atlas_S7"] == 0 and np.isnan(any_tls.loc[("C", "p2"), "pathologist_HE"])
    assert np.isnan(any_tls.loc[("C", "p3"), "pathologist_HE"])  # not evaluable is no label
    # maturity: among TLS+ only; the atlas calls a patient mature when it has a secondary follicle-like TLS
    assert mature.loc[("C", "p1")].to_dict() == {"HookNet-TLS_manual": 0.0, "pathologist_HE": 1.0, "atlas_S7": 1.0}
    assert ("C", "p2") not in mature.index or mature.loc[("C", "p2")].isna().all()
