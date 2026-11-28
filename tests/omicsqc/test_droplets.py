import pandas as pd
import pytest

from tls_model.omicsqc import droplets


def test_barcode_rank_sorted_with_rank_one_largest(sc_raw):
    ranks = droplets.barcode_rank(sc_raw)
    assert list(ranks.columns) == ["barcode", "total_counts", "rank"]
    assert ranks["rank"].iloc[0] == 1
    assert ranks["total_counts"].is_monotonic_decreasing


def test_call_empty_droplets_separates_cells_and_empties(sc_raw):
    obs_before = sc_raw.obs.columns.tolist()
    out = droplets.call_empty_droplets(sc_raw)
    truth = out.obs["truth"]
    assert sc_raw.obs.columns.tolist() == obs_before
    assert (~out.obs.loc[truth == "empty", "is_cell"]).mean() >= 0.95
    assert out.obs.loc[truth != "empty", "is_cell"].mean() >= 0.95
    assert out.obs["barcode_rank"].min() == 1
    assert set(out.uns["knee"]) == {"knee_rank", "knee_counts", "n_cells_called"}


def test_call_empty_droplets_accepts_precomputed_knee(sc_raw):
    knee = droplets.KneeResult(knee_rank=10, knee_counts=1e9, n_cells_called=0)
    out = droplets.call_empty_droplets(sc_raw, knee=knee)
    assert not out.obs["is_cell"].any()


def test_find_knee_errors():
    with pytest.raises(KeyError):
        droplets.find_knee(pd.DataFrame({"x": [1]}))
    tiny = pd.DataFrame({"total_counts": [5.0, 4.0], "rank": [1, 2]})
    with pytest.raises(ValueError, match="barcodes"):
        droplets.find_knee(tiny)
    line = pd.DataFrame({"total_counts": [100.0, 100.0, 100.0, 100.0], "rank": [1, 2, 3, 4]})
    with pytest.raises(ValueError):
        droplets.find_knee(line)


def test_looks_prefiltered(sc_raw, sc_cells):
    assert droplets.looks_prefiltered(sc_cells)
    assert not droplets.looks_prefiltered(sc_raw)
