import numpy as np
import scipy.sparse as sp

from tls_model import qc


def _counts(genes_per_spot):
    """One row per spot with the given number of detected genes (count 2 each)."""
    width = max(genes_per_spot)
    rows = [[2.0] * n + [0.0] * (width - n) for n in genes_per_spot]
    return sp.csr_matrix(np.array(rows, dtype=np.float32))


def test_spot_with_199_genes_fails_and_200_passes():
    table = qc.spot_qc(_counts([199, 200, 350]), min_genes=200)

    assert table["n_genes"].tolist() == [199, 200, 350]
    assert table["n_umi"].tolist() == [398.0, 400.0, 700.0]
    assert table["qc_pass"].tolist() == [False, True, True]


def test_threshold_zero_keeps_every_spot():
    table = qc.spot_qc(_counts([0, 1, 5]), min_genes=0)

    assert table["qc_pass"].all()


def test_section_with_median_999_umi_is_low_depth_and_1000_is_not():
    assert qc.is_low_depth(np.array([998.0, 999.0, 1000.0]), threshold=1000)
    assert not qc.is_low_depth(np.array([999.0, 1000.0, 1001.0]), threshold=1000)


def test_settings_come_from_the_config_section():
    cfg = {"qc": {"min_genes": 200, "low_depth_median_umi": 1000, "filter_spots": True}}

    assert qc.settings(cfg) == qc.Settings(min_genes=200, low_depth_median_umi=1000, filter_spots=True)


def test_without_a_qc_section_nothing_is_filtered_or_flagged():
    settings = qc.settings({})

    assert settings == qc.Settings(min_genes=0, low_depth_median_umi=0, filter_spots=False)
    assert qc.spot_qc(_counts([0, 3]), settings.min_genes)["qc_pass"].all()
    assert not qc.is_low_depth(np.array([1.0, 2.0]), settings.low_depth_median_umi)


def test_keep_mask_drops_excluded_always_and_failed_spots_only_when_filtering():
    excluded = np.array([False, True, False])
    qc_pass = np.array([True, True, False])

    assert qc.keep_mask(excluded, qc_pass, filter_spots=True).tolist() == [True, False, False]
    assert qc.keep_mask(excluded, qc_pass, filter_spots=False).tolist() == [True, False, True]


def test_mt_share_is_the_share_of_counts_in_mt_genes_and_nan_without_them():
    counts = sp.csr_matrix(np.array([[1.0, 3.0, 0.0], [0.0, 0.0, 0.0]]))

    assert np.allclose(qc.mt_share(counts, ["MT-CO1", "ACTB", "mt-nd1"]), [0.25, 0.0])
    assert np.isnan(qc.mt_share(counts, ["A", "B", "C"])).all()  # probe panels carry no mitochondrial gene


def test_section_summary_counts_what_qc_removes_per_label():
    import pandas as pd

    obs = pd.DataFrame(
        {
            "n_umi": [900.0, 950.0, 5000.0, 6000.0], "qc_pass": [False, False, True, True],
            "tls": [1.0, 0.0, 1.0, 0.0], "tls_mature": [1.0, np.nan, 0.0, np.nan],
        }
    )

    summary = qc.section_summary(obs, low_depth_median_umi=3000)

    assert summary == {"spots_dropped": 2, "share_dropped": 0.5, "tls_spots_dropped": 1, "mature_spots_dropped": 1,
                       "immature_spots_dropped": 0, "low_depth": True}
    assert not qc.section_summary(obs, low_depth_median_umi=1000)["low_depth"]
