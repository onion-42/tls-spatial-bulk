import logging

import numpy as np
import pytest

from tls_model.omicsqc import doublets


def test_expected_doublet_rate_is_clipped():
    assert doublets.expected_doublet_rate(10) == 0.01
    assert doublets.expected_doublet_rate(5000) == pytest.approx(0.04)
    assert doublets.expected_doublet_rate(10**6) == 0.30
    with pytest.raises(ValueError):
        doublets.expected_doublet_rate(-1)


def test_run_scrublet_scores_true_doublets_higher(sc_cells):
    cells = sc_cells[sc_cells.obs["truth"] != "high_mito"].copy()
    obs_before = cells.obs.columns.tolist()
    out = doublets.run_scrublet(cells)
    score, truth = out.obs["doublet_score"], out.obs["truth"]
    assert cells.obs.columns.tolist() == obs_before
    assert score[truth == "doublet"].median() > score[truth == "cell"].median()
    assert out.obs["predicted_doublet"].dtype == bool


def test_run_scrublet_small_group_warns(sc_cells, caplog):
    cells = sc_cells.copy()
    cells.obs["batch"] = ["tiny" if i < 10 else "big" for i in range(cells.n_obs)]
    with caplog.at_level(logging.WARNING, logger="omicsqc.doublets"):
        out = doublets.run_scrublet(cells, groupby="batch", expected_rate=0.05)
    tiny = out.obs["batch"] == "tiny"
    assert "tiny" in caplog.text
    assert np.isnan(out.obs.loc[tiny, "doublet_score"]).all()
    assert not out.obs.loc[tiny, "predicted_doublet"].any()


def test_run_scrublet_no_groupby_and_bad_key(sc_cells):
    out = doublets.run_scrublet(sc_cells, groupby=None)
    assert out.obs["doublet_score"].notna().all()
    with pytest.raises(KeyError):
        doublets.run_scrublet(sc_cells, groupby="nope")
