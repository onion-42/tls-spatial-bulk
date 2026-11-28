import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from tls_model import prepare

GENES = [f"G{i}" for i in range(6)]
CFG = {
    "units": {"ks": [1, 7], "cap_per_scale": 300, "max_positive_per_scale": 150},
    "qc": {"min_genes": 3, "low_depth_median_umi": 1000, "filter_spots": True},
    "labels": {"aggregate_is_tls": True, "maturity": "sfl"},
}


def _section(name, counts, split_dir, **obs_extra):
    """A 1-row strip of spots; `counts` = spots x 6 genes."""
    counts = np.asarray(counts, dtype=np.float32)
    n = len(counts)
    n_genes = (counts > 0).sum(axis=1)
    obs = pd.DataFrame(
        {
            "array_row": 0, "array_col": np.arange(n) * 2, "tls": 0, "tls_mature": np.nan, "tls_mature_sfl": np.nan,
            "tls_mature_legacy": np.nan, "excluded": False, "section": name, "patient": f"P_{name}",
            "protocol": "ffpe", "platform": "visium_ffpe", "source": "X", "bulk_id": "",
            "n_umi": counts.sum(axis=1), "n_genes": n_genes, "qc_pass": n_genes >= 3,
        },
        index=[f"{name}:b{i}" for i in range(n)],
    ).assign(**obs_extra)
    adata = ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=GENES))
    path = split_dir / f"{name}.h5ad"
    adata.write_h5ad(path)
    return path


def test_section_table_flags_low_depth_sections(tmp_path):
    _section("deep", [[1000, 0, 0, 0, 0, 0]] * 3, tmp_path)
    _section("shallow", [[999, 0, 0, 0, 0, 0]] * 3, tmp_path)

    table = prepare.section_table(tmp_path, low_depth_median_umi=1000).set_index("section")

    assert not table.loc["deep", "low_depth"] and table.loc["shallow", "low_depth"]
    assert not prepare.section_table(tmp_path)["low_depth"].any()  # no threshold -> no flag


def test_spot_detection_counts_only_qc_passed_spots_when_filtering(tmp_path):
    path = _section("s", [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 9]], tmp_path)
    sections = pd.DataFrame({"path": [path]})

    kept = prepare._spot_detection(sections, GENES, filter_qc=True)
    everything = prepare._spot_detection(sections, GENES, filter_qc=False)

    assert np.allclose(kept, [1, 1, 1, 0.5, 0, 0])  # the third spot (1 gene) failed QC
    assert np.allclose(everything, [2 / 3, 2 / 3, 2 / 3, 1 / 3, 0, 1 / 3])


def test_visium_units_drop_failed_spots_and_carry_qc_and_maturity_columns(tmp_path):
    counts = [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 9]]
    path = _section("s", counts, tmp_path, tls=[1, 0, 0], tls_mature=[1.0, np.nan, np.nan],
                    tls_mature_sfl=[1.0, np.nan, np.nan], tls_mature_legacy=[0.0, np.nan, np.nan])
    section = ad.read_h5ad(path)

    units = prepare._visium_units(section, "test", GENES, CFG, np.random.default_rng(0), low_depth=True)

    obs = units.obs
    assert (obs["unit"] == "spot").sum() == 2  # the QC-failed spot is gone
    assert obs["qc_pass"].all() and obs["low_depth"].all()
    spot = obs.loc["s:spot:s:b0"]
    assert spot["tls_mature"] == 1 and spot["tls_mature_sfl"] == 1 and spot["tls_mature_legacy"] == 0

    legacy_cfg = {**CFG, "qc": {**CFG["qc"], "filter_spots": False}, "labels": {"maturity": "legacy"}}
    legacy = prepare._visium_units(section, "test", GENES, legacy_cfg, np.random.default_rng(0), low_depth=False).obs
    assert (legacy["unit"] == "spot").sum() == 3 and not legacy.loc["s:spot:s:b2", "qc_pass"]
    assert legacy.loc["s:spot:s:b0", "tls_mature"] == 0


def test_filtering_refuses_sections_built_without_qc_columns(tmp_path):
    import pytest

    section = ad.read_h5ad(_section("s", [[1, 1, 1, 0, 0, 0]] * 2, tmp_path))
    section.obs = section.obs.drop(columns="qc_pass")

    with pytest.raises(ValueError, match="rebuild"):
        prepare._visium_units(section, "test", GENES, CFG, np.random.default_rng(0), low_depth=False)


def test_hvg_genes_read_train_sections_only(tmp_path):
    rng = np.random.default_rng(0)
    paths, splits = [], []
    for i in range(4):
        counts = rng.poisson(5, size=(60, 6)).astype(float)
        counts[::2, 0] += 80  # G0 is bimodal in every train section
        paths.append(_section(f"train{i}", counts, tmp_path))
        splits.append("train")
    held = rng.poisson(5, size=(60, 6)).astype(float)
    held[::2, 3] += 500  # G3 is variable only in the test section
    paths.append(_section("held", held, tmp_path))
    sections = pd.DataFrame({"path": paths, "split": splits + ["test"]})

    picked = prepare.hvg_genes(sections, GENES, n_top=1, n_per_section=1)

    assert picked == ["G0"]
    assert prepare.hvg_genes(sections, GENES, n_top=0, n_per_section=1) == []
