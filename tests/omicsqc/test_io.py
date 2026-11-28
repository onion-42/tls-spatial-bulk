import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as sio
from scipy import sparse

from tls_model.omicsqc import io, synthetic


def test_read_table_infers_separator(tmp_path):
    df = pd.DataFrame({"a": [1, 2]}, index=["g1", "g2"])
    df.to_csv(tmp_path / "x.csv")
    df.to_csv(tmp_path / "x.tsv.gz", sep="\t")
    pd.testing.assert_frame_equal(io.read_table(tmp_path / "x.csv"), df)
    pd.testing.assert_frame_equal(io.read_table(tmp_path / "x.tsv.gz"), df)


def test_read_table_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.read_table(tmp_path / "missing.csv")
    (tmp_path / "x.dat").write_text("a\n1\n")
    with pytest.raises(ValueError, match="infer"):
        io.read_table(tmp_path / "x.dat")


def _write_geo(path, intensities):
    samples = list(intensities.columns)
    q = lambda vals: "\t".join(f'"{v}"' for v in vals)  # noqa: E731
    lines = [
        '!Series_title\t"demo"',
        f"!Sample_title\t{q(f'title {s}' for s in samples)}",
        f"!Sample_geo_accession\t{q(samples)}",
        f"!Sample_characteristics_ch1\t{q('tissue: colon' for _ in samples)}",
        f"!Sample_characteristics_ch1\t{q(f'age: {i}' for i, _ in enumerate(samples))}",
        f"!Sample_characteristics_ch1\t{q('free text' for _ in samples)}",
        "!series_matrix_table_begin",
        "\t".join(['"ID_REF"', *(f'"{s}"' for s in samples)]),
    ]
    for probe, row in intensities.iterrows():
        lines.append("\t".join([f'"{probe}"', *(f"{v:.6f}" for v in row)]))
    lines.append("!series_matrix_table_end")
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def test_read_geo_series_matrix(tmp_path):
    intensities, _ = synthetic.make_microarray_matrix(n_samples=4, n_probes=50, n_genes=20)
    path = tmp_path / "GSE1_series_matrix.txt.gz"
    _write_geo(path, intensities)
    expr, ann = io.read_geo_series_matrix(path)
    assert expr.shape == (50, 4)
    assert expr.index.name == "ID_REF"
    np.testing.assert_allclose(expr.to_numpy(), intensities.to_numpy(), atol=1e-5)
    assert list(ann.index) == list(intensities.columns)
    assert set(ann["tissue"]) == {"colon"}
    assert ann["age"].iloc[1] == "1"
    assert "characteristics_ch1_3" in ann.columns
    assert ann["title"].iloc[0] == "title GSM1000"


def test_read_geo_errors(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text('!Sample_title\t"a"\n')
    with pytest.raises(ValueError, match="geo_accession"):
        io.read_geo_series_matrix(bad)
    bad.write_text('!Sample_geo_accession\t"GSM1"\n')
    with pytest.raises(ValueError, match="table"):
        io.read_geo_series_matrix(bad)


def _write_mtx_dir(d):
    d.mkdir()
    x = np.round(sparse.random(5, 3, density=0.5, random_state=0).toarray() * 10)
    sio.mmwrite(str(d / "matrix.mtx"), sparse.coo_matrix(x))
    for name, lines in {
        "matrix.mtx": None,
        "features.tsv": ["G1\tDUP\tGene Expression", "G2\tDUP\tGene Expression",
                         "G3\tB\tGene Expression", "G4\tC\tGene Expression",
                         "G5\tD\tGene Expression"],
        "barcodes.tsv": ["AAA-1", "CCC-1", "GGG-1"],
    }.items():  # fmt: skip
        src = d / name
        if lines is not None:
            src.write_text("\n".join(lines) + "\n")
        with open(src, "rb") as fi, gzip.open(d / f"{name}.gz", "wb") as fo:
            fo.write(fi.read())
        src.unlink()


def test_read_10x_mtx_dir(tmp_path):
    d = tmp_path / "filtered"
    _write_mtx_dir(d)
    adata = io.read_10x(d)
    assert adata.shape == (3, 5)
    assert adata.var_names.is_unique


def test_read_10x_h5ad_and_errors(tmp_path):
    a = ad.AnnData(np.ones((2, 2)), var=pd.DataFrame(index=["g", "g"]))
    a.write_h5ad(tmp_path / "x.h5ad")
    assert io.read_10x(tmp_path / "x.h5ad").var_names.is_unique
    (tmp_path / "x.loom").write_text("")
    with pytest.raises(ValueError):
        io.read_10x(tmp_path / "x.loom")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        io.read_10x(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        io.read_10x(tmp_path / "nope.h5")


def test_to_common_samples():
    a = pd.DataFrame({"x": [1, 2, 3]}, index=["s1", "s2", "s3"])
    b = pd.Series([5, 6], index=["s3", "s1"])
    ra, rb = io.to_common_samples([a, b])
    assert list(ra.index) == list(rb.index) == ["s1", "s3"]
    assert len(a) == 3
    ra2, rc = io.to_common_samples([a, pd.Series([1], index=["zz"])])
    assert ra2.empty
    with pytest.raises(ValueError):
        io.to_common_samples([])


def test_read_10x_reads_a_folder_of_sample_folders(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    _write_mtx_dir(root / "T1")
    _write_mtx_dir(root / "C1")
    (root / "logs").mkdir()  # a folder without a matrix is ignored
    (root / "notes.txt").write_text("not a sample")

    adata = io.read_10x(root)

    single = io.read_10x(root / "T1")
    t1 = adata[adata.obs["sample"] == "T1"]
    assert adata.shape == (6, 5)
    assert list(adata.obs["sample"].cat.categories) == ["C1", "T1"]
    assert adata.obs_names.is_unique  # the same barcodes occur in both samples
    assert list(t1.obs_names) == [f"T1_{b}" for b in single.obs_names]
    assert (t1.X != single.X).nnz == 0
    assert list(adata.var_names) == list(single.var_names)


def test_read_10x_rejects_sample_folders_with_different_genes(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    _write_mtx_dir(root / "T1")
    _write_mtx_dir(root / "C1")
    features = root / "C1" / "features.tsv.gz"
    text = gzip.open(features, "rt").read().replace("G5\tD", "G5\tOTHER")
    with gzip.open(features, "wt") as handle:
        handle.write(text)

    with pytest.raises(ValueError, match="different genes"):
        io.read_10x(root)
