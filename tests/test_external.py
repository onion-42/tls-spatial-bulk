"""Downloads and annotation tables of the external holdout datasets."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from tls_model import external


def test_fetch_copies_once_and_then_skips(tmp_path):
    source = tmp_path / "remote.bin"
    source.write_bytes(b"x" * 1000)
    dest = tmp_path / "local" / "file.bin"

    assert external.fetch(source.as_uri(), dest) == "ok"
    assert dest.read_bytes() == b"x" * 1000 and not dest.with_name("file.bin.part").exists()
    assert external.fetch(source.as_uri(), dest) == "skip"


def test_fetch_resumes_a_partial_file(tmp_path):
    source = tmp_path / "remote.bin"
    source.write_bytes(bytes(range(200)) * 5)
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(source.read_bytes()[:300])  # an interrupted earlier attempt

    assert external.fetch(source.as_uri(), dest) == "ok"
    assert dest.read_bytes() == source.read_bytes()


def test_fetch_checks_the_expected_size(tmp_path):
    source = tmp_path / "remote.bin"
    source.write_bytes(b"abc")

    with pytest.raises(OSError, match="3 bytes, expected 5"):
        external.fetch(source.as_uri(), tmp_path / "file.bin", size=5)


def test_fetch_reports_a_missing_source(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "RETRY_PAUSE", 0)
    with pytest.raises(OSError, match="download failed"):
        external.fetch((tmp_path / "absent.bin").as_uri(), tmp_path / "file.bin", retries=0)


def test_annotations_need_the_three_columns_and_unique_units(tmp_path):
    table = pd.DataFrame({"unit": ["a", "b"], "label": ["TLS", "control"], "source": ["authors"] * 2, "extra": [1, 2]})

    path = external.write_annotations(tmp_path / "x" / "annotations.tsv", table)

    assert pd.read_csv(path, sep="\t").columns.tolist() == ["unit", "label", "source", "extra"]
    with pytest.raises(ValueError, match="missing column"):
        external.write_annotations(tmp_path / "a.tsv", table.drop(columns="source"))
    with pytest.raises(ValueError, match="duplicated unit"):
        external.write_annotations(tmp_path / "a.tsv", pd.concat([table, table]))


def test_file_listing_gives_sizes_relative_to_the_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_bytes(b"12345")

    listing = external.file_listing(tmp_path)

    assert listing.to_dict("records") == [{"file": "sub/a.txt", "bytes": 5}]


def test_extract_unpacks_tar_and_zip_once(tmp_path):
    import tarfile
    import zipfile

    (tmp_path / "a.txt").write_text("hello")
    with tarfile.open(tmp_path / "x.tar", "w") as tar:
        tar.add(tmp_path / "a.txt", arcname="inner/a.txt")
    with zipfile.ZipFile(tmp_path / "y.zip", "w") as archive:
        archive.write(tmp_path / "a.txt", arcname="b.txt")

    assert external.extract(tmp_path / "x.tar", tmp_path / "out_tar") == "ok"
    assert external.extract(tmp_path / "y.zip", tmp_path / "out_zip") == "ok"

    assert (tmp_path / "out_tar" / "inner" / "a.txt").read_text() == "hello"
    assert (tmp_path / "out_zip" / "b.txt").read_text() == "hello"
    assert external.extract(tmp_path / "x.tar", tmp_path / "out_tar") == "skip"


def test_extract_rejects_an_unknown_archive_type(tmp_path):
    (tmp_path / "x.rar").write_bytes(b"")

    with pytest.raises(ValueError, match="unsupported archive"):
        external.extract(tmp_path / "x.rar", tmp_path / "out")


def test_fetch_repeats_curl_until_the_file_is_complete(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, capture_output, text):
        part = Path(cmd[cmd.index("--output") + 1])
        calls.append(part.stat().st_size if part.exists() else 0)
        with part.open("ab") as out:
            out.write(b"x" * 4)  # every attempt adds 4 bytes, then the connection "drops"
        done = len(calls) == 3
        return subprocess.CompletedProcess(cmd, 0 if done else 56, "", "" if done else "Connection reset by peer")

    monkeypatch.setattr(external.subprocess, "run", fake_run)
    monkeypatch.setattr(external, "RETRY_PAUSE", 0)

    assert external.fetch("https://example.org/f", tmp_path / "f.bin", size=12, retries=5) == "ok"
    assert calls == [0, 4, 8]  # each attempt continues where the previous one stopped
    assert (tmp_path / "f.bin").stat().st_size == 12
