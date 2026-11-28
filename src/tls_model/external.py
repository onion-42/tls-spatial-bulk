"""External holdout datasets (`datasets/<name>/`): resumable downloads and the annotation table layout.

Data go to `data/external/<name>/` (not committed). Every dataset has one `annotations.tsv` with at least the columns
`unit` (what the label is attached to: a spot, a section, a sample), `label` (the label as its source gives it) and
`source` (who made it and where it is published)."""

from __future__ import annotations

import logging
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

import pandas as pd

ANNOTATION_COLUMNS = ("unit", "label", "source")
RETRY_PAUSE = 30  # seconds between download attempts
log = logging.getLogger(__name__)


def fetch(url: str, dest: Path, size: int | None = None, retries: int = 5) -> str:
    """Download `url` to `dest` unless it exists; returns 'skip' or 'ok'.

    The transfer goes to `<dest>.part` and continues an interrupted attempt (`curl -C -`): some servers close the
    connection in the middle of a large file. `dest` appears only through a rename after the size check, so an
    existing `dest` is complete."""
    dest = Path(dest)
    if dest.exists():
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    # One curl call per attempt: curl's own --retry starts the file over, so a server that keeps closing the
    # connection would never let it finish. Each attempt here continues the .part file (`--continue-at -`).
    cmd = ["curl", "--silent", "--show-error", "--location", "--fail", "--continue-at", "-", "--output", str(part), url]
    for _ in range(retries + 1):
        done = subprocess.run(cmd, capture_output=True, text=True)
        is_complete = size is not None and part.exists() and part.stat().st_size == size
        # 33 / 36: nothing left to resume, fine only when the file already has its full size
        if is_complete or done.returncode == 0:
            break
        if done.returncode in (33, 36):
            raise OSError(f"cannot resume {url} (curl exit {done.returncode}); delete {part.name} and run again")
        log.warning("%s: attempt stopped (curl exit %d), continuing in %d s", dest.name, done.returncode, RETRY_PAUSE)
        time.sleep(RETRY_PAUSE)  # a server that refuses connections needs a pause, not 50 immediate retries
    else:
        raise OSError(f"download failed for {url} after {retries + 1} attempts (curl exit {done.returncode}): "
                      f"{done.stderr.strip()[-300:]}")
    if size is not None and part.stat().st_size != size:
        raise OSError(f"{url}: {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)
    return "ok"


def extract(archive: Path, dest: Path) -> str:
    """Unpack a `.tar` / `.tar.gz` / `.tgz` / `.zip` archive into `dest` once; returns 'skip' or 'ok'.

    A flag file `<dest>/.extracted-<archive name>` marks a finished extraction, so an interrupted one is repeated."""
    archive, dest = Path(archive), Path(dest)
    flag = dest / f".extracted-{archive.name}"
    if flag.exists():
        return "skip"
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")  # "data": no absolute paths, links or device files from the archive
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(dest)
    else:
        raise ValueError(f"unsupported archive type: {archive.name}")
    flag.touch()
    return "ok"


def file_listing(folder: Path) -> pd.DataFrame:
    """Every file under `folder` with its size, for the download notebook's record."""
    folder = Path(folder)
    rows = [{"file": str(path.relative_to(folder)), "bytes": path.stat().st_size}
            for path in sorted(folder.rglob("*")) if path.is_file() and not path.name.startswith(".extracted-")]
    return pd.DataFrame(rows, columns=["file", "bytes"])


def write_annotations(path: Path, table: pd.DataFrame) -> Path:
    """Write the annotation table of a dataset after checking its layout."""
    missing = [column for column in ANNOTATION_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"annotation table: missing column(s) {missing}")
    duplicated = table["unit"][table["unit"].duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f"annotation table: duplicated unit(s), e.g. {duplicated[:5]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rest = [column for column in table.columns if column not in ANNOTATION_COLUMNS]
    table[[*ANNOTATION_COLUMNS, *rest]].to_csv(path, sep="\t", index=False)
    return path
