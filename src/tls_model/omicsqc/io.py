"""Readers for expression tables, 10x outputs and GEO series matrices."""

from __future__ import annotations

import glob
import gzip
import logging
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)

NA_VALUES = ["Na", "NA", "NAN"]
_COMMA_SUFFIXES = (".csv",)
_TAB_SUFFIXES = (".tsv", ".txt")
_MTX_NAMES = ("matrix.mtx", "matrix.mtx.gz")
SAMPLE_OBS = "sample"
_GEO_TABLE_BEGIN = "!series_matrix_table_begin"
_GEO_TABLE_END = "!series_matrix_table_end"
_GEO_SAMPLE_PREFIX = "!Sample_"
_GEO_ACCESSION_KEY = "geo_accession"


def _require_exists(path: Path) -> None:
    """Raise ``FileNotFoundError`` if ``path`` does not exist."""
    if not path.exists():
        msg = f"File or directory not found: {path}"
        raise FileNotFoundError(msg)


def _infer_sep(path: Path) -> str:
    """Infer a column separator from the file suffix (``.gz`` is ignored)."""
    name = path.name.lower().removesuffix(".gz")
    if name.endswith(_COMMA_SUFFIXES):
        return ","
    if name.endswith(_TAB_SUFFIXES):
        return "\t"
    msg = f"Cannot infer separator from {path.name!r}; pass sep explicitly."
    raise ValueError(msg)


def read_table(
    path: str | Path, sep: str | None = None, index_col: int | str | None = 0
) -> pd.DataFrame:
    """Read a delimited expression or annotation table.

    Parameters
    ----------
    path
        File path; ``.csv``, ``.tsv`` or ``.txt``, optionally gzipped.
    sep
        Column separator. Inferred from the suffix when ``None``.
    index_col
        Column used as the index.

    Returns
    -------
    pandas.DataFrame
        The parsed table.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the separator cannot be inferred.
    """
    path = Path(path)
    _require_exists(path)
    sep = sep if sep is not None else _infer_sep(path)
    logger.info("Reading table %s (sep=%r)", path, sep)
    return pd.read_csv(path, sep=sep, index_col=index_col, na_values=NA_VALUES)


def _has_matrix(path: Path) -> bool:
    """Tell whether a directory holds a 10x ``matrix.mtx(.gz)``."""
    return any((path / name).exists() for name in _MTX_NAMES)


def _read_10x_samples(path: Path, sample_dirs: Sequence[Path]) -> ad.AnnData:
    """Read one 10x mtx folder per sample and stack the cells.

    Barcodes are prefixed with the folder name (``T1_AAAC...-1``) because the
    same barcode sequence occurs in every 10x channel.
    """
    parts = []
    for sample_dir in sample_dirs:
        part = sc.read_10x_mtx(sample_dir, var_names="gene_symbols")
        part.var_names_make_unique()
        if parts and not part.var_names.equals(parts[0].var_names):
            msg = f"Sample folders in {path} have different genes: {sample_dir.name}"
            raise ValueError(msg)
        part.obs_names = [f"{sample_dir.name}_{barcode}" for barcode in part.obs_names]
        part.obs[SAMPLE_OBS] = sample_dir.name
        parts.append(part)
    adata = ad.concat(parts, join="inner", merge="same")
    adata.obs[SAMPLE_OBS] = pd.Categorical(adata.obs[SAMPLE_OBS])
    return adata


def read_10x(path: str | Path) -> ad.AnnData:
    """Read a 10x count matrix (mtx directory, ``.h5`` or ``.h5ad``).

    Parameters
    ----------
    path
        A directory containing ``matrix.mtx(.gz)``, a Cell Ranger ``.h5`` file,
        an ``.h5ad`` file, or a directory of sample folders that each contain
        ``matrix.mtx(.gz)`` (the usual layout of a GEO ``*_RAW.tar``).

    Returns
    -------
    anndata.AnnData
        Cells x genes with unique ``var_names``. For a directory of sample
        folders: all samples stacked, ``obs["sample"]`` = folder name and
        barcodes prefixed with it.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the input is not one of the supported formats, or if sample folders
        do not share the same genes.
    """
    path = Path(path)
    _require_exists(path)
    if path.is_dir() and _has_matrix(path):
        adata = sc.read_10x_mtx(path, var_names="gene_symbols")
    elif path.is_dir():
        sample_dirs = sorted(d for d in path.iterdir() if d.is_dir() and _has_matrix(d))
        if not sample_dirs:
            msg = f"Directory {path} has no matrix.mtx(.gz) and no sample folders with one"
            raise ValueError(msg)
        adata = _read_10x_samples(path, sample_dirs)
    elif path.suffix == ".h5":
        adata = sc.read_10x_h5(path)
    elif path.suffix == ".h5ad":
        adata = ad.read_h5ad(path)
    else:
        msg = f"Unsupported 10x input: {path} (expected mtx dir, .h5 or .h5ad)"
        raise ValueError(msg)
    adata.var_names_make_unique()
    logger.info("Read %s: %d cells x %d genes", path, adata.n_obs, adata.n_vars)
    return adata


def resolve_glob(pattern: str) -> list[Path]:
    """Expand a glob pattern into a sorted list of existing files.

    Parameters
    ----------
    pattern
        Glob pattern, e.g. ``"data/GSE000000/*.h5ad"``. A plain path without
        wildcards is returned as a one-element list.

    Returns
    -------
    list[pathlib.Path]
        Matching files, sorted by name.

    Raises
    ------
    FileNotFoundError
        If the pattern matches no file.
    """
    if not _is_glob(pattern):
        path = Path(pattern)
        _require_exists(path)
        return [path]
    matches = sorted(Path(p) for p in glob.glob(pattern) if Path(p).is_file())  # noqa: PTH207
    if not matches:
        msg = f"Pattern {pattern!r} matched no files"
        raise FileNotFoundError(msg)
    return matches


def _is_glob(pattern: str) -> bool:
    """Tell whether a string contains glob wildcards."""
    return any(char in pattern for char in "*?[")


def _sample_name(path: Path) -> str:
    """Derive a sample name from a file name (all suffixes removed)."""
    name = path.name
    for suffix in path.suffixes:
        name = name.removesuffix(suffix)
    return name


def read_10x_files(
    paths: Sequence[str | Path], sample_names: Sequence[str] | None = None
) -> ad.AnnData:
    """Read one single-sample count file per sample and stack the cells.

    Parameters
    ----------
    paths
        10x ``.h5`` or ``.h5ad`` files; one file is one sample.
    sample_names
        Sample ids, one per file. Defaults to the file names without suffixes.

    Returns
    -------
    anndata.AnnData
        Cells x genes of all samples, ``obs["sample"]`` set and barcodes
        prefixed with the sample id (the same barcode sequence occurs in every
        10x channel). The input files are not modified.

    Raises
    ------
    ValueError
        If ``paths`` is empty or ``sample_names`` has a different length.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        msg = "read_10x_files needs at least one file"
        raise ValueError(msg)
    names = list(sample_names) if sample_names is not None else [_sample_name(p) for p in paths]
    if len(names) != len(paths):
        msg = f"sample_names has {len(names)} entries for {len(paths)} files"
        raise ValueError(msg)
    parts = []
    for path, name in zip(paths, names, strict=True):
        part = read_10x(path)
        part.obs_names = [f"{name}_{barcode}" for barcode in part.obs_names]
        part.obs[SAMPLE_OBS] = name
        parts.append(part)
    adata = ad.concat(parts, join="inner", merge="same")
    adata.obs[SAMPLE_OBS] = pd.Categorical(adata.obs[SAMPLE_OBS])
    logger.info("Read %d sample(s): %d cells x %d genes", len(paths), adata.n_obs, adata.n_vars)
    return adata


def read_contig_tables(
    paths: Sequence[str | Path], sample_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """Read one VDJ contig table per sample and stack the rows.

    Parameters
    ----------
    paths
        10x ``filtered_contig_annotations.csv`` files (or equivalent); one file
        is one sample.
    sample_names
        Sample ids, one per file. Defaults to the parent directory name when
        the file name is the generic Cell Ranger one, else the file name.

    Returns
    -------
    pandas.DataFrame
        All contigs with a ``sample`` column; ``barcode`` and
        ``raw_clonotype_id`` are prefixed with the sample id so that they stay
        unique across samples.

    Raises
    ------
    ValueError
        If ``paths`` is empty or ``sample_names`` has a different length.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        msg = "read_contig_tables needs at least one file"
        raise ValueError(msg)
    names = list(sample_names) if sample_names is not None else [_contig_sample(p) for p in paths]
    if len(names) != len(paths):
        msg = f"sample_names has {len(names)} entries for {len(paths)} files"
        raise ValueError(msg)
    parts = []
    for path, name in zip(paths, names, strict=True):
        _require_exists(path)
        part = pd.read_csv(path, na_values=NA_VALUES)
        part[SAMPLE_OBS] = name
        part["barcode"] = name + "_" + part["barcode"].astype(str)
        if "raw_clonotype_id" in part.columns:
            part["raw_clonotype_id"] = name + "_" + part["raw_clonotype_id"].astype(str)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    logger.info("Read %d contig table(s): %d contigs", len(paths), len(table))
    return table


def _contig_sample(path: Path) -> str:
    """Name a VDJ sample: the parent folder for generic Cell Ranger file names."""
    name = _sample_name(path)
    return path.parent.name if name.endswith("contig_annotations") else name


def _open_text(path: Path) -> list[str]:
    """Return the lines of a plain or gzipped text file."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return handle.read().splitlines()
    return path.read_text().splitlines()


def _split_geo_line(line: str) -> tuple[str, list[str]]:
    """Split a tab-separated ``!Key "v1" "v2"`` line into the key and unquoted values."""
    parts = line.split("\t")
    return parts[0], [p.strip().strip('"') for p in parts[1:]]


def _characteristics_columns(key: str, rows: list[list[str]]) -> dict[str, list[str]]:
    """Turn repeated rows of one key into columns.

    Rows of ``key: value`` pairs with a consistent key across samples become
    columns named after that key; anything else gets the ``_1``, ``_2`` suffix.
    """
    if len(rows) == 1:
        return {key: rows[0]}
    columns: dict[str, list[str]] = {}
    for i, values in enumerate(rows, 1):
        pairs = [v.split(":", 1) for v in values]
        keys = {p[0].strip() for p in pairs if len(p) == 2}
        if all(len(p) == 2 for p in pairs) and len(keys) == 1:
            name = keys.pop()
            if name not in columns:
                columns[name] = [p[1].strip() for p in pairs]
                continue
        columns[f"{key}_{i}"] = values
    return columns


def read_geo_series_matrix(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a GEO ``*_series_matrix.txt(.gz)`` file.

    Parameters
    ----------
    path
        Path to the series matrix file.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        ``(expression, annotation)``: probes x samples floats indexed by
        ``ID_REF``, and samples x fields indexed by GSM accession.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file has no sample accessions or no expression table.
    """
    path = Path(path)
    _require_exists(path)
    lines = _open_text(path)
    sample_rows: dict[str, list[list[str]]] = {}
    table: list[list[str]] = []
    in_table = False
    for line in lines:
        if line.startswith(_GEO_TABLE_BEGIN):
            in_table = True
        elif line.startswith(_GEO_TABLE_END):
            in_table = False
        elif in_table:
            table.append([p.strip().strip('"') for p in line.split("\t")])
        elif line.startswith(_GEO_SAMPLE_PREFIX):
            key, values = _split_geo_line(line)
            sample_rows.setdefault(key.removeprefix(_GEO_SAMPLE_PREFIX), []).append(values)
    if _GEO_ACCESSION_KEY not in sample_rows:
        msg = f"{path} has no !Sample_geo_accession line"
        raise ValueError(msg)
    if len(table) < 1:
        msg = f"{path} has no series_matrix_table"
        raise ValueError(msg)
    columns: dict[str, list[str]] = {}
    for key, rows in sample_rows.items():
        columns.update(_characteristics_columns(key, rows))
    accessions = columns.pop(_GEO_ACCESSION_KEY)
    annotation = pd.DataFrame(columns, index=pd.Index(accessions, name="geo_accession"))
    header, body = table[0], table[1:]
    expression = pd.DataFrame(body, columns=header).set_index(header[0])
    expression = expression.apply(pd.to_numeric, errors="coerce").astype(float)
    expression.index.name = "ID_REF"
    logger.info("GEO matrix %s: %d probes x %d samples", path, *expression.shape)
    return expression, annotation


def to_common_samples(
    frames: Sequence[pd.DataFrame | pd.Series],
) -> tuple[pd.DataFrame | pd.Series, ...]:
    """Restrict every frame to the shared index, in the same order.

    Parameters
    ----------
    frames
        DataFrames / Series indexed by sample.

    Returns
    -------
    tuple
        New objects restricted to the common index (order of the first frame).

    Raises
    ------
    ValueError
        If ``frames`` is empty.
    """
    if len(frames) == 0:
        msg = "frames must contain at least one DataFrame or Series"
        raise ValueError(msg)
    common = frames[0].index
    for frame in frames[1:]:
        common = common.intersection(frame.index, sort=False)
    if len(common) == 0:
        logger.warning("No common samples!")
    return tuple(frame.loc[common].copy() for frame in frames)
