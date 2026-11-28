"""Build the unit table (bulk + Visium + GeoMx ROIs) once: splits + roles, label-free gene filter, platform offset,
aggregates.

Output: <processed>/units.h5ad (X = log2 values on kept genes, obs = unit metadata) and <processed>/meta.json.
Everything that is fitted here (gene filter, highly variable genes, offset) uses train-split data only (Visium train
sections and the expression of the self-distilled bulk cohorts) and no labels; holdout cohorts touch nothing.
Spot QC (config `qc`) and the maturity definition (config `labels.maturity`) are applied here; every unit carries
`qc_pass`, `low_depth` and both maturity definitions, so one condition can be scored on the rows of another.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from tls_model import io_bulk, io_geomx, io_visium, qc
from tls_model.features import GC_SIGNATURE, gene_filter, platform_offset, robust_hvg
from tls_model.labels import MATURITY_DEFINITIONS, three_class_label
from tls_model.pseudobulk import MATURITY_COLUMNS, build_units, log2_cpm, spot_prevalence
from tls_model.splits import first_release_test, roles, split_bulk, split_visium

log = logging.getLogger(__name__)

UNIT_COLUMNS = [
    "kind", "unit", "k", "group", "cohort", "section", "patient", "split", "role", "platform", "source",
    "label_source", "tls_any", "tls_mature", "tls_three", "tls_fraction",
    "qc_pass", "low_depth", *MATURITY_COLUMNS, "penalty_any", "penalty_mature", "penalty_source",
    "first_release_test",
]
# Columns of units that have no spots (bulk samples, GeoMx ROIs): nothing to filter, one maturity label.
NO_SPOT_QC = {"qc_pass": True, "low_depth": False}
# Penalty labels and the first-release test flag exist for bulk samples only.
NO_BULK_LABELS = {"penalty_any": np.nan, "penalty_mature": np.nan, "penalty_source": "", "first_release_test": False}
PREV_PANEL_FILE = "Model_genes.tsv"


def _paths(cfg: dict, root: Path) -> dict[str, Path]:
    return {k: root / v for k, v in cfg["paths"].items()}


def _private_dir(paths: dict[str, Path]) -> Path | None:
    private = paths["bulk_private"]
    return private if (private / io_bulk.LABELS_PRIMARY).exists() else None


def section_table(h5ad_dir: Path, low_depth_median_umi: float = 0) -> pd.DataFrame:
    """One row per section from obs only (backed mode, X is not loaded). `low_depth` = median UMI per spot (all
    spots of the section, so the flag does not depend on the spot filter) below `low_depth_median_umi`."""
    rows = []
    for path in sorted(h5ad_dir.glob("*.h5ad")):
        adata = ad.read_h5ad(path, backed="r")
        obs = adata.obs
        low_depth = "n_umi" in obs and qc.is_low_depth(obs["n_umi"].to_numpy(), low_depth_median_umi)
        rows.append({"section": obs["section"].iloc[0], "patient": obs["patient"].iloc[0],
                     "source": obs["source"].iloc[0], "protocol": obs["protocol"].iloc[0],
                     "has_tls": int(obs["tls"].max()), "low_depth": bool(low_depth), "path": path,
                     "genes": set(adata.var_names)})
        adata.file.close()
    return pd.DataFrame(rows)


def _bulk_units(bulk: ad.AnnData, genes: list[str]) -> ad.AnnData:
    obs = bulk.obs
    unit_obs = pd.DataFrame(
        {
            "kind": "bulk", "unit": "bulk", "k": 0, "group": obs["cohort"], "cohort": obs["cohort"], "section": "",
            "patient": obs["patient"], "split": obs["split"], "platform": "bulk", "source": obs["cohort"],
            "label_source": obs["label_source"], "tls_any": obs["tls_any"].astype(float),
            "tls_mature": obs["tls_mature"].astype(float), "tls_fraction": np.nan, **NO_SPOT_QC,
            **{c: obs["tls_mature"].astype(float) for c in MATURITY_COLUMNS},
            **{c: obs[c] if c in obs else default for c, default in NO_BULK_LABELS.items()},
        },
        index=obs.index,
    )
    return ad.AnnData(X=np.asarray(bulk[:, genes].X, dtype=np.float32), obs=unit_obs, var=pd.DataFrame(index=genes))


def maturity_column(cfg: dict) -> str:
    """Spot column behind `tls_mature`: config `labels.maturity` = sfl (default) or legacy."""
    definition = cfg.get("labels", {}).get("maturity", "sfl")
    if definition not in MATURITY_DEFINITIONS:
        raise ValueError(f"labels.maturity must be one of {MATURITY_DEFINITIONS}, got {definition!r}")
    return f"tls_mature_{definition}"


def _visium_units(section: ad.AnnData, split: str, genes: list[str], cfg: dict, rng,
                  low_depth: bool = False) -> ad.AnnData:
    """Units of one section; test / ood sections give spots (k = 1) + the whole section only."""
    filter_qc = qc.settings(cfg).filter_spots
    column = maturity_column(cfg)
    missing = [c for c in (column, *(["qc_pass"] if filter_qc else [])) if c not in section.obs]
    if missing:
        raise ValueError(f"{section.obs['section'].iloc[0]}: columns {missing} are missing; rebuild the h5ad files "
                         "(io_visium.build_h5ad)")
    shared = dict(rng=rng, filter_qc=filter_qc, mature_column=column)
    if split == "train":
        units = build_units(section, ks=tuple(cfg["units"]["ks"]), cap=cfg["units"]["cap_per_scale"],
                            max_positive=cfg["units"]["max_positive_per_scale"], **shared)
    else:
        units = build_units(section, ks=(1,), cap=None, max_positive=None, **shared)
    # Genes absent from a section's probe set (possible for OOD cohorts) count as not detected: log2(0 + 1) = 0.
    gene_idx = section.var_names.get_indexer(genes)
    present = gene_idx >= 0
    values = np.zeros((units.n_obs, len(genes)), dtype=np.float32)
    values[:, present] = log2_cpm(units.X)[:, gene_idx[present]]
    if not present.all():
        log.warning("%s: %d / %d kept genes missing from the section, set to 0", units.obs["section"].iloc[0],
                    (~present).sum(), len(genes))
    obs = units.obs
    unit_obs = pd.DataFrame(
        {
            "kind": "visium", "unit": obs["unit"], "k": obs["k"], "group": obs["section"], "cohort": "",
            "section": obs["section"], "patient": obs["patient"], "split": split, "platform": obs["platform"],
            "source": obs["source"], "label_source": "pathologist", "tls_any": obs["tls"].astype(float),
            "tls_mature": obs["tls_mature"].astype(float), "tls_fraction": obs["tls_fraction"],
            "qc_pass": obs["qc_pass"].astype(bool), "low_depth": bool(low_depth),
            **{c: obs[c].astype(float) for c in MATURITY_COLUMNS}, **NO_BULK_LABELS,
        },
        index=obs.index,
    )
    return ad.AnnData(X=values, obs=unit_obs, var=pd.DataFrame(index=genes))


def geomx_split(cfg: dict, source: str) -> str:
    """'train' for a GeoMx series listed in cohorts.geomx_train, 'ood' for cohorts.geomx_holdout."""
    cohorts = cfg["cohorts"]
    if source in cohorts.get("geomx_train", []):
        return "train"
    if source in cohorts.get("geomx_holdout", []):
        return "ood"
    raise ValueError(f"GeoMx series {source} is in neither cohorts.geomx_train nor cohorts.geomx_holdout")


def geomx_units(rois: ad.AnnData, genes: list[str], split: str) -> tuple[ad.AnnData, float]:
    """ROI units of one GeoMx series (excluded ROIs dropped): log2-CPM on the kept genes, missing genes = 0.
    Returns (units, share of the kept genes present in the panel)."""
    rois = rois[~rois.obs["excluded"].to_numpy()]
    values, coverage = io_geomx.roi_log2cpm(rois, genes)
    obs = rois.obs
    source = obs["source"].iloc[0]
    unit_obs = pd.DataFrame(
        {
            "kind": "geomx", "unit": "roi", "k": 0, "group": obs["group"], "cohort": source, "section": "",
            "patient": source + ":" + obs["patient"].astype(str), "split": split, "platform": "geomx",
            "source": source, "label_source": "pathologist", "tls_any": obs["tls"].astype(float),
            "tls_mature": obs["tls_mature"].astype(float), "tls_fraction": np.nan, **NO_SPOT_QC,
            **{c: obs["tls_mature"].astype(float) for c in MATURITY_COLUMNS}, **NO_BULK_LABELS,
        },
        index=obs.index,
    )
    unit_obs = unit_obs[[c for c in UNIT_COLUMNS if c in unit_obs.columns]]
    return ad.AnnData(X=values, obs=unit_obs, var=pd.DataFrame(index=genes)), coverage


def _spot_detection(sections: pd.DataFrame, genes: list[str], filter_qc: bool = False) -> np.ndarray:
    """Share of train spots with count > 0, per gene (QC-passed spots only when filtering)."""
    detected, n_spots = np.zeros(len(genes)), 0
    for row in sections.itertuples():
        adata = ad.read_h5ad(row.path)
        if filter_qc:
            adata = adata[adata.obs["qc_pass"].to_numpy(dtype=bool)]
        sub = adata[:, adata.var_names.get_indexer(genes)].X
        detected += np.asarray((sub > 0).sum(axis=0)).ravel()
        n_spots += adata.n_obs
    return detected / max(n_spots, 1)


def hvg_genes(sections: pd.DataFrame, genes: list[str], n_top: int, n_per_section: int = 2000) -> list[str]:
    """Top `n_top` robust highly variable genes of the train sections (see `features.robust_hvg`); [] when off."""
    if n_top <= 0:
        return []
    train = sections[sections["split"] == "train"]
    return robust_hvg((ad.read_h5ad(path) for path in train["path"]), genes, n_top, n_per_section)


def _offset(sections: pd.DataFrame, raw_dir: Path, genes: list[str], filter_qc: bool = False) -> np.ndarray:
    """Per-gene bulk − pseudo-bulk from the frozen GSE175540 pairs whose patients are in train (pseudo-bulk = sum
    over the spots that enter the units)."""
    pairs = sections[(sections["split"] == "train") & (sections["protocol"] == "frozen")]
    gse_bulk = io_visium.load_gse_bulk(raw_dir)
    pseudo = {}
    for row in pairs.itertuples():
        adata = ad.read_h5ad(row.path)
        bulk_id = adata.obs["bulk_id"].iloc[0]
        if bulk_id and bulk_id in gse_bulk.index:
            if filter_qc:
                adata = adata[adata.obs["qc_pass"].to_numpy(dtype=bool)]
            total = np.asarray(adata.X.sum(axis=0))
            pseudo[bulk_id] = pd.Series(log2_cpm(total)[0], index=adata.var_names)
    if not pseudo:
        log.warning("no train bulk/Visium pairs -> zero offset")
        return np.zeros(len(genes), dtype=np.float32)
    log.info("platform offset from %d train pairs: %s", len(pseudo), sorted(pseudo))
    offset = platform_offset(gse_bulk, pd.DataFrame(pseudo).T, genes)
    return offset.to_numpy(dtype=np.float32)


def prev_panel_genes(paths: dict[str, Path]) -> list[str]:
    path = paths["bulk_private"] / "genesets" / PREV_PANEL_FILE
    if not path.exists():
        return []
    return pd.read_csv(path, sep="\t", index_col=0).iloc[:, 0].astype(str).tolist()


def prepare_units(cfg: dict, root: Path = Path(".")) -> tuple[ad.AnnData, dict]:
    paths = _paths(cfg, root)
    seed = cfg["split"]["seed"]
    bulk = io_bulk.load_bulk(paths["bulk_public"], _private_dir(paths))
    first_release = cfg["split"].get("first_release")
    bulk.obs["split"] = split_bulk(bulk.obs, cfg["cohorts"]["ood"], cfg["split"]["bulk_test_frac"], seed, first_release)
    bulk.obs["first_release_test"] = first_release_test(bulk.obs, cfg["split"]["bulk_test_frac"], seed, first_release)

    qc_cfg = qc.settings(cfg)
    sections = section_table(paths["visium_h5ad"], qc_cfg.low_depth_median_umi)
    patients = sections.groupby("patient").agg(source=("source", "first"), has_tls=("has_tls", "max")).reset_index()
    patients["split"] = split_visium(patients, cfg["split"]["visium_test_frac"], seed,
                                     cfg["cohorts"].get("visium_ood", [])).to_numpy()
    sections = sections.merge(patients[["patient", "split"]], on="patient")

    # Shared genes come from the train / test sections only: an OOD cohort must not shape the feature space.
    shared = sorted(set(bulk.var_names).intersection(*sections.loc[sections["split"] != "ood", "genes"]))
    fcfg = cfg["features"]
    signatures = io_bulk.load_signatures(paths["bulk_public"])
    if not fcfg.get("gc_signature", True):
        signatures = {name: genes for name, genes in signatures.items() if name != GC_SIGNATURE}
    signature_genes = {g for genes in signatures.values() for g in genes}
    # Highly variable genes of the train spots enter like signature genes: past the bulk-median / top-N filter.
    hvg = hvg_genes(sections, shared, fcfg.get("n_hvg", 0), fcfg.get("hvg_per_section", 2000))
    protected = signature_genes | set(hvg)
    train_bulk = np.asarray(bulk[bulk.obs["split"] == "train", shared].X)
    detection = _spot_detection(sections[sections["split"] == "train"], shared, qc_cfg.filter_spots)
    without_hvg = gene_filter(train_bulk, detection, shared, fcfg["n_top_variable"], signature_genes,
                              fcfg["min_bulk_median"], fcfg["min_spot_detection"])
    genes = gene_filter(train_bulk, detection, shared, fcfg["n_top_variable"], protected,
                        fcfg["min_bulk_median"], fcfg["min_spot_detection"])
    log.info("genes: shared=%d kept=%d (signature genes present=%d; hvg=%d, of them new=%d)", len(shared), len(genes),
             len(signature_genes & set(shared)), len(hvg), len(genes) - len(without_hvg))

    offset = _offset(sections, paths["visium_raw"], genes, qc_cfg.filter_spots)
    column = maturity_column(cfg)
    rng = np.random.default_rng(seed)
    blocks = [_bulk_units(bulk, genes)]
    natural = {"n_spots": 0, "n_tls": 0, "n_mature_known": 0, "n_mature": 0}
    for row in sections.itertuples():
        section = ad.read_h5ad(row.path)
        if row.split == "train":
            prevalence = spot_prevalence(section, qc_cfg.filter_spots, column)
            natural = {k: natural[k] + v for k, v in prevalence.items()}
        blocks.append(_visium_units(section, row.split, genes, cfg, rng, row.low_depth))
        log.info("units %s (%s): %d", row.section, row.split, blocks[-1].n_obs)
    spot_prior = {"any": natural["n_tls"] / natural["n_spots"],
                  "mature": natural["n_mature"] / max(natural["n_mature_known"], 1)}
    log.info("natural train-spot prevalence: %s (%s)", spot_prior, natural)
    # GeoMx ROIs: holdout (or train) units on the same genes; they never touch the gene filter or the offset.
    geomx_sources = [*cfg["cohorts"].get("geomx_train", []), *cfg["cohorts"].get("geomx_holdout", [])]
    geomx_coverage = {}
    for source, rois in io_geomx.load_geomx(paths["geomx"], geomx_sources).items():
        block, geomx_coverage[source] = geomx_units(rois, genes, geomx_split(cfg, source))
        blocks.append(block)
        log.info("units %s (%s): %d ROIs, model-gene coverage %.2f", source, block.obs["split"].iloc[0], block.n_obs,
                 geomx_coverage[source])
    units = ad.concat(blocks, join="outer")
    units.var_names = genes
    units.obs["role"] = roles(units.obs, cfg["cohorts"]["distill"])
    units.obs["tls_three"] = three_class_label(units.obs["tls_any"], units.obs["tls_mature"])
    units.obs = units.obs[UNIT_COLUMNS]
    log.info("roles: %s", units.obs.groupby("role", observed=True)["patient"].nunique().to_dict())

    meta = {
        "genes": genes,
        "signatures": {name: [g for g in members if g in set(genes)] for name, members in signatures.items()},
        "offset": offset.tolist(),
        "prev_panel_genes": prev_panel_genes(paths),
        "spot_prior": spot_prior,
        "geomx_coverage": geomx_coverage,
        "n_shared_genes": len(shared),
        "hvg_genes": hvg,
        "n_hvg_new": len(genes) - len(without_hvg),
        "qc": {"min_genes": qc_cfg.min_genes, "low_depth_median_umi": qc_cfg.low_depth_median_umi,
               "filter_spots": qc_cfg.filter_spots},
        "maturity": column.removeprefix("tls_mature_"),
        "pca_components": cfg.get("models", {}).get("pca_components", 50),
        "sections": sections[["section", "patient", "source", "protocol", "has_tls", "split", "low_depth"]]
        .to_dict("records"),
    }
    out = paths["processed"]
    out.mkdir(parents=True, exist_ok=True)
    units.write_h5ad(out / "units.h5ad")
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    bulk.write_h5ad(out / "bulk.h5ad", compression="gzip")
    return units, meta


def load_units(cfg: dict, root: Path = Path(".")) -> tuple[ad.AnnData, dict]:
    out = _paths(cfg, root)["processed"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["offset"] = np.asarray(meta["offset"], dtype=np.float32)
    return ad.read_h5ad(out / "units.h5ad"), meta
