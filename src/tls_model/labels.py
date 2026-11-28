"""Harmonised TLS labels for bulk samples and Visium spots.

Bulk: TLS = LA1 + LA2 (tumour-associated). LA0-only (lymphoid aggregates without HEV) = negative.
Maturity (head B) = LA2 vs LA1, from pathologists only; HookNet "GC" is a grid proxy, not LA2.
Spots: TLS / ETLS / MTLS / GC (GSE175540, USZ), TLS_* (GSE273952) and tls / aggregate (GSE351843 breast,
pathologist H&E) = positive; NO_TLS, unassigned, T-cell aggregates (T_agg), INFL, TUM, NOR, diffuse
lymphocytes_present = negative; LN (lymph node) and "Folded area" = excluded. Maturity (`maturity="sfl"`, the
default): mature = a germinal centre / secondary follicle-like TLS (MTLS, GC, TLS_SFL, tls); immature = ETLS,
TLS_immature, TLS_PFL (CD21+ CD23-), TLS_CD21NA_CD23neg (CD23- cannot be secondary follicle-like), aggregate;
NaN where not assessable. `maturity="legacy"` is the mapping used before 2026-11 (TLS_PFL = mature,
TLS_CD21NA_CD23neg = unknown), kept so old and new labels can be compared on the same spots.
`overlay_maturity` adds the CD21 / CD23 re-annotation of GSE273952 to the GSE175540 sections it re-annotates.
`aggregate` (lymphoid aggregate without a called follicle) can instead be excluded (`aggregate_is_tls=False`,
config `labels.aggregate_is_tls`) for a sensitivity analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BULK_STATUS = {"positive": 1.0, "negative": 0.0}
MATURE = "mature (LA2 / GC+)"
IMMATURE = "immature only (LA1, no GC)"


def three_class_label(tls_any: np.ndarray, tls_mature: np.ndarray) -> np.ndarray:
    """0 = no TLS, 1 = immature TLS, 2 = mature TLS; NaN = unlabelled or TLS of unknown maturity."""
    tls_any, tls_mature = np.asarray(tls_any, dtype=float), np.asarray(tls_mature, dtype=float)
    label = np.where(tls_mature == 1, 2.0, np.where(tls_mature == 0, 1.0, np.nan))
    label = np.where(tls_any == 0, 0.0, label)
    return np.where(np.isnan(tls_any), np.nan, label)


# Expert-drawn labels that are not called pathologist_*: the HookNet-TLS manual annotations (Zenodo 10614928).
EXPERT_METHODS = ("HookNet-TLS_manual",)


def label_source(method: pd.Series) -> pd.Series:
    """'pathologist' for pathologist_HE / pathologist_IHC and the expert annotations, 'cnn' for every model-made
    label."""
    is_expert = method.str.startswith("pathologist") | method.isin(EXPERT_METHODS)
    return np.where(is_expert, "pathologist", "cnn")


def bulk_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Return tls_any (0/1), tls_mature (0/1/NaN) and label_source for an archive label table."""
    source = label_source(table["method"])
    is_pathologist = source == "pathologist"
    mature = np.where(table["maturity_status"] == MATURE, 1.0, np.nan)
    mature = np.where(table["maturity_status"] == IMMATURE, 0.0, mature)
    return pd.DataFrame(
        {
            # anything other than positive / negative (not evaluable, missing) is unlabelled, not negative
            "tls_any": table["TLS_status"].map(BULK_STATUS).astype(float).to_numpy(),
            "tls_mature": np.where(is_pathologist, mature, np.nan),
            "label_source": source,
        },
        index=table.index,
    )


# value = maturity (NaN = unknown)
SPOT_TLS = {
    "TLS": np.nan, "ETLS": 0.0, "MTLS": 1.0, "GC": 1.0,  # GSE175540, USZ
    # GSE273952: SFL = secondary follicle-like (CD21+ CD23+, germinal centre) = mature. PFL = primary follicle-like
    # (CD21+ FDC network, CD23-) and CD23-negative TLS with unreadable CD21 cannot be SFL = immature, like TLS without
    # an FDC network. CD23 not assessable or TLS in adjacent healthy tissue ("sain") = TLS of unknown maturity.
    "TLS_SFL": 1.0, "TLS_PFL": 0.0, "TLS_immature": 0.0, "TLS_CD21NA_CD23neg": 0.0,
    "TLS_CD21NA_CD23NA": np.nan, "TLS_NA": np.nan, "TLS_sain": np.nan,
    "tls": 1.0, "aggregate": 0.0,  # GSE351843 breast (Zenodo pathology annotation, column `immune`)
}
# The mapping before 2026-11: a CD21+ FDC network alone counted as mature.
LEGACY_MATURITY = {"TLS_PFL": 1.0, "TLS_CD21NA_CD23neg": np.nan}
MATURITY_DEFINITIONS = ("sfl", "legacy")
# LN = lymph node (lymphoid but not a TLS), "Folded area" = tissue-fold artefact: neither positive nor negative.
SPOT_EXCLUDED = {"LN", "Folded area"}
SPOT_NEGATIVE = {"", "NO_TLS", "T_agg", "UNASSIGNED", "TUM", "NOR", "INFL", "lymphocytes_present"}
AGGREGATE = "aggregate"


def spot_labels(raw: pd.Series, aggregate_is_tls: bool = True, maturity: str = "sfl") -> pd.DataFrame:
    """Spot labels for every Visium cohort (see module docstring for the vocabulary).

    tls: 1 for any TLS spot, else 0 (incl. hard negatives T_agg / INFL / lymphocytes_present and unassigned).
    tls_mature: 1 / 0 where the annotation carries maturity, NaN otherwise.
    aggregate_is_tls=False: breast `aggregate` spots are excluded instead of counted as immature TLS.
    maturity: "sfl" (mature = secondary follicle-like only) or "legacy" (see the module docstring).
    """
    if maturity not in MATURITY_DEFINITIONS:
        raise ValueError(f"unknown maturity definition {maturity!r}; use one of {MATURITY_DEFINITIONS}")
    tls_map = {**SPOT_TLS, **(LEGACY_MATURITY if maturity == "legacy" else {})}
    excluded = set(SPOT_EXCLUDED)
    if not aggregate_is_tls:
        del tls_map[AGGREGATE]
        excluded.add(AGGREGATE)
    value = raw.astype(object).fillna("").astype(str).str.strip()
    unknown = set(value) - set(tls_map) - SPOT_NEGATIVE - excluded
    if unknown:
        raise ValueError(f"unknown spot labels {sorted(unknown)}; add them to labels.SPOT_* first")
    return pd.DataFrame(
        {
            "tls": value.isin(tls_map.keys()).astype(int),
            "tls_mature": value.map(tls_map).astype(float),
            "excluded": value.isin(excluded),
        },
        index=raw.index,
    )


# Labels of a re-annotation that carry maturity; every other known label (NO_TLS, TLS_NA, folds, ...) carries none.
REANNOTATION_MATURITY = {k: v for k, v in SPOT_TLS.items() if k.startswith("TLS_") and not np.isnan(v)}


def overlay_maturity(old: pd.DataFrame, reannotation: pd.Series) -> pd.DataFrame:
    """Add maturity from a later re-annotation of the same spots (GSE273952 over GSE175540) to `spot_labels` output.

    Only spots that the old annotation calls TLS and whose maturity it leaves unknown receive a value, so `tls`
    (head `any`) and `excluded` never change and a known maturity is never overwritten. `reannotation` is indexed
    by barcode; spots it does not list stay unknown. Returns a new table.
    """
    value = reannotation.astype(object).fillna("").astype(str).str.strip()
    unknown = set(value) - set(SPOT_TLS) - SPOT_NEGATIVE - SPOT_EXCLUDED
    if unknown:
        raise ValueError(f"unknown re-annotation labels {sorted(unknown)}; add them to labels.SPOT_* first")
    new = value.map(REANNOTATION_MATURITY).astype(float).reindex(old.index)
    target = (old["tls"] == 1) & old["tls_mature"].isna()
    return old.assign(tls_mature=old["tls_mature"].where(~target, new))
