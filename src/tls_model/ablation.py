"""Helpers of the train-only CV ablations (`scripts/cv_ablations.py`): which feature columns belong to the new
features, and maturity labels under either definition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tls_model.features import GC_SIGNATURE
from tls_model.labels import three_class_label

VARIANTS = ("none", "gc", "hvg", "both")  # which of the new features are kept


def variant_columns(names: list[str], base_genes, hvg_genes, gc_genes, variant: str) -> np.ndarray:
    """Columns of the full feature matrix (germinal-centre gene set + robust HVG) that one ablation variant keeps.

    base_genes: the gene set without the new features. A gene outside it is in the matrix only because of the HVG
    list, the gene set, or both; it stays when at least one of its reasons is kept. Columns built from the gene-set
    score (`sig:` / `sigpair:` carrying its name) stay only with the gene set."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known: {VARIANTS}")
    base, hvg, gc = set(base_genes), set(hvg_genes), set(gc_genes)
    keep_gc, keep_hvg = variant in ("gc", "both"), variant in ("hvg", "both")
    keep = np.ones(len(names), dtype=bool)
    for i, name in enumerate(names):
        if name.startswith("gene:"):
            gene = name.removeprefix("gene:")
            keep[i] = gene in base or (keep_hvg and gene in hvg) or (keep_gc and gene in gc)
        elif GC_SIGNATURE in name:
            keep[i] = keep_gc
    return keep


def maturity_view(obs: pd.DataFrame, definition: str, sources=None) -> pd.DataFrame:
    """A copy of the unit table whose maturity label follows `definition` (sfl / legacy); with `sources`, the label
    is kept only for units of those sources (the others become unknown)."""
    mature = obs[f"tls_mature_{definition}"].to_numpy(dtype=float).copy()
    if sources is not None:
        mature[~obs["source"].isin(list(sources)).to_numpy()] = np.nan
    return obs.assign(tls_mature=mature, tls_three=three_class_label(obs["tls_any"].to_numpy(dtype=float), mature))


def sources_with_labels(obs: pd.DataFrame, definition: str) -> list[str]:
    """Sources that carry at least one maturity label under `definition`."""
    known = obs[f"tls_mature_{definition}"].notna().to_numpy()
    return sorted(obs.loc[known, "source"].astype(str).unique())
