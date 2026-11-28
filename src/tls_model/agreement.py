"""Agreement between the TLS label sources of the bulk cohorts (per patient): our pathologist, HookNet-TLS manual
annotation, the HookNet-TLS CNN runs and the pan-cancer atlas (H&E AI, Table S7). Raw agreement and Cohen's kappa."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from tls_model.labels import ATLAS_METHOD, BULK_STATUS, IMMATURE, MATURE

MATURITY = {MATURE: 1.0, IMMATURE: 0.0}
COLUMNS = ["source_a", "source_b", "n", "agree", "kappa", "pos_a", "pos_b"]


def source_tables(long: pd.DataFrame, atlas: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(any TLS, maturity) tables: index (cohort, patient_id), one column per label source, values 0 / 1 / NaN.

    long: the long label table (one row per patient and method). atlas: e_tls / p_tls / s_tls by patient_id; its
    column is ATLAS_METHOD. Maturity is defined among TLS-positive patients only: the atlas calls a patient mature
    when it has at least one secondary follicle-like TLS."""
    rows = long[~long["excluded"].astype(bool)]
    key = ["cohort", "patient_id"]
    any_tls = rows.assign(value=rows["TLS_status"].map(BULK_STATUS)).pivot_table(
        index=key, columns="method", values="value", aggfunc="max", dropna=False)
    mature = rows.assign(value=rows["maturity_status"].map(MATURITY)).pivot_table(
        index=key, columns="method", values="value", aggfunc="max", dropna=False)
    any_tls.columns.name = mature.columns.name = None
    assert mature.index.equals(any_tls.index), "both pivots come from the same rows"
    if atlas is not None:
        counts = atlas[~atlas.index.duplicated()].reindex(any_tls.index.get_level_values("patient_id"))
        known = counts.notna().all(axis=1).to_numpy()
        total, s_tls = counts.sum(axis=1).to_numpy(), counts["s_tls"].to_numpy()
        any_tls[ATLAS_METHOD] = np.where(known, (total > 0).astype(float), np.nan)
        mature[ATLAS_METHOD] = np.where(known & (total > 0), (s_tls > 0).astype(float), np.nan)
    return any_tls, mature.dropna(how="all")


def pairwise_agreement(wide: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """Every pair of columns of `wide` (0 / 1 / NaN) on the rows where both are known: n, raw agreement, Cohen's
    kappa (NaN when a source is constant there) and the positives of each source. Pairs with n < min_n are skipped."""
    out = []
    for a, b in combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        if len(both) < min_n:
            continue
        x, y = both[a].to_numpy(dtype=int), both[b].to_numpy(dtype=int)
        varied = len(set(x)) > 1 and len(set(y)) > 1
        out.append({"source_a": a, "source_b": b, "n": len(both), "agree": float((x == y).mean()),
                    "kappa": float(cohen_kappa_score(x, y)) if varied else float("nan"),
                    "pos_a": int(x.sum()), "pos_b": int(y.sum())})
    return pd.DataFrame(out, columns=COLUMNS)
