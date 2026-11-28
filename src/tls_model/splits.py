"""Patient-grouped splits, roles, CV folds and sample weights.

Bulk: OOD cohorts are locked ("ood"). Every other cohort: 80/20 by patient, stratified by TLS status;
only patients with a pathologist label, or an atlas-table row (scored apart), can be in test (CNN labels are
train-only). The cohorts of the first release are drawn first from one shared random stream, also when one of them
is a holdout cohort today, so their test patients never move when cohorts are added; every other cohort has its own
stream.
Visium: OOD sources are locked ("ood"); of the rest ~25% of patients are held out, stratified by data source
and TLS presence.
Roles layer on the split: train = Visium train units (gold training), distill = bulk train units of the
self-distilled cohorts (teacher pseudo-labels only), test = every test unit, holdout = every OOD unit.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _stratified_pick(keys: pd.DataFrame, strata: list[str], test_frac: float, rng) -> set:
    """Pick ~test_frac of the rows of `keys` (one row per patient) inside every stratum."""
    picked = set()
    for _, group in keys.groupby(strata, sort=True):
        n_test = int(round(len(group) * test_frac))
        picked |= set(rng.permutation(group["patient"].to_numpy())[:n_test])
    return picked


TEST_ELIGIBLE = ("pathologist", "atlas")  # label sources whose patients may be drawn into test


def _eligible_patients(obs: pd.DataFrame) -> pd.DataFrame:
    """One row per patient that may be drawn into test: patient, cohort, tls."""
    patients = (
        obs.assign(can_test=obs["label_source"].isin(TEST_ELIGIBLE))
        .groupby("patient")
        .agg(cohort=("cohort", "first"), tls=("tls_any", "max"), can_test=("can_test", "any"))
        .reset_index()
    )
    return patients[patients["can_test"]]


def _test_patients(obs: pd.DataFrame, ood_cohorts, test_frac: float, seed: int, first_release) -> tuple[set, set]:
    """(test patients, test pick of the first-release cohorts incl. the ones that are OOD today)."""
    ood = set(ood_cohorts)
    if first_release is None:  # one shared stream over every non-OOD cohort
        picked = _stratified_pick(_eligible_patients(obs[~obs["cohort"].isin(ood)]), ["cohort", "tls"], test_frac,
                                  np.random.default_rng(seed))
        return picked, picked
    first = obs["cohort"].isin(first_release)
    release_pick = _stratified_pick(_eligible_patients(obs[first]), ["cohort", "tls"], test_frac,
                                    np.random.default_rng(seed))
    picked = set(release_pick)
    for cohort in sorted(set(obs.loc[~first, "cohort"]) - ood):
        rng = np.random.default_rng([seed, zlib.crc32(str(cohort).encode())])
        picked |= _stratified_pick(_eligible_patients(obs[obs["cohort"] == cohort]), ["cohort", "tls"], test_frac, rng)
    return picked, release_pick


def split_bulk(obs: pd.DataFrame, ood_cohorts, test_frac: float, seed: int, first_release=None) -> pd.Series:
    """'train' / 'test' / 'ood' per sample. `first_release` (config `split.first_release`) lists the cohorts whose
    test patients are pinned: see the module docstring. None = every non-OOD cohort shares one stream."""
    picked, _ = _test_patients(obs, ood_cohorts, test_frac, seed, first_release)
    split = pd.Series("train", index=obs.index)
    split[obs["patient"].isin(picked)] = "test"
    split[obs["cohort"].isin(ood_cohorts)] = "ood"
    return split


def first_release_test(obs: pd.DataFrame, test_frac: float, seed: int, first_release) -> pd.Series:
    """True for the samples the first release held out as test, whatever their cohort's role is today (a model of
    the first release may only be scored on these rows of a cohort it was distilled on)."""
    _, release_pick = _test_patients(obs, (), test_frac, seed, first_release)
    return obs["patient"].isin(release_pick) & obs["cohort"].isin(first_release or [])


def split_visium(patients: pd.DataFrame, test_frac: float, seed: int, ood_sources=()) -> pd.Series:
    """patients: one row per patient with columns patient, source, has_tls. Returns split per row."""
    rng = np.random.default_rng(seed)
    is_ood = patients["source"].isin(ood_sources)
    test_patients = _stratified_pick(patients[~is_ood], ["source", "has_tls"], test_frac, rng)
    split = pd.Series(np.where(patients["patient"].isin(test_patients), "test", "train"), index=patients.index)
    split[is_ood] = "ood"
    return split


ROLES = ("train", "distill", "test", "holdout")


def roles(obs: pd.DataFrame, distill_cohorts) -> pd.Series:
    """Role per unit from kind, cohort and split; a bulk train cohort that is not distilled is an error."""
    split = obs["split"].astype(str)
    is_bulk = (obs["kind"] == "bulk").to_numpy()
    role = pd.Series("", index=obs.index, dtype=object)
    role[(split == "ood").to_numpy()] = "holdout"
    role[(split == "test").to_numpy()] = "test"
    is_train = (split == "train").to_numpy()
    role[is_train & ~is_bulk] = "train"
    role[is_train & is_bulk & obs["cohort"].isin(distill_cohorts).to_numpy()] = "distill"
    stray = sorted(obs.loc[(role == "").to_numpy(), "cohort"].astype(str).unique())
    if stray:
        raise ValueError(f"bulk train cohorts {stray} are neither distilled nor held out: add them to "
                         "cohorts.distill or cohorts.ood")
    return role


def cv_folds(groups: np.ndarray, y: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    folds = np.full(len(groups), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(groups)), y, groups)):
        folds[test_idx] = fold
    return folds


def balanced_weights(kind: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Every kind (bulk / visium) gets equal total weight; inside a kind every group does. Mean weight = 1."""
    frame = pd.DataFrame({"kind": kind, "group": group})
    n_groups = frame.groupby("kind")["group"].transform("nunique")
    group_size = frame.groupby(["kind", "group"])["group"].transform("size")
    w = 1.0 / (n_groups * group_size)
    return (w / w.mean()).to_numpy()
