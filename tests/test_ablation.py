"""Helpers of the CV ablations: feature column groups and maturity label views."""

import numpy as np
import pandas as pd

from tls_model import ablation

NAMES = ["gene:A", "gene:B", "gene:HV", "gene:CR2", "gene:BOTH", "sig:TLS", "sig:GC_maturity", "sigpair:TLS*GC_maturity"]
BASE, HVG, GC = ["A", "B"], ["A", "HV", "BOTH"], ["CR2", "BOTH", "B"]


def _kept(variant):
    mask = ablation.variant_columns(NAMES, BASE, HVG, GC, variant)
    return [name for name, keep in zip(NAMES, mask) if keep]


def test_both_keeps_every_column_and_none_drops_everything_new():
    assert _kept("both") == NAMES
    assert _kept("none") == ["gene:A", "gene:B", "sig:TLS"]


def test_gc_keeps_the_gene_set_and_its_genes_but_not_genes_that_only_hvg_added():
    assert _kept("gc") == ["gene:A", "gene:B", "gene:CR2", "gene:BOTH", "sig:TLS", "sig:GC_maturity", "sigpair:TLS*GC_maturity"]


def test_hvg_keeps_the_variable_genes_but_not_the_gene_set():
    assert _kept("hvg") == ["gene:A", "gene:B", "gene:HV", "gene:BOTH", "sig:TLS"]


def test_maturity_view_switches_the_definition_and_can_restrict_the_sources():
    obs = pd.DataFrame({"source": ["U", "U", "G"], "tls_any": [1.0, 1.0, 1.0], "tls_mature": [9.0, 9.0, 9.0],
                        "tls_mature_sfl": [1.0, 0.0, 1.0], "tls_mature_legacy": [1.0, 1.0, np.nan], "tls_three": [0.0] * 3})

    sfl = ablation.maturity_view(obs, "sfl")
    usz_only = ablation.maturity_view(obs, "sfl", sources=["U"])

    assert sfl["tls_mature"].tolist() == [1.0, 0.0, 1.0] and sfl["tls_three"].tolist() == [2.0, 1.0, 2.0]
    assert usz_only["tls_mature"].tolist()[:2] == [1.0, 0.0] and np.isnan(usz_only["tls_mature"].iloc[2])
    assert obs["tls_mature"].tolist() == [9.0, 9.0, 9.0]  # the input is not mutated


def test_sources_with_labels_lists_the_cohorts_a_definition_covers():
    obs = pd.DataFrame({"source": ["U", "U", "G"], "tls_mature_legacy": [1.0, 0.0, np.nan], "tls_mature_sfl": [1.0, 0.0, 1.0]})

    assert ablation.sources_with_labels(obs, "legacy") == ["U"]
    assert ablation.sources_with_labels(obs, "sfl") == ["G", "U"]
