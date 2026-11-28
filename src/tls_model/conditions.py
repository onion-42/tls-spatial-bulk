"""The conditions of the "models x conditions" comparison: one chain, each step changes one thing.

    base             no spot QC filter, maturity labels as before 2026-11, no new features, plain self-distillation
    qc               + spots that fail QC are removed
    qc_sfl           + mature = secondary follicle-like TLS (with the CD21 / CD23 re-annotation)
    qc_sfl_feat      + germinal-centre gene set and robust highly variable genes
    qc_sfl_feat_pen  + hard-label penalty in the student loss

Cohort roles, splits and every other setting are the ones of config.yaml in all conditions. Every condition has its
own processed data, models and results (`data/processed_<code>`, `models/<code>`, `results/<code>`).
"""

from __future__ import annotations

import copy

CONDITIONS: dict[str, dict[str, object]] = {
    "base": {"qc.filter_spots": False, "labels.maturity": "legacy", "features.gc_signature": False,
             "features.n_hvg": 0, "distill.label_penalty": 0.0},
    "qc": {"qc.filter_spots": True, "labels.maturity": "legacy", "features.gc_signature": False,
           "features.n_hvg": 0, "distill.label_penalty": 0.0},
    "qc_sfl": {"qc.filter_spots": True, "labels.maturity": "sfl", "features.gc_signature": False,
               "features.n_hvg": 0, "distill.label_penalty": 0.0},
    "qc_sfl_feat": {"qc.filter_spots": True, "labels.maturity": "sfl", "features.gc_signature": True,
                    "features.n_hvg": 500, "distill.label_penalty": 0.0},
    "qc_sfl_feat_pen": {"qc.filter_spots": True, "labels.maturity": "sfl", "features.gc_signature": True,
                        "features.n_hvg": 500, "distill.label_penalty": 1.0},
}
# Paths that are separate per condition: key in `paths` -> how the condition code is attached.
CONDITION_PATHS = {"processed": "{base}_{code}", "results": "{base}/{code}", "models": "{base}/{code}"}
PATH_DEFAULTS = {"processed": "data/processed", "results": "results", "models": "models"}


def condition_config(cfg: dict, code: str) -> dict:
    """A copy of the config with the settings and the paths of one condition."""
    if code not in CONDITIONS:
        raise KeyError(f"unknown condition {code!r}; known: {list(CONDITIONS)}")
    out = copy.deepcopy(cfg)
    for dotted, value in CONDITIONS[code].items():
        section, key = dotted.split(".")
        out.setdefault(section, {})[key] = value
    paths = out.setdefault("paths", {})
    for key, pattern in CONDITION_PATHS.items():
        paths[key] = pattern.format(base=cfg.get("paths", {}).get(key, PATH_DEFAULTS[key]), code=code)
    return out
