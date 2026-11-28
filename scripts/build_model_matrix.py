"""Collect every model's metrics in every condition into results/model_matrix.tsv (long format, see
`tls_model.model_matrix`) and print the README tables.

    python scripts/build_model_matrix.py                    # every (model, condition) pair must be present
    python scripts/build_model_matrix.py --allow-missing    # partial matrix while runs are still going
    python scripts/build_model_matrix.py --markdown results/model_matrix.md
    python scripts/build_model_matrix.py --readme           # also refresh the generated block of README.md

Also writes results/condition_summary.tsv: per condition the settings, the number of genes (after QC the share of
spots with a gene is counted on the QC-passed spots, so the gene set can move a little), the new genes, the units.

Reads results/<code>/ of every condition (`scripts/run_conditions.py`). Light: runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tls_model import conditions, model_matrix  # noqa: E402

FAMILIES = ("logreg", "lgbm", "pca_logreg", "tabpfn", "lightautoml")
# README views: (title, head, split, block, rows, labels). Maturity is compared under one definition (SFL) and on
# the QC-passed rows, so that the columns differ by the training condition only.
VIEWS = (
    ("Head any, CV on train spots", "any", "cv", model_matrix.CV_BLOCK, "all", "condition"),
    ("Head any, test: Visium spots", "any", "test", "visium:spots", "qc_pass", "condition"),
    ("Head any, test: bulk TCGA (pathologist labels)", "any", "test", "bulk:all", "all", "condition"),
    ("Head any, holdout: Visium spots", "any", "ood", "visium:spots", "qc_pass", "condition"),
    ("Head any, holdout: bulk", "any", "ood", "bulk:all", "all", "condition"),
    ("Head mature, CV on train spots (each condition's own labels)", "mature", "cv", model_matrix.CV_BLOCK, "all", "condition"),
    ("Head mature (mature = SFL), test: Visium spots", "mature", "test", "visium:spots", "qc_pass", "sfl"),
    ("Head mature (mature = SFL), holdout: Visium spots", "mature", "ood", "visium:spots", "qc_pass", "sfl"),
    ("Head mature, holdout: bulk", "mature", "ood", "bulk:all", "all", "condition"),
)
README_START, README_END = "<!-- model-matrix:start -->", "<!-- model-matrix:end -->"
log = logging.getLogger("build_model_matrix")


def condition_summary(root: Path) -> pd.DataFrame:
    """Settings and sizes of every condition that has a unit table (from its config and meta.json)."""
    rows = []
    for code in conditions.CONDITIONS:
        config = root / "results" / code / "config.yaml"
        if not config.exists():
            continue
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        meta_path = root / cfg["paths"]["processed"] / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        rows.append({"condition": code, "filter_spots": cfg["qc"]["filter_spots"], "maturity": cfg["labels"]["maturity"],
                     "gc_signature": cfg["features"]["gc_signature"], "n_hvg": cfg["features"]["n_hvg"],
                     "label_penalty": cfg["distill"]["label_penalty"], "genes": len(meta.get("genes", [])) or None,
                     "new_hvg_genes": meta.get("n_hvg_new"), "signatures": len(meta.get("signatures", {})) or None})
    return pd.DataFrame(rows)


def qc_line(root: Path) -> str:
    """One sentence: what spot QC removes per Visium source (results/visium_qc.tsv, notebook 01)."""
    path = root / "results" / "visium_qc.tsv"
    if not path.exists():
        return ""
    qc = pd.read_csv(path, sep="\t")
    if "spots_dropped" not in qc:
        return ""
    by = qc.groupby("source")[["spots", "spots_dropped", "tls_spots", "tls_spots_dropped"]].sum()
    parts = [f"{source}: {row.spots_dropped:,} of {row.spots:,} spots ({100 * row.spots_dropped / row.spots:.1f} %), "
             f"{row.tls_spots_dropped:,} of {row.tls_spots:,} TLS spots" for source, row in by.iterrows()]
    low = qc.loc[qc["low_depth"].astype(bool), "section"].tolist()
    return "Spot QC removes — " + "; ".join(parts) + f". Low-depth sections (kept, flagged): {', '.join(low) or 'none'}."


def refresh_readme(readme: Path, body: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ValueError(f"{readme.name} has no {README_START} ... {README_END} block")
    head, rest = text.split(README_START, 1)
    readme.write_text(f"{head}{README_START}\n{body}\n{README_END}{rest.split(README_END, 1)[1]}", encoding="utf-8")


def readme_tables(matrix) -> str:
    codes = list(conditions.CONDITIONS)
    parts = []
    for title, head, split, block, rows, labels in VIEWS:
        table = model_matrix.markdown(matrix, head, split, block, rows, labels, conditions=codes)
        if len(table.splitlines()) > 2:
            parts.append(f"**{title}** (rows: `{rows}`, labels: `{labels}`)\n\n{table}")
    return "\n\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-missing", action="store_true", help="write a partial matrix instead of failing")
    parser.add_argument("--markdown", type=Path, help="also write the README tables to this file")
    parser.add_argument("--readme", action="store_true", help="replace the generated block of README.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    results = ROOT / "results"
    try:
        matrix = model_matrix.build(results, list(conditions.CONDITIONS), FAMILIES, allow_missing=args.allow_missing)
    except ValueError as error:
        log.error("%s", error)
        return 1
    matrix.to_csv(results / "model_matrix.tsv", sep="\t", index=False, float_format="%.4f")
    log.info("wrote results/model_matrix.tsv: %d rows, %d models, conditions %s", len(matrix), matrix["model"].nunique(),
             sorted(matrix["condition"].unique()))
    summary = condition_summary(ROOT)
    summary.to_csv(results / "condition_summary.tsv", sep="\t", index=False)
    text = readme_tables(matrix) + "\n" + qc_line(ROOT) + "\n\n**Conditions** (`results/condition_summary.tsv`)\n\n" \
        + model_matrix.frame_markdown(summary) + "\n"
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    if args.readme:
        refresh_readme(ROOT / "README.md", text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
