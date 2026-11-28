"""Collect every model's metrics in every condition into results/model_matrix.tsv (long format, see
`tls_model.model_matrix`) and print the README tables.

    python scripts/build_model_matrix.py                    # every (model, condition) pair must be present
    python scripts/build_model_matrix.py --allow-missing    # partial matrix while runs are still going
    python scripts/build_model_matrix.py --markdown results/model_matrix.md

Reads results/<code>/ of every condition (`scripts/run_conditions.py`). Light: runs anywhere.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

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
log = logging.getLogger("build_model_matrix")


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
    text = readme_tables(matrix)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
