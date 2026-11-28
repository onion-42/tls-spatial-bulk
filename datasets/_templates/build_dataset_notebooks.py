"""Write the dataset-specific notebooks (`datasets/<name>/01_download.ipynb`, `02_annotations.ipynb`) from the cell
sources in `datasets/_templates/dataset_cells/<name>.py`, without outputs; a notebook whose cells did not change is left as it is (outputs kept). The notebooks are then executed in place
by `scripts/run_dataset_notebooks.py`, and the executed copies are the ones kept in the repository.

    python datasets/_templates/build_dataset_notebooks.py [name ...]

A cell source file defines `NOTEBOOKS = {"01_download": [...], "02_annotations": [...]}`; a cell is `("md", text)`
or `("code", text)`. Editing a notebook = editing its cell source file and running this script again.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent
# First code cell of every dataset notebook: the driver runs notebooks from the repository root.
SETUP = '''from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
assert (ROOT / "pyproject.toml").exists(), "run from the repository root (scripts/run_dataset_notebooks.py does)"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)'''


def _sources(notebook) -> list[tuple[str, str]]:
    return [(cell.cell_type, cell.source) for cell in notebook.cells]


def build(name: str) -> list[Path]:
    cells_by_notebook = runpy.run_path(str(HERE / "dataset_cells" / f"{name}.py"))["NOTEBOOKS"]
    written = []
    for stem, cells in cells_by_notebook.items():
        notebook = nbformat.v4.new_notebook()
        notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        notebook.cells = [nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
                          for kind, text in [cells[0], ("code", SETUP), *cells[1:]]]
        nbformat.validate(notebook)
        path = DATASETS / name / f"{stem}.ipynb"
        if path.exists() and _sources(nbformat.read(path, as_version=4)) == _sources(notebook):
            continue  # unchanged: keep the executed copy and its outputs
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, path)
        written.append(path)
    return written


def main(names: list[str]) -> int:
    names = names or sorted(path.stem for path in (HERE / "dataset_cells").glob("*.py"))
    for name in names:
        for path in build(name):
            print("wrote", path.relative_to(DATASETS.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
