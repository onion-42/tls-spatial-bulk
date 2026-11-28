"""Build `datasets/_templates/spatial_qc.ipynb` (never hand-write the .ipynb JSON).

    uv run python datasets/_templates/build_spatial_qc.py

The notebook is written without outputs; `papermill` replaces the cell tagged `parameters`.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "spatial_qc.ipynb"

TITLE = """# Spatial QC of a section collection

Label-free quality control of one spatial dataset: depth and detected genes per spot, the share of spots that fail
the QC threshold, the spatial distribution of both, label counts before and after QC, and a pseudo-bulk PCA of the
sections. The notebook is executed unchanged on every dataset; only the papermill parameters differ.

**Input contract.** A directory with one `.h5ad` per section. `X` = raw counts (spots x genes, in-tissue spots
only), `var_names` = gene symbols. Optional: a label column in `obs` (categorical / string; empty or NaN = no
label), `obsm["spatial"]` (x, y) and `obs["excluded"]` (bool; such spots are counted separately and left out of
the label counts).

**Outputs.** Two tables in `out_dir` (`<dataset>_spatial_qc_sections.tsv` and, with labels,
`<dataset>_spatial_qc_labels.tsv`); every figure stays inline.
"""

PARAMETERS = '''dataset = ""  # dataset id, used in the output file names
h5ad_dir = ""  # directory with one .h5ad per section
pattern = "*.h5ad"  # glob inside h5ad_dir, e.g. to pick one cohort out of a shared directory
label_column = ""  # obs column with the spot label; leave empty to skip the label section
min_genes = 200  # spot QC threshold: a spot passes with at least this many detected genes
low_depth_median_umi = 1000  # a section with a lower median UMI per spot is flagged low_depth
out_dir = ""  # directory for the two TSV tables
'''

SETUP = '''from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tls_model import qc_spatial

for name in ("dataset", "h5ad_dir", "out_dir"):
    if not str(globals()[name]).strip():
        raise ValueError(f"parameter {name!r} is required and was not set")

h5ad_path = Path(h5ad_dir)
out_path = Path(out_dir)
out_path.mkdir(parents=True, exist_ok=True)
'''

LOAD = '''sections = qc_spatial.load_sections(h5ad_path, pattern)
spots = {name: qc_spatial.spot_table(section, min_genes) for name, section in sections.items()}

print(f"dataset={dataset} sections={len(sections)} dir={h5ad_path} pattern={pattern}")
print(f"min_genes={min_genes} low_depth_median_umi={low_depth_median_umi} label_column={label_column or '(none)'}")
print(pd.Series({name: section.n_obs for name, section in sections.items()}, name="spots").to_string())
'''

METRICS = '''metrics = pd.DataFrame(
    [qc_spatial.section_metrics(name, section, min_genes, low_depth_median_umi) for name, section in sections.items()]
).sort_values("median_umi")
low_depth = metrics.loc[metrics["low_depth"], "section"].tolist()

print(f"low-depth sections ({len(low_depth)}): {', '.join(low_depth) if low_depth else 'none'}")
metrics
'''

DISTRIBUTIONS = '''def _hist(axis, values, threshold, title, xlabel):
    positive = values[values > 0]
    if len(positive):
        axis.hist(positive, bins=np.logspace(np.log10(positive.min()), np.log10(positive.max()) + 1e-9, 40))
    axis.set_xscale("log")
    if threshold:
        axis.axvline(threshold, color="crimson", linestyle="--", linewidth=1)
    axis.set_title(title, fontsize=8)
    axis.set_xlabel(xlabel, fontsize=7)
    axis.tick_params(labelsize=6)


names = list(sections)
figure, axes = plt.subplots(len(names), 3, figsize=(9, 1.9 * len(names)), squeeze=False)
for row, name in enumerate(names):
    table = spots[name]
    _hist(axes[row][0], table["n_umi"].to_numpy(), low_depth_median_umi, f"{name}: UMI per spot", "UMI")
    _hist(axes[row][1], table["n_genes"].to_numpy(), min_genes, f"{name}: genes per spot", "genes")
    mt = table["mt_share"].dropna().to_numpy()
    if len(mt):
        axes[row][2].hist(mt, bins=30)
        axes[row][2].set_title(f"{name}: MT share", fontsize=8)
    else:
        axes[row][2].set_title(f"{name}: no MT genes in the panel", fontsize=8)
        axes[row][2].set_axis_off()
    axes[row][2].tick_params(labelsize=6)
figure.tight_layout()
plt.show()
'''

MAPS = '''MAX_MAPS = 12
with_coordinates = [name for name in sections if "spatial" in sections[name].obsm]
drawn = with_coordinates[:MAX_MAPS]

if not with_coordinates:
    print("skipped: no section carries obsm['spatial']")
else:
    print(f"{len(drawn)} of {len(sections)} sections drawn; {len(sections) - len(drawn)} skipped "
          f"(no coordinates or above the limit of {MAX_MAPS})")
    figure, axes = plt.subplots(len(drawn), 2, figsize=(7, 3.2 * len(drawn)), squeeze=False)
    for row, name in enumerate(drawn):
        coordinates = np.asarray(sections[name].obsm["spatial"], dtype=float)
        for column, field in enumerate(("n_umi", "n_genes")):
            axis = axes[row][column]
            points = axis.scatter(coordinates[:, 0], coordinates[:, 1], c=spots[name][field].to_numpy(), s=4)
            axis.set_title(f"{name}: {field}", fontsize=8)
            axis.set_aspect("equal")
            axis.invert_yaxis()
            axis.set_axis_off()
            figure.colorbar(points, ax=axis, fraction=0.04)
    figure.tight_layout()
    plt.show()
'''

DROPPED = '''figure, axis = plt.subplots(figsize=(max(4, 0.4 * len(metrics)), 3))
colors = ["crimson" if flag else "steelblue" for flag in metrics["low_depth"]]
axis.bar(metrics["section"], metrics["share_dropped"].fillna(0.0), color=colors)
axis.set_ylabel(f"share of spots with < {min_genes} genes")
axis.set_xlabel("section (red = low depth)")
axis.tick_params(axis="x", rotation=90, labelsize=7)
figure.tight_layout()
plt.show()
'''

LABELS = '''labels = pd.DataFrame()
if not label_column:
    print("skipped: no label_column was given")
else:
    per_section = []
    for name, section in sections.items():
        table = qc_spatial.label_counts(section, spots[name], label_column)
        per_section.append(table.assign(section=name))
    labels = pd.concat(per_section, ignore_index=True)[["section", "label", "before", "after"]]
    total = labels.groupby("label", as_index=False)[["before", "after"]].sum()
    print("all sections:")
    print(total.to_string(index=False))
    display(labels.pivot(index="section", columns="label", values="after").fillna(0).astype(int))
'''

PCA = '''before = qc_spatial.pseudobulk(sections)
after = qc_spatial.pseudobulk(sections, {n: spots[n]["qc_pass"].to_numpy(dtype=bool) for n in sections})
pcs_before, pcs_after = qc_spatial.pseudobulk_pca(before), qc_spatial.pseudobulk_pca(after)

if pcs_before.empty:
    print(f"skipped: a PCA needs at least 3 sections, the dataset has {len(sections)}")
else:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=False)
    for axis, pcs, title in ((axes[0], pcs_before, "before QC"), (axes[1], pcs_after, "after QC")):
        flagged = pcs.index.isin(low_depth)
        axis.scatter(pcs.loc[~flagged, "PC1"], pcs.loc[~flagged, "PC2"], color="steelblue", label="section")
        axis.scatter(pcs.loc[flagged, "PC1"], pcs.loc[flagged, "PC2"], color="crimson", label="low depth")
        for name, row in pcs.iterrows():
            axis.annotate(name, (row["PC1"], row["PC2"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        axis.set_title(f"pseudo-bulk PCA, {title}", fontsize=9)
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
        axis.legend(fontsize=7)
    figure.tight_layout()
    plt.show()
'''

OUTPUTS = '''sections_path = out_path / f"{dataset}_spatial_qc_sections.tsv"
metrics.to_csv(sections_path, sep="\\t", index=False)
print(f"wrote {sections_path}")

if not labels.empty:
    labels_path = out_path / f"{dataset}_spatial_qc_labels.tsv"
    labels.to_csv(labels_path, sep="\\t", index=False)
    print(f"wrote {labels_path}")
else:
    print("no label table written (no label_column)")
'''

CELLS = [
    ("md", TITLE),
    ("md", "## Parameters\n\nSet by papermill; the defaults below only document the types. `dataset`, `h5ad_dir` "
           "and `out_dir` have no usable default and raise when they are left empty."),
    ("params", PARAMETERS),
    ("code", SETUP),
    ("md", "## 1. Sections found and settings used\n\nCheck that the expected number of sections was found and that "
           "the thresholds are the ones you intended; a wrong `pattern` shows up here as a missing section."),
    ("code", LOAD),
    ("md", "## 2. Per-section metrics\n\nSorted by median UMI, so the shallowest sections come first. Look for "
           "sections with a high `share_dropped` or a `low_depth` flag: they carry little signal and are candidates "
           "for exclusion. A high `median_mt_share` points at degraded tissue."),
    ("code", METRICS),
    ("md", "## 3. Distributions per section\n\nUMI and detected genes per spot on a log axis, the QC thresholds as "
           "dashed lines. A healthy section is unimodal and well to the right of the line; a second peak at the left "
           "edge means a large population of empty or damaged spots. MT share is shown only when the panel contains "
           "MT- genes (probe-based FFPE panels usually do not)."),
    ("code", DISTRIBUTIONS),
    ("md", "## 4. Spatial maps\n\nUMI and detected genes in tissue coordinates. Look for gradients, stripes or a "
           "low-depth edge: a technical artefact appears as structure that does not follow the tissue."),
    ("code", MAPS),
    ("md", "## 5. Share of spots below the threshold\n\nOne bar per section; red marks the low-depth sections. A "
           "section that loses a large share of its spots will contribute few units downstream."),
    ("code", DROPPED),
    ("md", "## 6. Spots per label before and after QC\n\nOnly with a `label_column`. Compare `before` and `after`: a "
           "label that loses much more than the others is systematically in low-depth tissue, which biases every "
           "model trained on the QC-passed spots."),
    ("code", LABELS),
    ("md", "## 7. Pseudo-bulk PCA of the sections\n\nOne point per section, counts summed over its spots, CPM and "
           "log1p. Sections that separate here differ globally (protocol, batch, tissue); low-depth sections are "
           "marked and often sit apart before QC. Compare the two panels: QC should not move the sections much."),
    ("code", PCA),
    ("md", "## 8. Outputs\n\nThe two tables, written to `out_dir`. Everything else stays inline in this notebook."),
    ("code", OUTPUTS),
]


def build() -> Path:
    cells = []
    for kind, source in CELLS:
        if kind == "md":
            cells.append(new_markdown_cell(source.strip()))
        elif kind == "params":
            cell = new_code_cell(source.strip())
            cell.metadata["tags"] = ["parameters"]
            cells.append(cell)
        else:
            cells.append(new_code_cell(source.strip()))
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbformat.write(notebook, OUT)
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
