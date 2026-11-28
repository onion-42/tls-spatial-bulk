"""Build `datasets/_templates/sctcr_qc.ipynb` (never hand-write the .ipynb JSON).

    uv run python datasets/_templates/build_sctcr_qc.py

The notebook is written without outputs; `papermill` replaces the cell tagged `parameters`.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "sctcr_qc.ipynb"

TITLE = """# Single-cell TCR / BCR repertoire QC (10x VDJ)

Quality control of one single-cell immune-receptor dataset: productive / full-length / high-confidence contigs,
UMI support and CDR3 length, chain pairing per cell, clonotype expansion and the per-cell table that joins the
repertoire to a gene-expression object. The notebook is executed unchanged on every dataset; only the papermill
parameters differ.

**Input contract.** `contigs_glob` matches 10x `filtered_contig_annotations.csv`-like tables, one file per
sample; the sample id is the file name without its suffixes (or the parent directory for the generic Cell Ranger
file name) and is written to a `sample` column, with `barcode` and `raw_clonotype_id` prefixed by it so they stay
unique across samples. The table needs the Cell Ranger columns `barcode`, `chain`, `cdr3`, `umis`, `productive`,
`full_length`, `high_confidence` and `raw_clonotype_id`. `chain_type` selects the receptor: `"TCR"` (alpha /
beta) or `"BCR"` (light / heavy).

**Outputs.** One table, `<out_dir>/<dataset>_sctcr_qc_summary.tsv`, with one row per sample, and a per-cell table
`<out_dir>/<dataset>_sctcr_per_cell.tsv` ready to join with a gene-expression object. Every figure stays inline.
"""

PARAMETERS = '''dataset = ""  # dataset id, used in titles and in the output file names
contigs_glob = ""  # glob matching 10x filtered_contig_annotations.csv-like files; one file = one sample
chain_type = ""  # "TCR" (alpha / beta) or "BCR" (light / heavy)
out_dir = ""  # directory for the output tables
'''

SETUP = '''from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from tls_model.omicsqc import io, plotting, tcr

missing = [n for n in ("dataset", "contigs_glob", "chain_type", "out_dir") if not str(globals()[n]).strip()]
if missing:
    raise ValueError(f"required parameter(s) not set: {', '.join(missing)}")
spec = tcr.chain_spec(chain_type)  # raises when chain_type is neither "TCR" nor "BCR"

SAMPLE_KEY = io.SAMPLE_OBS
out_path = Path(out_dir)
out_path.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 100
'''

LOAD = '''paths = io.resolve_glob(contigs_glob)
contigs = tcr.validate_contigs(io.read_contig_tables(paths))

print(f"dataset={dataset} chain_type={chain_type} files={len(paths)}")
print(f"{len(contigs)} contigs from {contigs['barcode'].nunique()} barcodes")
print(contigs.groupby(SAMPLE_KEY)["barcode"].nunique().to_string())
contigs.head()
'''

SUMMARY_RAW = '''summary_raw = pd.DataFrame(
    {
        name: tcr.tcr_qc_summary(part, chain_type=chain_type)
        for name, part in contigs.groupby(SAMPLE_KEY, observed=True)
    }
).T
summary_raw.index.name = "sample"
summary_raw.round(1)
'''

FILTER = '''clean = tcr.filter_contigs(contigs, chain_type=chain_type)
print(f"kept {len(clean)} / {len(contigs)} contigs after the productive / full-length / confidence filter")
clean.groupby([SAMPLE_KEY, "chain"]).size().unstack(fill_value=0)
'''

DENSITIES = '''clean_len = clean.assign(cdr3_length=clean["cdr3"].str.len())
plotting.density_by_group(
    clean_len, columns=["umis", "cdr3_length"], groupby="chain", log_x=("umis",)
)
plt.show()
'''

PAIRING = '''pairing = tcr.chain_pairing(clean, chain_type=chain_type)
plotting.tcr_pairing_bar(pairing)
plt.show()
pairing["pairing"].value_counts(normalize=True).mul(100).round(1)
'''

CLONOTYPES = '''sizes = tcr.clonotype_sizes(clean)
plotting.clonotype_size_plot(sizes)
plt.show()
sizes.head(10)
'''

PER_CELL = '''clonotype_per_cell = clean.groupby("barcode")["raw_clonotype_id"].first()
sample_per_cell = clean.groupby("barcode")[SAMPLE_KEY].first()
per_cell = pairing.join(clonotype_per_cell).join(sample_per_cell)
per_cell["clone_size"] = per_cell["raw_clonotype_id"].map(
    sizes.set_index("clonotype_id")["n_cells"]
)

per_cell_file = out_path / f"{dataset}_sctcr_per_cell.tsv"
per_cell.to_csv(per_cell_file, sep="\\t")
print(f"wrote {per_cell_file}")
per_cell.head()
'''

OUTPUTS = '''paired_label = spec.paired_label
summary = summary_raw.copy()
summary.insert(0, "dataset", dataset)
summary.insert(1, "chain_type", chain_type)
summary["n_contigs_kept"] = clean.groupby(SAMPLE_KEY, observed=True).size().reindex(summary.index).fillna(0)
summary["median_umis_per_contig"] = (
    clean.groupby(SAMPLE_KEY, observed=True)["umis"].median().reindex(summary.index)
)
summary["max_clone_size"] = (
    per_cell.groupby(SAMPLE_KEY, observed=True)["clone_size"].max().reindex(summary.index)
)

summary_file = out_path / f"{dataset}_sctcr_qc_summary.tsv"
summary.to_csv(summary_file, sep="\\t")
print(f"paired category used for this receptor: {paired_label}")
print(f"wrote {summary_file}")
summary.round(2)
'''

CELLS = [
    ("md", TITLE),
    ("md", "## Parameters\n\nSet by papermill; the defaults below are empty and only document the names. All four "
           "are required and raise when left empty."),
    ("params", PARAMETERS),
    ("code", SETUP),
    ("md", "## Load the contig tables\n\nOne file is one sample. Check that the expected number of files was "
           "found and that the barcode counts per sample look plausible; a wrong `contigs_glob` shows up here as "
           "a missing sample. Loading also validates that the required Cell Ranger columns are present and "
           "coerces the flag columns to booleans."),
    ("code", LOAD),
    ("md", "## 1. Contig-level QC per sample\n\n`pct_productive` and `pct_full_length` are shares of all contigs "
           "of the sample; the pairing, clonotype and top-clonotype fields are computed on the filtered contigs "
           "(the steps below). A contig that is not productive (out of frame or with a stop codon), not "
           "full-length or not high-confidence cannot encode a receptor or may be a chimeric assembly, so it is "
           "dropped.\n\nExpect most contigs to pass all three flags. A sample well below roughly 80-90 % "
           "productive or full-length had poor VDJ enrichment, degraded RNA or many non-lymphocytes amplified; "
           "its clonotype table is incomplete and biased towards the abundant clones."),
    ("code", SUMMARY_RAW),
    ("code", FILTER),
    ("md", "### UMI support and CDR3 length per chain\n\nDensity of the UMIs supporting each filtered contig (log "
           "axis) and of the CDR3 length in amino acids, one curve per chain. One or two UMIs are exactly what an "
           "ambient transcript from another cell looks like, so a curve piled up at 1-2 means the receptors "
           "cannot be told from background. CDR3 lengths should form one bell per chain around the low teens; a "
           "flat or multi-humped length distribution points at assembly problems, and individual contigs far "
           "outside the bell are usually assembly errors."),
    ("code", DENSITIES),
    ("md", "## 2. Chain pairing\n\nA lymphocyte expresses one of each chain group, and a second copy of the "
           "primary chain is common (up to roughly 30 % of T cells express two alpha chains). Per barcode the "
           "filtered contigs of each group are counted and the cell is labelled accordingly; an orphan is a cell "
           "with only one group, and more than two chains of one group is a `multichain` cell.\n\nThe paired "
           "category should be the largest group. Many orphans mean low capture or degraded RNA, so the clonotype "
           "table is fragmented and the clonotypes are incomplete. Many doubly-paired or `multichain` barcodes "
           "break allelic exclusion and are usually doublets or ambient contigs; cross-check them against the "
           "doublet calls of the matching gene-expression QC."),
    ("code", PAIRING),
    ("md", "## 3. Clonotype expansion\n\nThe 20 largest clonotypes, bar height = number of cells sharing the same "
           "set of CDR3 nucleotide sequences. A few expanded clonotypes on a long tail of singletons is the "
           "expected signature of an antigen-driven response in inflamed tissue, and the long tail shows the "
           "repertoire was sampled broadly. A single clonotype covering most cells points at a cell line, "
           "contamination or a mislabelled sample; a complete absence of expansion where it is expected usually "
           "means that few lymphocytes were captured."),
    ("code", CLONOTYPES),
    ("md", "## 4. Per-cell table\n\nOne row per barcode: the chain counts, the pairing category, the sample, the "
           "first clonotype id of its filtered contigs and the size of that clonotype. This is the table to join "
           "onto the `obs` of the matching gene-expression object, by barcode, so that every clonotype can be "
           "linked to a phenotype. Receptors should then sit on lymphocyte clusters only; contigs on myeloid or "
           "epithelial cells are ambient RNA or doublets."),
    ("code", PER_CELL),
    ("md", "## 5. Output\n\nOne row per sample with the QC metrics of this notebook, written to `out_dir`; every "
           "figure stays inline."),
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
