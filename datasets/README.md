# Datasets

One folder per dataset. The notebooks that are specific to a dataset live in its folder; the QC notebooks are
shared templates that are executed unchanged with papermill parameters.

## Layout of a dataset folder

```
datasets/<name>/
  01_download.ipynb      # optional: fetch the raw files (executed in place)
  02_annotations.ipynb   # optional: build labels / section h5ad files (executed in place)
  dataset.yaml           # optional: which templates to run with which parameters
  03_qc_spatial.ipynb    # executed copy of a template, written by the driver
```

Folder names starting with `_` are not datasets (`_templates/` holds the templates and their builder scripts).

`dataset.yaml`:

```yaml
qc:
  - template: spatial_qc            # datasets/_templates/<template>.ipynb
    output: 03_qc_spatial.ipynb     # executed copy, written into the dataset folder
    parameters:
      dataset: demo
      h5ad_dir: data/external/demo/h5ad
      label_column: tls_label
      out_dir: results/datasets/demo
```

Every notebook runs with the repository root as working directory, so relative paths in `parameters` are relative
to the root.

## Running the driver

```bash
uv run --with papermill python scripts/run_dataset_notebooks.py                 # every dataset
uv run --with papermill python scripts/run_dataset_notebooks.py connected_cohorts
uv run --with papermill python scripts/run_dataset_notebooks.py --only qc --force
```

Per dataset the driver runs `01_download.ipynb`, then `02_annotations.ipynb`, then every `qc` entry. A failing step
stops the later steps of that dataset only; the run log is `results/dataset_notebooks.log` and the exit code is 1
when anything failed. A step is skipped when its output exists and is newer than its template (for `01` / `02`:
when every code cell is executed), unless `--force` is given. `--only {download,annotations,qc}` restricts the kind
of step.

## Templates

Templates are built with `nbformat` by `datasets/_templates/build_<name>.py` and committed without outputs. Edit
the builder, not the `.ipynb`.

### `spatial_qc`

Label-free spot QC of a collection of spatial sections.

Input contract: a directory with one `.h5ad` per section. `X` = raw counts (spots x genes, in-tissue spots only),
`var_names` = gene symbols. Optional: a label column in `obs` (categorical / string; empty or NaN = no label),
`obsm["spatial"]` (x, y) and `obs["excluded"]` (bool; such spots are counted separately and left out of the label
counts).

| parameter | default | meaning |
| --- | --- | --- |
| `dataset` | — (required) | dataset id, used in the output file names |
| `h5ad_dir` | — (required) | directory with the section `.h5ad` files |
| `pattern` | `*.h5ad` | glob inside `h5ad_dir`, e.g. to pick one cohort out of a shared directory |
| `label_column` | `""` | `obs` column with the spot label; empty = no label section |
| `min_genes` | `200` | spot QC threshold (`tls_model.qc.spot_qc`) |
| `low_depth_median_umi` | `1000` | a section with a lower median UMI per spot is flagged `low_depth` |
| `out_dir` | — (required) | directory for the two output tables |

Outputs: `<out_dir>/<dataset>_spatial_qc_sections.tsv` and, when `label_column` is set,
`<out_dir>/<dataset>_spatial_qc_labels.tsv`. Every figure stays inline in the executed notebook.

## `connected_cohorts`

The four Visium cohorts already in the project (GSE175540, USZ, GSE273952, GSE351843). They share the h5ad
directory `data/visium/h5ad` built by `uv run python -m tls_model.io_visium`, so each cohort is selected by a
file-name pattern; the raw spot label is `obs["label_raw"]`.
