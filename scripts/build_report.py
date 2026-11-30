"""Build the report from results/ (PNG figures embedded as base64) + per-sample inputs of report_data.py.

report.html       public: the per-sample UMAP shows only cohorts whose data-use terms allow it (RND_USE = Allowed).
report_full.html  local (gitignored): every cohort.
Usage: uv run python scripts/build_report.py [--full]   (from the repo root)
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
RES, FIG, ICI = ROOT / "results", ROOT / "results" / "figures", ROOT / "results" / "ici"
IS_FULL = "--full" in sys.argv[1:]
OUT = ROOT / ("report_full.html" if IS_FULL else "report.html")
PRIVATE = ROOT / "data" / "private" / "report"  # per-sample inputs from report_data.py (no sample ids)
OURS = "TLS model (ours)"


def tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def ci(est, lo, hi, digits=3) -> str:
    if pd.isna(est):
        return "–"
    return f"{est:.{digits}f} <span class=ci>[{lo:.{digits}f}, {hi:.{digits}f}]</span>"


def table(df: pd.DataFrame, caption: str = "", index: bool = False) -> str:
    """DataFrame -> HTML. Cells are escaped here unless they were built by ci() / mark()."""
    def cell(v):
        if isinstance(v, str) and ("<span" in v or "<b>" in v):
            return v
        if isinstance(v, float):
            return "–" if pd.isna(v) else (f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}")
        return html.escape(str(v))

    df = df.reset_index() if index else df
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div class=tw><table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figure(name: str, caption: str) -> str:
    data = base64.b64encode((FIG / name).read_bytes()).decode()
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}" loading="lazy">'
            f"<figcaption><b>{name}</b> · {caption}</figcaption></figure>")


def metric_rows(df: pd.DataFrame, head: str) -> pd.DataFrame:
    t = df[df["head"] == head]
    return pd.DataFrame({
        "evaluation": t["split"], "block": t["block"], "n": t["n"].astype("Int64"), "TLS+": t["n_pos"].astype("Int64"),
        "AUROC": [ci(*r) for r in t[["auroc", "auroc_lo", "auroc_hi"]].itertuples(index=False)],
        "AUPRC": [ci(*r) for r in t[["auprc", "auprc_lo", "auprc_hi"]].itertuples(index=False)],
        "Brier": [ci(*r) for r in t[["brier", "brier_lo", "brier_hi"]].itertuples(index=False)],
    })


def block_ci(df: pd.DataFrame, block: str, head: str = "any") -> str:
    """AUROC [CI] of one block, or a note when the cohort is absent from this run (e.g. the local Internal lung)."""
    t = df[(df["head"] == head) & (df["block"] == block)]
    return "n/a (not in this run)" if t.empty else ci(*t[["auroc", "auroc_lo", "auroc_hi"]].iloc[0])


def three_class_rows(df: pd.DataFrame) -> pd.DataFrame:
    t = df[df["head"] == "3-class"]
    return pd.DataFrame({
        "evaluation": t["split"], "block": t["block"], "n": t["n"].astype("Int64"),
        "none / immature / mature": [f"{a} / {b} / {c}" for a, b, c in t[["n_none", "n_immature", "n_mature"]].astype(int).itertuples(index=False)],
        "balanced accuracy": [ci(*r) for r in t[["balanced_accuracy", "balanced_accuracy_lo", "balanced_accuracy_hi"]].itertuples(index=False)],
        "macro AUROC": [ci(*r) for r in t[["macro_auroc", "macro_auroc_lo", "macro_auroc_hi"]].itertuples(index=False)],
        "AUROC mature vs rest": t["auroc_mature_vs_rest"].round(3),
        "confusion (rows = truth)": t["confusion"],
    })


def baselines_view(baselines: pd.DataFrame) -> pd.DataFrame:
    """block × model AUROC [CI] for the test and holdout splits (ours, dummy, published signatures)."""
    t = baselines.assign(AUROC=[ci(*r) for r in baselines[["auroc", "auroc_lo", "auroc_hi"]].itertuples(index=False)],
                         evaluation=baselines["split"] + " · " + baselines["block"])
    models = [m for m in ("ours (P(TLS))", "dummy") if m in set(t["model"])] + sorted(set(t["model"]) - {"ours (P(TLS))", "dummy"})
    wide = t.pivot_table(index="evaluation", columns="model", values="AUROC", aggfunc="first").reindex(columns=models)
    n = t.groupby("evaluation")[["n", "n_pos"]].first().astype("Int64").rename(columns={"n_pos": "TLS+"})
    return n.join(wide).reset_index().sort_values("evaluation", key=lambda s: ~s.str.startswith("test"), kind="stable")


def ablation_view(ablation: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "head": ablation["head"], "evaluation": ablation["split"].map({"test": "test", "ood": "holdout"}),
        "block": ablation["block"], "n": ablation["n"].astype("Int64"), "positives": ablation["n_pos"].astype("Int64"),
        "teacher AUROC": [ci(*r) for r in ablation[["teacher_auroc", "teacher_lo", "teacher_hi"]].itertuples(index=False)],
        "student AUROC": [ci(*r) for r in ablation[["student_auroc", "student_lo", "student_hi"]].itertuples(index=False)],
        "Δ": ablation["delta"].map(lambda v: f"{v:+.3f}"),
    })


def forms_view(forms: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "stage": forms["stage"], "form": forms["form"], "n": forms["n"].astype("Int64"),
        "balanced accuracy": [ci(*r) for r in forms[["balanced_accuracy", "balanced_accuracy_lo", "balanced_accuracy_hi"]].itertuples(index=False)],
        "macro AUROC": [ci(*r) for r in forms[["macro_auroc", "macro_auroc_lo", "macro_auroc_hi"]].itertuples(index=False)],
        "AUROC mature vs rest": forms["auroc_mature_vs_rest"].round(3),
        "P(TLS) AUROC, all train spots": forms["auroc_tls_all_spots"].round(3) if "auroc_tls_all_spots" in forms else "n/a (before the rule change)",
    })


def by_endpoint(p: pd.DataFrame) -> pd.DataFrame:
    """Rows in endpoint order (OS, PFS, Response, DCR), diagnoses alphabetical, pooled last."""
    order = {e: i for i, e in enumerate(["OS", "PFS", "Response", "DCR"])}
    return p.reindex(sorted(p.index, key=lambda k: (order[k[0]], k[1] == "All", k[1])))


def effect_pivot(assoc: pd.DataFrame) -> pd.DataFrame:
    """HR / OR per 1 SD [95% CI] per endpoint × diagnosis × score; bold when the CI excludes 1."""
    a = assoc[assoc["score"] != "covariates only"].copy()

    def mark(r):
        if pd.isna(r.estimate):
            return "–"
        text = ci(r.estimate, r.lo, r.hi, 2)
        return f"<b>{text}</b>" if (r.lo > 1 or r.hi < 1) else text

    a["cell"] = a.apply(mark, axis=1)
    p = by_endpoint(a.pivot_table(index=["endpoint", "diagnosis"], columns="score", values="cell", aggfunc="first"))
    return p[[OURS] + [c for c in p.columns if c != OURS]]


def delta_pivot(delta: pd.DataFrame, rows, column: str) -> pd.DataFrame:
    d = delta[rows].copy()

    def mark(r):
        if pd.isna(r.delta):
            return "–"
        text = f"{r.delta:+.3f} <span class=ci>[{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]</span>"
        return f"<b>{text}</b>" if (r.delta_lo > 0 or r.delta_hi < 0) else text

    d["cell"] = d.apply(mark, axis=1)
    return by_endpoint(d.pivot_table(index=["endpoint", "diagnosis"], columns=column, values="cell", aggfunc="first"))


def added_pivot(delta: pd.DataFrame) -> pd.DataFrame:
    d = delta.copy()

    def mark(r):
        if pd.isna(r.delta):
            return "–"
        p = "" if pd.isna(r.lr_p) else f" · p={r.lr_p:.2g}"
        text = f"{r.delta:+.3f} <span class=ci>[{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]{p}</span>"
        return f"<b>{text}</b>" if (pd.notna(r.lr_p) and r.lr_p < 0.05) else text

    d["cell"] = d.apply(mark, axis=1)
    d["comparison"] = d["comparison"].str.split(":").str[0]
    p = by_endpoint(d.pivot_table(index=["endpoint", "diagnosis"], columns="comparison", values="cell", aggfunc="first"))
    return p[[c for c in ["a", "b", "b vs a", "c", "d", "e", "e vs d"] if c in p.columns]]


def interactive_roc() -> str:
    path = PRIVATE / "roc.json"
    if not path.exists():
        return "<p class=pending>Interactive ROC: run scripts/report_data.py first.</p>"
    return f"""
<h3>ROC by cohort (interactive)</h3>
<p>Pathologist TLS labels on held-out patients and the two OOD cohorts; our final model against the three published
signatures (ssGSEA on bulk; on spots the signatures use only the model's gene panel). Pick a cohort; hover a curve
for its AUROC.</p>
<div class=controls><label for=roc-block>Cohort</label><select id=roc-block></select></div>
<div id=roc-plot class=plot></div>
<p>Our model leads on Visium spots, on the Internal lung OOD cohort and on bulk pooled across cohorts. Inside single
held-out bulk cohorts (17–45 patients each) a published signature is often as good or better, e.g. the 12-chemokine
signature in TCGA-PAAD and CPTAC-ccRCC; these cohorts are small and their intervals wide.</p>
<script type="application/json" id=roc-data>{path.read_text(encoding="utf-8")}</script>"""


def interactive_umap() -> str:
    path = PRIVATE / "umap.tsv"
    if not path.exists():
        return "<p class=pending>Interactive UMAP: run scripts/report_data.py first.</p>"
    u = pd.read_csv(path, sep="\t")
    shown = u if IS_FULL else u[u["rnd_use"] == "Allowed"]
    scope = ("all ICI-treated samples" if IS_FULL else
             f"{len(shown):,} of {len(u):,} ICI-treated samples: studies whose data-use terms do not allow sharing "
             "per-patient values are left out here (they are in every aggregate table above)")
    shown = shown.drop(columns="rnd_use")
    return f"""
<h3>UMAP of ICI-treated samples (interactive)</h3>
<p>Shown: {scope}. Embedding computed on all samples: log2(TPM+1) of the 2,000 most variable genes, standardised,
50 principal components, UMAP. Samples group mainly by study; colour by cohort shows the batch structure that
within-cohort z-scoring and cohort strata remove from the outcome models.</p>
<div class=controls><label for=umap-colour>Colour by</label><select id=umap-colour>
<option value=diagnosis>diagnosis</option><option value=cohort>cohort</option><option value=response>response (ORR)</option>
<option value=p_tls>P(TLS), our model</option><option value=chem>12-chemokine score</option></select></div>
<div id=umap-plot class="plot tall"></div>
<script type="application/json" id=umap-data>{json.dumps(shown.to_dict("list"))}</script>"""


def conditions_section() -> str:
    """Model × condition tables (F1, AUPRC, AUROC) from results/model_matrix.tsv (scripts/build_model_matrix.py)."""
    path = RES / "model_matrix.tsv"
    if not path.exists():
        return "<p>Not built yet: run <code>scripts/build_model_matrix.py</code> after the condition runs.</p>"
    from tls_model import model_matrix  # noqa: PLC0415 - only needed for this section

    matrix = tsv(path)
    summary = RES / "condition_summary.tsv"
    parts = ["""<h3>What the matrix shows</h3>
<ul class=findings>
<li><b>Head <code>any</code> transfers.</b> Holdout spots: AUROC 0.92–0.95 for every family; best F1 TabPFN teacher
0.30–0.32. <code>lgbm</code>, TabPFN and LightAutoML beat the best published signature (Cabrita, F1 0.21–0.23),
<code>logreg</code> is level with it, <code>pca_logreg</code> below it.</li>
<li><b>Mature TLS among all spots does not transfer as a decision.</b> Head <code>mature</code> AUROC on holdout
spots 0.63–0.74, but the F1 of mature TLS among all holdout spots stays at 0.01–0.07: mature TLS are about 0.08 % of
the holdout spots, far rarer than in training, so the training threshold lands in the wrong place.</li>
<li><b>The GC gene set without training</b> (thresholds from training rows like every model) scores 0.070–0.078 there
and matches or beats every trained model; only the LightAutoML student of <code>qc_sfl_feat_pen</code> comes close
(0.073).</li>
<li><b>Bulk.</b> The <code>mature</code> thresholds fitted on the distill samples are very small (the probability scale
shifts from spots to bulk); many models reach exactly the F1 of <code>every unit called positive</code>, i.e. they
call every sample mature. The hard-label penalty is the one condition that lifts the students on bulk consistently
(head <code>any</code> AUROC, e.g. <code>lgbm</code> 0.648 → 0.703, TabPFN 0.693 → 0.724; intervals touch).</li>
<li><b>On spots</b> spot QC, SFL labels, new features and the penalty change the numbers by less than their
confidence intervals.</li>
</ul>
<p>Five training conditions; each changes one thing against the previous one (spot QC, maturity = SFL,
germinal-centre gene set + 500 robust highly variable genes, hard-label penalty in distillation). Cells: the metric
named in the title [95% CI]; — = not evaluated. The F1 of mature TLS is the main metric and comes first. Every F1 uses a
decision threshold fitted on training rows only (out-of-fold predictions of the train spots, pathologist-labelled
distill bulk); test and holdout rows never move it. The row <code>every unit called positive</code> is the F1 a model
gets for free: compare F1 values inside one table only, the level differs between blocks. CV rows: model and threshold
both out of fold.</p>"""]
    if summary.exists():
        parts.append(table(tsv(summary), "Conditions (results/condition_summary.tsv)"))
    for title, head, split, block, rows, labels, metric in model_matrix.VIEWS:
        wide = model_matrix.wide(matrix, head, split, block, rows, labels, metric=metric)
        if len(wide):
            parts.append(table(wide, f"{title} (rows: {rows}, labels: {labels})"))
    return "\n".join(parts)


def main() -> None:
    test, ood = tsv(RES / "test_metrics.tsv"), tsv(RES / "ood_metrics.tsv")
    cv_a, cv_b, forms = tsv(RES / "cv_stage_a.tsv"), tsv(RES / "cv_stage_b_any.tsv"), tsv(RES / "cv_forms.tsv")
    ceiling, cohorts_bulk = tsv(RES / "label_ceiling_luad.tsv"), tsv(RES / "bulk_cohorts.tsv")
    ceiling_kirc, geomx_qc = tsv(RES / "label_ceiling_kirc.tsv"), tsv(RES / "geomx_qc.tsv")
    hooknet_strict, ood_geomx = tsv(RES / "ood_hooknet_strict.tsv"), tsv(RES / "ood_geomx.tsv")
    coverage, ici_cohorts = tsv(ICI / "coverage.tsv"), tsv(ICI / "cohorts.tsv")
    rho = tsv(ICI / "score_correlation.tsv")
    assoc_main, delta_main = tsv(ICI / "assoc_main.tsv"), tsv(ICI / "delta_main.tsv")
    assoc_n, delta_n = tsv(ICI / "assoc_tmb_pdl1.tsv"), tsv(ICI / "delta_tmb_pdl1.tsv")
    added = tsv(ICI / "delta_added_value.tsv")
    ablation = tsv(RES / "ablation_distillation.tsv")
    baselines = tsv(RES / "baselines.tsv")
    three_cv = tsv(RES / "cv_stage_b_three.tsv")

    cv_names = {"auroc_bulk": "bulk AUROC, within cohort", "auroc_spot": "spot AUROC",
                "auroc_bulk_pooled": "bulk AUROC, pooled", "score": "selection score"}
    cv_a_view = cv_a.rename(columns=cv_names)
    cv_b_view = cv_b[["candidate", *cv_names]].rename(columns=cv_names)

    sections = {
        "summary": ("Summary", f"""
<p class=lede>One expression-only model reads tertiary lymphoid structures (TLS) from a Visium spot or from a bulk
RNA-seq sample, one sample at a time, as three class probabilities: no TLS / immature TLS / mature TLS. It was
trained on spot annotations from spatial transcriptomics (the gold labels), carried to bulk RNA-seq by
self-distillation on TCGA (the teacher's own soft predictions train the student; the TCGA pathologist labels are
never fitted), selected by grouped cross-validation, tested on held-out patients (Visium sections and the TCGA test
split) and checked once on locked holdout cohorts: CPTAC-PAAD, CPTAC-ccRCC, Internal lung, TCGA-BLCA and TCGA-LUSC
(HookNet-TLS manual annotations), two new Visium cohorts (GSE273952 ccRCC, GSE351843 breast), two GeoMx ROI series
(GSE271255 glioma, GSE276935 ovarian) and the whole-section pseudo-bulks. The earlier version of the model (trained
on spot and bulk labels together, no maturity output) was frozen and scored in 2,689 patients treated with immune
checkpoint inhibitors (ICI); that analysis was not repeated.</p>
<ul class=findings>
<li><b>Mature TLS as a decision does not transfer (main metric, 2026-11-30).</b> Five training conditions, every
model family retrained and selected by F1, thresholds fitted on training rows only. On holdout spots the F1 of mature
TLS among all spots is 0.01–0.07 for every trained model, while the ranking is fair (head <code>mature</code> AUROC
up to about 0.73). The germinal-centre gene set without training (<code>GC_maturity</code>) scores 0.070–0.078 and
matches or beats every trained model. Mature TLS are about 0.08 % of the holdout spots, far rarer than in training,
so a threshold fitted on training rows lands in the wrong place (likely). See <a href="#conditions">Models ×
conditions</a>.</li>
<li><b>Spots work.</b> Held-out Visium patients: AUROC {ci(*test[(test['head']=='any')&(test['block']=='visium:spots')][['auroc','auroc_lo','auroc_hi']].iloc[0])}.
Holdout Visium (two new cohorts, one of them breast on a new chemistry): {block_ci(ood, 'visium:spots')}.</li>
<li><b>Maturity.</b> Among TLS, mature vs immature separates weakly: P(mature | TLS) AUROC
{block_ci(test, 'bulk:all', 'mature')} on the TCGA test split, {block_ci(ood, 'visium:spots', 'mature')} on holdout
spots. The 3-class ranking of mature TLS against everything else is high on spots (mature TLS are also the strongest
TLS signal) and near chance on bulk; see the 3-class tables.</li>
<li><b>Self-distillation did not move the bulk metrics.</b> Teacher (Visium only) vs student (Visium + TCGA
pseudo-labels) differ by less than ±0.05 AUROC on every bulk block, within the bootstrap intervals (ablation table).</li>
<li><b>Bulk ranks TLS across cancer types, weakly within one.</b> Held-out bulk, pooled: AUROC
{ci(*test[(test['head']=='any')&(test['block']=='bulk:all')][['auroc','auroc_lo','auroc_hi']].iloc[0])}; within a cohort
0.45–0.70 with wide intervals. Every model family, published signatures included, stays near 0.55–0.65 here.</li>
<li><b>Holdout, scored once.</b> CPTAC-PAAD {block_ci(ood, 'bulk:CPTAC-PAAD')}, CPTAC-ccRCC
{block_ci(ood, 'bulk:CPTAC-ccRCC')}, Internal lung {block_ci(ood, 'bulk:Internal_lung')}; TCGA-BLCA
{block_ci(ood, 'bulk:TCGA-BLCA')} and TCGA-LUSC {block_ci(ood, 'bulk:TCGA-LUSC')} against the HookNet-TLS manual
annotations (any TLS polygon; the GC-anchored strict label in the results section); whole-section pseudo-bulks
{block_ci(ood, 'visium:sections')}.</li>
<li><b>GeoMx regions, a labelled tier between spot and sample.</b> TLS vs control ROIs in glioma (GSE271255)
{block_ci(ood, 'geomx:GSE271255')}; CD20 follicle segments vs the other segments in ovarian cancer (GSE276935)
{block_ci(ood, 'geomx:GSE276935')}, with the hard contrast against immune segments without a follicle in the results
section. Scored with the raw model probability (no ROI calibration data), so only the ranking is read.</li>
<li><b>Immunotherapy.</b> A higher score goes with longer survival and more responses, but the effect is small
(pooled OS HR 0.92 per SD), and the model is not better than the 12-chemokine signature: added on top of it, it
contributes nothing (likelihood-ratio tests near null). A positive interaction of the two scores appears in bladder
cancer (IMvigor210) and ccRCC; it is uncorrected for multiplicity and is a hypothesis.</li>
</ul>"""),

        "background": ("Background", f"""
<p>A TLS is an ectopic lymphoid organ that forms inside chronically inflamed tissue, tumours included: a B-cell
follicle (mature TLS carry a germinal centre and follicular dendritic cells), a T-cell zone and high endothelial
venules. In 540 tumours treated with anti-PD-1 / PD-L1, mature TLS predicted objective response (43.1% vs 19.6%),
PFS and OS independently of PD-L1 and CD8 density (Vanhersecke et al., <i>Nat Cancer</i> 2021,
<a href="https://doi.org/10.1038/s43018-021-00232-6">doi:10.1038/s43018-021-00232-6</a>).</p>
<p>TLS are scored on H&amp;E, multiplex immunofluorescence or spatial transcriptomics: accurate, but slow and costly.
Bulk RNA-seq is routine, yet bulk TLS signatures are imprecise against pathologist calls. This project trains one
model on both worlds so that the same model scores a spot or a bulk sample.</p>
{figure("00_tls_biology.png", "TLS formation and maturation, what they release, and the transcriptomic markers of each stage.")}
{figure("00_tls_mechanisms.png", "TLS cell types and signalling markers (chemokines, receptors, LTBR ligands) and the two ways TLS kill tumour cells: antibodies and cytotoxic T cells.")}
{figure("00_tls_in_solid_cancers.png", "TLS across solid cancers: presence, induction, prognosis, detection method, surrogate response markers and TLS-guided clinical trials.")}"""),

        "data": ("Data", f"""
<p>Roles on top of a patient-grouped split (seed fixed): <b>train</b> = Visium train sections (gold labels; the
teacher and the student learn from them), <b>distill</b> = the train split of the TCGA cohorts (expression only: the
teacher's soft predictions are the student's targets; the pathologist labels there serve as a diagnostic and for the
two Platt parameters of bulk calibration), <b>test</b> = Visium test sections and the TCGA test split (in-distribution),
<b>holdout</b> = CPTAC-PAAD, CPTAC-ccRCC, Internal lung, TCGA-BLCA, TCGA-LUSC, GSE273952, GSE351843, the GeoMx
series GSE271255 and GSE276935 and the whole-section pseudo-bulks of every test and holdout section, scored once. A
leakage report asserts that no patient sits in two of these groups, that every fitted row is a train or distill unit
and that calibration sees gold labels only.</p>
<p>Bulk cohorts. TLS+ counts are pathologist calls except TCGA-BRCA and part of TCGA-LUAD, where HookNet-TLS labels
(CNN) exist; CNN labels are neither fitted nor scored in this version. TCGA-BLCA and TCGA-LUSC (expression from the
UCSC Xena GDC hub, STAR TPM, reindexed to the archive gene list) carry the <b>HookNet-TLS manual annotations</b>
(Zenodo 10614928, van Rijthoven et al.): polygons drawn on the diagnostic FFPE slide, TLS+ = at least one TLS polygon,
mature = at least one germinal-centre polygon. This definition is more inclusive than the archive's LA1+ call: on the
kidney cohort 44 % of the archive's pathologist negatives carry a HookNet TLS (label ceiling below). Like every TCGA
label, they are read on the FFPE slide while the RNA comes from a different frozen piece of the tumour (Silina lab
caveat), so they are holdout labels and are never fitted.</p>
{table(cohorts_bulk)}
<p>GeoMx DSP regions of interest (unit kind <code>geomx</code>, unit <code>roi</code>): a labelled mini-bulk between a
spot and a sample. GSE271255 (glioma): TLS vs control ROIs, a CTA-like 7,157-gene panel that covers 41 % of the model
genes (absent genes = 0). GSE276935 (high-grade serous ovarian cancer, whole-transcriptome atlas): no explicit TLS
label; the segment of each AOI gives the mapping CD20 (B-cell follicle) = TLS+, Immune / Stroma / Tumor = negative,
Other and the lymph-node slide excluded, Full ROI unlabelled. Neither series calls germinal centres, so maturity is
unknown. Both are holdout.</p>
{table(geomx_qc, "GeoMx series: ROIs after exclusions, label counts and model-gene coverage")}
<p>Visium: GSE175540 (ccRCC, 23 sections, FFPE and frozen; Meylan <i>Immunity</i> 2022; TLS spots carry no maturity)
and USZ (8 FFPE kidney and lung sections with mature / immature spot labels; Zenodo 14620362, CC-BY-4.0) are the
training sources; GSE273952 (ccRCC FFPE, Fridman lab; 8 sections that are not GSE175540 re-annotations) and
GSE351843 (primary breast, CytAssist FFPE; pathologist labels from Zenodo 18917100, lymphoid aggregates counted as
immature TLS) are holdout. Non-public cohorts (Internal lung, MGH) stay outside the repository. Caveat on GSE273952:
it comes from the same clinical cohort (BIONIKK) as GSE175540 and GEO gives no patient ids for either series; the 8
new sections show no duplicate-level expression match with any GSE175540 section (pseudo-bulk Spearman 0.885–0.915,
the range of unrelated FFPE pairs), but a same-patient overlap cannot be excluded from expression alone.</p>
<p>Label ceiling, TCGA-LUAD: two pathologists agree almost perfectly with each other (κ 0.96), while two runs of
the public HookNet-TLS model (HookNet-TLS_a, HookNet-TLS_b) agree with pathologists only moderately (κ 0.20–0.51)
and with each other poorly (κ 0.20). A model trained partly on these CNN labels cannot be expected to beat that
agreement.</p>
{table(ceiling)}
<p>Label ceiling, TCGA-KIRC: the archive pathologist against the HookNet-TLS manual annotation on the same samples.
The manual annotation calls many more samples TLS-positive (any TLS polygon), which sets the agreement.</p>
{table(ceiling_kirc)}"""),

        "methods": ("Methods", """
<h3>Model</h3>
<ul>
<li><b>Units.</b> A bulk sample, a Visium spot, an aggregate of k neighbouring spots (k = 1, 7, 19), a whole-section
pseudo-bulk and a GeoMx region (log2-CPM of the region's counts; holdout only); all share one gene panel (16,788 genes
detected on every platform; genes a holdout panel lacks are set to 0).</li>
<li><b>Features.</b> Within-sample ranks (chosen in stage A over log2(TPM+1); the bulk↔Visium platform offset did not
help and was dropped), ssGSEA of 30 public signatures, their pairwise products and products of the top signature
genes chosen inside each fold.</li>
<li><b>Ladder.</b> Signature baseline, elastic-net logistic regression, k-top-scoring pairs, LightGBM; feature
selection by correlation or by mean |SHAP|, both inside folds.</li>
<li><b>Heads and forms.</b> Head A = P(TLS), head B = P(mature | TLS) (fitted on units with a known maturity only),
combined into no TLS / immature / mature by the product (the <i>hierarchy</i>). A <i>direct</i> 3-class LightGBM
(same selectors, one-vs-rest correlation or mean |SHAP| over classes) is trained on units with a known 3-class label
and compared out-of-fold. Deployed form: the hierarchy, unless the direct model wins both the 3-class macro AUROC and
P(TLS) on all train spots.</li>
<li><b>Self-distillation.</b> The teacher (fitted on Visium train only) predicts soft labels for the TCGA train split;
the student is fitted on the Visium rows plus every TCGA row repeated once per class with weight = soft probability
(exact for the log-loss; maturity rows weighted by the teacher's P(TLS)). In the student's cross-validation the
pseudo-labels of fold f come from the teacher fitted without fold f, so no held-out gold label reaches the fit.</li>
<li><b>Selection.</b> Grouped 5-fold CV over the training patients, one patient partition shared by every head;
spot AUROC (k = 1) for the heads, macro one-vs-rest AUROC for the 3-class model. Winner everywhere: LightGBM with
SHAP selection.</li>
<li><b>Calibration.</b> Platt scaling per unit kind: out-of-fold predictions on train spots, in-sample predictions on
the pathologist-labelled TCGA train samples (labels never fitted); spot probabilities corrected for the TLS-enriched
sampling of training spots. The direct 3-class model has no calibration, which is one reason it is not deployed.</li>
<li><b>Evaluation.</b> Held-out patients; bootstrap 95% CI for every metric (sections resampled for spots, patients
for the Visium cohort tables); holdout cohorts scored once, with nothing tuned afterwards. 3-class metrics: balanced
accuracy of the argmax call, macro one-vs-rest AUROC, per-class AUROC, confusion matrix.</li>
</ul>
<h3>Signature scores (baselines)</h3>
<ul>
<li><b>Gene sets.</b> Cabrita TLS signature (Cabrita et al., Nature 2020; 9 genes: CD1D, CETP, LAT, SKAP1, CCR6, RBP5,
CD79B, EIF1AY, PTGDS). 12-chemokine (Coppola et al., Am J Pathol 2011; CXCL9, CXCL10, CXCL11, CXCL13, CCL2, CCL3, CCL4,
CCL5, CCL8, CCL18, CCL19, CCL21). TLS imprint (Meylan et al., Immunity 2022; 29 genes as listed in Nat Commun 2025,
PMC12059173; PTLP is not an HGNC symbol and is absent, so 28 genes are scored).</li>
<li><b>Method.</b> Single-sample GSEA (Barbie et al., Nature 2009), one sample at a time, no reference cohort. Genes of a
sample are ranked by expression (average ranks for ties); with rank r and weight w = r<sup>0.25</sup>, the score is the
weighted mean rank of the set's genes minus the mean rank of all other genes. This is the closed form of the ssGSEA
running sum, unnormalised (no rescaling to the range of a cohort). Genes of a set missing from the matrix are skipped.</li>
<li><b>Input.</b> log2(TPM+1). ICI cohorts: all 20,062 genes shared by the 28 studies. Bulk ROC: all 20,062 genes of
the bulk matrix. Visium spots: only the model's gene panel (5,049 genes), so spot-level signature scores are an
approximation.</li>
<li><b>Scale in outcome models.</b> Each score, ours included (ours on the logit scale of P(TLS)), is z-scored within
cohort before modelling, so effects read per 1 SD inside a study.</li>
<li>The same ssGSEA implementation computes the 30 signature features inside our model.</li>
</ul>
<h3>Immunotherapy validation</h3>
<ul>
<li><b>Cohorts.</b> 28 published or internal ICI studies; regimens containing an ICI only (ICI with TKI,
bevacizumab or chemotherapy kept; TKI / mTOR / EGFR-only arms dropped); duplicate samples removed.</li>
<li><b>Scores.</b> Our P(TLS) on the logit scale, and three published TLS signatures as baselines: Cabrita (Nature
2020), 12-chemokine (Coppola, AJP 2011) and the TLS imprint (Meylan, Immunity 2022; 29 genes), all ssGSEA on
log2(TPM+1). Every score is z-scored within cohort, so HR and OR are per 1 SD.</li>
<li><b>Endpoints.</b> OS and PFS (Cox, stratified by cohort; lifelines); objective response from RECIST (CR/PR vs
SD/PD; study-annotated R/NR only where RECIST is missing) and disease control (CR/PR/SD vs PD) by logistic
regression with cohort fixed effects (statsmodels).</li>
<li><b>Confounders</b> in every model: ICI class, age, sex, stage, site, location. A missing category is its own
level; missing age is median-imputed with a missing indicator; covariates without variation inside cohorts are
dropped.</li>
<li><b>Comparison.</b> ΔC-index (OS, PFS) and ΔAUC (response, DCR) between models on the same patients, with a paired
bootstrap: patients resampled within cohort, every model refitted, 20 replicates.</li>
<li><b>TMB and PD-L1.</b> TMB-high = ≥ 10 mut/Mb (studies reporting raw mutation counts excluded); PD-L1 = tumour-cell
IHC category TC0 / TC1 / TC2+ as an ordinal covariate. Pooled always; a diagnosis alone only with ≥ 30 OS events.</li>
<li><b>Added value over the 12-chemokine signature.</b> Nested models with the same confounders on complete cases.
<b>a</b> 12-chemokine + ours vs 12-chemokine; <b>b</b> 12-chemokine + ours + 12-chemokine × ours vs 12-chemokine,
and vs a. On the TMB + PD-L1 subset (both as covariates, never in an interaction): <b>c</b> ours over TMB + PD-L1;
<b>d</b> ours over TMB + PD-L1 + 12-chemokine; <b>e</b> with the 12-chemokine × ours term, vs the d base and vs d.
The primary statistic is the likelihood-ratio test of each nested pair; Δ and HR / OR are descriptive.</li>
</ul>"""),

        "course": ("Course of the work", """
<ol class=timeline>
<li><b>Plan.</b> One model with a TLS head and a maturity head; OOD cohorts locked before any training.</li>
<li><b>First run, three fixes.</b> The elastic-net solver was slow and over-shrunk (replaced by SGD). The maturity
head looked inverted on bulk because all mature positives fell into one or two folds (fixed by stratifying folds by
data block and label). Bulk model selection moved to within-cohort AUROC.</li>
<li><b>Stage A.</b> Rank features beat log-expression; the platform offset did not help.</li>
<li><b>Stage B.</b> LightGBM with SHAP selection had the best selection score; signature baselines were close.</li>
<li><b>Review.</b> Calibration by unit type, lymph-node spots removed before aggregation, unknown labels made
explicit; leave-one-cohort-out kept as a robustness table only.</li>
<li><b>Maturity head removed</b> in that version: bulk maturity showed no signal.</li>
<li><b>OOD scored once</b> and reported as is.</li>
<li><b>Immunotherapy.</b> Model frozen; 28 studies harmonised; baselines, Cox and logistic models, TMB + PD-L1 subset.</li>
<li><b>Added value.</b> Nested models with the 12-chemokine signature and its interaction with our score.</li>
<li><b>Two new Visium cohorts</b> (GSE273952 ccRCC, GSE351843 breast) added as locked holdout; 11 of the 19 GSE273952
sections turned out to be the GSE175540 sections re-annotated and were dropped.</li>
<li><b>Redesign: roles.</b> Spatial data became the only gold training set; TCGA moved to self-distillation (train
split) and an in-distribution test (test split); CPTAC-ccRCC moved to holdout. A leakage report with hard assertions
replaced the ad-hoc checks. Leave-one-cohort-out lost its meaning (no bulk cohort is fitted on gold labels) and was
dropped.</li>
<li><b>Maturity back as a 3-class output.</b> Hierarchy (two calibrated heads) and a direct 3-class LightGBM were
compared out-of-fold. The first selection rule (macro AUROC on units with a known 3-class label) picked the direct
model; on the held-out Visium spots its P(TLS) fell to 0.76 against 0.93 for the hierarchy, because the units with a
known 3-class label leave out the 1,901 GSE175540 TLS spots that only the hierarchy learns from, and without
calibration its argmax never calls TLS on bulk. The rule now requires the direct model to win on both criteria; the
hierarchy is deployed and the direct model stays as a comparison.</li>
<li><b>Ablation of the distillation.</b> Teacher vs student on the TCGA test split, Visium test spots and the bulk
holdout: no change beyond the bootstrap noise. The student is kept (it is the design), but the bulk gain expected
from distillation did not materialise.</li>
<li><b>HookNet-TLS manual annotations and GeoMx regions</b> as holdout. The HookNet-TLS authors shared their manual
TCGA annotations (BLCA, LUSC, KIRC): BLCA and LUSC became holdout bulk cohorts with a germinal-centre maturity label,
KIRC a second label for the ceiling table. Two GeoMx series (glioma TLS vs control ROIs, ovarian CD20 vs other
segments) entered as a new unit kind. GSE271255 was first planned as a training source (gold ROI labels for a
ROI calibrator) and was held out instead because its panel covers only 41 % of the model genes; single-cell
pseudo-bulks were skipped. The training set, the gene list and the saved model did not change (asserted in
notebook 02), so only notebooks 02 and 04 were re-run.</li>
<li><b>Five training conditions</b> as ablations, each changing one thing: <code>base</code> (no spot QC, legacy
maturity labels), <code>qc</code> (spot QC), <code>qc_sfl</code> (mature = secondary follicle only),
<code>qc_sfl_feat</code> (germinal-centre gene set + 500 robust highly variable genes), <code>qc_sfl_feat_pen</code>
(hard-label penalty in distillation). TabPFN and LightAutoML joined the model families.</li>
<li><b>F1 became the main metric (2026-11-29).</b> Every model gets decision thresholds fitted on training rows only;
cross-validation picks head <code>mature</code> by the F1 of mature TLS among all train spots, not by AUROC. The
elastic net was repaired (its SGD step diverged; adaptive step now). All five conditions were retrained. The
first-release model (<code>saved_v1</code>) left the comparison: it needs genes the current panel drops. The
germinal-centre gene set entered as a reference without training.</li>
<li><b>Result:</b> TLS detection transfers to the holdout, the mature-TLS decision does not; the untrained GC gene set
is as good as any model there.</li>
</ol>"""),

        "model": ("Model results", f"""
<h3>Cross-validation</h3>
{table(cv_a_view, "Stage A · feature representation (elastic net, correlation selection)")}
{table(cv_b_view, "Stage B · model × selector; the highest selection score was kept")}
<h3>Held-out test and OOD</h3>
{table(metric_rows(pd.concat([test, ood]), "any"), "P(any TLS): held-out patients and the two OOD cohorts")}
{table(three_class_rows(pd.concat([test, ood])), "3-class (no TLS / immature / mature): held-out patients and the holdout cohorts")}
{table(hooknet_strict, "HookNet-TLS holdout cohorts: P(TLS) against the inclusive label (any TLS polygon) and the strict label (germinal-centre polygon present)")}
{table(ood_geomx, "GeoMx ROI holdout: TLS vs control ROIs (GSE271255) and CD20 follicle segments against immune, stroma / tumour and all negative segments (GSE276935); bootstrap over patients")}
{table(forms_view(forms), "Hierarchy (P(TLS) · P(mature | TLS)) vs direct 3-class model, out-of-fold on the gold train units with a known 3-class label")}
{table(three_cv[["candidate", "macro_auroc", "balanced_accuracy", "auroc_mature_vs_rest", "seconds"]], "Direct 3-class candidates (teacher CV, train spots)")}
<h3>Reference points: dummy and published signatures on the same blocks</h3>
<p>Dummy = one constant per unit kind, the TLS prevalence of the gold training data (natural train-spot prevalence
for spots and ROIs, pathologist prevalence of the TCGA train split for bulk): AUROC 0.5 by construction, the floor
for AUPRC and Brier. Signatures = ssGSEA of Cabrita (9 genes), the 12-chemokine score and the TLS imprint (Meylan
2022) on the model's gene panel, rankings without calibration; same blocks and bootstrap as the model
(<code>results/baselines.tsv</code>, <code>scripts/score_baselines.py</code>).</p>
{table(baselines_view(baselines), "AUROC [95% CI] of our P(TLS), the dummy and the published signatures per block")}
<h3>Ablation: does self-distillation on TCGA help?</h3>
<p>Teacher = the two heads fitted on Visium train only; student = the same heads refitted with the TCGA pseudo-labels.
Raw head probabilities (AUROC is rank-based, calibration does not matter), bootstrap 95% CI.</p>
{table(ablation_view(ablation), "Teacher vs student AUROC on the TCGA test split, Visium test spots and the bulk holdout")}
{interactive_roc()}
{figure("01_label_maps_GSE175540.png", "Visium spot labels (GSE175540 sections).")}
{figure("02_bulk_pca.png", "Bulk cohorts, PCA of the shared gene panel: cohorts separate, so pooled AUROC is easy and within-cohort AUROC is the honest metric.")}
{figure("03_reliability_test.png", "Calibration on held-out patients.")}
{figure("03_shap_any.png", "SHAP of the final P(TLS) head (student).")}
{figure("03_shap_mature.png", "SHAP of the final P(mature | TLS) head (student).")}
{figure("03_shap_three.png", "SHAP of the direct 3-class model, contributions to the mature class (comparison only, not deployed).")}
{figure("04_reliability_ood.png", "Calibration on the OOD cohorts: bulk probabilities over-call TLS on a new cohort.")}
{figure("04_spot_maps.png", "Held-out Visium sections: expert 3-class label, predicted P(TLS) (one colour scale, capped at the 99th percentile of the shown spots) and the argmax class call.")}
{figure("04_spot_maps_ood.png", "The same on four holdout sections: GSE273952 P_16 and breast P22 / P26 carry mature TLS, breast P17 lymphoid aggregates only.")}"""),

        "conditions": ("Models × conditions", conditions_section()),

        "ici": ("Immunotherapy cohorts", f"""
{table(coverage, "Patients per diagnosis and endpoint coverage")}
{table(ici_cohorts, "Studies and cohorts")}
{table(rho, "Spearman correlation of our score with each signature, within diagnosis")}
{interactive_umap()}
<h3>Association with outcome</h3>
<p>HR (OS, PFS) or OR (response, DCR) per 1 SD, adjusted; bold when the 95% CI excludes 1. HR &lt; 1 means longer
survival, OR &gt; 1 more responses.</p>
{table(effect_pivot(assoc_main), index=True)}
<h3>Discrimination: ours vs each signature</h3>
<p>ΔC-index or ΔAUC of the model with our score minus the model with the signature, same patients; bold when the
bootstrap CI excludes 0.</p>
{table(delta_pivot(delta_main, delta_main['reference'] == OURS, 'other'), index=True)}
<p>Each score vs the confounders-only model:</p>
{table(delta_pivot(delta_main, delta_main['other'] == 'covariates only', 'reference'), index=True)}
{''.join(figure(f'05_forest_{e}.png', f'{e}: left, adjusted HR / OR per SD; right, Δ of ours vs each signature.') for e in ['OS', 'PFS', 'Response', 'DCR'])}
<h3>TMB-high + PD-L1 subset</h3>
<p>Patients with both a TMB call and PD-L1 IHC (271 BLCA, 106 NSCLC). Base model = confounders + TMB-high + PD-L1.</p>
{table(effect_pivot(assoc_n), index=True)}
{table(delta_pivot(delta_n, delta_n['other'] == 'covariates only', 'reference'), "Each score over confounders + TMB-high + PD-L1", index=True)}
{''.join(figure(f'05_forest_tmb_pdl1_{e}.png', f'{e}, adjusted for TMB-high and PD-L1.') for e in ['OS', 'PFS', 'Response', 'DCR'] if (FIG / f'05_forest_tmb_pdl1_{e}.png').exists())}"""),

        "added": ("Added value over 12-chemokine", f"""
<p>Δ (bigger − smaller nested model) with bootstrap CI, then the likelihood-ratio p. Bold: p &lt; 0.05,
uncorrected. Comparisons a–e are defined in Methods.</p>
{table(added_pivot(added), index=True)}
<p>Our score adds nothing over the 12-chemokine signature (a, d). On the TMB + PD-L1 subset it adds to TMB and PD-L1
alone (c), mostly in bladder cancer. The interaction term (b vs a, e vs d) reaches p &lt; 0.05 in bladder cancer and
ccRCC OS: patients high on both scores fare better than either score predicts. The subset and the bladder cohort are
largely the same IMvigor210 patients, so these are not independent confirmations.</p>
{figure("05_added_value_chem.png", "Comparisons a and b, all patients.")}
{figure("05_added_value_tmb_pdl1_chem.png", "Comparisons c–e, TMB-high + PD-L1 subset.")}"""),

        "limits": ("Limitations", """
<ul>
<li>Bulk within one cohort is weak (AUROC about 0.55–0.65 for every model family, signatures included); bulk
probabilities over-call TLS on a new cohort, so use the ranking there.</li>
<li>Maturity: mature TLS are ranked fairly, but the F1 decision does not transfer to the holdout (threshold fitted on
training prevalence); the untrained GC gene set is as good as any model. Test spots hold few mature TLS, so the lower
bound of their F1 intervals is 0.</li>
<li>Out-of-fold predictions of the LightAutoML student are slightly optimistic (its folds get pseudo-labels of the
full teacher); this moves only its threshold, not the test and holdout rows.</li>
<li>For immunotherapy outcome the model is at best equal to the 12-chemokine signature.</li>
<li>Bootstrap uses 20 replicates: intervals are rough and occasionally do not contain the point estimate.</li>
<li>No correction for multiplicity across diagnoses × endpoints × comparisons; the interaction finding is a hypothesis.</li>
<li>Pooled PFS and the TMB + PD-L1 PFS models needed a small ridge penalty to converge; no likelihood-ratio test is
reported for them.</li>
<li>Confounder coverage is uneven: age, stage and site are missing for most studies; TMB and PD-L1 exist for two
diagnoses only.</li>
<li>Several studies carry restricted-use terms; this report holds aggregates only and is not for public release.</li>
</ul>"""),
    }

    toc = "".join(f'<li><a href="#{k}">{t}</a></li>' for k, (t, _) in sections.items())
    body = "".join(f'<section id="{k}"><h2>{t}</h2>{content}</section>' for k, (t, content) in sections.items())
    OUT.write_text(TEMPLATE.replace("{{TOC}}", toc).replace("{{BODY}}", body), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>TLS Model Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,650&family=Source+Sans+3:wght@400;600&family=JetBrains+Mono:wght@400&display=swap">
<style>
/* Layout: sticky contents rail beside one reading column; stains of H&E as the palette (haematoxylin ink, eosin accent). */
:root {
  --paper: #fbf9fa; --ink: #231d2b; --muted: #6b6274; --rule: #e6dfe7; --tint: #f3eef4;
  --hema: #3b3a8c; --eosin: #c2456b;
  --display: "Source Serif 4", Georgia, serif; --body: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --paper: #17141c; --ink: #ebe6ef; --muted: #a59cae; --rule: #332d3b; --tint: #211d28;
  --hema: #a9a8f0; --eosin: #f08aa8; color-scheme: dark } }
:root[data-theme="dark"] {
  --paper: #17141c; --ink: #ebe6ef; --muted: #a59cae; --rule: #332d3b; --tint: #211d28;
  --hema: #a9a8f0; --eosin: #f08aa8; color-scheme: dark }
* { box-sizing: border-box }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.6 var(--body); }
.wrap { display: grid; grid-template-columns: 13rem minmax(0, 1fr); gap: 3rem; max-width: 78rem; margin: 0 auto;
        padding-inline: 24px; padding-block: 2.5rem 4rem; }
nav { position: sticky; top: 1.5rem; align-self: start; font-size: .9rem; }
nav p { font: 600 .72rem/1 var(--body); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 0 0 .8rem }
nav ol { list-style: none; margin: 0; padding: 0; display: grid; gap: .35rem; }
nav a { color: var(--ink); text-decoration: none; border-left: 2px solid var(--rule); padding-left: .7rem; display: block }
nav a:hover, nav a:focus-visible { border-color: var(--eosin); color: var(--hema); outline: none }
main { min-width: 0 }
header h1 { font: 650 2.4rem/1.15 var(--display); margin: 0 0 .4rem; text-wrap: balance; color: var(--hema) }
header p { color: var(--muted); margin: 0 0 2rem; font-size: .95rem }
section { border-top: 1px solid var(--rule); padding-block: 1.6rem; }
h2 { font: 650 1.55rem/1.25 var(--display); margin: 0 0 1rem; text-wrap: balance }
h3 { font: 500 1.15rem/1.3 var(--display); margin: 1.6rem 0 .6rem; color: var(--hema) }
p, li { max-width: 68ch }
.lede { font-size: 1.08rem }
.findings { padding-left: 1.1rem; display: grid; gap: .5rem }
.findings li::marker { color: var(--eosin) }
.timeline { padding-left: 1.4rem; display: grid; gap: .45rem }
.timeline li::marker { color: var(--eosin); font-weight: 600 }
a { color: var(--hema) }
.ci { color: var(--muted); font-size: .88em; white-space: nowrap }
b .ci { color: inherit }
.tw { overflow-x: auto; margin: 1rem 0 1.4rem; }
table { border-collapse: collapse; font: .82rem/1.4 var(--mono); font-variant-numeric: tabular-nums; }
caption { text-align: left; font: 600 .85rem var(--body); color: var(--muted); padding-bottom: .5rem }
th { text-align: left; font: 600 .76rem/1.3 var(--body); color: var(--muted); border-bottom: 1.5px solid var(--ink);
     padding: .35rem .7rem; vertical-align: bottom }
td { padding: .3rem .7rem; border-bottom: 1px solid var(--rule); white-space: nowrap; vertical-align: top }
tbody tr:hover td { background: var(--tint) }
td b { color: var(--eosin); font-weight: 600 }
figure { margin: 1.4rem 0 2rem; }
figure img { width: 100%; max-width: 100%; height: auto; background: #fff; border: 1px solid var(--rule); border-radius: 4px }
figcaption { font-size: .85rem; color: var(--muted); margin-top: .4rem; max-width: 80ch }
.pending { border: 1px dashed var(--eosin); padding: .8rem 1rem; border-radius: 4px; color: var(--muted); max-width: 68ch }
.controls { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin: .6rem 0; font-size: .9rem }
.controls label { font-weight: 600; color: var(--muted) }
select { font: inherit; color: var(--ink); background: var(--paper); border: 1px solid var(--rule); border-radius: 4px; padding: .25rem .5rem }
select:focus-visible { outline: 2px solid var(--eosin); outline-offset: 1px }
.plot { width: 100%; height: 440px; border: 1px solid var(--rule); border-radius: 4px; margin-bottom: 1.6rem }
.plot.tall { height: 560px }
@media (max-width: 860px) {
  .wrap { grid-template-columns: minmax(0, 1fr); gap: 1rem; padding-inline: 16px }
  nav { position: static } nav ol { grid-template-columns: repeat(auto-fill, minmax(10rem, 1fr)) }
  header h1 { font-size: 1.9rem }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto } }
html { scroll-behavior: smooth }
</style>
</head>
<body>
<div class="wrap">
<nav aria-label="Contents"><p>Contents</p><ol>{{TOC}}</ol></nav>
<main>
<header><h1>TLS Model Report</h1><p>One expression-only TLS model for Visium spots and bulk RNA-seq · validation on held-out,
out-of-distribution and immunotherapy cohorts · aggregates only</p></header>
{{BODY}}
</main>
</div>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<script>
(function () {
  if (!window.Plotly) {
    document.querySelectorAll(".plot").forEach(el => { el.textContent = "Interactive plots need an internet connection (plotly.js from jsDelivr)."; });
    return;
  }
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const PALETTE = ["#3b3a8c", "#c2456b", "#2a9d8f", "#e9a23b", "#7a5195", "#5c8001", "#d1495b", "#00798c", "#8d6e63", "#6c757d"];
  const base = () => ({
    paper_bgcolor: css("--paper"), plot_bgcolor: css("--paper"),
    font: { family: css("--body"), color: css("--ink"), size: 12 },
    margin: { l: 50, r: 10, t: 10, b: 45 },
    xaxis: { gridcolor: css("--rule"), zerolinecolor: css("--rule") },
    yaxis: { gridcolor: css("--rule"), zerolinecolor: css("--rule") },
    legend: { orientation: "h", y: -0.18 },
  });
  const config = { responsive: true, displaylogo: false };
  const redraws = [];

  const rocData = document.getElementById("roc-data");
  if (rocData) {
    const curves = JSON.parse(rocData.textContent);
    const keyOf = c => c.split + " | " + c.block;
    const blocks = [...new Set(curves.map(keyOf))];
    const select = document.getElementById("roc-block");
    blocks.forEach(b => { const o = document.createElement("option"); o.value = b; o.textContent = b.replace(" | ", " · "); select.appendChild(o); });
    const drawRoc = () => {
      const chosen = curves.filter(c => keyOf(c) === select.value);
      const traces = chosen.map((c, i) => ({
        x: c.fpr, y: c.tpr, type: "scatter", mode: "lines", line: { width: i === 0 ? 3 : 1.6, color: PALETTE[i] },
        name: c.score + " · AUROC " + c.auc.toFixed(3),
        hovertemplate: c.score + "<br>AUROC " + c.auc.toFixed(3) + "<br>FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>",
      }));
      traces.push({ x: [0, 1], y: [0, 1], mode: "lines", line: { dash: "dot", color: css("--muted"), width: 1 }, hoverinfo: "skip", showlegend: false });
      const layout = base();
      layout.xaxis.title = "false positive rate"; layout.yaxis.title = "true positive rate";
      layout.xaxis.range = [0, 1]; layout.yaxis.range = [0, 1.02];
      layout.annotations = [{ x: 0.98, y: 0.04, xref: "x", yref: "y", xanchor: "right", showarrow: false,
        text: "n = " + chosen[0].n + " (" + chosen[0].n_pos + " TLS+)", font: { color: css("--muted") } }];
      Plotly.react("roc-plot", traces, layout, config);
    };
    select.addEventListener("change", drawRoc);
    redraws.push(drawRoc);
  }

  const umapData = document.getElementById("umap-data");
  if (umapData) {
    const d = JSON.parse(umapData.textContent);
    const select = document.getElementById("umap-colour");
    const hover = d.x.map((_, i) => d.diagnosis[i] + " · " + d.cohort[i] + "<br>response: " + d.response[i] +
      "<br>P(TLS) " + d.p_tls[i].toFixed(3) + " · 12-chem " + d.chem[i].toFixed(3));
    const drawUmap = () => {
      const key = select.value;
      const layout = base();
      layout.xaxis.title = "UMAP 1"; layout.yaxis.title = "UMAP 2";
      layout.xaxis.showticklabels = false; layout.yaxis.showticklabels = false;
      let traces;
      if (key === "p_tls" || key === "chem") {
        traces = [{ x: d.x, y: d.y, type: "scattergl", mode: "markers", text: hover, hovertemplate: "%{text}<extra></extra>", showlegend: false,
          marker: { size: 4, color: d[key], colorscale: "Viridis", showscale: true, colorbar: { title: key === "p_tls" ? "P(TLS)" : "12-chem" } } }];
      } else {
        const levels = [...new Set(d[key])].sort();
        const fixed = key === "response" ? { "CR/PR": "#2a9d8f", "SD/PD": "#c2456b", "not available": css("--rule") } : null;
        traces = levels.map((lv, j) => {
          const idx = [];
          d[key].forEach((v, i) => { if (v === lv) idx.push(i); });
          return { x: idx.map(i => d.x[i]), y: idx.map(i => d.y[i]), text: idx.map(i => hover[i]), name: lv + " (" + idx.length + ")",
            type: "scattergl", mode: "markers", hovertemplate: "%{text}<extra></extra>",
            marker: { size: 4, color: fixed ? fixed[lv]
              : levels.length > PALETTE.length ? "hsl(" + Math.round(360 * j / levels.length) + ",55%,52%)" : PALETTE[j] } };
        });
        if (key === "cohort") { layout.legend = { font: { size: 9 }, orientation: "v", x: 1.02, y: 1 }; layout.margin.r = 10; }
      }
      Plotly.react("umap-plot", traces, layout, config);
    };
    select.addEventListener("change", drawUmap);
    redraws.push(drawUmap);
  }

  const redraw = () => redraws.forEach(f => f());
  redraw();
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  if (mq.addEventListener) mq.addEventListener("change", redraw);
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
