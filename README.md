# tls-spatial-bulk

One expression-only model that reads **tertiary lymphoid structures (TLS)** from a **Visium spot** or a
**bulk RNA-seq sample**: *no TLS / immature TLS / mature TLS* class probabilities, one sample at a time.

## Why

**What a TLS is.** An ectopic lymphoid organ that forms *de novo* inside chronically inflamed tissue, tumours
included: a B-cell follicle (mature TLS: with a germinal centre and follicular dendritic cells), a T-cell zone and
high endothelial venules. Inside the tumour it primes T cells and produces plasma cells and antibodies against
the tumour.

![TLS formation and maturation, what they release, transcriptomic markers](results/figures/00_tls_biology.png)

![TLS cell types, signalling markers and the two ways TLS kill tumour cells](results/figures/00_tls_mechanisms.png)

**Why it matters.** TLS are an immunotherapy biomarker that adds to the ones used today. In 540 tumours treated
with anti-PD-1 / PD-L1, mature TLS predicted objective response (43.1 % vs 19.6 %), PFS and OS **independently of
PD-L1 and CD8 density** (Vanhersecke et al., *Nat Cancer* 2021,
[doi:10.1038/s43018-021-00232-6](https://doi.org/10.1038/s43018-021-00232-6)); in a small subset (n = 70) the
mature-TLS rate did not differ by TMB.

![TLS across solid cancers: presence, induction, prognosis, detection, clinical trials](results/figures/00_tls_in_solid_cancers.png)

**The gap.** TLS are scored on H&E / multiplex IF or with spatial transcriptomics: accurate, but slow and expensive.
Bulk RNA-seq is routine, yet bulk TLS signatures are imprecise: inside one cohort the published signatures reach
an AUROC of only ~0.6 against pathologist calls (this repo, CV).

**This project** trains one model on spot-level TLS annotation from spatial transcriptomics (the gold labels),
carries it to bulk RNA-seq by self-distillation on TCGA (the teacher's own soft predictions, not the TCGA labels, train
the student), on shared single-sample features, so the same model scores a spot or a bulk sample. Pathologist TLS
calls on bulk samples are kept for testing: the TCGA test split in-distribution, CPTAC and new Visium cohorts as a true
holdout.

## Key numbers

All values: 95 % bootstrap CI; test and holdout patients were never seen in training. Model retrained 2026-11-10 on
public data only (no MGH, no Internal lung; the previous run had Internal lung at 0.855 [0.742, 0.950]).

| evaluation | n (TLS+) | AUROC |
|---|---|---|
| Visium spots, held-out patients (test) | 25,206 (374), 7 patients | **0.930 [0.890, 0.961]** |
| Bulk, TCGA test split, four cohorts pooled | 142 (73) | 0.747 [0.667, 0.824] |
| Bulk, TCGA test split, within one cohort | 24–45 per cohort | 0.57–0.69 (wide CIs) |
| Holdout Visium, GSE273952 (ccRCC FFPE, 8 new sections) | 38,227 spots (871), 8 patients | **0.934 [0.883, 0.952]** |
| Holdout Visium, GSE351843 (breast), lymphoid aggregates = TLS | 259,176 spots (4,698), 32 patients | **0.948 [0.926, 0.967]** |
| Holdout Visium, GSE351843, aggregates excluded (only H&E-called TLS positive) | 254,667 spots (189), 32 patients | 0.982 [0.969, 0.991] |
| Holdout pseudo-bulk: whole test + holdout Visium sections | 41 (32) | 0.868 [0.735, 0.967] |
| Holdout bulk, CPTAC-PAAD | 129 (54) | 0.673 [0.571, 0.762] |
| Holdout bulk, CPTAC-ccRCC | 86 (25) | 0.595 [0.467, 0.718] |
| Holdout bulk, TCGA-BLCA, HookNet-TLS manual label (any TLS polygon) | 303 (225) | 0.644 [0.572, 0.720] |
| Holdout bulk, TCGA-BLCA, strict label (germinal-centre polygon present) | 303 (114) | 0.624 [0.557, 0.689] |
| Holdout bulk, TCGA-LUSC, HookNet-TLS manual label | 342 (312) | 0.615 [0.514, 0.718] |
| Holdout bulk, TCGA-LUSC, strict label | 342 (98) | 0.571 [0.502, 0.634] |
| Holdout GeoMx ROIs, GSE271255 glioma: TLS vs control ROIs | 81 (61), 20 patients | **0.963 [0.922, 0.995]** |
| Holdout GeoMx AOIs, GSE276935 ovarian: CD20 follicle vs Immune / Stroma / Tumor segments | 289 (78), 11 patients | 0.781 [0.696, 0.880] |
| GSE276935, CD20 vs Immune only (immune cells without a follicle) | 172 (78) | 0.606 [0.488, 0.718] |
| GSE276935, CD20 vs Stroma + Tumor | 195 (78) | 0.921 [0.868, 0.979] |

Maturity (P(mature | TLS), among TLS-positive units with a known maturity) and the 3-class output (macro one-vs-rest
AUROC over no TLS / immature / mature; the AUROC of mature vs everything else in brackets):

| evaluation | n (mature) | P(mature \| TLS) AUROC | 3-class macro AUROC (mature vs rest) |
|---|---|---|---|
| Bulk, TCGA test split | 68 (10) | 0.607 [0.370, 0.812] | 0.700 (0.598) |
| Bulk, CPTAC-PAAD holdout | 54 (11) | 0.539 [0.299, 0.759] | 0.635 (0.567) |
| Bulk, TCGA-BLCA holdout (HookNet GC = mature) | 225 (114) | 0.618 [0.549, 0.688] | 0.591 (0.634) |
| Bulk, TCGA-LUSC holdout (HookNet GC = mature) | 312 (98) | 0.545 [0.474, 0.615] | 0.554 (0.569) |
| USZ test spots | 73 (17) | 0.413 [0.413, 0.601] | – |
| Holdout Visium spots, GSE273952 | 793 (65) | – | 0.941 (0.963) |
| Holdout Visium spots, GSE351843 | 4698 (189) | – | 0.956 (0.979) |
| Holdout Visium spots, both cohorts | 5,491 (254) | 0.670 [0.605, 0.812] | 0.948 (0.969) |
| Holdout pseudo-bulk sections | 32 (7) | – | 0.762 (0.828) |

Mature vs rest is high on spots because mature TLS are also the strongest TLS signal; **mature vs immature among TLS
is weak everywhere** (0.4–0.7, intervals crossing 0.5), and the argmax call never returns "mature" (P(mature) =
P(TLS) · P(mature | TLS) rarely exceeds the other two). Read the 3-class output as a ranking, not as a call. The two
HookNet cohorts are the first bulk maturity test with hundreds of germinal-centre calls: BLCA 0.62 [0.55, 0.69] is the
first bulk maturity interval that excludes 0.5, LUSC does not.

**HookNet-TLS holdout (TCGA-BLCA, TCGA-LUSC).** TLS+ = any TLS polygon on the diagnostic FFPE slide (more inclusive than
the archive LA1+ call: 44 % of the archive's KIRC pathologist negatives carry a HookNet TLS, κ 0.25 on 142 shared kidney
samples, `results/label_ceiling_kirc.tsv`), mature = a germinal-centre polygon; the RNA comes from a different frozen
piece. P(TLS) reaches 0.64 / 0.62 against the inclusive label and 0.62 / 0.57 against the GC-anchored strict label
(`results/ood_hooknet_strict.tsv`) — the same within-cohort band as CPTAC.

**GeoMx regions** (`results/ood_geomx.tsv`, raw model probability, bootstrap over patients): TLS vs control ROIs in
glioma separate almost perfectly (0.96), CD20 follicle segments vs stroma / tumour segments in ovarian cancer too
(0.92), but CD20 vs immune segments without a follicle only 0.61 [0.49, 0.72] (0.77 on the 48 AOIs without an author
QC flag): the model reads lymphocyte content well and the follicle itself weakly, which is the same limit the
maturity head shows.

**Reference points** (`results/baselines.tsv`, `scripts/score_baselines.py`): the same blocks and bootstrap for a dummy
(one constant per unit kind = the gold training prevalence; AUROC 0.5 by construction) and the three published TLS
signatures scored by ssGSEA on the model's gene panel (rankings, no calibration). For maturity the reference is the
germinal-centre gene set `GC_maturity` (10 genes of `signatures.tsv`, ssGSEA, no training), present in every condition
even where it is not a model feature: as head mature (mature against immature among the units with a TLS) and as the
mature class among all units (head 3-class), with its decision thresholds fitted on training rows only, like those of
the signatures. AUROC [95 % CI] of head any:

| evaluation | ours | best signature | 12-chemokine | Cabrita | TLS imprint |
|---|---|---|---|---|---|
| Visium spots, test | **0.930 [0.890, 0.961]** | TLS imprint 0.828 | 0.789 | 0.755 | 0.828 |
| Visium spots, holdout (both cohorts) | **0.940 [0.922, 0.956]** | Cabrita 0.878 | 0.849 | 0.878 | 0.841 |
| Pseudo-bulk sections, holdout | 0.868 [0.735, 0.967] | 12-chemokine 0.934 | 0.934 | 0.872 | 0.906 |
| Bulk, TCGA test split pooled | 0.747 [0.667, 0.824] | TLS imprint 0.729 | 0.596 | 0.387 | 0.729 |
| Bulk, CPTAC-PAAD | 0.673 [0.571, 0.762] | Cabrita 0.643 | 0.576 | 0.643 | 0.636 |
| Bulk, CPTAC-ccRCC | 0.595 [0.467, 0.718] | TLS imprint 0.582 | 0.579 | 0.538 | 0.582 |
| Bulk, TCGA-BLCA (HookNet) | 0.644 [0.572, 0.720] | TLS imprint 0.650 | 0.634 | 0.526 | 0.650 |
| Bulk, TCGA-LUSC (HookNet) | 0.615 [0.514, 0.718] | TLS imprint 0.583 | 0.540 | 0.566 | 0.583 |
| GeoMx GSE271255, TLS vs control ROIs | 0.963 [0.922, 0.995] | TLS imprint 0.985 | 0.691 | 0.732 | 0.985 |
| GeoMx GSE276935, CD20 vs other segments | **0.781 [0.696, 0.880]** | 12-chemokine 0.686 | 0.686 | 0.686 | 0.596 |

The model's margin is on spots (+0.06 to +0.10 over the best signature) and on the ovarian follicle contrast; on bulk
within one cohort it sits in the same 0.55–0.70 band as the best signature on every cohort, in the same bootstrap
interval; on the glioma ROIs the TLS imprint (plasma-cell / immunoglobulin genes) is as good or better; on whole-section
pseudo-bulks the 12-chemokine score is higher (41 sections, wide intervals). Pooled across cohorts a signature can even
be anticorrelated (Cabrita 0.34–0.39 pooled) because it tracks cancer type, which is why within-cohort rows are the
ones to read.

**Self-distillation ablation** (`results/ablation_distillation.tsv`): teacher (Visium only) vs student (Visium + TCGA
pseudo-labels), AUROC on the TCGA test split pooled 0.753 → 0.747,
CPTAC-PAAD 0.659 → 0.673, Visium test spots
0.935 → 0.930: no change beyond the bootstrap noise. The direct 3-class LightGBM
(`results/cv_forms.tsv`) wins the 3-class macro AUROC out-of-fold but loses P(TLS) on the GSE175540 test spots
(0.756 vs 0.930: it never trains on TLS spots of unknown maturity) and has no calibration, so the hierarchy is deployed.

Holdout Visium: spot AUROC, bootstrap over patients (`results/ood_visium.tsv`, per section in
`results/ood_visium_sections.tsv`; median per-section AUROC 0.88 ccRCC, 0.96 breast). The breast cohort is new tissue,
new chemistry (CytAssist, probe set v2; 95 of the 5,050 model genes absent → 0) and its negatives include 38,926
spots of diffuse lymphocytic infiltrate. With aggregates excluded only 6 sections carry a positive and AUPRC is
0.06 (189 positives in 254k spots): the ranking holds, the calibrated probabilities over-call TLS there. Previous
version (spot and bulk gold labels trained together, no maturity): Visium test 0.938, bulk pooled 0.763, CPTAC-PAAD 0.687.

Held-out Visium sections (patients never seen in training): expert 3-class label, P(TLS) on one colour scale capped
at the 99th percentile (TLS cover only ~4 % of spots), and the argmax class call:

![Predicted P(TLS) on held-out Visium sections](results/figures/04_spot_maps.png)

The same on four holdout sections (ccRCC P_16; breast P22 / P26 with H&E-called TLS, P17 with a lymphoid aggregate only):

![Predicted P(TLS) on OOD Visium sections](results/figures/04_spot_maps_ood.png)

What the P(TLS) head uses (final LightGBM student, top-20 features; left: mean |SHAP|, right: SHAP per unit coloured
by feature value):

![SHAP of the final TLS model](results/figures/03_shap_any.png)

Interactive ROC curves per cohort (our model vs the published signatures) and a UMAP of the immunotherapy
samples: [online report](https://onion-42.github.io/tls-spatial-bulk/report.html).

**Immunotherapy cohorts** (previous model with the local cohorts — notebook 05 needs the local ICI data and was not
re-run after the 2026-11-09 retrain; 2,689 ICI-treated patients, 6 cancer types; adjusted Cox / logistic models vs three
published TLS signatures, `results/ici/`): a higher TLS score goes with longer OS / PFS and more responses, but
the effect is small (pooled OS HR 0.92 per SD), and the model is **not better than the 12-chemokine signature** —
it adds nothing on top of it (likelihood-ratio tests ≈ null). An interaction of the two scores is a hypothesis
only (bladder IMvigor210 and ccRCC, not corrected for multiplicity).

![OS: adjusted HR per SD and ΔC-index of our score vs each signature, per cancer type](results/figures/05_forest_OS.png)
**Limitations.** Spots work; bulk within one cohort is weak (~0.55–0.70 for every model family, signatures
included), and every TCGA label is read on the diagnostic FFPE slide while the RNA comes from a different, frozen
piece of the tumour (TLS sit at the periphery, RNA pieces come from the centre), which caps what any bulk model can
reach there; the HookNet-TLS cohorts (BLCA / LUSC, 0.62–0.64) confirm the band. Bulk probabilities over-call TLS on a
new cohort — use the ranking. GeoMx ROIs are scored with the raw probability (no ROI calibration data) and the model
separates follicles from other immune regions only weakly (0.61). Maturity rests on 6 USZ training
patients: mature vs immature among TLS is near chance on bulk and weak on spots; the 3-class output is a ranking.
Self-distillation on TCGA did not improve the bulk arm.

**TabPFN side experiment** (2026-11-23, branch `tabpfn`; `scripts/compare_tabpfn.py`, the deployed model is only
read). Question: does a tabular foundation model (TabPFN-3.5, in-context learning, non-commercial weights) beat
LightGBM on the same rows? Four models, each as a teacher (gold Visium train rows) and as a student (plus the TCGA
distill rows with the soft labels of its own teacher): dummy (training prevalence), logreg (family `enet`), lgbm,
tabpfn. First run: one shared panel of 200 features per head (the deployed `shap` selector), raw head probabilities,
1,000 bootstrap replicates; "better" = the paired-bootstrap interval of the AUROC difference excludes 0. Head P(TLS),
AUROC teacher / student:

| block | n (TLS+) | dummy | logreg | lgbm | tabpfn |
|---|---|---|---|---|---|
| test, bulk pooled | 142 (73) | 0.5 | 0.298 / 0.700 | 0.753 / 0.748 | 0.761 / 0.760 |
| test, Visium spots | 25,206 (374) | 0.5 | 0.189 / 0.477 | 0.935 / 0.930 | 0.933 / 0.938 |
| holdout, bulk pooled | 860 (616) | 0.5 | 0.397 / 0.436 | 0.684 / 0.689 | 0.668 / 0.675 |
| holdout, Visium spots | 297,403 (5,569) | 0.5 | 0.136 / 0.605 | 0.938 / 0.939 | 0.940 / 0.945 |

**TabPFN is not better than LightGBM.** No difference on the test blocks and on the holdout spots; on the pooled
holdout bulk it is slightly worse (teacher −0.016, 95 % CI −0.031 to −0.002; student −0.014, −0.026 to −0.000). Over
all 52 block × head pairs per role: teacher 2 better / 21 no difference / 3 worse, student 3 / 21 / 2, not corrected
for multiplicity, so the isolated calls are within what chance gives. Distillation changes TabPFN as little as it
changes LightGBM. The same ceiling as above applies: within-cohort bulk stays at ~0.55–0.70 whatever the classifier.
Caveats: (1) the `enet` family ranks below chance here, as it already did in the teacher CV
(`results/cv_stage_b_any.tsv`: 0.22 with `shap`, 0.45 with `corr`), so the logreg column is not a usable linear
baseline and "tabpfn better than logreg" says nothing about TabPFN — cause not investigated; (2) TabPFN-3.5 takes no
row weights (`SAMPLE_WEIGHT_MODE` unset), so its sample weights and soft labels enter through one weighted bootstrap
of the fit rows — an approximation of the exact distillation the other two get; (3) no GeoMx block; the maturity head
on the 73 test spots and the per-section blocks (n = 2–7) have degenerate intervals. Full tables:
`results/tabpfn_comparison.tsv`, `results/tabpfn_deltas.tsv`.

Per-model feature selection (`--selection own`, now the default of the script: lgbm by its own SHAP, logreg by its
own elastic-net coefficients — selector `coef`, tabpfn on every base column — selector `all`, 5,512 columns) is
implemented and tested, but **the full run is not done yet**. Pilot only (TabPFN teacher, head P(TLS), test split,
200 bootstrap replicates, not a paired comparison): bulk pooled 0.682 (0.600–0.767) against 0.761 (0.671–0.837) with
the shared panel, Visium spots 0.927 against 0.933. Cost on one 24 GB GPU: fit 21,624 rows in ~2 min, 9–10.5 GB peak
GPU memory, ~2–4.5 s per 1,000 scored units; the shared-panel run took 1 h 51 min.

```bash
uv sync --group tabpfn                                   # torch + tabpfn; weights need a Prior Labs licence token
uv run python scripts/compare_tabpfn.py --pilot          # time and GPU memory first
uv run python scripts/compare_tabpfn.py                  # --selection own -> results/tabpfn_*_own.tsv
uv run python scripts/compare_tabpfn.py --selection shared   # the run reported above
```

## Models × conditions

Five training conditions, each changing one thing against the previous one; every condition uses the same cohort
roles (`config.yaml`) and is retrained from its own unit table (`scripts/run_conditions.py`, one Slurm job each,
`scripts/slurm/README.md`).

| code | change against the previous condition |
|---|---|
| `base` | no spot QC, maturity labels as before (legacy), no new features, no label penalty |
| `qc` | spot QC on (`qc.min_genes: 200`); sections with median UMI < 1000 flagged `low_depth` and kept |
| `qc_sfl` | mature = secondary follicle (SFL) only; GSE175540 maturity from the GSE273952 re-annotation |
| `qc_sfl_feat` | features: germinal-centre gene set `GC_maturity` + 500 robust highly variable genes |
| `qc_sfl_feat_pen` | distillation with a hard-label penalty (λ = 1.0) on cohorts with an independent label |

The model saved before this work (`saved_v1`) is not in the matrix: it needs genes (e.g. `ADIRF`) that today's gene
panel no longer keeps, so it cannot be scored on the current unit table. Every metric is reported on
all rows and on the rows that pass QC / without `low_depth` sections (`rows`), and for maturity also against the SFL
definition (`labels`), so the conditions can be compared on the same rows and the same labels.

Main metric: the F1 of mature TLS. F1, precision and recall need a yes / no answer, so every model has decision
thresholds, one per head and unit kind (spots, bulk). A threshold is the cut with the best F1 on training rows only:
out-of-fold predictions of the Visium train spots (weighted back to their natural prevalence) and the
pathologist-labelled TCGA distill samples. Test and holdout rows never move it. The 3-class answer: no TLS below the
`any` threshold, else mature at or above the `mature` threshold, else immature. Candidates in cross-validation are
ranked by this F1 with model and threshold both out of fold (before 2026-11-29 by AUROC): head `any` by its own F1
(`f1_spot`), head `mature` by the F1 of mature TLS among all train spots, combined with the chosen head `any`
(`f1_mature_spot`). The own F1 of head `mature` hardly separates candidates: about a third of the TLS spots is
mature, so calling every TLS mature already scores about 0.52. Every F1 table
opens with the row `every unit called positive`: the F1 a model gets for free in that block. Compare F1 values inside
one table only. `weighted_f1` is dominated by the largest class (no TLS) and stays high for a model that finds no
mature TLS; GeoMx regions have no training rows, hence no threshold and no F1.

What the matrix shows (2026-11-30, all 5 conditions retrained):

- Head `any` transfers. On holdout spots TabPFN is best (teacher F1 0.30–0.32); `lgbm`, TabPFN and LightAutoML beat the
  best published signature (Cabrita, 0.21–0.23), `logreg` is level with it and `pca_logreg` is below it.
- Mature TLS among all spots does not transfer as a decision. Rankings are fair (head `mature` AUROC up to about
  0.73), but the F1 of mature TLS among all holdout spots stays at 0.01–0.07: mature TLS are about 0.08 % of the
  holdout spots, far rarer than in training, so a threshold fitted on training rows lands in the wrong place.
- The GC gene set without training (`GC gene set (GC_maturity)`, thresholds from training rows like every model)
  scores 0.070–0.078 there and matches or beats every trained model; only the LightAutoML student of
  `qc_sfl_feat_pen` comes close (0.073).
- On bulk, the `mature` thresholds fitted on the distill samples are very small (the probability scale shifts from
  spots to bulk), and many models reach exactly the F1 of `every unit called positive`: they call every sample mature.
- Spot QC, SFL labels, new features and the label penalty change these numbers by less than their confidence
  intervals. The largest gain is the label penalty for the LightAutoML student (0.032 → 0.073), and even there the
  intervals overlap.

<!-- model-matrix:start -->
**F1, mature among 3 classes (mature = SFL), test: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| deployed | 0.174 [0.000, 0.237] | 0.144 [0.000, 0.236] | 0.130 [0.000, 0.184] | 0.157 [0.000, 0.186] | 0.296 [0.000, 0.345] |
| logreg (teacher) | 0.156 [0.000, 0.282] | 0.099 [0.000, 0.198] | 0.105 [0.000, 0.191] | 0.125 [0.000, 0.244] | 0.125 [0.000, 0.244] |
| logreg (student) | 0.126 [0.000, 0.235] | 0.115 [0.000, 0.223] | 0.121 [0.000, 0.221] | 0.186 [0.000, 0.330] | 0.207 [0.000, 0.305] |
| lgbm (teacher) | 0.179 [0.000, 0.269] | 0.203 [0.000, 0.298] | 0.193 [0.000, 0.283] | 0.189 [0.000, 0.274] | 0.189 [0.000, 0.274] |
| lgbm (student) | 0.144 [0.000, 0.224] | 0.149 [0.000, 0.256] | 0.165 [0.000, 0.240] | 0.120 [0.000, 0.190] | 0.192 [0.000, 0.271] |
| pca_logreg (teacher) | 0.120 [0.000, 0.203] | 0.101 [0.000, 0.189] | 0.280 [0.000, 0.337] | 0.215 [0.000, 0.266] | 0.215 [0.000, 0.266] |
| pca_logreg (student) | 0.143 [0.000, 0.214] | 0.118 [0.000, 0.173] | 0.121 [0.000, 0.157] | 0.127 [0.000, 0.166] | 0.407 [0.000, 0.453] |
| tabpfn (teacher) | 0.241 [0.000, 0.323] | 0.268 [0.000, 0.352] | 0.360 [0.000, 0.438] | 0.272 [0.000, 0.354] | 0.272 [0.000, 0.354] |
| tabpfn (student) | 0.260 [0.000, 0.344] | 0.253 [0.000, 0.342] | 0.381 [0.000, 0.476] | 0.226 [0.000, 0.294] | 0.302 [0.000, 0.391] |
| lightautoml (teacher) | 0.115 [0.000, 0.174] | 0.339 [0.000, 0.459] | 0.465 [0.000, 0.526] | 0.197 [0.000, 0.222] | 0.191 [0.000, 0.214] |
| lightautoml (student) | 0.283 [0.000, 0.395] | 0.317 [0.000, 0.417] | 0.307 [0.000, 0.339] | 0.387 [0.000, 0.460] | 0.462 [0.000, 0.547] |
| GC gene set (GC_maturity) | 0.348 [0.000, 0.444] | 0.353 [0.000, 0.450] | 0.353 [0.000, 0.450] | 0.331 [0.000, 0.423] | 0.331 [0.000, 0.423] |

**F1, mature among 3 classes (mature = SFL), holdout: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| deployed | 0.014 [0.004, 0.026] | 0.014 [0.005, 0.026] | 0.013 [0.004, 0.025] | 0.016 [0.005, 0.032] | 0.027 [0.008, 0.061] |
| logreg (teacher) | 0.011 [0.003, 0.021] | 0.012 [0.003, 0.023] | 0.013 [0.004, 0.024] | 0.014 [0.004, 0.027] | 0.014 [0.004, 0.027] |
| logreg (student) | 0.010 [0.003, 0.019] | 0.012 [0.004, 0.024] | 0.013 [0.004, 0.025] | 0.018 [0.005, 0.035] | 0.015 [0.005, 0.029] |
| lgbm (teacher) | 0.014 [0.004, 0.027] | 0.015 [0.005, 0.029] | 0.015 [0.005, 0.029] | 0.014 [0.004, 0.027] | 0.014 [0.004, 0.027] |
| lgbm (student) | 0.013 [0.004, 0.024] | 0.014 [0.004, 0.027] | 0.014 [0.005, 0.028] | 0.012 [0.004, 0.023] | 0.014 [0.004, 0.027] |
| pca_logreg (teacher) | 0.010 [0.003, 0.018] | 0.010 [0.003, 0.018] | 0.027 [0.008, 0.062] | 0.023 [0.006, 0.052] | 0.023 [0.006, 0.052] |
| pca_logreg (student) | 0.010 [0.003, 0.019] | 0.010 [0.003, 0.019] | 0.011 [0.003, 0.022] | 0.014 [0.004, 0.027] | 0.039 [0.012, 0.089] |
| tabpfn (teacher) | 0.019 [0.006, 0.035] | 0.020 [0.006, 0.037] | 0.023 [0.007, 0.043] | 0.020 [0.006, 0.038] | 0.020 [0.006, 0.038] |
| tabpfn (student) | 0.016 [0.005, 0.030] | 0.018 [0.006, 0.033] | 0.029 [0.009, 0.056] | 0.019 [0.006, 0.035] | 0.024 [0.008, 0.044] |
| lightautoml (teacher) | 0.011 [0.003, 0.022] | 0.023 [0.008, 0.041] | 0.057 [0.019, 0.110] | 0.015 [0.004, 0.029] | 0.015 [0.004, 0.029] |
| lightautoml (student) | 0.019 [0.006, 0.035] | 0.022 [0.007, 0.038] | 0.020 [0.006, 0.036] | 0.032 [0.011, 0.058] | 0.073 [0.024, 0.142] |
| GC gene set (GC_maturity) | 0.070 [0.024, 0.122] | 0.070 [0.024, 0.122] | 0.070 [0.024, 0.122] | 0.078 [0.027, 0.134] | 0.078 [0.027, 0.134] |

**F1, mature among 3 classes, holdout: bulk** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.340 | 0.340 | 0.340 | 0.340 | 0.340 |
| deployed | 0.270 [0.207, 0.331] | 0.343 [0.289, 0.390] | 0.288 [0.236, 0.343] | 0.353 [0.304, 0.398] | 0.378 [0.328, 0.427] |
| logreg (teacher) | 0.247 [0.195, 0.296] | 0.345 [0.298, 0.390] | 0.331 [0.285, 0.375] | 0.330 [0.280, 0.375] | 0.330 [0.280, 0.375] |
| logreg (student) | 0.258 [0.203, 0.307] | 0.335 [0.288, 0.379] | 0.329 [0.284, 0.372] | 0.339 [0.291, 0.384] | 0.379 [0.328, 0.426] |
| lgbm (teacher) | 0.332 [0.284, 0.380] | 0.319 [0.271, 0.367] | 0.335 [0.286, 0.381] | 0.341 [0.290, 0.388] | 0.341 [0.290, 0.388] |
| lgbm (student) | 0.332 [0.281, 0.377] | 0.324 [0.273, 0.370] | 0.336 [0.284, 0.386] | 0.350 [0.301, 0.398] | 0.371 [0.320, 0.417] |
| pca_logreg (teacher) | 0.321 [0.275, 0.366] | 0.316 [0.268, 0.364] | 0.310 [0.251, 0.371] | 0.336 [0.278, 0.396] | 0.336 [0.278, 0.396] |
| pca_logreg (student) | 0.298 [0.251, 0.345] | 0.317 [0.270, 0.363] | 0.330 [0.277, 0.379] | 0.321 [0.271, 0.370] | 0.364 [0.301, 0.429] |
| tabpfn (teacher) | 0.359 [0.311, 0.405] | 0.358 [0.310, 0.402] | 0.359 [0.312, 0.403] | 0.356 [0.310, 0.401] | 0.356 [0.310, 0.401] |
| tabpfn (student) | 0.369 [0.320, 0.414] | 0.371 [0.322, 0.417] | 0.372 [0.323, 0.418] | 0.386 [0.336, 0.431] | 0.392 [0.341, 0.439] |
| lightautoml (teacher) | 0.334 [0.287, 0.379] | 0.325 [0.277, 0.373] | 0.325 [0.277, 0.372] | 0.371 [0.317, 0.423] | 0.374 [0.321, 0.425] |
| lightautoml (student) | 0.311 [0.264, 0.360] | 0.328 [0.280, 0.376] | 0.342 [0.296, 0.388] | 0.352 [0.302, 0.397] | 0.404 [0.353, 0.450] |
| GC gene set (GC_maturity) | 0.386 [0.317, 0.455] | 0.386 [0.317, 0.455] | 0.386 [0.317, 0.455] | 0.385 [0.316, 0.457] | 0.385 [0.316, 0.457] |

**F1, head mature, CV on train spots (each condition's own labels)** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.616 | 0.609 | 0.522 | 0.522 | 0.522 |
| cv: signature|- | 0.616 | 0.614 | 0.462 | 0.462 | 0.462 |
| cv: pca_logreg|- | 0.610 | 0.579 | 0.493 | 0.492 | 0.492 |
| cv: lgbm|shap | 0.595 | 0.594 | 0.476 | 0.483 | 0.483 |
| cv: enet|shap | 0.606 | 0.593 | 0.523 | 0.501 | 0.501 |
| cv: lgbm|corr | 0.606 | 0.588 | 0.505 | 0.484 | 0.484 |
| cv: ktsp|corr | 0.473 | 0.594 | 0.533 | 0.541 | 0.541 |
| cv: ktsp|shap | 0.616 | 0.595 | 0.485 | 0.509 | 0.509 |
| cv: enet|corr | 0.594 | 0.592 | 0.495 | 0.494 | 0.494 |

**F1, head mature (mature = SFL), holdout: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.083 | 0.083 | 0.083 | 0.083 | 0.083 |
| deployed | 0.088 [0.024, 0.190] | 0.088 [0.025, 0.192] | 0.088 [0.024, 0.189] | 0.093 [0.026, 0.208] | 0.110 [0.028, 0.246] |
| logreg (teacher) | 0.085 [0.023, 0.184] | 0.085 [0.023, 0.184] | 0.091 [0.026, 0.196] | 0.091 [0.026, 0.194] | 0.091 [0.026, 0.194] |
| logreg (student) | 0.084 [0.023, 0.182] | 0.085 [0.023, 0.184] | 0.090 [0.025, 0.192] | 0.098 [0.028, 0.216] | 0.091 [0.026, 0.194] |
| lgbm (teacher) | 0.083 [0.022, 0.180] | 0.083 [0.023, 0.180] | 0.083 [0.022, 0.180] | 0.084 [0.023, 0.185] | 0.084 [0.023, 0.185] |
| lgbm (student) | 0.083 [0.022, 0.180] | 0.088 [0.024, 0.190] | 0.089 [0.024, 0.192] | 0.083 [0.022, 0.180] | 0.084 [0.023, 0.185] |
| pca_logreg (teacher) | 0.083 [0.022, 0.180] | 0.086 [0.023, 0.185] | 0.123 [0.034, 0.276] | 0.118 [0.033, 0.266] | 0.118 [0.033, 0.266] |
| pca_logreg (student) | 0.084 [0.023, 0.183] | 0.085 [0.023, 0.184] | 0.088 [0.024, 0.187] | 0.091 [0.025, 0.195] | 0.126 [0.033, 0.273] |
| tabpfn (teacher) | 0.083 [0.022, 0.181] | 0.083 [0.022, 0.180] | 0.092 [0.026, 0.197] | 0.083 [0.022, 0.180] | 0.083 [0.022, 0.180] |
| tabpfn (student) | 0.083 [0.022, 0.180] | 0.083 [0.022, 0.180] | 0.103 [0.028, 0.219] | 0.083 [0.022, 0.180] | 0.092 [0.025, 0.197] |
| lightautoml (teacher) | 0.084 [0.023, 0.182] | 0.093 [0.027, 0.198] | 0.138 [0.041, 0.288] | 0.086 [0.023, 0.184] | 0.087 [0.023, 0.186] |
| lightautoml (student) | 0.091 [0.026, 0.193] | 0.095 [0.028, 0.200] | 0.098 [0.029, 0.205] | 0.112 [0.032, 0.236] | 0.142 [0.043, 0.295] |
| GC gene set (GC_maturity) | 0.095 [0.026, 0.203] | 0.088 [0.024, 0.192] | 0.095 [0.026, 0.203] | 0.101 [0.028, 0.213] | 0.101 [0.028, 0.213] |

**F1, head mature, holdout: bulk** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.501 | 0.501 | 0.501 | 0.501 | 0.501 |
| deployed | 0.316 [0.244, 0.384] | 0.475 [0.423, 0.527] | 0.400 [0.338, 0.456] | 0.492 [0.440, 0.543] | 0.493 [0.439, 0.541] |
| logreg (teacher) | 0.498 [0.442, 0.552] | 0.503 [0.452, 0.553] | 0.486 [0.430, 0.538] | 0.463 [0.406, 0.514] | 0.463 [0.406, 0.514] |
| logreg (student) | 0.497 [0.439, 0.553] | 0.491 [0.440, 0.541] | 0.483 [0.427, 0.535] | 0.472 [0.416, 0.524] | 0.497 [0.444, 0.547] |
| lgbm (teacher) | 0.471 [0.418, 0.522] | 0.484 [0.430, 0.542] | 0.492 [0.441, 0.542] | 0.503 [0.452, 0.551] | 0.503 [0.452, 0.551] |
| lgbm (student) | 0.467 [0.413, 0.519] | 0.501 [0.447, 0.552] | 0.495 [0.443, 0.546] | 0.504 [0.454, 0.553] | 0.501 [0.450, 0.551] |
| pca_logreg (teacher) | 0.502 [0.450, 0.551] | 0.488 [0.435, 0.540] | 0.428 [0.364, 0.486] | 0.463 [0.402, 0.517] | 0.463 [0.402, 0.517] |
| pca_logreg (student) | 0.470 [0.417, 0.522] | 0.501 [0.450, 0.551] | 0.493 [0.440, 0.545] | 0.484 [0.432, 0.535] | 0.452 [0.385, 0.513] |
| tabpfn (teacher) | 0.497 [0.444, 0.548] | 0.501 [0.450, 0.551] | 0.504 [0.453, 0.554] | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] |
| tabpfn (student) | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] |
| lightautoml (teacher) | 0.495 [0.442, 0.545] | 0.487 [0.435, 0.538] | 0.484 [0.432, 0.533] | 0.509 [0.456, 0.560] | 0.509 [0.456, 0.560] |
| lightautoml (student) | 0.475 [0.419, 0.527] | 0.501 [0.450, 0.551] | 0.501 [0.450, 0.551] | 0.500 [0.449, 0.549] | 0.503 [0.451, 0.553] |
| GC gene set (GC_maturity) | 0.425 [0.355, 0.483] | 0.425 [0.355, 0.483] | 0.425 [0.355, 0.483] | 0.424 [0.357, 0.485] | 0.424 [0.357, 0.485] |

**F1, head any, CV on train spots** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.081 | 0.079 | 0.079 | 0.079 | 0.079 |
| cv: lgbm|corr | 0.338 | 0.335 | 0.335 | 0.344 | 0.344 |
| cv: signature|- | 0.333 | 0.305 | 0.305 | 0.313 | 0.313 |
| cv: lgbm|shap | 0.313 | 0.314 | 0.314 | 0.326 | 0.326 |
| cv: enet|corr | 0.301 | 0.326 | 0.326 | 0.332 | 0.332 |
| cv: pca_logreg|- | 0.285 | 0.305 | 0.305 | 0.306 | 0.306 |
| cv: enet|shap | 0.273 | 0.282 | 0.282 | 0.311 | 0.311 |
| cv: ktsp|shap | 0.171 | 0.241 | 0.241 | 0.232 | 0.232 |
| cv: ktsp|corr | 0.166 | 0.148 | 0.148 | 0.133 | 0.133 |

**F1, head any, holdout: Visium spots** (rows: `qc_pass`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 |
| deployed | 0.238 [0.177, 0.305] | 0.229 [0.170, 0.293] | 0.229 [0.170, 0.293] | 0.216 [0.159, 0.278] | 0.245 [0.181, 0.321] |
| dummy | — | — | — | — | — |
| logreg (teacher) | 0.200 [0.144, 0.259] | 0.205 [0.154, 0.259] | 0.205 [0.154, 0.259] | 0.220 [0.167, 0.278] | 0.220 [0.167, 0.278] |
| logreg (student) | 0.191 [0.137, 0.250] | 0.215 [0.162, 0.272] | 0.215 [0.162, 0.272] | 0.235 [0.179, 0.297] | 0.236 [0.179, 0.297] |
| lgbm (teacher) | 0.265 [0.200, 0.338] | 0.276 [0.210, 0.347] | 0.276 [0.210, 0.347] | 0.262 [0.198, 0.332] | 0.262 [0.198, 0.332] |
| lgbm (student) | 0.242 [0.181, 0.310] | 0.232 [0.173, 0.298] | 0.232 [0.173, 0.298] | 0.224 [0.166, 0.288] | 0.258 [0.194, 0.333] |
| pca_logreg (teacher) | 0.191 [0.136, 0.256] | 0.167 [0.118, 0.227] | 0.167 [0.118, 0.227] | 0.164 [0.115, 0.222] | 0.164 [0.115, 0.222] |
| pca_logreg (student) | 0.181 [0.127, 0.245] | 0.179 [0.126, 0.245] | 0.179 [0.126, 0.245] | 0.183 [0.128, 0.250] | 0.198 [0.140, 0.271] |
| tabpfn (teacher) | 0.302 [0.237, 0.371] | 0.315 [0.250, 0.380] | 0.315 [0.250, 0.380] | 0.324 [0.256, 0.395] | 0.324 [0.256, 0.395] |
| tabpfn (student) | 0.285 [0.215, 0.359] | 0.294 [0.227, 0.365] | 0.294 [0.227, 0.365] | 0.307 [0.237, 0.379] | 0.307 [0.237, 0.380] |
| lightautoml (teacher) | 0.204 [0.153, 0.257] | 0.302 [0.232, 0.379] | 0.302 [0.231, 0.379] | 0.237 [0.178, 0.302] | 0.230 [0.173, 0.294] |
| lightautoml (student) | 0.265 [0.197, 0.341] | 0.273 [0.207, 0.348] | 0.256 [0.189, 0.329] | 0.285 [0.215, 0.365] | 0.273 [0.205, 0.350] |
| Cabrita (TLS_SKCM) | 0.231 [0.176, 0.273] | 0.211 [0.157, 0.255] | 0.211 [0.157, 0.255] | 0.213 [0.158, 0.256] | 0.213 [0.158, 0.256] |
| 12-chemokine (TLS_Chem) | 0.150 [0.100, 0.205] | 0.152 [0.102, 0.208] | 0.152 [0.102, 0.208] | 0.153 [0.101, 0.208] | 0.153 [0.101, 0.208] |
| TLS imprint (Meylan 2022) | 0.115 [0.084, 0.145] | 0.113 [0.083, 0.142] | 0.113 [0.083, 0.142] | 0.093 [0.065, 0.121] | 0.093 [0.065, 0.121] |

**F1, head any, holdout: bulk** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| every unit called positive | 0.769 | 0.769 | 0.769 | 0.769 | 0.769 |
| deployed | 0.769 [0.741, 0.797] | 0.751 [0.723, 0.781] | 0.751 [0.723, 0.781] | 0.764 [0.737, 0.792] | 0.758 [0.729, 0.786] |
| dummy | — | — | — | — | — |
| logreg (teacher) | 0.649 [0.615, 0.683] | 0.763 [0.735, 0.787] | 0.763 [0.735, 0.787] | 0.770 [0.743, 0.794] | 0.770 [0.743, 0.794] |
| logreg (student) | 0.657 [0.624, 0.689] | 0.765 [0.737, 0.789] | 0.765 [0.737, 0.789] | 0.769 [0.741, 0.793] | 0.780 [0.752, 0.807] |
| lgbm (teacher) | 0.755 [0.728, 0.783] | 0.744 [0.715, 0.774] | 0.744 [0.715, 0.774] | 0.742 [0.712, 0.771] | 0.742 [0.712, 0.771] |
| lgbm (student) | 0.768 [0.740, 0.796] | 0.732 [0.701, 0.763] | 0.732 [0.701, 0.763] | 0.749 [0.722, 0.778] | 0.766 [0.738, 0.794] |
| pca_logreg (teacher) | 0.717 [0.687, 0.745] | 0.732 [0.702, 0.760] | 0.732 [0.702, 0.760] | 0.720 [0.690, 0.747] | 0.720 [0.690, 0.747] |
| pca_logreg (student) | 0.710 [0.679, 0.738] | 0.724 [0.694, 0.752] | 0.724 [0.694, 0.752] | 0.715 [0.684, 0.743] | 0.748 [0.721, 0.776] |
| tabpfn (teacher) | 0.784 [0.757, 0.810] | 0.779 [0.751, 0.805] | 0.779 [0.751, 0.805] | 0.781 [0.754, 0.806] | 0.781 [0.754, 0.806] |
| tabpfn (student) | 0.789 [0.761, 0.815] | 0.786 [0.758, 0.811] | 0.786 [0.758, 0.811] | 0.782 [0.754, 0.809] | 0.768 [0.738, 0.795] |
| lightautoml (teacher) | 0.733 [0.703, 0.763] | 0.733 [0.702, 0.761] | 0.733 [0.702, 0.761] | 0.745 [0.716, 0.773] | 0.741 [0.714, 0.769] |
| lightautoml (student) | 0.703 [0.672, 0.735] | 0.717 [0.686, 0.746] | 0.764 [0.738, 0.789] | 0.734 [0.705, 0.764] | 0.778 [0.750, 0.803] |
| Cabrita (TLS_SKCM) | 0.768 [0.740, 0.792] | 0.768 [0.740, 0.792] | 0.768 [0.740, 0.792] | 0.768 [0.740, 0.792] | 0.768 [0.740, 0.792] |
| 12-chemokine (TLS_Chem) | 0.753 [0.726, 0.779] | 0.753 [0.726, 0.779] | 0.753 [0.726, 0.779] | 0.754 [0.727, 0.780] | 0.754 [0.727, 0.780] |
| TLS imprint (Meylan 2022) | 0.721 [0.692, 0.751] | 0.722 [0.693, 0.752] | 0.722 [0.693, 0.752] | 0.741 [0.712, 0.769] | 0.741 [0.712, 0.769] |

**AUPRC, head mature (mature = SFL), holdout: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.128 [0.030, 0.256] | 0.099 [0.032, 0.247] | 0.094 [0.026, 0.264] | 0.062 [0.016, 0.167] | 0.066 [0.017, 0.177] |
| logreg (teacher) | 0.082 [0.018, 0.196] | 0.080 [0.023, 0.184] | 0.083 [0.027, 0.215] | 0.078 [0.024, 0.207] | 0.078 [0.024, 0.207] |
| logreg (student) | 0.080 [0.017, 0.195] | 0.085 [0.023, 0.206] | 0.085 [0.027, 0.224] | 0.080 [0.023, 0.214] | 0.076 [0.023, 0.205] |
| lgbm (teacher) | 0.129 [0.031, 0.285] | 0.116 [0.038, 0.269] | 0.084 [0.025, 0.238] | 0.084 [0.027, 0.209] | 0.084 [0.027, 0.209] |
| lgbm (student) | 0.110 [0.030, 0.258] | 0.121 [0.036, 0.283] | 0.076 [0.022, 0.212] | 0.081 [0.025, 0.205] | 0.082 [0.027, 0.205] |
| pca_logreg (teacher) | 0.145 [0.031, 0.274] | 0.164 [0.033, 0.295] | 0.116 [0.027, 0.257] | 0.117 [0.026, 0.258] | 0.117 [0.026, 0.258] |
| pca_logreg (student) | 0.154 [0.034, 0.296] | 0.158 [0.034, 0.293] | 0.124 [0.028, 0.264] | 0.115 [0.028, 0.262] | 0.125 [0.030, 0.271] |
| tabpfn (teacher) | 0.131 [0.040, 0.273] | 0.139 [0.040, 0.275] | 0.110 [0.031, 0.261] | 0.100 [0.027, 0.265] | 0.100 [0.027, 0.265] |
| tabpfn (student) | 0.104 [0.033, 0.251] | 0.086 [0.025, 0.240] | 0.090 [0.025, 0.243] | 0.100 [0.027, 0.275] | 0.102 [0.028, 0.270] |
| lightautoml (teacher) | 0.095 [0.027, 0.233] | 0.118 [0.035, 0.268] | 0.101 [0.030, 0.254] | 0.075 [0.022, 0.184] | 0.075 [0.022, 0.184] |
| lightautoml (student) | 0.093 [0.028, 0.222] | 0.121 [0.033, 0.284] | 0.097 [0.028, 0.232] | 0.133 [0.036, 0.275] | 0.115 [0.032, 0.256] |
| GC gene set (GC_maturity) | 0.136 [0.038, 0.267] | 0.136 [0.038, 0.267] | 0.136 [0.038, 0.267] | 0.142 [0.038, 0.279] | 0.142 [0.038, 0.279] |

**AUROC, head any, CV on train spots** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| cv: lgbm|corr | 0.840 | 0.839 | 0.839 | 0.839 | 0.839 |
| cv: signature|- | 0.825 | 0.821 | 0.821 | 0.821 | 0.821 |
| cv: lgbm|shap | 0.841 | 0.840 | 0.840 | 0.839 | 0.839 |
| cv: enet|corr | 0.819 | 0.828 | 0.828 | 0.828 | 0.828 |
| cv: pca_logreg|- | 0.818 | 0.833 | 0.833 | 0.833 | 0.833 |
| cv: enet|shap | 0.828 | 0.833 | 0.833 | 0.838 | 0.838 |
| cv: ktsp|shap | 0.787 | 0.813 | 0.813 | 0.814 | 0.814 |
| cv: ktsp|corr | 0.739 | 0.736 | 0.736 | 0.740 | 0.740 |

**AUROC, head any, test: Visium spots** (rows: `qc_pass`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.878 [0.755, 0.956] | 0.876 [0.758, 0.954] | 0.876 [0.758, 0.954] | 0.870 [0.743, 0.953] | 0.877 [0.764, 0.952] |
| dummy | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| logreg (teacher) | 0.885 [0.819, 0.941] | 0.908 [0.863, 0.948] | 0.908 [0.863, 0.948] | 0.908 [0.859, 0.947] | 0.908 [0.859, 0.947] |
| logreg (student) | 0.888 [0.821, 0.944] | 0.911 [0.867, 0.950] | 0.911 [0.867, 0.950] | 0.910 [0.861, 0.949] | 0.906 [0.852, 0.949] |
| lgbm (teacher) | 0.857 [0.701, 0.948] | 0.878 [0.769, 0.951] | 0.878 [0.769, 0.951] | 0.879 [0.774, 0.948] | 0.879 [0.774, 0.948] |
| lgbm (student) | 0.854 [0.701, 0.946] | 0.880 [0.772, 0.950] | 0.880 [0.772, 0.950] | 0.880 [0.773, 0.950] | 0.880 [0.769, 0.950] |
| pca_logreg (teacher) | 0.906 [0.847, 0.960] | 0.911 [0.856, 0.960] | 0.911 [0.856, 0.960] | 0.908 [0.848, 0.959] | 0.908 [0.848, 0.959] |
| pca_logreg (student) | 0.911 [0.847, 0.963] | 0.911 [0.848, 0.962] | 0.911 [0.848, 0.962] | 0.905 [0.834, 0.960] | 0.912 [0.842, 0.961] |
| tabpfn (teacher) | 0.927 [0.889, 0.965] | 0.937 [0.907, 0.968] | 0.937 [0.907, 0.968] | 0.926 [0.891, 0.965] | 0.926 [0.891, 0.965] |
| tabpfn (student) | 0.929 [0.895, 0.961] | 0.929 [0.890, 0.965] | 0.929 [0.890, 0.965] | 0.926 [0.885, 0.965] | 0.926 [0.885, 0.964] |
| lightautoml (teacher) | 0.933 [0.887, 0.971] | 0.930 [0.880, 0.970] | 0.930 [0.880, 0.970] | 0.933 [0.886, 0.971] | 0.932 [0.883, 0.971] |
| lightautoml (student) | 0.937 [0.895, 0.970] | 0.938 [0.896, 0.972] | 0.935 [0.889, 0.971] | 0.934 [0.887, 0.971] | 0.937 [0.897, 0.972] |
| Cabrita (TLS_SKCM) | 0.756 [0.610, 0.872] | 0.756 [0.610, 0.872] | 0.756 [0.610, 0.872] | 0.757 [0.610, 0.871] | 0.757 [0.610, 0.871] |
| 12-chemokine (TLS_Chem) | 0.796 [0.642, 0.883] | 0.796 [0.642, 0.883] | 0.796 [0.642, 0.883] | 0.796 [0.640, 0.883] | 0.796 [0.640, 0.883] |
| TLS imprint (Meylan 2022) | 0.841 [0.685, 0.931] | 0.841 [0.685, 0.931] | 0.841 [0.685, 0.931] | 0.840 [0.685, 0.931] | 0.840 [0.685, 0.931] |

**AUROC, head any, test: bulk TCGA (pathologist labels)** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.820 [0.751, 0.883] | 0.824 [0.757, 0.887] | 0.824 [0.757, 0.887] | 0.831 [0.765, 0.891] | 0.862 [0.797, 0.915] |
| dummy | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| logreg (teacher) | 0.762 [0.686, 0.835] | 0.624 [0.537, 0.708] | 0.624 [0.537, 0.708] | 0.651 [0.563, 0.732] | 0.651 [0.563, 0.732] |
| logreg (student) | 0.760 [0.684, 0.833] | 0.620 [0.533, 0.704] | 0.620 [0.533, 0.704] | 0.648 [0.560, 0.729] | 0.857 [0.801, 0.911] |
| lgbm (teacher) | 0.836 [0.770, 0.895] | 0.817 [0.749, 0.880] | 0.817 [0.749, 0.880] | 0.827 [0.761, 0.890] | 0.827 [0.761, 0.890] |
| lgbm (student) | 0.830 [0.760, 0.892] | 0.824 [0.757, 0.887] | 0.824 [0.757, 0.887] | 0.828 [0.756, 0.890] | 0.857 [0.792, 0.910] |
| pca_logreg (teacher) | 0.780 [0.711, 0.852] | 0.754 [0.684, 0.834] | 0.754 [0.684, 0.834] | 0.740 [0.667, 0.820] | 0.740 [0.667, 0.820] |
| pca_logreg (student) | 0.773 [0.703, 0.846] | 0.752 [0.681, 0.831] | 0.752 [0.681, 0.831] | 0.738 [0.664, 0.819] | 0.837 [0.775, 0.895] |
| tabpfn (teacher) | 0.799 [0.726, 0.864] | 0.793 [0.719, 0.860] | 0.793 [0.719, 0.860] | 0.785 [0.708, 0.852] | 0.785 [0.708, 0.852] |
| tabpfn (student) | 0.798 [0.725, 0.866] | 0.809 [0.736, 0.874] | 0.809 [0.736, 0.874] | 0.788 [0.714, 0.856] | 0.874 [0.814, 0.925] |
| lightautoml (teacher) | 0.792 [0.718, 0.861] | 0.785 [0.705, 0.856] | 0.785 [0.704, 0.856] | 0.774 [0.692, 0.847] | 0.769 [0.690, 0.844] |
| lightautoml (student) | 0.781 [0.703, 0.852] | 0.772 [0.694, 0.843] | 0.773 [0.693, 0.845] | 0.751 [0.671, 0.827] | 0.862 [0.802, 0.920] |
| Cabrita (TLS_SKCM) | 0.228 [0.156, 0.303] | 0.228 [0.156, 0.303] | 0.228 [0.156, 0.303] | 0.227 [0.155, 0.301] | 0.227 [0.155, 0.301] |
| 12-chemokine (TLS_Chem) | 0.741 [0.660, 0.812] | 0.741 [0.660, 0.812] | 0.741 [0.660, 0.812] | 0.741 [0.661, 0.812] | 0.741 [0.661, 0.812] |
| TLS imprint (Meylan 2022) | 0.757 [0.674, 0.828] | 0.757 [0.674, 0.827] | 0.757 [0.674, 0.827] | 0.736 [0.652, 0.810] | 0.736 [0.652, 0.810] |

**AUROC, head any, holdout: Visium spots** (rows: `qc_pass`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.945 [0.929, 0.960] | 0.945 [0.928, 0.959] | 0.945 [0.928, 0.959] | 0.945 [0.929, 0.960] | 0.943 [0.925, 0.958] |
| dummy | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| logreg (teacher) | 0.921 [0.899, 0.940] | 0.925 [0.903, 0.943] | 0.925 [0.903, 0.943] | 0.928 [0.906, 0.947] | 0.928 [0.906, 0.947] |
| logreg (student) | 0.922 [0.900, 0.940] | 0.926 [0.905, 0.944] | 0.926 [0.905, 0.944] | 0.929 [0.907, 0.948] | 0.930 [0.908, 0.949] |
| lgbm (teacher) | 0.944 [0.928, 0.959] | 0.947 [0.931, 0.961] | 0.947 [0.931, 0.961] | 0.947 [0.931, 0.960] | 0.947 [0.931, 0.960] |
| lgbm (student) | 0.946 [0.930, 0.960] | 0.947 [0.932, 0.961] | 0.947 [0.932, 0.961] | 0.947 [0.931, 0.960] | 0.945 [0.929, 0.960] |
| pca_logreg (teacher) | 0.938 [0.916, 0.957] | 0.936 [0.914, 0.955] | 0.936 [0.914, 0.955] | 0.937 [0.915, 0.956] | 0.937 [0.915, 0.956] |
| pca_logreg (student) | 0.938 [0.915, 0.956] | 0.936 [0.913, 0.955] | 0.936 [0.913, 0.955] | 0.936 [0.914, 0.955] | 0.933 [0.909, 0.953] |
| tabpfn (teacher) | 0.945 [0.927, 0.960] | 0.948 [0.931, 0.963] | 0.948 [0.931, 0.963] | 0.948 [0.930, 0.963] | 0.948 [0.930, 0.963] |
| tabpfn (student) | 0.949 [0.933, 0.962] | 0.945 [0.927, 0.961] | 0.945 [0.927, 0.961] | 0.949 [0.932, 0.964] | 0.950 [0.934, 0.964] |
| lightautoml (teacher) | 0.945 [0.928, 0.959] | 0.945 [0.928, 0.960] | 0.945 [0.928, 0.960] | 0.947 [0.930, 0.961] | 0.947 [0.930, 0.962] |
| lightautoml (student) | 0.946 [0.928, 0.961] | 0.945 [0.927, 0.961] | 0.945 [0.928, 0.961] | 0.947 [0.930, 0.962] | 0.945 [0.928, 0.961] |
| Cabrita (TLS_SKCM) | 0.885 [0.852, 0.916] | 0.885 [0.852, 0.916] | 0.885 [0.852, 0.916] | 0.885 [0.852, 0.916] | 0.885 [0.852, 0.916] |
| 12-chemokine (TLS_Chem) | 0.855 [0.815, 0.893] | 0.855 [0.815, 0.893] | 0.855 [0.815, 0.893] | 0.855 [0.815, 0.893] | 0.855 [0.815, 0.893] |
| TLS imprint (Meylan 2022) | 0.859 [0.825, 0.894] | 0.859 [0.825, 0.894] | 0.859 [0.825, 0.894] | 0.852 [0.817, 0.888] | 0.852 [0.817, 0.888] |

**AUROC, head any, holdout: bulk** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.659 [0.617, 0.698] | 0.662 [0.621, 0.702] | 0.662 [0.621, 0.702] | 0.666 [0.623, 0.705] | 0.688 [0.651, 0.725] |
| dummy | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| logreg (teacher) | 0.560 [0.518, 0.600] | 0.578 [0.536, 0.619] | 0.578 [0.536, 0.619] | 0.601 [0.560, 0.645] | 0.601 [0.560, 0.645] |
| logreg (student) | 0.566 [0.523, 0.606] | 0.582 [0.540, 0.622] | 0.582 [0.540, 0.622] | 0.602 [0.562, 0.643] | 0.681 [0.639, 0.718] |
| lgbm (teacher) | 0.652 [0.610, 0.692] | 0.644 [0.602, 0.684] | 0.644 [0.602, 0.684] | 0.642 [0.601, 0.683] | 0.642 [0.601, 0.683] |
| lgbm (student) | 0.652 [0.609, 0.693] | 0.643 [0.601, 0.684] | 0.643 [0.601, 0.684] | 0.648 [0.607, 0.689] | 0.703 [0.665, 0.742] |
| pca_logreg (teacher) | 0.570 [0.529, 0.612] | 0.586 [0.546, 0.628] | 0.586 [0.546, 0.628] | 0.559 [0.518, 0.601] | 0.559 [0.518, 0.601] |
| pca_logreg (student) | 0.579 [0.537, 0.620] | 0.578 [0.538, 0.619] | 0.578 [0.538, 0.619] | 0.559 [0.519, 0.600] | 0.630 [0.591, 0.672] |
| tabpfn (teacher) | 0.682 [0.645, 0.720] | 0.679 [0.641, 0.716] | 0.679 [0.641, 0.716] | 0.665 [0.627, 0.705] | 0.665 [0.627, 0.705] |
| tabpfn (student) | 0.688 [0.651, 0.726] | 0.682 [0.644, 0.722] | 0.682 [0.644, 0.722] | 0.693 [0.655, 0.731] | 0.724 [0.686, 0.761] |
| lightautoml (teacher) | 0.649 [0.608, 0.689] | 0.646 [0.605, 0.686] | 0.646 [0.605, 0.686] | 0.642 [0.601, 0.682] | 0.641 [0.601, 0.681] |
| lightautoml (student) | 0.637 [0.597, 0.678] | 0.634 [0.594, 0.673] | 0.627 [0.587, 0.667] | 0.635 [0.596, 0.676] | 0.698 [0.658, 0.736] |
| Cabrita (TLS_SKCM) | 0.472 [0.432, 0.517] | 0.472 [0.432, 0.517] | 0.472 [0.432, 0.517] | 0.473 [0.432, 0.517] | 0.473 [0.432, 0.517] |
| 12-chemokine (TLS_Chem) | 0.662 [0.623, 0.698] | 0.662 [0.624, 0.698] | 0.662 [0.624, 0.698] | 0.663 [0.624, 0.698] | 0.663 [0.624, 0.698] |
| TLS imprint (Meylan 2022) | 0.593 [0.550, 0.634] | 0.593 [0.550, 0.634] | 0.593 [0.550, 0.634] | 0.582 [0.540, 0.624] | 0.582 [0.540, 0.624] |

**AUROC, head mature, CV on train spots (each condition's own labels)** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| cv: signature|- | 0.598 | 0.621 | 0.608 | 0.606 | 0.606 |
| cv: pca_logreg|- | 0.494 | 0.559 | 0.621 | 0.615 | 0.615 |
| cv: lgbm|shap | 0.572 | 0.600 | 0.611 | 0.609 | 0.609 |
| cv: enet|shap | 0.606 | 0.565 | 0.623 | 0.609 | 0.609 |
| cv: lgbm|corr | 0.554 | 0.575 | 0.578 | 0.590 | 0.590 |
| cv: ktsp|corr | 0.494 | 0.578 | 0.634 | 0.635 | 0.635 |
| cv: ktsp|shap | 0.503 | 0.553 | 0.580 | 0.557 | 0.557 |
| cv: enet|corr | 0.559 | 0.549 | 0.574 | 0.566 | 0.566 |

**AUROC, head mature (mature = SFL), test: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.714 [0.436, 0.782] | 0.537 [0.307, 0.615] | 0.636 [0.368, 0.822] | 0.693 [0.340, 0.934] | 0.668 [0.284, 0.932] |
| logreg (teacher) | 0.641 [0.475, 0.731] | 0.591 [0.567, 0.670] | 0.627 [0.449, 0.878] | 0.632 [0.431, 0.850] | 0.632 [0.431, 0.850] |
| logreg (student) | 0.653 [0.482, 0.743] | 0.609 [0.564, 0.637] | 0.626 [0.443, 0.841] | 0.619 [0.431, 0.840] | 0.626 [0.423, 0.852] |
| lgbm (teacher) | 0.514 [0.418, 0.597] | 0.560 [0.373, 0.646] | 0.644 [0.484, 0.851] | 0.782 [0.475, 0.901] | 0.782 [0.475, 0.901] |
| lgbm (student) | 0.532 [0.387, 0.615] | 0.542 [0.364, 0.617] | 0.658 [0.469, 0.858] | 0.769 [0.459, 0.884] | 0.789 [0.423, 0.917] |
| pca_logreg (teacher) | 0.621 [0.442, 0.756] | 0.695 [0.391, 0.904] | 0.813 [0.461, 0.971] | 0.811 [0.459, 0.964] | 0.811 [0.459, 0.964] |
| pca_logreg (student) | 0.623 [0.336, 0.778] | 0.639 [0.255, 0.907] | 0.779 [0.289, 0.954] | 0.769 [0.294, 0.941] | 0.736 [0.252, 0.941] |
| tabpfn (teacher) | 0.543 [0.312, 0.605] | 0.564 [0.211, 0.663] | 0.813 [0.451, 0.943] | 0.787 [0.346, 0.943] | 0.787 [0.346, 0.943] |
| tabpfn (student) | 0.612 [0.310, 0.699] | 0.565 [0.289, 0.624] | 0.782 [0.443, 0.929] | 0.753 [0.366, 0.900] | 0.757 [0.328, 0.911] |
| lightautoml (teacher) | 0.597 [0.471, 0.670] | 0.623 [0.394, 0.730] | 0.830 [0.572, 0.955] | 0.781 [0.386, 0.924] | 0.782 [0.389, 0.924] |
| lightautoml (student) | 0.596 [0.458, 0.653] | 0.646 [0.230, 0.793] | 0.815 [0.335, 0.940] | 0.808 [0.528, 0.934] | 0.744 [0.404, 0.863] |
| GC gene set (GC_maturity) | 0.766 [0.598, 0.800] | 0.765 [0.598, 0.800] | 0.765 [0.598, 0.800] | 0.771 [0.615, 0.811] | 0.771 [0.615, 0.811] |

**AUROC, head mature (mature = SFL), holdout: Visium spots** (rows: `qc_pass`, labels: `sfl`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.687 [0.619, 0.797] | 0.695 [0.626, 0.818] | 0.697 [0.598, 0.835] | 0.598 [0.486, 0.758] | 0.612 [0.506, 0.768] |
| logreg (teacher) | 0.633 [0.518, 0.728] | 0.632 [0.544, 0.753] | 0.646 [0.554, 0.783] | 0.637 [0.544, 0.781] | 0.637 [0.544, 0.781] |
| logreg (student) | 0.633 [0.511, 0.735] | 0.646 [0.561, 0.758] | 0.650 [0.558, 0.792] | 0.640 [0.544, 0.794] | 0.634 [0.542, 0.778] |
| lgbm (teacher) | 0.685 [0.567, 0.831] | 0.705 [0.627, 0.824] | 0.706 [0.609, 0.838] | 0.660 [0.560, 0.827] | 0.660 [0.560, 0.827] |
| lgbm (student) | 0.678 [0.575, 0.820] | 0.706 [0.629, 0.829] | 0.685 [0.587, 0.824] | 0.659 [0.556, 0.820] | 0.657 [0.565, 0.814] |
| pca_logreg (teacher) | 0.709 [0.577, 0.833] | 0.720 [0.590, 0.816] | 0.689 [0.588, 0.823] | 0.690 [0.589, 0.821] | 0.690 [0.589, 0.821] |
| pca_logreg (student) | 0.737 [0.590, 0.849] | 0.734 [0.581, 0.834] | 0.709 [0.604, 0.820] | 0.697 [0.587, 0.818] | 0.704 [0.597, 0.832] |
| tabpfn (teacher) | 0.722 [0.633, 0.821] | 0.727 [0.659, 0.817] | 0.712 [0.624, 0.831] | 0.724 [0.642, 0.836] | 0.724 [0.642, 0.836] |
| tabpfn (student) | 0.713 [0.632, 0.802] | 0.697 [0.634, 0.791] | 0.699 [0.618, 0.806] | 0.727 [0.641, 0.851] | 0.726 [0.647, 0.840] |
| lightautoml (teacher) | 0.678 [0.585, 0.807] | 0.706 [0.634, 0.828] | 0.705 [0.640, 0.804] | 0.603 [0.524, 0.731] | 0.603 [0.525, 0.730] |
| lightautoml (student) | 0.667 [0.582, 0.803] | 0.724 [0.641, 0.830] | 0.654 [0.581, 0.773] | 0.720 [0.644, 0.837] | 0.712 [0.641, 0.823] |
| GC gene set (GC_maturity) | 0.704 [0.639, 0.788] | 0.704 [0.639, 0.787] | 0.704 [0.639, 0.787] | 0.703 [0.649, 0.791] | 0.703 [0.649, 0.791] |

**AUROC, head mature, holdout: bulk** (rows: `all`, labels: `condition`)

| model | base | qc | qc_sfl | qc_sfl_feat | qc_sfl_feat_pen |
|---|---|---|---|---|---|
| deployed | 0.497 [0.437, 0.549] | 0.435 [0.378, 0.493] | 0.439 [0.380, 0.496] | 0.540 [0.486, 0.590] | 0.536 [0.482, 0.591] |
| logreg (teacher) | 0.614 [0.557, 0.670] | 0.444 [0.383, 0.501] | 0.415 [0.359, 0.471] | 0.470 [0.413, 0.525] | 0.470 [0.413, 0.525] |
| logreg (student) | 0.621 [0.564, 0.677] | 0.432 [0.372, 0.484] | 0.412 [0.357, 0.469] | 0.460 [0.401, 0.515] | 0.463 [0.407, 0.519] |
| lgbm (teacher) | 0.443 [0.385, 0.503] | 0.552 [0.495, 0.612] | 0.546 [0.491, 0.600] | 0.453 [0.389, 0.515] | 0.453 [0.389, 0.515] |
| lgbm (student) | 0.473 [0.413, 0.533] | 0.580 [0.526, 0.638] | 0.552 [0.498, 0.606] | 0.471 [0.408, 0.532] | 0.504 [0.446, 0.560] |
| pca_logreg (teacher) | 0.372 [0.314, 0.425] | 0.388 [0.335, 0.442] | 0.533 [0.474, 0.588] | 0.542 [0.484, 0.596] | 0.542 [0.484, 0.596] |
| pca_logreg (student) | 0.375 [0.319, 0.428] | 0.352 [0.296, 0.405] | 0.527 [0.470, 0.583] | 0.504 [0.446, 0.559] | 0.595 [0.540, 0.652] |
| tabpfn (teacher) | 0.436 [0.375, 0.495] | 0.478 [0.420, 0.536] | 0.587 [0.533, 0.646] | 0.602 [0.552, 0.659] | 0.602 [0.552, 0.659] |
| tabpfn (student) | 0.432 [0.373, 0.485] | 0.496 [0.436, 0.551] | 0.543 [0.482, 0.605] | 0.497 [0.443, 0.554] | 0.585 [0.531, 0.641] |
| lightautoml (teacher) | 0.431 [0.369, 0.490] | 0.377 [0.319, 0.434] | 0.497 [0.436, 0.557] | 0.603 [0.549, 0.657] | 0.602 [0.549, 0.657] |
| lightautoml (student) | 0.415 [0.354, 0.470] | 0.347 [0.292, 0.405] | 0.474 [0.418, 0.535] | 0.524 [0.472, 0.579] | 0.544 [0.490, 0.597] |
| GC gene set (GC_maturity) | 0.636 [0.584, 0.688] | 0.636 [0.584, 0.687] | 0.636 [0.584, 0.687] | 0.631 [0.580, 0.683] | 0.631 [0.580, 0.683] |

Spot QC removes — GSE175540: 223 of 69,360 spots (0.3 %), 7 of 2,324 TLS spots; GSE273952: 2,015 of 38,681 spots (5.2 %), 148 of 871 TLS spots; GSE351843: 7,928 of 259,176 spots (3.1 %), 18 of 4,698 TLS spots; USZ: 915 of 24,246 spots (3.8 %), 103 of 925 TLS spots. Low-depth sections (kept, flagged): GSE273952_P_16, USZ_KC1, USZ_KC2, USZ_LC1, USZ_LC4.

**Conditions** (`results/condition_summary.tsv`)

| condition | filter_spots | maturity | gc_signature | n_hvg | label_penalty | genes | new_hvg_genes | signatures |
|---|---|---|---|---|---|---|---|---|
| base | False | legacy | False | 0 | 0 | 5054 | 0 | 30 |
| qc | True | legacy | False | 0 | 0 | 5054 | 0 | 30 |
| qc_sfl | True | sfl | False | 0 | 0 | 5054 | 0 | 30 |
| qc_sfl_feat | True | sfl | True | 500 | 0 | 5140 | 85 | 31 |
| qc_sfl_feat_pen | True | sfl | True | 500 | 1 | 5140 | 85 | 31 |

<!-- model-matrix:end -->

Limitations of this comparison:

- The PCA baseline (`pca_logreg`) fits the PCA without sample weights.
- LightAutoML runs with a fixed time budget (`--lightautoml-timeout 1800`), so its result depends on the CPU it got.
- TCGA-STAD and TCGA-COAD labels in the pan-cancer atlas are made by a model (HookNet-TLS on H&E), not by a
  pathologist.
- HookNet-TLS manual labels and the atlas labels are not independent for "any TLS" (Cohen's κ 0.97–1.00 on BLCA,
  KIRC, LUSC, `results/label_agreement_tcga.tsv`), so "both sources agree" removes almost nothing there.

## Data, splits and roles

Patient-grouped split (seed 42); roles on top of it: **train** = Visium train sections (gold labels; teacher and
student), **distill** = TCGA train split (expression only; the teacher's soft predictions are the student's targets,
the TCGA labels are a diagnostic), **test** = Visium test sections + TCGA test split (in-distribution), **holdout** =
every OOD cohort plus the whole-section pseudo-bulks of the test and holdout Visium sections (notebook 04, once).

| block | source | train / distill | test | holdout |
|---|---|---|---|---|
| Visium, GSE175540 (ccRCC, FFPE + frozen; Meylan *Immunity* 2022) | GEO | 17 patients · 18 sections · 49,861 spots (2,023 TLS) | 5 · 5 · 19,499 (301) | – |
| Visium, USZ (kidney + lung FFPE; Zenodo 14620362, CC-BY-4.0) | Zenodo | 6 · 6 · 18,539 (852) | 2 · 2 · 5,707 (73) | – |
| Visium, GSE273952 (ccRCC FFPE; Fridman lab, BIONIKK) — 8 of 19 sections, the other 11 are GSE175540 re-annotated; same clinical cohort, patient overlap with GSE175540 not excludable (see note) | GEO | – | – | 8 · 8 · 38,227 (871) |
| Visium, GSE351843 (primary breast, CytAssist FFPE; no paper yet; pathologist labels Zenodo 18917100, CC-BY-4.0) | GEO + Zenodo | – | – | 32 · 33 · 259,176 (4,698; 189 called TLS) |
| TCGA-LUAD | TCGA | distill 406 (313) | 45 (32) | – |
| TCGA-BRCA | TCGA | distill 389 (185) | 31 (18) | – |
| TCGA-KIRC/KIRP/KICH | TCGA | distill 168 (18) | 42 (5) | – |
| TCGA-PAAD | TCGA | distill 94 (71) | 24 (18) | – |
| CPTAC-ccRCC | CPTAC | – | – | 86 (25) |
| CPTAC-PAAD | CPTAC | – | – | 129 (54) |
| TCGA-BLCA (HookNet-TLS manual annotation, Zenodo 10614928; expression UCSC Xena GDC hub) | TCGA + Zenodo | – | – | 303 (225; 114 mature) |
| TCGA-LUSC (same) | TCGA + Zenodo | – | – | 342 (312; 98 mature) |
| GeoMx, GSE271255 (glioma; TLS vs control ROIs, CTA-like panel, 41 % of model genes) | GEO | – | – | 20 patients · 81 ROIs (61) |
| GeoMx, GSE276935 (ovarian HGSOC; CD20 segments = TLS, Immune / Stroma / Tumor = negative, Full ROI unlabelled) | GEO | – | – | 16 · 543 AOIs (78 CD20; 211 negative; 254 Full ROI unlabelled) |
| Internal lung (local, not in repo) | non-public | – | – | 47 (17) |
| MGH LUAD (local, not in repo; not in the public retrain) | non-public | – | – | 12 (9) |

Visium cells: patients · sections · spots (TLS spots). Bulk cells: samples (TLS+). Maturity labels: USZ spots (mature /
immature), GSE273952 and GSE351843 spots, pathologist LA1 / LA2 calls on TCGA-LUAD / BRCA / PAAD and CPTAC-PAAD, and the
HookNet-TLS manual annotations on TCGA-BLCA / LUSC (TLS+ = any TLS polygon on the diagnostic FFPE slide, more inclusive
than the archive LA1+ call; mature = a germinal-centre polygon; the RNA comes from a different frozen piece, so these
are holdout labels only — `results/ood_hooknet_strict.tsv` reports the GC-anchored strict label as a control, and
`results/label_ceiling_kirc.tsv` the agreement with the archive pathologist on kidney). GSE175540 TLS spots carry no
maturity. GSE273952 note: GEO gives no patient ids for either series (GSE273952 samples point to BIONIKK bulk ids,
GSE175540 only to section names), so the 8 new sections could in principle come from patients that also have a
GSE175540 section; pseudo-bulk Spearman against every GSE175540 section (best match 0.885–0.915) is indistinguishable
from unrelated FFPE pairs inside GSE175540 (median 0.86, max 0.93), so there is no duplicate-level match, but a
same-patient / different-block overlap cannot be excluded from expression alone (raw reads of GSE175540 are withheld).
Read the GSE273952 holdout numbers with that caveat. GeoMx ROIs are a new unit kind (`geomx` / `roi`, log2-CPM on the model genes, absent genes = 0, no germinal-
centre call → maturity unknown; `results/geomx_qc.tsv`); they get the raw model probability (no ROI calibration data),
so only their ranking is read. Test and holdout metrics use expert labels only (HookNet-TLS CNN labels are never fitted
or scored). Public bulk expression + labels are in `data/bulk/` (`scripts/fetch_tcga_xena.py` rebuilds the BLCA / LUSC
matrices); Visium is downloaded by notebook 01, GeoMx by `scripts/fetch_geomx.py`; non-public cohorts and the
immunotherapy cohorts live in `data/private/` (gitignored) — the pipeline runs without them.
`pipeline.leakage_report` asserts the role discipline (patients disjoint, fitted rows ⊆ train ∪ distill, calibration on
gold labels only) in notebooks 03 and 04.

## Install

```bash
uv sync                 # Python 3.12
uv run pytest -q        # unit tests incl. "no OOD / test patient in train" and repo hygiene
```

## Use

Run the notebooks top to bottom (`uv run jupyter lab`, or `uv run python scripts/run_notebooks.py 02 03 04` with a
run log); every step is idempotent and all paths live in `config.yaml`.

| notebook | does |
|---|---|
| `01_load_visium` | downloads GEO + Zenodo (~4.6 GB; ~8 GB on disk incl. the extracted USZ archive), one AnnData per section, QC, label maps |
| `02_load_bulk` | bulk cohorts + labels, label-agreement ceilings (LUAD, KIRC), builds the unit table (splits + roles) incl. the GeoMx ROI units |
| `03_train` | teacher CV (heads any / mature + direct 3-class), self-distillation on TCGA, student, calibration, held-out test, SHAP → `models/tls_model.pkl` |
| `04_predict_ood` | holdout cohorts (bulk, Visium, GeoMx) and pseudo-bulks, once; HookNet strict-label table; 3-class spot maps on held-out sections |
| `05_ici_validation` | immunotherapy cohorts: response / DCR / OS / PFS vs baseline signatures, forest plots |

Score your own bulk samples (log2(TPM + 1), samples × HUGO genes) with the trained model:

```python
import json, pickle
import pandas as pd
from tls_model import io_ici

log_tpm = pd.read_csv("my_samples.tsv", sep="\t", index_col=0)          # samples × genes
meta = json.load(open("data/processed/meta.json"))
saved = pickle.load(open("models/tls_model.pkl", "rb"))
p_tls = io_ici.score_tls(log_tpm, meta, saved)                         # calibrated P(TLS) per sample
```

Class probabilities (no TLS / immature / mature) for a unit table: `pipeline.predict_three_in_chunks(units, meta,
saved["variant"], saved)`; `pipeline.heads_from_three(probs)` gives P(TLS) and P(mature | TLS) back.

Methods, the course of the work, all figures, baselines and the survival analysis: **`report.html`**, online at
**https://onion-42.github.io/tls-spatial-bulk/report.html** (interactive ROC and UMAP need an internet connection for plotly.js). Rebuild it after notebook 05 with
`uv run python scripts/report_data.py` (per-sample inputs → `data/private/report/`, needs the local cohorts) and
`uv run python scripts/build_report.py`.

## Layout

```
src/tls_model/   io_visium · io_bulk · io_bulk_hooknet · io_geomx · io_ici · labels · pseudobulk · features · splits
                 models · evaluate · prepare · pipeline · ici_stats · ici_report
notebooks/       01–05 (executed; no per-sample output of non-public cohorts)
scripts/         run_notebooks.py (logged driver) · fetch_tcga_xena.py · fetch_geomx.py · build_report.py ·
                 report_data.py (report.html) · compare_tabpfn.py (TabPFN side experiment, GPU)
tests/           pytest
results/         metric tables (tsv), results/ici/, figures
report.html      full report (aggregates + interactive ROC / UMAP; no sample ids)
```
