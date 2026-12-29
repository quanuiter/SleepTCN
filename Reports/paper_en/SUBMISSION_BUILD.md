# Building the SleepTCN English manuscript source bundle

This is a LaTeX source bundle, not a complete experimental-data archive. It contains the manuscript,
standalone supplement, bibliography, figure assets, vector plot source and editable highlights text.
No raw data, participant identifiers, predictions or internal audit documents are included.

Revision, 29 December 2026: the claim limits of the 20 December review, so far only in the Vietnamese version, were applied to
the English text (abstract conclusion, subgroup range at seed 42, amplitude versus entropy gate, adaptation on the ResNet-1D-TCN
backbone); the abstract was shortened to fewer than 250 words; Table 9 gives the N2 F1 change of ADAST as -0.044 (unrounded
-0.04446, previously -0.045) and the class-weighting interval as [-0.0002, 0.0040]. No result changed.

Revision, 27 December 2026 (post-hoc runs requested in the manuscript feedback; no model was trained): E1 was scored on
the 500 holdout participants (Table 6, Figs. 5b and 6b, Section 4.3) and its two telemetry rows were added to Table 7; Table 9
gives class weighting on the holdout sample instead of the first sample and the interval of the EM row; Fig. 5b shows the interval
of the E2 seed difference; Fig. 7 and Supplementary Section S7 include the telemetry spectrum; Sections 4.4 and 5.2 replace the
neighbouring-epoch explanation of the REM difference after the current-epoch E1 was scored on telemetry; Section 5.1 names the
three simulated low-pass corners of the NSRR equipment notes; the limitations state that only a 30 Hz low-pass corner was tested.
New Supplementary Section S15. The range of seed differences on the holdout sample is now 0.005-0.024 (0.005-0.020 before E1).
Aggregates: `Reports/analysis/revision_v4_20261227/` and `runs/cohort_psd/psd_telemetry.json`; scripts
`scripts/revision_holdout_additions.py` and `scripts/revision_gate8c_telemetry.py`. Main text 22 pages, supplement 33 pages.

Revision, 22 December 2026: every main-text figure and the amplitude figure of the supplement were redrawn
in one style, and three figures were added: preprocessing (Fig. 2), an overview of the ResNet-1D-TCN (Fig. 3)
and its layers (Fig. 4).
Captions follow the new drawings. The builders are in `Reports/figure_sources/` of the project repository. The
example signal is Sleep-EDF recording SC4001E; no SHHS recording is shown. No reported value changed. Main
text 20 pages, supplement 32 pages.

Revision, 10 December 2026: the abstract specifies the confirmatory configuration E3, Section 3.1 accounts
for the 20 reserve SHHS1 participants, Table 3 includes amendment A5, Table 5 marks unmeasured E1 cells,
Section 3.6 and Section 4.6 clarify the EM prior estimates from five versus 500 recordings and the target
samples of the interventions, Table 9 includes the gated-rule N3 recall change, Sections 4.4 and 5.2 clarify
the post-hoc telemetry comparisons, the limitations correct the direction of the single-model versus ensemble
effect, Supplementary Sections S12-S14 and Provenance note that target-prediction summary outputs under
`runs/a4/`, `runs/a6/` and `runs/revision/` are local to the externally held predictions, and Ngo Nhat Quan's
CRediT statement includes Writing - original draft. All delivery PDFs, the portable source ZIP and the SHA-256
manifests were rebuilt.

Revision, 9 December 2026 (review against the v3 comments): the response of the SHHS1 125 to 100 Hz
filter was remeasured on sinusoids (`shhs_response` in `src/sleeptcn/amendment_a6_data.py`; the earlier
helper decimated the impulse response and overstated the attenuation). The filter attenuates by at most
0.1 dB up to 43 Hz, 3.0 dB at 48 Hz and 6.0 dB at 50 Hz; Section 3.1, Section 3.8, Supplementary Section S7
(new table) and S14 now give these values, and the PSD paragraph of Section 4.4 notes that the SHHS1 deficit
starts near 35 Hz, below the transition band. The abstract, contributions, Sections 5.2 and 5.3, the
limitations and the conclusion were tightened. No model result changed.

Revision, 8 December 2026 (amendment A6 results): A6 was locked at commit `381aedc` (GitHub server
timestamp 2026-12-06 12:10:10 UTC) before its 50 runs were trained. Section 3.8 describes it, Table 8 adds
E2RS, Section 4.5 reports the resampling control, Section 4.3 and Figs. 2b and 3 give E2 at five seeds, the
abstract, discussion and limitations were updated, and Supplementary Section S14 gives the contrasts
(`runs/a6/analysis/a6_summary.json`, `scripts/a6_analyze.py`). Under the pre-specified rules the low-pass
gain is not explained by the resampling mismatch and the filtering gain is stable across five seeds. No
previously reported value changed. Main text 19 pages, supplement 32 pages.

Revision, 6 December 2026 (advisor's comments): Fig. 5 shows the E3 confusion matrix on the 500 holdout
participants and Section 4.6 reports its values and the AUC of the amplitude separation; Table 9 collects the
attempts to correct the N3 error; Table 2 explains why E5 was retired; the cost table gives E4 (and the
CPU time of E2/E6) with footnotes; Fig. 1b lists both target cohorts and E6R/E4HP/E4LP; Fig. 3 offsets
overlapping seeds and marks E1 as not evaluated on the holdout; Fig. 4 has 20/40 Hz ticks; intervals in
the text are written [lower, upper]; reference [2] carries the volume year 2026. Post hoc: E1 was scored on
telemetry from checkpoints restored from commit `a005df3` (`scripts/final_infer.py e1-telemetry`) and the
telemetry results were broken down by stage (`scripts/telemetry_stage_analysis.py`, summary
`runs/revision/telemetry_stage_analysis.json`, Supplementary Section S13): the deficit of the ResNet-1D-TCN
pipelines comes from the encoder and concerns REM. The limitations name the single cross-derivation pair
and the microvolt dependence of the gate, and the AI declaration states the authors' roles. Amendment A6
(resampling control E2RS and three further E2 seeds, `configs/amendment_a6.json`) was locked at the
time of this revision; its results were added on 8 December 2026 (below). No previously reported value changed.

Revision, 20 November 2026: the manuscript is organised by scientific topic instead of by amendment
and is repositioned as a controlled evaluation (new title, abstract and contribution 1; keyword
"pre-specified analysis" instead of "external validation"). Added: amendment A4 on the two filter
edges (Section 4.5, Table 7, Supplementary Section S12; lock commit `73a2050`); a table of the role of
every analysis (Table 3); E6R defined beside E6; the five-seed E4 band in Fig. 2b and the E6R,
seed-asymmetry and ADAST paragraphs from branch `production_2`; the Holm p-values of the Sleep-EDF
contrasts; the E3/E4 roles; and the post-hoc telemetry split by placebo and temazepam night, sleep
parameters with Bland-Altman limits and ICC, and holdout subgroups by age, sex and AHI
(`scripts/revision_extra_analyses.py`, summary `runs/revision/extra_analyses.json`, Supplementary
Section S13). The supplement title matches the manuscript. No previously reported experimental value
changed. The manifest and source ZIP below were regenerated for this revision.

Second revision of the same day: the cost table gains a GFLOPs column counted post hoc from the
architectures (`scripts/count_model_flops.py`, summary `runs/revision/model_flops.json`; parameter
counts reproduce the table), Section 2 cites version 3 of the AASM scoring manual, the holdout section
reports fold-paired single-model E3-E0 differences (`scripts/single_model_holdout.py`, summary
`runs/revision/single_model_holdout.json`; it reproduces Supplementary Table `tab:sup_a2_single`), and
highlight 5 states the N3 deficit in minutes. No previously reported value changed; the manifest and
source ZIP were regenerated again.

Revision, 11 November 2026: the second-amendment results are placed beside the results they qualify
instead of in a separate section, and a post-hoc description of the input power spectra is added
(`scripts/analyze_cohort_psd.py`, summary in `runs/cohort_psd/psd_summary.json`, new main-text figure
`figures/results_psd_en.pdf` from `figure_sources/psd_figure.py`, Supplementary Section S7). Related
work cites twelve further studies, and a table positions the Sleep-EDF results against published
single-channel results. Editorial corrections: en dashes for ranges, uniform table sizes and decimals,
the E0 training time rounded consistently (33 h 36 min), and AI-assistance statements kept in the
declaration only. No previously reported experimental value changed.

Second revision of the same day: two further post-hoc descriptions were added, a stage-wise
description of input amplitude and 0.5-4 Hz power (`scripts/analyze_stage_spectra.py`, summary in
`runs/cohort_psd/stage_spectra_summary.json`, Supplementary Section S8) and a whole-night CPU timing
(`scripts/benchmark_cpu_whole_night.py`, summary in `runs/cpu_benchmark/whole_night_cpu_benchmark.json`,
Supplementary Section S9). The three-point speed-up figure was replaced by a per-seed figure of every
configuration (`figures/results_seeds_en.pdf`, source `figure_sources/seeds_en.tex` written by
`results_figures.py`), the evaluation panel of the study-design schematic now lists the holdout
sample, and panel (b) of the holdout figure was retitled. Contrast names use a minus sign (E3$-$E0)
so that they cannot be read as ranges. No previously reported experimental value changed.

Revision, 4 November 2026: the qualifications added on 2 November are stated once per section instead
of repeatedly; their content is unchanged. Highlight 4 avoids configuration codes, and Ngo Nhat Quan's
CRediT statement again includes Writing - original draft, as confirmed by the author.

Revision, 2 November 2026: the manuscript and supplement describe E3-E4 as approximately
scale-invariant under batch normalisation, with finite-epsilon, running-statistic and numerical
limitations rather than identical training trajectories. Between-seed conclusions refer to the
observed five E4 seeds and two seeds of each comparator; the source/target dispersion comparison
does not identify a fourfold amplification due to transfer because the metric aggregation and
evaluation procedures differ. Experimental values and tables are unchanged. Funding and
acknowledgements are combined in the author-supplied paragraph, and Ngo Nhat Quan's CRediT statement
no longer includes Writing - original draft. Rebuild the English manuscript, supplement and source
ZIP together after these editorial changes.

Revision, 13 October 2026: Methods, Discussion and new Supplementary Table `tab:sup_e0_original`
compare E0 with the published ZleepAnlystNet Sleep-EDF-18 Fpz-Cz results (macro-F1 0.7754 versus
0.7826) and list the implementation differences; the original study's SHHS N3 F1 is cited as
corroborating context. The Vietnamese translation was fully resynchronised with this manuscript.

Revision, 12 October 2026: the manuscript and supplement report the confirmatory evaluation on 500
held-out SHHS1 participants (protocol commit `a275617`, analysis commit `2019b51`). Abstract,
introduction, methods, results, discussion, conclusion, declarations and highlights were revised
accordingly; Supplementary Section S3 contains the holdout tables and protocol deviations. Supplementary Section S4
(post-hoc) compares the Sleep-EDF checkpoints of E3 and E4; its interpretation is qualified by the
2 November revision above (`scripts/compare_e3_e4_checkpoints.py`, outputs in
`runs/e3_e4_checkpoint_comparison/`). The
reproducibility statement now cites the protocol and analysis commits instead of snapshot `f7c22e7`.
Supplementary Section S5 and manuscript Sections 3.7 and 4.8 report the post-confirmatory
amendment A1 (input-amplitude sweep and AdaBN; amendment commit `ad61aa0`, GPU scripts `e5a255a`).
The text also incorporates Pham Thai Son's paraphrase commit `08361d2` (style: hyphens instead of
dashes, "baseline" for E0, revised running header, funding statement).
The main text was condensed to about 5,800 words (excluding tables, captions, references and
declarations); three first-sample tables and procedural details moved to the supplement without
removing any reported value.
`SUBMISSION_MANIFEST.sha256` and the source ZIP predate this revision and must be regenerated.

Revision, 7 October 2026: the abstract and interpretation distinguish the
primary E3 comparisons from the same-seed E4 extensions at seeds 42 and 123. Additional
intervention experiments are reported with their own matched controls and ensemble sizes.
Class weighting now reports a verified matched ten-fold ensemble, with CPU-trained folds 0--5
and CUDA-trained folds 6--9. The earlier single-fold result remains separate. ADAST now reports
a verified matched ten-fold CUDA-trained comparison, evaluated locally on all 180 SHHS
participants and all source outer-test subjects at two matched budgets. With 1,140 updates,
ADAST improves target N3 recall but reduces class-balanced performance and produces no N1
predictions. With 30 complete source passes, epoch-30 ADAST improves subject-mean macro-F1
by 0.0445 and N3 recall by 0.3679 over its matched control, while reducing N1/N2/REM F1
and source outer-test performance. The paired difference of budget effects is 0.0897.
The source-validation-selected secondary evaluation retains the same direction of
N3 benefit and stage/source-performance costs: SHHS subject-mean macro-F1 improves
by 0.0322. Supplementary Tables S32-S33 report aggregate and all-class results;
epoch 30 remains primary. The earlier CPU pilot remains separate. New CUDA training times do not replace the
historical benchmark.
Two coauthors have been appended
with the confirmed Information Systems affiliation; the corresponding author is unchanged.
This is a working manuscript revision with limited-budget and full-source multi-fold ADAST comparisons, not
a comprehensive UDA benchmark or a final
submission approval. Author contribution statements still require all coauthors' confirmation.

The current revision also reports the full-source budget and loss-component studies, including
the three-arm fold-1 comparison. Results distinguish selected and final checkpoints and source-
validation attention paths. A numerical and claim review preserved all table values and replaced
repeated procedural caveats with direct descriptions of measured effects and experimental scope.

The manuscript retains author-supplied declarations; these do not independently verify ethics,
CRediT or figure provenance. It identifies archived repository snapshot `f7c22e7`, not a newly
verified execution revision. Before submitting, push the
final editorial revision and verify journal-specific upload
requirements against the current BSPC Guide for Authors.

## Build order

Run these commands from the bundle root. Build the supplement first because `main.tex` imports its
table labels with `xr-hyper`:

All figures are supplied as vector PDFs. They are drawn with Matplotlib by `python make_figures.py paper`
in `Reports/figure_sources/` of the project repository, which reads the plotted values from
`figure_sources/results_figures.py`. No experimental results are recalculated.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item -LiteralPath supplement.pdf -Destination SleepTCN_Supplement_EN.pdf
Copy-Item -LiteralPath main.pdf -Destination SleepTCN_Scientific_Article_EN.pdf
```

Check the exit code of each command. Place the two named delivery PDFs together so that the main
manuscript's supplementary-table links resolve. When a submission service builds only `main.tex`,
provide the freshly generated `supplement.aux` as a cross-reference dependency if the service permits
it, or follow the venue's process for building the two documents. Do not silently omit the supplement
or accept undefined references.

Standard TeX Live/MiKTeX packages are used, including `newtxtext`, `newtxmath`, `authblk`, `titlesec`,
`abstract`, `booktabs`, `tabularx`, `subcaption`, `placeins`, `float`, `microtype`, `xurl`, `xr-hyper`,
`fancyhdr` and `hyperref`. English figure dependencies are under `figures/`; no parent-directory
assets are required by the active documents.
The local `ieeetr-doi.bst` is included and must remain beside `main.tex`; it preserves numeric
first-citation order, adds available DOI or URL links, and distinguishes article identifiers
from page ranges.

## Final checks

- Inspect all pages, table numbers, citations and external supplement references.
- Check every source change against a fresh build; do not upload a stale PDF.
- The five bullets in `highlights.txt` are source text; convert to the required editable upload
  format and recheck the journal's character limit.
- Do not interpret a successful PDF build as author approval, proof of ethics authorisation,
  clinical validation or end-to-end scientific reproducibility.

The supplementary figure source is `scripts/build_english_supplement_figures.py` in the project
repository. It reads two hash-pinned aggregate JSON files named in the script. Those inputs and the
script are not part of this typesetting ZIP; use the repository for plotting provenance. This bundle
does not rerun a model or recalculate experimental statistics.

## Submission items (Guide for Authors supplied on 11 September 2026)

- Upload the English manuscript source, figure files and the English supplement. The Vietnamese
  documents are synchronised internal reports, not additional manuscripts for BSPC.
- Upload `highlights.txt` separately as an editable highlights file, or convert it to an editable
  format accepted by the portal. It contains five bullets, each at most 85 characters.
- Complete Elsevier's declarations tool and upload its resulting `.doc`/`.docx` file even if no
  competing interests are declared. A manuscript sentence does not replace that workflow.
- Supply a concise caption for the supplementary file, for example: "Supplementary methods,
  paired statistics, seed sensitivity, and supporting error and representation analyses."
- Graphical abstract is encouraged, not required. BSPC uses single-anonymized review.
- Final author confirmation, the funder's role, the basis for the ethics statement, data-use
  compliance and approval of the current revision must be settled before Submit.
