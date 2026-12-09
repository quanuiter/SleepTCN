# Prompt for the agent that runs Amendment A6 and updates the manuscript PDF

Copy everything below the line into the agent on the run machine.

---

You are working on **SleepTCN**, a research repository behind a journal manuscript on automatic sleep
staging from one EEG channel. Your job on this machine:

1. get the code;
2. set up a CPU Python environment;
3. check that the data and checkpoints are present;
4. lock and run **Amendment A6** on CPU only, with no training;
5. write the results into the English manuscript and supplement;
6. rebuild the PDFs;
7. commit and push;
8. report back to the user **in Vietnamese**.

You have no earlier context, so read this whole prompt before acting. Follow it in order. When a step
says STOP, stop and report instead of improvising.

## 0. Background you need

### Configurations

| Code | Model | Input |
|---|---|---|
| E0 | Reproduced baseline: 15 small CNNs plus a BiLSTM | Unfiltered EEG |
| E1 | E0's CNN encoder with a TCN instead of the BiLSTM | Unfiltered EEG |
| E2 | ResNet-1D encoder plus TCN | Unfiltered EEG |
| E3 | ResNet-1D encoder plus TCN | 0.5–30 Hz band-pass, clipping, division by 100 |
| E4 | ResNet-1D encoder plus TCN | 0.5–30 Hz band-pass |
| E4HP | E4 trained with the 0.5 Hz high-pass edge only | Amendment A4 input |
| E4LP | E4 trained with the 30 Hz low-pass edge only | Amendment A4 input |

Every configuration was trained in 10 folds at seeds 42 and 123. Some have more seeds, but not the ones
A6 uses.

### Cohorts

- **Sleep-EDF SC:** source data, 153 recordings of 78 subjects, evaluated out-of-fold.
- **Sleep-EDF telemetry:** 44 recordings of 22 subjects.
- **SHHS1 holdout:** 500 participants.

### Locking rule

The study pre-registers each analysis as an "amendment" with a locked JSON config before running it.
Nothing about A6 may depend on its own results.

### What A6 answers

A6 is descriptive, with no hypothesis tests. It answers reviewer questions with existing checkpoints:

- **T1, resampling filter.** SHHS1 was resampled from 125 to 100 Hz, and Sleep-EDF was not. Sleep-EDF
  is passed twice through the SHHS1 resampling filter (100 to 125 to 100 Hz) and rescored out-of-fold
  with E2, E4 and E4LP. Locked rule: if |Δ subject-mean macro-F1| of E2 is below 0.01 at both seeds,
  the filter does not change source performance and no retraining ("E2RS") is needed.
- **T2, telemetry REM deficit.** On telemetry the ResNet-1D models score REM as N2 more often than E0.
  E1 is scored on telemetry, and optionally on the holdout, to see whether the TCN or the encoder is
  responsible.
- **T3, filter edges on telemetry.** Stage-wise errors of E4HP and E4LP on telemetry.
- **T4, CPU timing.** CPU timing of E4 next to E0 and E3.

### Files to read first

- `docs/AMENDMENT_A6.md` (Vietnamese)
- `configs/amendment_a6.json`
- `Reports/GOPY_V3_REVIEW_AND_PLAN_20261205_VI.md`, the reviewer feedback plan (Vietnamese)
- `Reports/paper_en/SUBMISSION_BUILD.md`

## 1. Hard rules

- **No training of any kind.** CPU inference only: `--device cpu`.
- **Do not overwrite results.** Never delete or overwrite existing files under `data/` or `runs/`, or
  any existing result JSON. The scripts refuse to overwrite; do not work around that.
- **Do not weaken checks.** Never edit a check, tolerance, lock test or decision rule to make a step
  pass. If a check fails, diagnose it and report it.
- **Config edits.** Do not edit any config except the single `status` field of
  `configs/amendment_a6.json` in step 4.
- **Reported numbers.** Do not change any number already in the manuscript. Only add A6 results and
  replace the sentences listed in step 7.
- **Data sources.** Do not download or regenerate data, and do not restore other checkpoints than
  `scripts/a6_restore_e1.py` does.
- **Git.** No force push, no history rewrite, no `git clean`. Do not commit data, predictions (`.npz`)
  or checkpoints (`.pt`).
- **Manuscript style.**
  - No em dashes: neither `---` nor `—`.
  - Keep parentheses to a minimum.
  - Confidence intervals are written `\ci\ [a, b]` or `[a, b]`.
  - Contrasts are written `E1$-$E0`.
  - Call A6 results "descriptive". Never write "significant", and never give p-values for A6.

## 2. Get the code

Clone the repository in full, not shallow, because A6 reads two old commits from history:

```
git clone https://github.com/quanuiter/SleepTCN.git
cd SleepTCN
git checkout production_3
git pull
git log --oneline -5
```

If the repository already exists on this machine, `cd` into it, run `git status`, then
`git fetch --all` and `git checkout production_3`, then `git pull --ff-only`. If the working tree is not
clean, STOP and report what is uncommitted.

Then check the commits:

- The log must contain a commit whose subject starts with `Draft Amendment A6` and the later commits
  that add `scripts/a6_preflight.py`. If they are missing, STOP: the user has not pushed yet.
- `git cat-file -e a005df3^{commit}` and `git cat-file -e 8af1d12^{commit}` must both succeed. These
  commits live on branch `origin/run-in-docker`. If they fail, run `git fetch origin run-in-docker`
  and check again.

The `data/` and `runs/` folders are git-ignored. They must already be on this machine, copied by the
user into the repository root. Git will not bring them.

## 3. Environment, CPU only

- Python must be 3.10 or 3.11; `pyproject.toml` forbids 3.12.
- Create a virtual environment `.venv` in the repository root and activate it:
  - Windows: `.venv\Scripts\Activate.ps1`
  - Linux: `source .venv/bin/activate`

Then install the packages:

```
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/base.txt
python -m pip install -e . --no-deps
python -m pytest -q tests/test_amendment_a6.py tests/test_amendment_a3.py
```

Every test must pass. If a test fails, STOP and report the output.

LaTeX is needed in step 8: `pdflatex`, `bibtex`, `xelatex` and the PGFPlots package.
- If it is missing, install TeX Live (Linux: `texlive-full`) or MiKTeX (Windows, with automatic package
  installation enabled).
- If installing is not possible, still do steps 4 to 7, and say clearly in the report that the PDFs
  were not rebuilt.

## 4. Preflight, then lock

Run `python scripts/a6_preflight.py`. It changes nothing and lists every requirement as `OK`, `MISSING`
or `OPTIONAL-MISSING`.

**If any required item is `MISSING`, STOP.** Report the exact list. These folders must be copied from
the original research machine:
- `data/processed/...`
- `runs/holdout_ckpt_restore_20261010`
- `runs/a3/telemetry/ensemble`
- and the others the preflight names.

The E0, E2 and E4 checkpoints cannot be rebuilt from git here.

Optional items decide the scope of the run. Note each one that is missing; it becomes a "deviation" in
the report.

| Missing optional item | Consequence |
|---|---|
| `runs/a4/full` E4LP or `data/processed/lowpass_v4` | Run T1 with `--arms E2 E4` |
| `data/processed/shhs_holdout_v1` or `runs/holdout_inference_v1/ensemble` | Run E1 on telemetry only |
| `runs/final/a4/telemetry` | T3 is skipped |
| `runs/a3/sleep_edf_oof` | T1 cannot report its reproduction check |
| SHHS1 holdout `bandpass_v2` | T4 is skipped |

**Locking.** The user authorises the lock by giving you this prompt.

- `configs/amendment_a6.json` must currently say `"status": "draft_not_locked"`.
- Change only that value to `"locked_before_a6_inference"`. Use a minimal edit; do not reformat the
  file.
- `git diff` must show exactly one changed line.
- Commit only that file with the exact subject `Lock Amendment A6`, then `git push`.
- If the push fails for lack of credentials, STOP. Ask the user to push the lock commit, and continue
  only after `git status` shows the branch is up to date with origin.
- Record the lock commit hash and its date for the manuscript.

## 5. Run A6

Use the number of physical CPU cores for `N`. Log every command's output to a file under `runs/a6/logs/`,
for example with `2>&1 | tee` on Linux or `Tee-Object` in PowerShell.

| Order | Command | Expected time |
|---|---|---|
| 1 | `python scripts/a6_prepare.py` | Minutes. Builds `data/processed/a6/*` and `runs/a6/manifests/a6_preprocess_manifest.json` |
| 2 | `python scripts/a6_restore_e1.py` | Minutes. Restores and verifies 20 E1 checkpoints |
| 3 | `python scripts/a6_infer.py roundtrip --device cpu --threads N`, adding `--arms E2 E4` if E4LP is unavailable | Under 2 hours |
| 4 | `python scripts/a6_infer.py e1 --device cpu --threads N`, adding `--holdout` if the holdout inputs and references exist | About 30 minutes on telemetry; about 5 to 6 hours more with `--holdout` |
| 5 | `python scripts/a6_analyze.py` | Minutes. Writes `runs/a6/analysis/a6_summary.json`. Add `--parts T1 T2` if T3 inputs are missing |
| 6 | `python scripts/benchmark_cpu_whole_night.py --arms E0 E3 E4 --threads 1 4 --output runs/cpu_benchmark/whole_night_cpu_benchmark_a6.json` | About 10 minutes. Do not run other heavy jobs at the same time |

Notes on the run:
- Steps 3 and 4 skip finished records and can be restarted after an interruption.
- The long holdout run of step 4 may be started in the background, but never two inference runs at
  once.
- If a step fails: read the traceback, fix only environment problems such as packages or paths, and
  rerun. Do not change A6 code to get past a check. If the cause is in the code or the data, STOP and
  report.

## 6. Check the results before writing anything

Open `runs/a6/analysis/a6_summary.json`.

**T1 reproduction.** `parts.T1.arms.<arm>.reproduction.agreement` compares A6's original-input
predictions with the archived ones.
- For E2 and E4 it should be at least 0.999.
- If it is lower, do not hide it. Report it, and mention it in Supplement S14.

**T2 references.** The E0 and E2 telemetry values in `parts.T2.telemetry.arms` must match the existing
Supplementary Table `tab:sup_tele_stage` in `Reports/paper_en/supplement.tex`:
- REM F1 for E0 is 0.863 at seed 42 and 0.855 at seed 123.
- REM F1 for E2 is 0.746 at seed 42 and 0.740 at seed 123.

If holdout was run, the E0 and E2 holdout subject-mean macro-F1 must be:
- E0: 0.5170 at seed 42 and 0.5216 at seed 123.
- E2: 0.5122 at seed 42 and 0.5321 at seed 123.

A mismatch beyond rounding means something is wrong. STOP and report it.

**T1 decision.** Read `parts.T1.decision.run_E2RS`. False means no retraining is needed. True means
the manuscript must say that the filter changed source performance and that E2RS training is pending.

**T2 reading.** Apply the locked reading in `configs/amendment_a6.json`, key `analysis.T2.reading`:
- E1 keeps E0's REM F1 while E2 loses it: the deficit belongs to the ResNet-1D encoder.
- E1 loses REM like E2: the TCN is implicated.
- The two seeds disagree: say exactly that.

## 7. Update the manuscript

Edit `Reports/paper_en/main.tex` and `Reports/paper_en/supplement.tex`, which have LF line endings.
Find each place by searching for the quoted text. Use three decimals in running text, as the
manuscript does. Use the values and intervals from `a6_summary.json`.

### a) Table `tab:roles` in `main.tex`

After the row starting `A4 & Filter edges`, add:

```
A6 & Resampling roundtrip on Sleep-EDF, E1 on telemetry<, and holdout>, stage-wise telemetry errors of E4HP and E4LP, CPU time of E4 & Descriptive & <lock date, e.g. 10 Dec 2026> \\
```

### b) Discussion, filter subsection

After the sentence ending `so the difference was already present in the 125\,Hz recordings.`, add one
sentence with the T1 result for E2 at both seeds: the Δ subject-mean macro-F1 and its interval. If E4
and E4LP were run, also say briefly that their Δ is near zero.

### c) Limitations

Replace `but its effect on the models was not tested directly, for instance by training on Sleep-EDF
passed through the same resampling chain.`

- If `run_E2RS` is false, write that passing Sleep-EDF twice through the same chain changed the
  unfiltered model's out-of-fold subject-mean macro-F1 by at most <value> (Supplementary Section S14).
  Also say that a model trained on resampled Sleep-EDF was not evaluated.
- If `run_E2RS` is true, state the change and say that retraining on resampled input is required and
  not yet done.

### d) Discussion, subsection "The transfer advantage depends on the target"

Replace these two sentences:

> The present runs cannot tell whether the current-epoch encoder or the TCN is responsible, because E1,
> which pairs the baseline encoder with the TCN, was not scored on telemetry. The baseline encoder sees
> the previous and next epochs directly, which may help to follow REM periods; this was not tested on
> telemetry.

Write two or three sentences with the T2 result instead: REM F1 and REM-to-N2 rate of E1 next to E0 and
E2, per seed, and the conclusion from the locked reading.

### e) Same subsection, one-edge sentence

Replace `may carry information that the low-pass edge removes; the stage-wise errors of the one-edge
configurations would test this.` with the T3 result: does E4HP have a higher REM F1 and a lower REM-to-N2
rate than E4LP at both seeds? Keep it to one or two sentences. If T3 was skipped, leave the sentence
unchanged.

### f) Results, telemetry stage-wise paragraph

This is the paragraph starting `The stage-wise errors, examined post hoc`. Add one sentence giving E1's
REM F1 at both seeds, with a reference to Supplementary Section S14.

### g) Fig. 3, panel (b), only if E1 holdout ensembles exist

- In `Reports/paper_en/figure_sources/results_figures.py`, set `SEED_HOLD[1]` to
  `(<E1 s42 holdout subject-mean>, <E1 s123>, [])`, using four decimals, and update the comment above it.
- Check that the new markers fall inside the plotted x range. If they do not, widen the range, and
  update the caption sentence `Both horizontal axes span 0.09.`
- Remove the "not evaluated on holdout" label if it no longer applies.
- In the caption of `fig:seeds` in `main.tex`, replace `E1 has no marker in (b) because it was evaluated
  on the first SHHS1 sample only.`
- Search `main.tex` for every other statement that E1 was not evaluated on the holdout and update it.

### h) CPU timing

Read the `environment.processor` field of `whole_night_cpu_benchmark_a6.json`.

- **If the processor is an Intel Core i5-13500H,** which is the machine of the original timing:
  - In Table `tab:cost`, replace E4's CPU value `1.38$^{\dagger}$` with the measured one-thread median,
    without a dagger.
  - Keep the dagger on E4's GPU value. Edit the footnote so that it covers the GPU value only.
- **Otherwise,** leave `tab:cost` values unchanged.
  - Add to its footnote one sentence: on a second machine, E4 and E3 took <x> and <y> s, a difference
    of <z>%, see Supplementary Section S9.
  - In the supplement section S9, table `tab:sup_cpu`, add a second block for the new machine with E0,
    E3 and E4 at 1 and 4 threads.
  - In the S9 text, name the new processor, OS, Python and PyTorch, and say the E4 timing belongs to
    amendment A6.

### i) Supplement: new section S14

Insert it just before `\section*{Provenance}`:

```
\section*{Supplementary Section S14: resampling roundtrip, E1 on telemetry and one-edge errors (amendment A6)}
\label{sec:sup_a6}
```

Follow the style of S12 (`sec:sup_a4`). Contents:

1. **Short method paragraph.** Cover these points:
   - the lock commit hash;
   - the roundtrip chain and its measured response: within 0.04 dB up to 42 Hz, -2.2 dB at 46 Hz,
     -4.6 dB at 48 Hz, about twice the single SHHS1 filter;
   - the median RMS fraction removed, from `runs/a6/manifests/a6_preprocess_manifest.json`;
   - the exclusion of the first and last epoch of each window;
   - the bootstrap: 10,000 resamples, seed 2050;
   - the E1 checkpoint restore and its verification.
2. **Table `tab:sup_a6_roundtrip`.** One row per arm and seed. Columns: subject-mean macro-F1 on the
   original input, on the roundtrip input, Δ with interval, epochs changed, reproduction agreement.
   Then one sentence stating the locked decision and its outcome.
3. **Table `tab:sup_a6_e1`.** One row per cohort, arm and seed, for E0, E1 and E2. Columns:
   subject-mean macro-F1, F1 N1, F1 REM, REM to N2, N1 to N2. Then the contrasts E1$-$E0 and
   E1$-$E2 in subject-mean macro-F1 and REM F1, with intervals, in text or in extra rows.
4. **Table `tab:sup_a6_edges`,** if T3 ran. E2, E4, E4HP and E4LP per seed, same columns as item 3.
5. **Deviations.** One sentence listing every skipped arm or cohort and why. If there were none, write
   that there were none.

Also make these supplement edits:
- In the introductory paragraph near the top, which lists Supplementary Sections S1 to S13, add S14.
- In `\section*{Provenance}`, add one sentence naming `configs/amendment_a6.json`, the lock commit and
  `runs/a6/analysis/a6_summary.json`.

### j) Do not touch

Do not edit the abstract, the highlights or any other existing number.

### k) Revision note

Add a short dated note at the top of the revision list in `Reports/paper_en/SUBMISSION_BUILD.md`. It
says what A6 added and that no previously reported value changed.

### l) Checks after editing

Search both files for:
- `---`
- `—`
- any `\ref{...}` you added that has no matching `\label`

Check that `{`/`}` and `\begin`/`\end` still balance.

## 8. Rebuild figures and PDFs

From `Reports/paper_en/figure_sources/`:

```
python results_figures.py
python psd_figure.py
pdflatex -interaction=nonstopmode -halt-on-error seeds_en.tex
pdflatex -interaction=nonstopmode -halt-on-error confusion_en.tex
pdflatex -interaction=nonstopmode -halt-on-error psd_en.tex
```

`results_figures.py` also writes the Vietnamese figure sources; that is expected.

Copy the three PDFs, overwriting the old figure files:

| Built file | Copy to |
|---|---|
| `seeds_en.pdf` | `../figures/results_seeds_en.pdf` |
| `confusion_en.pdf` | `../figures/results_confusion_en.pdf` |
| `psd_en.pdf` | `../figures/results_psd_en.pdf` |

Open each one, render it to an image if you can, and check that nothing is clipped or overlapping.
The confusion and PSD figures changed in an earlier commit and have never been compiled, so they must
be rebuilt even if A6 did not touch them.

From `Reports/paper_en/`, build the supplement first, because `main.tex` imports its labels:

```
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Requirements for a valid build:
- Every command exits with code 0.
- `main.log` and `supplement.log` contain no `undefined` reference or citation warning and no
  `Missing character`.
- No overfull box wider than 10pt appears in the new tables. If one does, shrink the table, for example
  with `\small` or a `tabularx` column.

Then copy:

| Built file | Copy to |
|---|---|
| `main.pdf` | `Reports/output/pdf/SleepTCN_Scientific_Article_EN.pdf` |
| `supplement.pdf` | `Reports/output/pdf/SleepTCN_Supplement_EN.pdf` |

Look through the rendered pages that changed: Table 3, Table 5, the Discussion, Fig. 3 and S14.

Do **not** run `scripts/rebuild_bspc_delivery.ps1` or `scripts/build_public_delivery.py`. They also
build the Vietnamese translation, which has not been resynchronised yet, and rewrite the manifests.
That is a later task.

Do not commit LaTeX by-products: `.aux`, `.log`, `.bbl`, `.blg`, `.out` and the local `main.pdf` and
`supplement.pdf`. Check `git status` before committing.

## 9. Commit and push

Make one commit, after the lock commit, containing:

- the edited `main.tex`, `supplement.tex`, `SUBMISSION_BUILD.md` and `figure_sources/*`;
- the three figure PDFs;
- the two delivery PDFs in `Reports/output/pdf/`;
- the result JSON files, force-added because `runs/` is ignored:
  ```
  git add -f runs/a6/analysis/a6_summary.json runs/a6/manifests/a6_preprocess_manifest.json runs/a6/manifests/e1_restore_manifest.json runs/cpu_benchmark/whole_night_cpu_benchmark_a6.json
  ```

Never add `.npz` or `.pt` files, or anything under `data/`.

Suggested subject: `Amendment A6 results: roundtrip, E1 on telemetry, one-edge errors, E4 CPU time; manuscript and PDFs updated`.

End the message body with the attribution line your own system instructions give, if any. Then push.
If the push fails, leave the commit local and say so.

## 10. Report to the user, in Vietnamese

Write plainly, without em dashes, and keep parentheses to a minimum. Include:

1. The lock commit and the results commit hashes, and whether each was pushed.
2. What was run and what was skipped, with the reason for each deviation.
3. **T1:** Δ for every arm and seed with its interval, the reproduction agreement, and the decision:
   is E2RS needed?
4. **T2:** REM F1, REM-to-N2 and subject-mean macro-F1 of E1 next to E0 and E2 on telemetry, and on the
   holdout if run, plus the conclusion from the locked reading.
5. **T3:** whether E4HP beats E4LP on REM at both seeds.
6. **T4:** the timings, the machine, and what changed in Table 5 and S9.
7. The list of manuscript passages changed.
8. Whether the PDFs were rebuilt cleanly, and any warning left.
9. What remains:
   - resynchronising the Vietnamese translation, the source ZIP and the manifests;
   - training E2 with three more seeds, to be proposed as Amendment A7, on GPU;
   - E2RS, if T1 requires it.
