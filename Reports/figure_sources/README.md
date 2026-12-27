# Figures of the thesis and the paper

One style (`style.py`) and one set of drawing functions serve both documents.

    python make_figures.py thesis          # Vietnamese, Reports/thesis_vi/figures/fig_*.pdf
    python make_figures.py paper           # English, Reports/paper_en/figures/fig_*.pdf
    python make_figures.py thesis holdout  # a single figure
    python schematics.py                   # checks the printed layer sizes

Needs matplotlib, numpy, scipy and Arial or Liberation Sans. Configuration names live in `NAMES` in
`make_figures.py`; change them there and rerun.

Data:
- result figures read the values in `Reports/paper_en/figure_sources/results_figures.py` (transcribed from the
  locked tables) and `runs/cohort_psd/psd_summary.json` and `psd_telemetry.json`;
- real EEG epochs and the hypnogram come from `figure_data.json`, written by `extract_data.py` from the public
  Sleep-EDF recording SC4001E and the seed-42 out-of-fold predictions at commit `a005df3`. The selection rules are
  in that script. No SHHS recording is included.
