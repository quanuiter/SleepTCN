# Sample recordings for the hosted demo

Four nights (SC4331F, SC4412E, SC4601E, SC4612E) derived from the Sleep-EDF Database Expanded 1.0.0, Sleep Cassette,
published on PhysioNet under the Open Data Commons Attribution License (ODC-By) 1.0:
https://physionet.org/content/sleep-edfx/1.0.0/

Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. Analysis of a sleep-dependent neuronal feedback loop: the
slow-wave microcontinuity of the EEG. IEEE Trans Biomed Eng 47(9):1185-1194, 2000.

Changes made: EEG Fpz-Cz only, cut into 30 s epochs from 30 minutes before to 30 minutes after sleep.
`paper_raw_v1` is unfiltered; `filtered_v2` is band-passed at 0.5 to 30 Hz and clipped. Built with
`scripts/preprocess_sleepedf.py` from source files whose SHA-256 match `data/manifests/raw_inventory.json`.

This folder and `demo/assets/` exist only on the `streamlit-demo` branch. `main` keeps ignoring them.
