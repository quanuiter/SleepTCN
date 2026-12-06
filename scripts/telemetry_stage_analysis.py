"""Why does E0 score higher than the ResNet-1D-TCN pipelines on telemetry? (post hoc, descriptive)

Per-class F1, N3/N2 error rates and paired contrasts on the telemetry cohort for E0 (15-CNN + BiLSTM),
E1 (15-CNN + TCN; checkpoints restored from commit a005df3, scored by ``scripts/final_infer.py
e1-telemetry``), E2 (ResNet-1D + TCN, unfiltered) and E4 (ResNet-1D + TCN, band-pass) at seeds 42 and 123.
E1-E0 isolates the sequence model and E2-E1 the epoch encoder, both on unfiltered input. Uses the metric and
bootstrap functions of the A3 analysis with the revision bootstrap seed 2048. No model is trained or rerun
except the E1 inference.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a3_analyze", ROOT / "scripts/a3_analyze.py")
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)
a3.SEED = 2048

TELEMETRY = ROOT / "data/processed/telemetry_a3/bandpass_v2"
FOLDERS = {"E0": ROOT / "runs/a3/telemetry/ensemble", "E2": ROOT / "runs/a3/telemetry/ensemble",
           "E3": ROOT / "runs/a3/telemetry/ensemble", "E4": ROOT / "runs/a3/telemetry/ensemble",
           "E1": ROOT / "runs/final/e1/telemetry"}
KEEP = ("subject_mean_macro_f1", "pooled_macro_f1", "accuracy", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM",
        "recall_N3", "n3_to_n2_rate")
CONTRASTS = ("E1-E0", "E2-E1", "E4-E2", "E4-E0")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/revision/telemetry_stage_analysis.json")
    args = parser.parse_args()
    records = a3.load_cohort(TELEMETRY, lambda k: k[:5])
    stage_share = np.bincount(np.concatenate([r["y"][r["valid"]] for r in records.values()]), minlength=5)
    matrices = {}
    for seed in (42, 123):
        for arm, folder in FOLDERS.items():
            probabilities = a3.load_probabilities(folder / f"{arm}_s{seed}", records)
            preds = {k: p.argmax(axis=1) for k, p in probabilities.items()}
            _, matrices[f"{arm}_s{seed}"] = a3.subject_confusions(records, preds)
    weights = a3.bootstrap_weights(len(next(iter(matrices.values()))))
    out = {"subjects": int(weights.shape[1]), "bootstrap_seed": a3.SEED,
           "reference_stage_share": dict(zip(a3.STAGES if hasattr(a3, "STAGES") else ["W", "N1", "N2", "N3", "REM"],
                                             (stage_share / stage_share.sum()).round(4).tolist())),
           "arms": {}, "contrasts": {}, "pooled_confusion": {}}
    for name, matrix in matrices.items():
        summary = a3.summary(matrix, weights)
        out["arms"][name] = {k: summary[k] for k in KEEP}
        out["pooled_confusion"][name] = matrix.sum(axis=0).tolist()
    for seed in (42, 123):
        for contrast in CONTRASTS:
            left, right = contrast.split("-")
            delta = a3.difference(matrices[f"{left}_s{seed}"], matrices[f"{right}_s{seed}"], weights)
            out["contrasts"][f"{contrast}_s{seed}"] = {k: delta[k] for k in KEEP}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    for name, values in out["arms"].items():
        print(name, {k: round(v["value"], 3) for k, v in values.items()})
    for name, values in out["contrasts"].items():
        print(name, {k: (round(v["value"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in values.items()
                     if k in ("subject_mean_macro_f1", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM")})


if __name__ == "__main__":
    main()
