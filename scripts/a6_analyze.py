"""Amendment A6: resampling control (E2RS) and five-seed E2 (descriptive, no tests).

(a) Compares E2RS (E2 trained on Sleep-EDF passed through the SHHS1 resampling filter) with the archived E2,
E4LP and E4 at seeds 42 and 123 on Sleep-EDF (out-of-fold), the SHHS1 holdout and telemetry.
(b) Reports E2 at five seeds (42, 123 archived; 2025, 2027, 2029 from A6) beside E4 at the same seeds on
Sleep-EDF and the holdout, with holdout E4-E2 paired by seed, and the five-seed E2 range on telemetry.
Uses the metric and bootstrap functions of the A3 analysis. See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/amendment_a6.json").read_text(encoding="utf8"))
BOOT = CONFIG["analysis"]["bootstrap"]

spec = importlib.util.spec_from_file_location("a3_analyze", ROOT / "scripts/a3_analyze.py")
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)
a3.SEED, a3.RESAMPLES = BOOT["seed"], BOOT["resamples"]  # A6 uses its own locked bootstrap seed

COHORTS = {
    "sleep_edf_oof": (ROOT / "data/processed/bandpass_v2", lambda k: k[:5]),
    "shhs1_holdout": (ROOT / "data/processed/shhs_holdout_v1/bandpass_v2", lambda k: k),
    "telemetry": (ROOT / "data/processed/telemetry_a3/bandpass_v2", lambda k: k[:5]),
}
ENSEMBLES = {  # (arm, seed) -> folder per cohort; Sleep-EDF uses out-of-fold test predictions instead
    "archived": {"shhs1_holdout": ROOT / "runs/holdout_inference_v1/ensemble",
                 "telemetry": ROOT / "runs/a3/telemetry/ensemble"},
    "a2": {"shhs1_holdout": ROOT / "runs/a2/holdout/ensemble"},
    "a4": {"shhs1_holdout": ROOT / "runs/final/a4/shhs1_holdout", "telemetry": ROOT / "runs/final/a4/telemetry"},
    "a6": {"shhs1_holdout": ROOT / "runs/final/a6/shhs1_holdout", "telemetry": ROOT / "runs/final/a6/telemetry"},
}
OOF_ROOTS = {"a2": ROOT / "runs/a2/full", "a4": ROOT / "runs/a4/full", "a6": ROOT / "runs/a6/full"}
ARCHIVED_OOF = ROOT / "runs/a3/sleep_edf_oof"
KEEP = ("subject_mean_macro_f1", "pooled_macro_f1", "accuracy", "kappa", "recall_N3", "n3_to_n2_rate",
        "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM")
SEEDS_A = (42, 123)
SEEDS_B = (42, 123, 2025, 2027, 2029)


def source(arm: str, seed: int) -> str:
    if arm in ("E2RS",) or (arm == "E2" and seed in (2025, 2027, 2029)):
        return "a6"
    if arm == "E4LP":
        return "a4"
    if arm == "E4" and seed in (2025, 2027, 2029):
        return "a2"
    return "archived"


def oof_predictions(root: Path, arm: str, seed: int, records: dict) -> dict[str, np.ndarray]:
    predictions = {key: np.full(len(r["y"]), -1, dtype=np.int64) for key, r in records.items()}
    for fold in range(10):
        path = root / arm / f"fold_{fold:02d}" / f"seed_{seed}" / "predictions" / "test.npz"
        with np.load(path, allow_pickle=False) as z:
            for key in np.unique(z["record_key"]):
                rows = z["record_key"] == key
                position = np.searchsorted(records[key]["index"], z["original_epoch_index"][rows])
                if not np.array_equal(records[key]["index"][position], z["original_epoch_index"][rows]):
                    raise ValueError(f"{arm} s{seed} {key}: epoch index mismatch")
                if not np.array_equal(records[key]["y"][position], z["true_label"][rows]):
                    raise ValueError(f"{arm} s{seed} {key}: label mismatch")
                predictions[key][position] = z["predicted_label"][rows]
    for key, record in records.items():
        if np.any(predictions[key][record["valid"]] < 0):
            raise ValueError(f"{arm} s{seed} {key}: missing out-of-fold predictions")
    return predictions


def predictions(cohort: str, arm: str, seed: int, records: dict) -> dict[str, np.ndarray] | None:
    where = source(arm, seed)
    if cohort == "sleep_edf_oof":
        if where == "archived":
            folder = ARCHIVED_OOF / f"{arm}_s{seed}"
        else:
            return oof_predictions(OOF_ROOTS[where], arm, seed, records)
    else:
        base = ENSEMBLES[where].get(cohort)
        if base is None:
            return None
        folder = base / f"{arm}_s{seed}"
    return {key: p.argmax(axis=1) for key, p in a3.load_probabilities(folder, records).items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/a6/analysis/a6_summary.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing summary; do not overwrite")
    report = {"schema_version": 1, "amendment": "A6", "role": "descriptive", "bootstrap": BOOT, "cohorts": {}}
    wanted = {(a, s) for a in ("E2", "E2RS", "E4", "E4LP") for s in SEEDS_A} | \
             {(a, s) for a in ("E2", "E4") for s in SEEDS_B}
    for cohort, (folder, subject_rule) in COHORTS.items():
        records = a3.load_cohort(folder, subject_rule)
        matrices = {}
        for arm, seed in sorted(wanted):
            preds = predictions(cohort, arm, seed, records)
            if preds is not None:
                _, matrices[f"{arm}_s{seed}"] = a3.subject_confusions(records, preds)
        weights = a3.bootstrap_weights(len(next(iter(matrices.values()))))
        result = {"subjects": int(weights.shape[1]), "arms": {}, "contrasts": {}}
        for name, matrix in matrices.items():
            summary = a3.summary(matrix, weights)
            result["arms"][name] = {k: summary[k] for k in KEEP}

        def contrast(left: str, right: str, seed: int) -> None:
            if f"{left}_s{seed}" in matrices and f"{right}_s{seed}" in matrices:
                delta = a3.difference(matrices[f"{left}_s{seed}"], matrices[f"{right}_s{seed}"], weights)
                result["contrasts"][f"{left}-{right}_s{seed}"] = {k: delta[k] for k in KEEP}

        for seed in SEEDS_A:
            for name in CONFIG["analysis"]["resampling_control"]["contrasts_per_seed"]:
                contrast(*name.split("-"), seed)
        for seed in SEEDS_B:
            contrast("E4", "E2", seed)
        share = {}
        for seed in SEEDS_A:
            lp = result["contrasts"][f"E4LP-E2RS_s{seed}"]["subject_mean_macro_f1"]["value"] + \
                result["contrasts"][f"E2RS-E2_s{seed}"]["subject_mean_macro_f1"]["value"]
            share[f"s{seed}"] = result["contrasts"][f"E2RS-E2_s{seed}"]["subject_mean_macro_f1"]["value"] / lp \
                if lp != 0 else None
        result["share_of_lowpass_gain_explained_by_resampling"] = share
        e2 = [result["arms"][f"E2_s{s}"]["subject_mean_macro_f1"]["value"] for s in SEEDS_B if f"E2_s{s}" in matrices]
        e4 = [result["arms"][f"E4_s{s}"]["subject_mean_macro_f1"]["value"] for s in SEEDS_B if f"E4_s{s}" in matrices]
        result["five_seed"] = {
            "E2": {"seeds": len(e2), "range": float(np.ptp(e2)), "sd": float(np.std(e2, ddof=1)), "mean": float(np.mean(e2))},
            "E4": ({"seeds": len(e4), "range": float(np.ptp(e4)), "sd": float(np.std(e4, ddof=1)), "mean": float(np.mean(e4))}
                   if len(e4) > 1 else None)}
        if cohort == "shhs1_holdout":
            rc = {s: result["contrasts"] for s in SEEDS_A}
            not_explained = all(rc[s][f"E4LP-E2RS_s{s}"]["subject_mean_macro_f1"]["ci95"][0] > 0 for s in SEEDS_A)
            explained = all(rc[s][f"E2RS-E2_s{s}"]["subject_mean_macro_f1"]["ci95"][0] > 0 and
                            rc[s][f"E4LP-E2RS_s{s}"]["subject_mean_macro_f1"]["ci95"][0] <= 0 for s in SEEDS_A)
            result["verdicts"] = {
                "resampling_control": "not explained" if not_explained else ("explained" if explained else "partly"),
                "filtering_gain_stable_across_five_seeds": all(
                    result["contrasts"][f"E4-E2_s{s}"]["subject_mean_macro_f1"]["ci95"][0] > 0 for s in SEEDS_B)}
        report["cohorts"][cohort] = result
        print(cohort, json.dumps({a: round(v["subject_mean_macro_f1"]["value"], 4)
                                  for a, v in result["arms"].items()}), result.get("verdicts"), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
