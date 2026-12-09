"""Amendment A6: descriptive analysis of the roundtrip, E1 and one-edge telemetry questions (no tests).

T1  roundtrip minus original input on Sleep-EDF out-of-fold for E2, E4 and E4LP, with a reproduction check
    against the archived out-of-fold predictions and the locked E2 decision rule
T2  E1 beside E0 and E2 on telemetry, and on the SHHS1 holdout when the E1 holdout ensembles exist
T3  E4HP and E4LP beside E2 and E4 on telemetry, stage by stage

Metric and bootstrap functions are those of the A3 analysis, with the A6 bootstrap seed, plus the REM-to-N2
and N1-to-N2 rates. See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sleeptcn.amendment_a6 import load_a6_config  # noqa: E402

CONFIG, CONFIG_SHA = None, None


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


a3 = _load("a3_analyze")
N1, N2, REM = 1, 2, 4
SEEDS = (42, 123)
REPORTED = a3.REPORTED + ("recall_REM", "precision_REM", "rem_to_n2_rate", "n1_to_n2_rate")
DECISION_THRESHOLD = 0.01

SLEEP_EDF = (ROOT / "data/processed/bandpass_v2", lambda k: k[:5])
TELEMETRY = (ROOT / "data/processed/telemetry_a3/bandpass_v2", lambda k: k[:5])
HOLDOUT = (ROOT / "data/processed/shhs_holdout_v1/bandpass_v2", lambda k: k)
ARCHIVED_OOF = ROOT / "runs/a3/sleep_edf_oof"
TELEMETRY_REFERENCE = ROOT / "runs/a3/telemetry/ensemble"
HOLDOUT_REFERENCE = ROOT / "runs/holdout_inference_v1/ensemble"
A4_TELEMETRY = ROOT / "runs/final/a4/telemetry"
A6 = ROOT / "runs/a6"


# --------------------------------------------------------------------------- metrics
def values(matrices: np.ndarray, weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """A3 metrics plus pooled REM-to-N2 and N1-to-N2 rates."""
    result = a3.all_values(matrices, weights)
    if weights is None:
        pooled = matrices.sum(axis=0).astype(np.float64)
    else:
        pooled = (weights @ matrices.reshape(len(matrices), 25).astype(np.float64)).reshape(-1, 5, 5)
    result["rem_to_n2_rate"] = a3.safe_divide(pooled[..., REM, N2], pooled[..., REM, :].sum(axis=-1))
    result["n1_to_n2_rate"] = a3.safe_divide(pooled[..., N1, N2], pooled[..., N1, :].sum(axis=-1))
    return result


def summary(matrices: np.ndarray, weights: np.ndarray) -> dict:
    point, resampled = values(matrices), values(matrices, weights)
    return {k: {"value": float(point[k]), "ci95": [float(v) for v in np.quantile(resampled[k], [0.025, 0.975])]}
            for k in REPORTED}


def difference(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> dict:
    """left minus right, paired over the same subjects and resamples."""
    point_l, point_r = values(left), values(right)
    boot_l, boot_r = values(left, weights), values(right, weights)
    return {k: {"value": float(point_l[k] - point_r[k]),
                "ci95": [float(v) for v in np.quantile(boot_l[k] - boot_r[k], [0.025, 0.975])]}
            for k in REPORTED}


def confusions(records: dict, predictions: dict, subjects_expected: list | None = None):
    subjects, matrices = a3.subject_confusions(records, predictions)
    if subjects_expected is not None and subjects != subjects_expected:
        raise ValueError("arms cover different subjects")
    return subjects, matrices


def argmax_predictions(folder: Path, records: dict) -> dict[str, np.ndarray]:
    return {k: p.argmax(axis=1) for k, p in a3.load_probabilities(folder, records).items()}


def complete(folder: Path, records: dict) -> bool:
    return folder.is_dir() and all((folder / f"{key}.npz").exists() for key in records)


def compare_arms(records: dict, folders: dict[str, Path], contrasts: list[str]) -> dict:
    """Summaries of every arm and the listed per-seed contrasts (names without the seed suffix)."""
    matrices, subjects = {}, None
    for name, folder in folders.items():
        subjects, matrices[name] = confusions(records, argmax_predictions(folder, records), subjects)
    weights = a3.bootstrap_weights(len(subjects))
    result = {"subjects": len(subjects), "arms": {n: summary(m, weights) for n, m in matrices.items()},
              "contrasts": {}}
    for seed in SEEDS:
        for contrast in contrasts:
            left, right = (f"{part}_s{seed}" for part in contrast.split("-"))
            if left in matrices and right in matrices:
                result["contrasts"][f"{contrast}_s{seed}"] = difference(matrices[left], matrices[right], weights)
    return result


# --------------------------------------------------------------------------- T1
def masked_window_edges(records: dict) -> dict:
    masked = {}
    for key, record in records.items():
        valid = record["valid"].copy()
        valid[[0, -1]] = False
        masked[key] = {**record, "valid": valid}
    return masked


def archived_oof(arm: str, seed: int, records: dict) -> dict[str, np.ndarray] | None:
    if arm == "E4LP":
        try:
            return _load("a4_analyze").oof_predictions(arm, seed, records)
        except FileNotFoundError:
            return None
    folder = ARCHIVED_OOF / f"{arm}_s{seed}"
    return argmax_predictions(folder, records) if complete(folder, records) else None


def t1() -> dict:
    task = CONFIG["inference"]["roundtrip_task"]
    full = a3.load_cohort(*SLEEP_EDF)
    records = masked_window_edges(full)
    result = {"window_edge_epochs_excluded": int(sum(r["valid"].sum() for r in full.values())
                                                 - sum(r["valid"].sum() for r in records.values())),
              "arms": {}, "decision": None}
    weights = None
    for arm in task["arms"]:
        for seed in task["seeds"]:
            name = f"{arm}_s{seed}"
            folders = {kind: A6 / "sleep_edf_oof" / kind / name for kind in ("original", "roundtrip")}
            if not all(complete(folder, full) for folder in folders.values()):
                result["arms"][name] = "predictions not present; reported as a deviation from the locked arms"
                print(f"T1 {name}: predictions missing, skipped", flush=True)
                continue
            predictions = {kind: argmax_predictions(folder, full) for kind, folder in folders.items()}
            subjects, original = confusions(records, predictions["original"])
            _, trip = confusions(records, predictions["roundtrip"], subjects)
            if weights is None:
                weights = a3.bootstrap_weights(len(subjects))
            entry = {"original": summary(original, weights), "roundtrip": summary(trip, weights),
                     "roundtrip_minus_original": difference(trip, original, weights)}
            changed = sum(int((predictions["original"][k] != predictions["roundtrip"][k])[r["valid"]].sum())
                          for k, r in records.items())
            entry["epochs_changed_by_roundtrip"] = changed
            stored = archived_oof(arm, seed, full)
            if stored is None:
                entry["reproduction"] = "archived out-of-fold predictions not present on this machine"
            else:
                same = sum(int((stored[k] == predictions["original"][k])[r["valid"]].sum()) for k, r in full.items())
                total = sum(int(r["valid"].sum()) for r in full.values())
                entry["reproduction"] = {"valid_epochs": total, "identical_argmax": same,
                                         "agreement": same / total}
            result["arms"][name] = entry
            delta = entry["roundtrip_minus_original"]["subject_mean_macro_f1"]
            print(f"T1 {name}: delta subject-mean macro-F1 {delta['value']:+.4f} {delta['ci95']}", flush=True)
    if any(not isinstance(result["arms"].get(f"E2_s{s}"), dict) for s in task["seeds"]):
        raise SystemExit("T1 needs the E2 roundtrip predictions at every locked seed")
    e2 = [result["arms"][f"E2_s{s}"]["roundtrip_minus_original"]["subject_mean_macro_f1"]["value"]
          for s in task["seeds"]]
    negligible = all(abs(v) < DECISION_THRESHOLD for v in e2)
    result["decision"] = {"rule": CONFIG["analysis"]["T1"]["decision_rule"], "E2_deltas": e2,
                          "filter_changes_source_performance": not negligible,
                          "run_E2RS": not negligible}
    return result


# --------------------------------------------------------------------------- T2, T3
def t2() -> dict:
    result = {}
    cohorts = {"telemetry": (TELEMETRY, TELEMETRY_REFERENCE), "shhs1_holdout": (HOLDOUT, HOLDOUT_REFERENCE)}
    for cohort, (source, reference) in cohorts.items():
        records = a3.load_cohort(*source)
        folders = {}
        for seed in SEEDS:
            e1 = A6 / cohort / "ensemble" / f"E1_s{seed}"
            if not complete(e1, records):
                continue
            folders[f"E1_s{seed}"] = e1
            for arm in ("E0", "E2"):
                folders[f"{arm}_s{seed}"] = reference / f"{arm}_s{seed}"
        if not folders:
            result[cohort] = "E1 predictions not present"
            continue
        result[cohort] = compare_arms(records, folders, CONFIG["analysis"]["T2"]["contrasts_per_seed"])
        arms = result[cohort]["arms"]
        print(f"T2 {cohort}:", {n: (round(a["f1_REM"]["value"], 3), round(a["rem_to_n2_rate"]["value"], 3))
                                 for n, a in arms.items()}, flush=True)
    return result


def t3() -> dict:
    records = a3.load_cohort(*TELEMETRY)
    folders = {}
    for seed in SEEDS:
        for arm in ("E2", "E4"):
            folders[f"{arm}_s{seed}"] = TELEMETRY_REFERENCE / f"{arm}_s{seed}"
        for arm in ("E4HP", "E4LP"):
            folders[f"{arm}_s{seed}"] = A4_TELEMETRY / f"{arm}_s{seed}"
    missing = [n for n, f in folders.items() if not complete(f, records)]
    if missing:
        return {"missing": missing}
    result = compare_arms(records, folders, ["E4HP-E2", "E4LP-E2", "E4-E4HP", "E4-E4LP"])
    print("T3 telemetry:", {n: (round(a["f1_REM"]["value"], 3), round(a["f1_N1"]["value"], 3))
                            for n, a in result["arms"].items()}, flush=True)
    return result


def main() -> None:
    global CONFIG, CONFIG_SHA
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", choices=["T1", "T2", "T3"], default=["T1", "T2", "T3"])
    parser.add_argument("--output", type=Path, default=A6 / "analysis/a6_summary.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing summary; do not overwrite")
    CONFIG, CONFIG_SHA = load_a6_config(ROOT)
    boot = CONFIG["analysis"]["bootstrap"]
    a3.SEED, a3.RESAMPLES = boot["seed"], boot["resamples"]
    report = {"schema_version": 1, "amendment": "A6", "role": "descriptive", "a6_config_sha256": CONFIG_SHA,
              "bootstrap": boot, "parts": {}}
    for part in args.parts:
        report["parts"][part] = {"T1": t1, "T2": t2, "T3": t3}[part]()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
