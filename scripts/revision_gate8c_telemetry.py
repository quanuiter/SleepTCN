"""Post hoc: Gate 8 condition C (current-epoch CNN features only) on sleep telemetry (no training).

Condition C keeps the 25 current-epoch features of the E1 encoder and replaces the 50 features of the
previous- and next-epoch CNNs by their per-fold training mean; the TCN still sees the neighbouring
epochs through its own receptive field. Seed 42, ten folds, checkpoints and means from commit a005df3.

  restore    write the archived condition C files to a new folder (git show, nothing is checked out)
  infer      per fold: verify hashes, reproduce the archived Sleep-EDF test predictions of condition C
             (softmax within 1e-4, identical labels), then score the telemetry recordings
  analyze    ten-fold mean of softmax outputs, metrics and paired subject bootstrap (10,000, seed 2048);
             both nights of a participant form one cluster

Existing files are never overwritten; ``infer`` resumes after the last finished fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_infer import E1_RESTORE, load_x  # noqa: E402
from sleeptcn.experiment import build_context, load_cnn15_from_e0  # noqa: E402
from sleeptcn.features import extract_15cnn_features  # noqa: E402
from sleeptcn.io.hashing import sha256_file  # noqa: E402
from sleeptcn.test_gate import _load_sequence_model  # noqa: E402
from sleeptcn.workflows.context_ablation import GROUP_SLICES  # noqa: E402
from sleeptcn.workflows.model_factory import build_sequence_model  # noqa: E402

COMMIT, FOLDS, SEED, TOLERANCE = "a005df3", 10, 2048, 1e-4
OUT = ROOT / "runs/revision/gate8c_telemetry"
FILES = {"best.pt": "checkpoints/sequence/tcn/best.pt", "mean.npz": "feature_mask/train_replacement_mean.npz",
         "test.npz": "predictions/test.npz", "run_manifest.json": "run_manifest.json"}
TELEMETRY = ROOT / "data/processed/telemetry_a3"
SLEEP_EDF = ROOT / "data/processed/paper_raw_v1"


def restore() -> None:
    for fold in range(FOLDS):
        folder = OUT / "restored" / f"fold_{fold:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, source in FILES.items():
            blob = subprocess.run(["git", "-C", str(ROOT), "show",
                                   f"{COMMIT}:runs/v2/gate8/full/C/fold_{fold:02d}/seed_42/{source}"],
                                  capture_output=True, check=True).stdout
            path = folder / name
            if path.exists():
                if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(blob).digest():
                    raise SystemExit(f"{path} differs from the commit")
                continue
            path.write_bytes(blob)
    print("restored", flush=True)


def softmax(model, features: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        logits = model(torch.from_numpy(np.ascontiguousarray(features)).unsqueeze(0), padding_mask=None)
        return torch.softmax(logits.squeeze(0).double(), -1).numpy()


def infer(folds: list[int]) -> None:
    for fold in folds:
        target = OUT / "folds" / f"fold_{fold:02d}.npz"
        if target.exists():
            print("fold", fold, "already complete", flush=True)
            continue
        started, folder = time.time(), OUT / "restored" / f"fold_{fold:02d}"
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        context = build_context(E1_RESTORE.resolve(), "E1", fold, 42, "cpu", smoke=False,
                                allow_test_evaluation=True, num_workers=0, resume=True)
        cnns, encoder_hash = load_cnn15_from_e0(context)
        found = (manifest["condition"], manifest["outer_fold"], manifest["seed"], manifest["status"], encoder_hash,
                 sha256_file(folder / "best.pt"), sha256_file(folder / "mean.npz"))
        wanted = ("C", fold, 42, "complete", manifest["source_e0_extractor_sha256"],
                  manifest["sequence_checkpoint_sha256"], manifest["replacement_mean_sha256"])
        if found != wanted:
            raise SystemExit(f"fold {fold}: provenance differs from the archived manifest")
        with np.load(folder / "mean.npz", allow_pickle=False) as z:
            mean = z["replacement_mean"].astype(np.float32)
        model = build_sequence_model(context.config, "common_tcn", input_dim=75)
        # the checkpoints also hold the NumPy generator state; allow only these array types
        numpy_types = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        with torch.serialization.safe_globals(numpy_types):
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)["model_state"]
        model.load_state_dict(state)
        model.eval()
        full = _load_sequence_model(context)[1].eval()

        def features_of(path: Path):
            x, index = load_x(path)
            with torch.inference_mode():
                features = extract_15cnn_features(x, cnns, device="cpu", batch_size=256)
            masked = features.copy()
            for group in ("P", "N"):
                masked[:, slice(*GROUP_SLICES[group])] = mean[slice(*GROUP_SLICES[group])]
            return features, masked, index

        with np.load(folder / "test.npz", allow_pickle=False) as z:
            archive = {k: z[k] for k in ("record_key", "original_epoch_index", "predicted_label", "logits")}
        gap = changed = epochs = 0
        for key in dict.fromkeys(archive["record_key"].tolist()):
            rows = archive["record_key"] == key
            _, masked, index = features_of(SLEEP_EDF / f"{key}.npz")
            where = np.searchsorted(index, archive["original_epoch_index"][rows])
            if not np.array_equal(index[where], archive["original_epoch_index"][rows]):
                raise SystemExit(f"fold {fold}: epoch index differs")
            p = softmax(model, masked)[where]
            old = torch.softmax(torch.from_numpy(archive["logits"][rows]).double(), -1).numpy()
            gap = max(gap, float(np.abs(p - old).max()))
            changed += int((p.argmax(1) != archive["predicted_label"][rows]).sum())
            epochs += int(rows.sum())
        print(f"fold {fold} Sleep-EDF test: {epochs} epochs, largest softmax difference {gap:.2e}, "
              f"changed labels {changed}, {time.time() - started:.0f}s", flush=True)
        if gap > TOLERANCE or changed:
            raise SystemExit(f"fold {fold}: archived condition C predictions are not reproduced")
        paths = sorted((TELEMETRY / "paper_raw_v1").glob("*.npz"))
        if len(paths) != 44:
            raise SystemExit("expected 44 telemetry recordings")
        store = {"check": np.array([gap, changed, epochs], dtype=np.float64)}
        for path in paths:
            features, masked, index = features_of(path)
            store[f"C/{path.stem}"], store[f"E1/{path.stem}"] = softmax(model, masked), softmax(full, features)
            store[f"index/{path.stem}"] = index
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp.npz")
        np.savez(temporary, **store)
        temporary.replace(target)
        print(f"fold {fold} done {time.time() - started:.0f}s", flush=True)


def analyze() -> None:
    import a3_analyze as a3

    a3.SEED = SEED
    records = a3.load_cohort(TELEMETRY / "bandpass_v2", lambda key: key[:5])
    parts = [np.load(OUT / "folds" / f"fold_{f:02d}.npz") for f in range(FOLDS)]
    for key in records:
        if not all(np.array_equal(z[f"index/{key}"], records[key]["index"]) for z in parts):
            raise SystemExit("epoch index differs")
    mean = {arm: {k: sum(z[f"{arm}/{k}"] for z in parts) / FOLDS for k in records} for arm in ("C", "E1")}
    stored = a3.load_probabilities(ROOT / "runs/final/e1/telemetry/E1_s42", records)
    gap = max(float(np.abs(mean["E1"][k] - stored[k]).max()) for k in records)
    if gap > TOLERANCE:
        raise SystemExit(f"archived telemetry E1 is not reproduced ({gap:.2e})")
    probabilities = {"C_s42": mean["C"], "E1_s42": stored,
                     "E2_s42": a3.load_probabilities(ROOT / "runs/a3/telemetry/ensemble/E2_s42", records)}
    matrices = {}
    for arm, p in probabilities.items():
        subjects, matrices[arm] = a3.subject_confusions(records, {k: v.argmax(1) for k, v in p.items()})
    weights = a3.bootstrap_weights(len(subjects))
    names = ("subject_mean_macro_f1", "pooled_macro_f1", "accuracy", "kappa", "recall_REM", "precision_REM",
             "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM")
    values = {arm: (a3.all_values(m), a3.all_values(m, weights)) for arm, m in matrices.items()}

    def row(point, resampled) -> dict:
        return {n: {"value": float(point[n]), "ci95": [float(v) for v in np.quantile(resampled[n], [0.025, 0.975])]}
                for n in names}

    pairs = [("C_s42", "E1_s42"), ("C_s42", "E2_s42"), ("E2_s42", "E1_s42")]
    result = {
        "schema_version": 1, "role": "post-hoc descriptive; no hypothesis tests", "recordings": len(records),
        "subjects": len(subjects), "bootstrap": {"type": "paired subject-cluster percentile",
                                                 "resamples": a3.RESAMPLES, "seed": SEED},
        "checkpoint_commit": COMMIT, "telemetry_e1_reproduction_gap": gap,
        "sleep_edf_reproduction": [dict(zip(("largest_softmax_difference", "changed_labels", "epochs"),
                                            z["check"].tolist(), strict=True)) for z in parts],
        "arms": {arm: {**row(*v), "pooled_confusion": matrices[arm].sum(0).tolist()} for arm, v in values.items()},
        "contrasts": {f"{a} - {b}": row({n: values[a][0][n] - values[b][0][n] for n in names},
                                        {n: values[a][1][n] - values[b][1][n] for n in names}) for a, b in pairs}}
    with (OUT / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("subjects", "telemetry_e1_reproduction_gap", "sleep_edf_reproduction")}))
    for group in ("arms", "contrasts"):
        for name, values_ in result[group].items():
            print(name, " | ".join(f"{n} {values_[n]['value']:.4f} [{values_[n]['ci95'][0]:.4f}; "
                                   f"{values_[n]['ci95'][1]:.4f}]" for n in names), flush=True)
    for arm, m in matrices.items():
        print(arm, "REM row W N1 N2 N3 REM", m.sum(0)[4].tolist(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["restore", "infer", "analyze"])
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)))
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    {"restore": restore, "infer": lambda: infer(args.folds), "analyze": analyze}[args.task]()


if __name__ == "__main__":
    main()
