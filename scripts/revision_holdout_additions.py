"""Post-hoc descriptive additions for the v4 manuscript feedback (no training).

  psd        Welch spectra of the 44 telemetry recordings, method of scripts/analyze_cohort_psd.py
  intervals  bootstrap intervals for the EM prior correction (Table 9) and for E2 seed 42 - 123 (Fig. 2b)
  weighted   the twenty archived E3 seed-123 sequence models (class-weighted and unweighted) on the holdout
  e1         E1 (seeds 42, 123; checkpoints restored from commit a005df3) on the holdout
  analyze    metrics and paired contrasts of the weighted and E1 arms
  pack       tar for a GPU machine: --part core (checkpoints and the archived predictions of the two
             reproduction checks) or --part paper_raw_v1 | filtered_v2 (signals without labels)

Zero-shot ensembles follow the holdout protocol: mean of the ten fold softmax outputs in float64, then
argmax, on the stored evaluation-window inputs; labels are read only by ``intervals`` and ``analyze``.
EM reuses the A2 bootstrap (seed 2043) and the E2 seed difference the draws of the confirmatory analysis
(seed 2040), so both are comparable with the published intervals; the new arms use the revision seed 2048.
Results go to runs/revision/holdout_additions; existing files are never overwritten and the
inference tasks resume after the last finished fold.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path, PureWindowsPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sleeptcn.io.hashing import sha256_file  # noqa: E402

OUT = ROOT / "runs/revision/holdout_additions"
HOLDOUT = ROOT / "data/processed/shhs_holdout_v1"
ENSEMBLE = ROOT / "runs/holdout_inference_v1/ensemble"
FROZEN = ROOT / "runs/teacher_revision_gpu_20261004/weighted_10fold_mixed_backend/all_checkpoints_frozen.json"
RESTORED = ROOT / "runs/teacher_revision_cpu_20261002/restored_checkpoints"
FOLDS, RECORDS = 10, 500
REVISION_SEED = 2048
CHECK_KEY = "ST7011J"  # telemetry recording of the E1 reproduction check


def write_json(name: str, data: dict) -> None:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print("WROTE", path, flush=True)


def inputs(variant: str) -> list[Path]:
    paths = sorted((HOLDOUT / variant).glob("*.npz"))
    if len(paths) != RECORDS:
        raise SystemExit(f"{variant}: expected {RECORDS} holdout inputs, found {len(paths)}")
    return paths


def load_x(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return np.ascontiguousarray(z["x"], dtype=np.float32), z["original_epoch_index"].copy()


def input_sha256(path: Path) -> str:
    """Hash of the original input; label-free copies made by ``pack`` carry it with them."""
    with np.load(path, allow_pickle=False) as z:
        if "source_sha256" in z.files:
            return str(z["source_sha256"])
    return sha256_file(path)


def frozen_path(text: str) -> Path:
    """Checkpoint path of the frozen list (absolute on the analysis computer) under this repository."""
    parts = PureWindowsPath(text).parts
    return ROOT.joinpath(*parts[parts.index("runs"):])


def task_pack(args) -> None:
    import io

    from final_infer import E1_RESTORE

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    files = [p for p in sorted(E1_RESTORE.rglob("*")) if p.is_file()] + [FROZEN]
    files += [frozen_path(e["checkpoint_path"]) for r in frozen["records"] for e in r["arms"].values()]
    files += [RESTORED / "restoration_manifest.json", RESTORED / "configs/experiments_v2.json",
              RESTORED / "data/splits/sleepedf_sc_10fold_seed42_v2.json"]
    files += [RESTORED / f"runs/v2/full/E3/fold_{f:02d}/seed_123/checkpoints/{stage}/best.pt"
              for f in range(FOLDS) for stage in ("resnet1d", "sequence/tcn")]
    files += [ROOT / f"data/processed/telemetry_a3/paper_raw_v1/{CHECK_KEY}.npz",
              ROOT / f"runs/final/e1/telemetry/E1_s42/{CHECK_KEY}.npz",
              ENSEMBLE.parent / "fold_predictions/E3_s123/fold_00" / inputs("filtered_v2")[0].name]
    destination = Path(args.output)
    if destination.exists():
        raise SystemExit(f"{destination} exists")
    with tarfile.open(destination, "w") as archive:
        for path in files if args.part == "core" else []:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix())
        for path in [] if args.part == "core" else inputs(args.part):
            x, index = load_x(path)
            stream = io.BytesIO()
            np.savez(stream, x=x, original_epoch_index=index, source_sha256=np.array(sha256_file(path)))
            info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
            info.size = stream.tell()
            stream.seek(0)
            archive.addfile(info, stream)
    print(f"PACKED {destination} {destination.stat().st_size / 1e9:.2f} GB SHA-256 {sha256_file(destination)}")


# --------------------------------------------------------------------------- spectra and intervals
def task_psd(args) -> None:
    import analyze_cohort_psd as cohort

    folder = ROOT / "data/processed/telemetry_a3"
    summary = {variant: cohort.summarise(folder / variant) for variant in cohort.VARIANTS}
    if any(s["recordings"] != 44 for s in summary.values()):
        raise SystemExit("expected 44 telemetry recordings")
    archived = json.loads((ROOT / "runs/cohort_psd/psd_summary.json").read_text(encoding="utf8"))
    write_json("psd_telemetry.json", {"schema_version": 1, "role": "post-hoc descriptive", "welch": archived["welch"],
                                      "cohorts": {"telemetry": summary}})
    for variant, s in summary.items():
        print(variant, s["power_fraction"], flush=True)


def task_intervals(args) -> None:
    from scipy.special import logsumexp

    import analyze_amendment_a2 as a2
    import analyze_holdout_confirmatory as ahc
    from sleeptcn.calibration import apply_temperature, estimate_target_prior
    from sleeptcn.metrics import confusion_matrix_5

    config, _ = a2.load_a2_config(ROOT)
    parent = a2.load_parent_manifest(ROOT / "runs/a2/manifests/parent_preprocess_holdout_v1.json", config)
    holdout = a2.Holdout(parent, HOLDOUT)
    protocol = json.loads((ROOT / "configs/shhs_holdout_confirmatory_v1.json").read_text(encoding="utf-8"))
    boot = protocol["statistics"]["bootstrap"]

    # E2 seed 42 - 123 with the draws of the confirmatory analysis; E3 is recomputed as a check
    seeds = {arm: a2.load_ensemble(holdout, arm) for arm in ("E2_s42", "E2_s123", "E3_s42", "E3_s123")}
    analysis = ahc.Analysis(holdout.subjects, seeds, boot["resamples"], boot["seed"])
    seed_rows = {arm: analysis.contrast(f"{arm}_s42", f"{arm}_s123", with_test=False) for arm in ("E2", "E3")}

    # EM with priors from all 500 unlabelled recordings against temperature scaling alone (A2, analysis D)
    folds = a2.load_fold_probabilities(holdout, "E3_s123")
    fits = [json.loads((a2.CALIBRATION_FITS / f"fold_{f:02d}.json").read_text(encoding="utf-8")) for f in range(FOLDS)]
    total = {"em_all_500": 0.0, "temperature_only": 0.0}
    for fold, fit in enumerate(fits):
        raw = np.concatenate([folds[fold][k] for k in holdout.keys])
        source = np.asarray(fit["source_prior"], dtype=np.float64)
        q = apply_temperature(raw, fit["temperature"])
        prior = estimate_target_prior(q, source).target_prior
        for name, shift in (("em_all_500", np.log(prior) - np.log(source)), ("temperature_only", 0.0)):
            score = np.log(q) + shift
            total[name] = total[name] + np.exp(score - logsumexp(score, axis=1, keepdims=True))
    ends = np.cumsum([len(holdout.y[k]) for k in holdout.keys])[:-1]
    matrices = {}
    for name, p in total.items():
        parts = np.split(p.argmax(1), ends)
        matrices[name] = np.stack([confusion_matrix_5(holdout.y[k][holdout.y[k] >= 0], part[holdout.y[k] >= 0])
                                   for k, part in zip(holdout.keys, parts, strict=True)])
    em = ahc.Analysis(holdout.subjects, matrices, 10000, 2043)
    contrast = em.contrast("em_all_500", "temperature_only", with_test=False)
    for stat in ("n3_recall", "w_f1", "n1_f1", "n2_f1", "n3_f1", "rem_f1"):
        contrast[stat] = em.pooled_difference("em_all_500", "temperature_only", stat)
    write_json("intervals.json", {
        "schema_version": 1, "role": "post-hoc descriptive", "subjects": len(holdout.keys),
        "e2_seed_difference": {"bootstrap_seed": boot["seed"], "E2_s42 - E2_s123": seed_rows["E2"],
                               "check_E3_s42 - E3_s123": seed_rows["E3"]},
        "em_prior_correction": {"bootstrap_seed": 2043, "arms": {n: em.describe(n) for n in matrices},
                                "em_all_500 - temperature_only": contrast}})
    print("E2 seed", seed_rows["E2"]["subject_mean_macro_f1_difference"], seed_rows["E2"]["ci95"])
    print("E3 check", seed_rows["E3"]["subject_mean_macro_f1_difference"], seed_rows["E3"]["ci95"])
    print("EM", contrast["subject_mean_macro_f1_difference"], contrast["ci95"], contrast["n3_recall"], flush=True)


# --------------------------------------------------------------------------- inference
def run_folds(name: str, paths: list[Path], arms: tuple[str, ...], predictor, metadata: dict) -> None:
    """Sum fold probabilities recording by recording; one file per fold makes the task resumable."""
    work = OUT / "folds" / name
    work.mkdir(parents=True, exist_ok=True)
    if all((OUT / "ensemble" / arm / p.name).exists() for arm in arms for p in paths):
        print(name, "already complete", flush=True)
        return
    hashes = []
    for fold in range(FOLDS):
        target = work / f"fold_{fold:02d}.npz"
        predict, model_hashes = predictor(fold)
        hashes.append(model_hashes)
        if target.exists():
            continue
        started, store = time.time(), {}
        for number, path in enumerate(paths, 1):
            x, _ = load_x(path)
            for arm, p in predict(x).items():
                if p.shape != (len(x), 5) or not np.isfinite(p).all():
                    raise ValueError(f"{name}/{path.stem}: invalid probabilities")
                store[f"{arm}/{path.stem}"] = p.astype(np.float32)
            if number % 50 == 0:
                print(f"{name} fold {fold} {number}/{len(paths)} {time.time() - started:.0f}s", flush=True)
        temporary = target.with_name(target.name + ".tmp.npz")
        np.savez(temporary, **store)
        temporary.replace(target)
    parts = [np.load(work / f"fold_{f:02d}.npz") for f in range(FOLDS)]
    for path in paths:
        _, index = load_x(path)
        digest = input_sha256(path)
        for arm in arms:
            mean = sum(z[f"{arm}/{path.stem}"].astype(np.float64) for z in parts) / FOLDS
            out = OUT / "ensemble" / arm / path.name
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, probabilities=mean.astype(np.float32), prediction=mean.argmax(1).astype(np.int8),
                     original_epoch_index=index, metadata_json=np.array(json.dumps(
                         {**metadata, "arm": arm, "folds": FOLDS, "input_sha256": digest, "models": hashes},
                         sort_keys=True)))
    print(name, "ensembles written", flush=True)


def task_e1(args) -> None:
    import torch

    from final_infer import E1_RESTORE, Model
    from sleeptcn.experiment import build_context

    device, paths = torch.device(args.device), inputs("paper_raw_v1")
    # reproduce the archived telemetry E1 ensemble for one recording first
    key, total = CHECK_KEY, 0.0
    x, _ = load_x(ROOT / f"data/processed/telemetry_a3/paper_raw_v1/{key}.npz")
    contexts = {seed: [build_context(E1_RESTORE.resolve(), "E1", fold, seed, args.device, smoke=False,
                                     allow_test_evaluation=True, num_workers=0, resume=True)
                       for fold in range(FOLDS)] for seed in (42, 123)}
    for context in contexts[42]:
        total = total + Model(context, device, args.batch_size)(x)
    with np.load(ROOT / f"runs/final/e1/telemetry/E1_s42/{key}.npz") as z:
        gap = float(np.abs(total / FOLDS - z["probabilities"]).max())
    print("telemetry E1 reproduction, largest difference", gap, flush=True)
    if gap > 1e-4:
        raise SystemExit("archived telemetry E1 probabilities are not reproduced")
    for seed in (42, 123):
        arm = f"E1_s{seed}"

        def predictor(fold, seed=seed, arm=arm):
            model = Model(contexts[seed][fold], device, args.batch_size)
            return (lambda x: {arm: model(x)}), model.hashes

        run_folds(arm, paths, (arm,), predictor,
                  {"analysis": "post hoc E1 holdout", "checkpoint_commit": "a005df3", "device": args.device})


def task_weighted(args) -> None:
    import torch

    from sleeptcn.models import SleepTCN
    from sleeptcn.revision_campaign import load_restored_pair

    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    @torch.inference_mode()
    def probabilities(encoder, sequences, x):
        features = torch.cat([encoder.extract_features(torch.from_numpy(x[i:i + 64]).unsqueeze(1).to(device))
                              for i in range(0, len(x), 64)]).unsqueeze(0)
        return {arm: torch.softmax(m(features, padding_mask=None), -1).squeeze(0).cpu().numpy()
                for arm, m in sequences.items()}

    frozen, paths = json.loads(FROZEN.read_text(encoding="utf-8")), inputs("filtered_v2")
    # reproduce one archived E3 seed-123 fold prediction with the restored encoder first
    encoder, sequence, _ = load_restored_pair(RESTORED, "E3", 0, 123)
    p = probabilities(encoder.to(device), {"E3": sequence.to(device)}, load_x(paths[0])[0])["E3"]
    with np.load(ENSEMBLE.parent / "fold_predictions/E3_s123/fold_00" / paths[0].name) as z:
        gap = float(np.abs(p - z["probabilities"]).max())
    print("holdout E3_s123 reproduction, largest difference", gap, flush=True)
    if gap > 1e-4:
        raise SystemExit("archived E3_s123 probabilities are not reproduced")
    arms = ("weighted", "unweighted")

    def predictor(fold):
        record = frozen["records"][fold]
        encoder, _, hashes = load_restored_pair(RESTORED, "E3", fold, 123)
        if record["fold"] != fold or hashes[0] != record["encoder_sha256"]:
            raise ValueError("frozen encoder differs")
        models, used = {}, {"encoder_sha256": hashes[0]}
        for arm in arms:
            entry = record["arms"][arm]
            path = frozen_path(entry["checkpoint_path"])
            if sha256_file(path) != entry["checkpoint_sha256"]:
                raise ValueError("frozen sequence checkpoint differs")
            model = SleepTCN(input_dim=128).eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state"], strict=True)
            models[arm], used[arm] = model.to(device), entry["checkpoint_sha256"]

        encoder.to(device)
        return (lambda x: probabilities(encoder, models, x)), used

    run_folds("class_weighting", paths, arms, predictor,
              {"analysis": "post hoc class weighting on the holdout", "experiment": "E3", "seed": 123, "device": args.device})


# --------------------------------------------------------------------------- analysis
def task_analyze(args) -> None:
    import a3_analyze as a3

    a3.SEED = REVISION_SEED
    records = a3.load_cohort(HOLDOUT / "bandpass_v2", lambda k: k)
    folders = {**{f"{a}_s{s}": ENSEMBLE / f"{a}_s{s}" for a in ("E0", "E2", "E3", "E4") for s in (42, 123)},
               **{a: OUT / "ensemble" / a for a in ("E1_s42", "E1_s123", "weighted", "unweighted")}}
    matrices = {}
    for arm, folder in folders.items():
        predictions = {k: p.argmax(1) for k, p in a3.load_probabilities(folder, records).items()}
        _, matrices[arm] = a3.subject_confusions(records, predictions)
    weights = a3.bootstrap_weights(len(records))
    pairs = [("weighted", "unweighted"), ("E1_s42", "E1_s123")]
    pairs += [(f"{a}_s{s}", f"{b}_s{s}") for s in (42, 123) for a, b in (("E1", "E0"), ("E2", "E1"), ("E4", "E1"))]
    write_json("analysis.json", {
        "schema_version": 1, "role": "post-hoc descriptive; no hypothesis tests", "subjects": len(records),
        "bootstrap": {"type": "paired subject-cluster percentile", "resamples": a3.RESAMPLES, "seed": REVISION_SEED},
        "arms": {arm: {**a3.summary(m, weights), "pooled_confusion": m.sum(0).tolist()} for arm, m in matrices.items()},
        "contrasts": {f"{a} - {b}": a3.difference(matrices[a], matrices[b], weights) for a, b in pairs}})
    for a, b in pairs:
        delta = a3.difference(matrices[a], matrices[b], weights)
        print(a, "-", b, {k: delta[k] for k in ("subject_mean_macro_f1", "recall_N3", "f1_REM")}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["psd", "intervals", "weighted", "e1", "analyze", "pack"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--part", choices=["core", "paper_raw_v1", "filtered_v2"], default="core")
    parser.add_argument("--output", default=None, help="tar path for pack, outside the repository")
    args = parser.parse_args()
    if args.task == "pack" and not args.output:
        parser.error("pack needs --output")
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    if args.task in ("weighted", "e1"):
        import torch  # full float32, as in the archived CUDA runs (TF32 is on by default from Ampere)

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    {"psd": task_psd, "intervals": task_intervals, "weighted": task_weighted, "e1": task_e1,
     "analyze": task_analyze, "pack": task_pack}[args.task](args)


if __name__ == "__main__":
    main()
