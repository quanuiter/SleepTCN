"""Amendment A6: inference with existing checkpoints on CPU or CUDA (no training, labels never read).

Tasks
  roundtrip  Sleep-EDF out-of-fold for E2, E4 (archived) and E4LP (A4) at seeds 42 and 123: every fold
             model scores the records of its own locked test fold on the original input and on the
             SHHS1-resampling roundtrip input of the same variant (built by sleeptcn.amendment_a6)
  e1         E1 ten-fold ensemble on telemetry and, with --holdout, on the SHHS1 holdout

Outputs are written per record as in scripts/final_infer.py; finished records are skipped, so a task can
be restarted. See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sleeptcn.amendment_a6 import INPUT_ROOT, OUTPUT_ROOT, ROUNDTRIP_OF, load_a6_config  # noqa: E402
from sleeptcn.io.hashing import sha256_file  # noqa: E402

spec = importlib.util.spec_from_file_location("final_infer", ROOT / "scripts/final_infer.py")
final_infer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final_infer)

SPLIT = ROOT / "data/splits/sleepedf_sc_10fold_seed42_v2.json"
OUT = ROOT / "runs/a6"
FOLDS = 10
E1_COHORTS = {"telemetry": (ROOT / "data/processed/telemetry_a3/paper_raw_v1", 44),
              "shhs1_holdout": (ROOT / "data/processed/shhs_holdout_v1/paper_raw_v1", 500)}


def context_for(arm: str, seed: int, fold: int, device: str):
    if arm == "E4LP":
        from sleeptcn.amendment_a4 import A4Target, build_a4_context, load_a4_config, training_state

        config, _ = load_a4_config(ROOT)
        target = A4Target(arm, seed, fold)
        if training_state(ROOT, target) != "tested":
            raise SystemExit(f"{target.key}: A4 run is not trained and tested on this machine")
        return build_a4_context(ROOT, config, target, device, num_workers=0, allow_test_evaluation=True,
                                resume=True)
    return final_infer.archived_context(arm, seed, fold, device)


def task_roundtrip(args, device, config, config_sha) -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    task = config["inference"]["roundtrip_task"]
    for arm, original in task["arms"].items():
        if args.arms and arm not in args.arms:
            print(f"roundtrip {arm}: skipped (--arms); report this as a deviation", flush=True)
            continue
        for seed in task["seeds"]:
            name = f"{arm}_s{seed}"
            folders = {"original": ROOT / INPUT_ROOT / original,
                       "roundtrip": ROOT / OUTPUT_ROOT / ROUNDTRIP_OF[original]}
            outs = {kind: OUT / "sleep_edf_oof" / kind / name for kind in folders}
            started = time.time()
            for fold in range(FOLDS):
                keys = split["folds"][fold]["record_keys"]
                if all((outs[k] / f"{key}.npz").exists() for k in folders for key in keys):
                    continue
                model = final_infer.Model(context_for(arm, seed, fold, args.device), device, args.batch_size)
                if model.data_variant != original:
                    raise SystemExit(f"{name} fold {fold}: model input is {model.data_variant}, expected {original}")
                for kind, folder in folders.items():
                    for key in keys:
                        out = outs[kind] / f"{key}.npz"
                        if out.exists():
                            continue
                        path = folder / f"{key}.npz"
                        x, index = final_infer.load_x(path)
                        final_infer.save(out, model(x), index,
                                         {"amendment": "A6", "task": "roundtrip", "arm": name, "input": kind,
                                          "variant": folder.name, "test_fold": fold, "device": args.device,
                                          "a6_config_sha256": config_sha, "input_sha256": sha256_file(path),
                                          "model": model.hashes})
                del model
                print(f"roundtrip {name} fold {fold} done", flush=True)
            print(f"roundtrip {name}: {time.time() - started:.0f} s", flush=True)


def task_e1(args, device, config, config_sha) -> None:
    cohorts = ["telemetry"] + (["shhs1_holdout"] if args.holdout else [])
    for cohort in cohorts:
        folder, expected = E1_COHORTS[cohort]
        for seed in config["inference"]["e1_task"]["seeds"]:
            contexts = [final_infer.archived_context("E1", seed, fold, args.device) for fold in range(FOLDS)]

            def paths_for_variant(variant, folder=folder, expected=expected):
                if variant != folder.name:
                    raise SystemExit(f"E1 input is {variant}, expected {folder.name}")
                paths = sorted(folder.glob("*.npz"))
                if len(paths) != expected:
                    raise SystemExit(f"{folder}: expected {expected} inputs, found {len(paths)}")
                return paths

            started = time.time()
            count = final_infer.ensemble(contexts, paths_for_variant, OUT / cohort / "ensemble" / f"E1_s{seed}",
                                         {"amendment": "A6", "task": "e1", "arm": f"E1_s{seed}", "cohort": cohort,
                                          "a6_config_sha256": config_sha, "device": args.device},
                                         device, args.batch_size)
            print(f"e1 {cohort} E1_s{seed}: {count} new files in {time.time() - started:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["roundtrip", "e1"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--holdout", action="store_true", help="e1 task: also score the SHHS1 holdout")
    parser.add_argument("--arms", nargs="+", choices=["E2", "E4", "E4LP"], default=None,
                        help="roundtrip task: run only these arms (default: all locked arms)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config, config_sha = load_a6_config(ROOT)
    device = torch.device(args.device)
    {"roundtrip": task_roundtrip, "e1": task_e1}[args.task](args, device, config, config_sha)
    print("DONE", args.task)


if __name__ == "__main__":
    main()
