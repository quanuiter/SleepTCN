"""Amendment A6: read-only check that this machine has everything A6 needs. Changes nothing.

Prints one line per requirement (OK / MISSING / OPTIONAL-MISSING) and writes nothing. Exit code 0 when every
required item is present, 1 otherwise. See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESTORE = ROOT / "runs/holdout_ckpt_restore_20261010/runs/v2/full"
SEEDS = (42, 123)


def count(folder: Path, pattern: str = "*.npz") -> int:
    return len(list(folder.glob(pattern))) if folder.is_dir() else 0


def checkpoints(experiment: str, seed: int, stage_glob: str) -> int:
    return sum(len(list((RESTORE / experiment / f"fold_{f:02d}" / f"seed_{seed}" / "checkpoints").glob(stage_glob)))
               for f in range(10))


def a4_tested(arm: str, seed: int) -> int:
    done = 0
    for fold in range(10):
        manifest = ROOT / "runs/a4/full" / arm / f"fold_{fold:02d}" / f"seed_{seed}" / "run_manifest.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            done += data.get("status") == "complete" and "test" in data.get("metrics_roles", [])
    return done


def git_has(revision: str) -> bool:
    result = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{revision}^{{commit}}"],
                            capture_output=True)
    return result.returncode == 0


def main() -> int:
    rows: list[tuple[str, str, bool, str]] = []  # (level, item, ok, detail)

    def need(item: str, ok: bool, detail: str = "", level: str = "required") -> None:
        rows.append((level, item, ok, detail))

    config = json.loads((ROOT / "configs/amendment_a6.json").read_text(encoding="utf-8"))
    need("configs/amendment_a6.json status", True, config["status"], "info")
    for name in ("paper_raw_v1", "bandpass_v2"):
        n = count(ROOT / "data/processed" / name, "SC*.npz")
        need(f"data/processed/{name} (Sleep-EDF, T1)", n == 153, f"{n}/153")
    n = count(ROOT / "data/processed/lowpass_v4", "SC*.npz")
    need("data/processed/lowpass_v4 (Sleep-EDF, T1 arm E4LP)", n == 153, f"{n}/153", "optional")
    for name in ("paper_raw_v1", "bandpass_v2"):
        n = count(ROOT / "data/processed/telemetry_a3" / name)
        need(f"data/processed/telemetry_a3/{name} (T2, T3)", n == 44, f"{n}/44")
    for name in ("paper_raw_v1", "bandpass_v2"):
        n = count(ROOT / "data/processed/shhs_holdout_v1" / name)
        need(f"data/processed/shhs_holdout_v1/{name} (E1 holdout, T4)", n == 500, f"{n}/500", "optional")
    need("split data/splits/sleepedf_sc_10fold_seed42_v2.json",
         (ROOT / "data/splits/sleepedf_sc_10fold_seed42_v2.json").is_file())
    for seed in SEEDS:
        n = checkpoints("E0", seed, "cnn15/*/best.pt")
        need(f"restore workspace E0 cnn15 seed {seed} (15 per fold)", n == 150, f"{n}/150")
        for experiment in ("E0", "E2", "E3", "E4"):
            n = checkpoints(experiment, seed, "sequence/*/best.pt")
            level = "optional" if experiment == "E3" else "required"
            need(f"restore workspace {experiment} sequence seed {seed}", n == 10, f"{n}/10", level)
        n = checkpoints("E1", seed, "sequence/tcn/best.pt")
        need(f"restore workspace E1 seed {seed} (restored by a6_restore_e1.py)", True, f"{n}/10 present", "info")
        n = a4_tested("E4LP", seed)
        need(f"runs/a4/full E4LP seed {seed} tested (T1 arm E4LP)", n == 10, f"{n}/10", "optional")
        for arm in ("E0", "E2", "E4"):
            n = count(ROOT / "runs/a3/telemetry/ensemble" / f"{arm}_s{seed}")
            need(f"runs/a3/telemetry/ensemble/{arm}_s{seed} (T2, T3 reference)", n == 44, f"{n}/44")
        for arm in ("E0", "E2"):
            n = count(ROOT / "runs/holdout_inference_v1/ensemble" / f"{arm}_s{seed}")
            need(f"runs/holdout_inference_v1/ensemble/{arm}_s{seed} (T2 holdout reference)", n == 500,
                 f"{n}/500", "optional")
        for arm in ("E4HP", "E4LP"):
            n = count(ROOT / "runs/final/a4/telemetry" / f"{arm}_s{seed}")
            need(f"runs/final/a4/telemetry/{arm}_s{seed} (T3)", n == 44, f"{n}/44", "optional")
        for arm in ("E2", "E4"):
            n = count(ROOT / "runs/a3/sleep_edf_oof" / f"{arm}_s{seed}")
            need(f"runs/a3/sleep_edf_oof/{arm}_s{seed} (T1 reproduction check)", n == 153, f"{n}/153", "optional")
    for revision in ("a005df3", "8af1d12"):
        need(f"git commit {revision} (E1 checkpoints)", git_has(revision))
    for tool in ("pdflatex", "bibtex", "xelatex"):
        need(f"TeX tool {tool}", shutil.which(tool) is not None, shutil.which(tool) or "", "optional")
    try:
        import torch  # noqa: F401

        need("python package torch", True, torch.__version__)
    except ImportError:
        need("python package torch", False)
    missing_required = 0
    for level, item, ok, detail in rows:
        tag = "INFO" if level == "info" else ("OK" if ok else ("MISSING" if level == "required" else "OPTIONAL-MISSING"))
        missing_required += level == "required" and not ok
        print(f"{tag:17} {item}  {detail}")
    print("RESULT:", "READY" if not missing_required else f"{missing_required} REQUIRED ITEM(S) MISSING")
    return 0 if not missing_required else 1


if __name__ == "__main__":
    sys.exit(main())
