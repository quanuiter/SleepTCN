"""Amendment A6: restore the archived E1 sequence checkpoints from Git history.

E1 keeps the 15-CNN encoder of E0 and trains only a TCN on its features, so an E1 fold model needs the
E1 ``sequence/tcn`` checkpoint and the E0 ``cnn15`` checkpoints of the same fold and seed. The E0
checkpoints are already in the restore workspace (scripts/restore_holdout_checkpoints.py); this script
adds the E1 ones from the commits that archived them, seed 42 at a005df3 and seed 123 at 8af1d12.

Blobs are read with ``git cat-file`` (no checkout, the working tree is not touched). Files that exist are
re-hashed and never overwritten. Every ``best.pt`` must match the ``best_checkpoint_sha256`` of its
``complete.json``, and the marker must carry the config and split hashes of the E0 cnn15 markers of the
same fold and seed. With ``--audit`` the checkpoint hashes are also checked against that audit file.
See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from restore_holdout_checkpoints import BlobReader  # noqa: E402
from sleeptcn.amendment_a6 import load_a6_config  # noqa: E402

FOLDS = 10
STAGE = "checkpoints/sequence/tcn"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_path(seed: int, fold: int, experiment: str = "E1") -> str:
    return f"runs/v2/full/{experiment}/fold_{fold:02d}/seed_{seed}"


def e0_marker_hashes(workspace: Path, seed: int, fold: int) -> set[tuple[str, str]]:
    markers = sorted((workspace / run_path(seed, fold, "E0") / "checkpoints/cnn15").glob("*/complete.json"))
    if not markers:
        raise FileNotFoundError(f"E0 cnn15 markers of fold {fold} seed {seed} are missing in {workspace}; "
                                "run scripts/restore_holdout_checkpoints.py first")
    pairs = set()
    for path in markers:
        marker = json.loads(path.read_text(encoding="utf-8"))
        pairs.add((marker["config_sha256"], marker["split_sha256"]))
    return pairs


def restore_file(reader: BlobReader, workspace: Path, git_path: str) -> tuple[bytes, bool]:
    dest = (workspace / git_path).resolve()
    if not dest.is_relative_to(workspace):
        raise ValueError("path escaped the restore workspace")
    if dest.exists():
        return dest.read_bytes(), False
    data = reader.read(git_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(dest)
    return data, True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--audit", type=Path, default=None,
                        help="optional checkpoint audit JSON with entries {git_path, sha256}")
    args = parser.parse_args()
    config, config_sha = load_a6_config(ROOT)
    spec = config["checkpoints"]
    workspace = (args.workspace or ROOT / spec["archived_workspace"]).resolve()
    if not workspace.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("the restore workspace must be under the git-ignored runs/ folder")
    audited = {}
    if args.audit:
        audited = {e["git_path"]: e["sha256"] for e in json.loads(args.audit.read_text(encoding="utf-8"))["checkpoints"]}
    rows = []
    for seed_text, revision in spec["e1_restore"]["sources"].items():
        seed = int(seed_text)
        reader = BlobReader(revision)
        try:
            for fold in range(FOLDS):
                base = f"{run_path(seed, fold)}/{STAGE}"
                best, new_best = restore_file(reader, workspace, f"{base}/best.pt")
                marker_raw, new_marker = restore_file(reader, workspace, f"{base}/complete.json")
                marker = json.loads(marker_raw)
                digest = sha256_bytes(best)
                if marker.get("best_checkpoint_sha256") != digest:
                    raise ValueError(f"{base}: best.pt does not match its complete.json")
                if marker.get("stage") != "sequence/tcn" or int(marker.get("outer_fold", -1)) != fold:
                    raise ValueError(f"{base}: marker names another stage or fold")
                if (marker["config_sha256"], marker["split_sha256"]) not in e0_marker_hashes(workspace, seed, fold):
                    raise ValueError(f"{base}: config or split hash differs from the E0 cnn15 markers")
                if audited and audited.get(f"{base}/best.pt") != digest:
                    raise ValueError(f"{base}: SHA-256 differs from the audit")
                rows.append({"git_path": f"{base}/best.pt", "revision": revision, "sha256": digest,
                             "bytes": len(best), "restored_now": new_best or new_marker,
                             "audited": bool(audited)})
                print(f"E1 seed {seed} fold {fold}: {'restored' if new_best else 'verified'}", flush=True)
        finally:
            reader.close()
    manifest = {"schema_version": 1, "amendment": "A6", "a6_config_sha256": config_sha,
                "workspace": str(workspace), "checkpoints": len(rows),
                "combined_sha256": sha256_bytes("".join(r["sha256"] for r in rows).encode()), "rows": rows}
    out = ROOT / "runs/a6/manifests/e1_restore_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("STATUS: COMPLETE", len(rows), "E1 checkpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
