"""Amendment A6: SHHS1 resampling-filter roundtrip inputs for Sleep-EDF and the A6 config gate.

The SHHS1 EEG was resampled from 125 to 100 Hz with ``scipy.signal.resample_poly`` (up 4, down 5,
Kaiser window beta 5, constant padding), whose anti-aliasing filter attenuates the band above about
43 Hz. Sleep-EDF never passed through that filter. A6 applies it to the stored Sleep-EDF evaluation
windows through a 100 -> 125 -> 100 Hz roundtrip. Both steps use the same filter, so the roundtrip
applies it twice and bounds its effect from above.

Variants, each built from the stored contiguous ``paper_raw_v1`` window filtered as one signal:

* ``raw_roundtrip_v6``: roundtrip only (input of E2);
* ``bandpass_roundtrip_v6``: roundtrip, then the locked 0.5-30 Hz band-pass (input of E4);
* ``lowpass_roundtrip_v6``: roundtrip, then the A4 30 Hz low-pass (input of E4LP).

See docs/AMENDMENT_A6.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from .amendment_a4_data import _sos, filter_window
from .io.hashing import sha256_file
from .io.serialization import atomic_savez, read_json

A6_CONFIG = Path("configs/amendment_a6.json")
LOCKED_STATUS = "locked_before_a6_inference"
RESAMPLE_KW = {"window": ("kaiser", 5.0), "padtype": "constant"}
SOURCE_UP, SOURCE_DOWN = 5, 4  # 100 Hz -> 125 Hz, the SHHS1 source rate
VARIANTS = {
    "raw_roundtrip_v6": ("paper_raw_v1", None),
    "bandpass_roundtrip_v6": ("bandpass_v2", ("bandpass", (0.5, 30.0))),
    "lowpass_roundtrip_v6": ("lowpass_v4", ("lowpass", 30.0)),
}
ROUNDTRIP_OF = {original: variant for variant, (original, _) in VARIANTS.items()}
INPUT_ROOT = Path("data/processed")
OUTPUT_ROOT = Path("data/processed/a6")
PATTERN = "SC*.npz"
EXPECTED_RECORDS = 153
LOWPASS_CHECK_TOLERANCE = 1e-4
MANIFEST = Path("runs/a6/manifests/a6_preprocess_manifest.json")


def load_a6_config(workspace: Path, *, require_locked: bool = True) -> tuple[dict[str, Any], str]:
    path = workspace / A6_CONFIG
    config = read_json(path)
    if config.get("amendment") != "A6":
        raise ValueError("not the A6 amendment config")
    if require_locked and config.get("status") != LOCKED_STATUS:
        raise ValueError(
            f"A6 config status is {config.get('status')!r}; lock it ({LOCKED_STATUS!r}), commit it with the "
            "subject 'Lock Amendment A6' and push before any A6 step"
        )
    return config, sha256_file(path)


def roundtrip(x: np.ndarray) -> np.ndarray:
    """100 -> 125 -> 100 Hz through the SHHS1 resampling filter; epochs x samples in, float64 out."""
    signal = np.asarray(x, dtype=np.float64).ravel()
    up = resample_poly(signal, SOURCE_UP, SOURCE_DOWN, **RESAMPLE_KW)
    back = resample_poly(up, SOURCE_DOWN, SOURCE_UP, **RESAMPLE_KW)
    if back.size != signal.size:
        raise ValueError(f"roundtrip changed the length from {signal.size} to {back.size}")
    if not np.isfinite(back).all():
        raise ValueError("roundtrip produced NaN or infinity")
    return back.reshape(np.shape(x))


def build_variant(raw_x: np.ndarray, variant: str) -> np.ndarray:
    """One A6 input variant from the unfiltered window, as float32 epochs."""
    trip = roundtrip(raw_x)
    spec = VARIANTS[variant][1]
    if spec is None:
        return trip.astype(np.float32)
    kind, cutoff = spec
    return filter_window(trip, _sos(kind, cutoff))


def _relative(a: np.ndarray, b: np.ndarray, *, interior: bool) -> float:
    """Largest per-epoch max |a-b| / std(b); ``interior`` drops the first and last window epoch."""
    scale = np.maximum(np.asarray(b, dtype=np.float64).std(axis=1), 1e-6)
    relative = np.abs(np.asarray(a, dtype=np.float64) - b).max(axis=1) / scale
    if interior:
        relative = relative[1:-1]
    return float(relative.max()) if relative.size else 0.0


def build_record(raw_path: Path, input_root: Path, output_root: Path) -> dict[str, Any]:
    with np.load(raw_path, allow_pickle=False) as npz:
        raw = {name: npz[name].copy() for name in npz.files}
    if str(raw["preprocess_version"].item()) != "paper_raw_v1":
        raise ValueError(f"{raw_path}: not a paper_raw_v1 record")
    if not np.all(np.diff(raw["original_epoch_index"]) == 1):
        raise ValueError(f"{raw_path}: evaluation window is not contiguous")
    raw_x = raw["x"].astype(np.float64)
    trip = roundtrip(raw_x)
    removed = trip - raw_x
    row: dict[str, Any] = {
        "record_key": raw_path.stem, "raw_sha256": sha256_file(raw_path), "epochs": int(len(raw_x)),
        "rms_fraction_removed": float(np.sqrt(np.mean(removed ** 2)) / max(np.sqrt(np.mean(raw_x ** 2)), 1e-12)),
        "outputs": {}, "interior_relative_difference_to_original": {}}
    for variant, (original, spec) in VARIANTS.items():
        with np.load(input_root / original / raw_path.name, allow_pickle=False) as npz:
            stored_x = npz["x"].astype(np.float64)
            for field in ("original_epoch_index", "y", "valid_mask"):
                if not np.array_equal(npz[field], raw[field]):
                    raise ValueError(f"{raw_path.name}: {original} differs from paper_raw_v1 in {field}")
        if spec is None:
            x = trip.astype(np.float32)
            label = "resample_poly_5_4_then_4_5_kaiser5_constant_on_evaluation_window"
        else:
            kind, cutoff = spec
            sos = _sos(kind, cutoff)
            x = filter_window(trip, sos)
            label = (f"resample_poly_5_4_then_4_5_kaiser5_constant_then_butterworth_sosfiltfilt_order4_"
                     f"{kind}_{cutoff}Hz_on_evaluation_window")
            if variant == "lowpass_roundtrip_v6":
                reproduced = _relative(filter_window(raw_x, sos), stored_x, interior=False)
                if reproduced > LOWPASS_CHECK_TOLERANCE:
                    raise ValueError(f"{raw_path.name}: window route does not reproduce stored lowpass_v4 "
                                     f"(relative {reproduced})")
                row["lowpass_v4_reproduction_relative"] = reproduced
        row["interior_relative_difference_to_original"][variant] = _relative(x, stored_x, interior=True)
        record = dict(raw)
        record["x"] = x
        record["preprocess_version"] = np.array(variant)
        record["filter"] = np.array(label)
        record["normalization"] = np.array("none")
        record["normalization_scope"] = np.array("none")
        record["normalization_mean"] = np.float64(np.nan)
        record["normalization_std"] = np.float64(np.nan)
        path = output_root / variant / raw_path.name
        if path.exists():
            raise FileExistsError(f"{path} exists; A6 inputs are write-once")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez(path, record)
        row["outputs"][variant] = {"path": path.as_posix(), "sha256": sha256_file(path)}
    return row


def prepare(workspace: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    _, config_sha = load_a6_config(workspace)
    input_root, output_root = workspace / INPUT_ROOT, workspace / OUTPUT_ROOT
    raw_paths = sorted((input_root / "paper_raw_v1").glob(PATTERN))
    if len(raw_paths) != EXPECTED_RECORDS:
        raise ValueError(f"expected {EXPECTED_RECORDS} Sleep-EDF records, found {len(raw_paths)}")
    manifest_path = workspace / MANIFEST
    if manifest_path.exists():
        raise FileExistsError(f"{manifest_path} exists; A6 inputs are write-once")
    rows = []
    for index, raw_path in enumerate(raw_paths, start=1):
        rows.append(build_record(raw_path, input_root, output_root))
        if index % 25 == 0:
            print(f"[{index}/{len(raw_paths)}] built", flush=True)
    removed = np.array([r["rms_fraction_removed"] for r in rows])
    manifest = {
        "schema_version": 1, "amendment": "A6", "a6_config_sha256": config_sha,
        "roundtrip": {"steps": [[SOURCE_UP, SOURCE_DOWN], [SOURCE_DOWN, SOURCE_UP]],
                      "window": list(RESAMPLE_KW["window"]), "padtype": RESAMPLE_KW["padtype"]},
        "variants": {k: {"original": v[0], "filter_after_roundtrip": v[1]} for k, v in VARIANTS.items()},
        "records": len(rows),
        "rms_fraction_removed": {"median": float(np.median(removed)), "max": float(removed.max())},
        "max_interior_relative_difference_to_original": {
            v: max(r["interior_relative_difference_to_original"][v] for r in rows) for v in VARIANTS},
        "rows": rows}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "rows"}, indent=1), flush=True)
    return manifest
