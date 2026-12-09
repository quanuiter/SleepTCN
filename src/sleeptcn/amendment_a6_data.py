"""Amendment A6: Sleep-EDF inputs passed through the SHHS1 resampling filter (``resample_chain_v6``).

SHHS1 EEG is recorded at 125 Hz and reaches the models through ``resample_poly(up=4, down=5,
window=("kaiser", 5.0), padtype="constant")`` (src/sleeptcn/shhs_preprocessing.py), whose anti-aliasing
filter is flat within 0.1 dB up to 43 Hz and attenuates by 3.0 dB at 48 Hz and 6.0 dB at 50 Hz. Sleep-EDF is recorded at 100 Hz and is never resampled. The A6
variant takes the stored contiguous unfiltered evaluation window of every Sleep-EDF record
(``paper_raw_v1``), treats it as one signal, upsamples it to 125 Hz with
``resample_poly(up=5, down=4)`` (same window and padding) and returns it to 100 Hz with the exact SHHS1
call. Nothing else changes: no band-pass, clipping or rescaling. The net magnitude response of the chain is
measured with an impulse and recorded in the manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from .io.hashing import sha256_file
from .io.serialization import atomic_savez

FS = 100.0
VARIANT = "resample_chain_v6"
SOURCE_VARIANT = "paper_raw_v1"
WINDOW = ("kaiser", 5.0)
PADTYPE = "constant"
UP_TO_125 = (5, 4)
SHHS_DOWN = (4, 5)
SLEEP_EDF = Path("data/processed")
MANIFEST = Path("runs/a6/manifests/a6_preprocess_manifest.json")
RESPONSE_FREQUENCIES_HZ = (0.5, 1.0, 2.0, 10.0, 20.0, 30.0, 35.0, 38.0, 40.0, 42.0, 45.0, 48.0, 49.5)


def resample_chain(x: np.ndarray) -> np.ndarray:
    """100 Hz -> 125 Hz -> 100 Hz on one contiguous signal (float64 in, float64 out, same length)."""
    up = resample_poly(x, UP_TO_125[0], UP_TO_125[1], window=WINDOW, padtype=PADTYPE)
    down = resample_poly(up, SHHS_DOWN[0], SHHS_DOWN[1], window=WINDOW, padtype=PADTYPE)
    if down.shape != x.shape:
        raise ValueError(f"resampling chain changed the length: {x.shape} -> {down.shape}")
    return down


def chain_window(x: np.ndarray) -> np.ndarray:
    """Apply the chain to the window (epochs x samples) as one signal and return float32 epochs."""
    return resample_chain(x.astype(np.float64).ravel()).reshape(x.shape).astype(np.float32)


def net_response(n: int = 2 ** 16) -> dict[str, float]:
    """Magnitude response (dB) of the chain at selected frequencies, from a centred impulse."""
    impulse = np.zeros(n)
    impulse[n // 2] = 1.0
    h = resample_chain(impulse)
    spectrum = np.abs(np.fft.rfft(h))
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    return {f"{f:g}": float(20 * np.log10(max(np.interp(f, freqs, spectrum), 1e-12)))
            for f in RESPONSE_FREQUENCIES_HZ}


def shhs_response(seconds: int = 600) -> dict[str, float]:
    """Gain (dB) of the SHHS1 125 -> 100 Hz call alone, for comparison with the chain.

    Measured on sinusoids sampled at 125 Hz: the amplitude of the output tone is fitted by least squares
    away from the padded ends. An earlier version decimated the 125 Hz impulse response to 100 Hz; that
    aliases near 50 Hz and roughly doubled the attenuation in dB (-6.0 instead of -3.0 dB at 48 Hz).
    The values agree with ``firwin(101, 1/5, window=("kaiser", 5.0))`` evaluated at 500 Hz.
    """
    source_rate = FS * SHHS_DOWN[1] / SHHS_DOWN[0]
    t_in = np.arange(int(seconds * source_rate)) / source_rate
    result = {}
    for f in RESPONSE_FREQUENCIES_HZ:
        y = resample_poly(np.sin(2 * np.pi * f * t_in), SHHS_DOWN[0], SHHS_DOWN[1], window=WINDOW, padtype=PADTYPE)
        t_out = np.arange(y.size) / FS
        core = slice(int(10 * FS), y.size - int(10 * FS))
        basis = np.stack([np.sin(2 * np.pi * f * t_out[core]), np.cos(2 * np.pi * f * t_out[core])], axis=1)
        coefficients, *_ = np.linalg.lstsq(basis, y[core], rcond=None)
        result[f"{f:g}"] = float(20 * np.log10(max(np.hypot(*coefficients), 1e-12)))
    return result


def build_record(raw_path: Path, output_root: Path) -> dict[str, Any]:
    with np.load(raw_path, allow_pickle=False) as npz:
        raw = {name: npz[name].copy() for name in npz.files}
    if str(raw["preprocess_version"].item()) != SOURCE_VARIANT:
        raise ValueError(f"{raw_path}: not a {SOURCE_VARIANT} record")
    if float(raw["sampling_rate_hz"]) != FS:
        raise ValueError(f"{raw_path}: sampling rate is not {FS} Hz")
    if not np.all(np.diff(raw["original_epoch_index"]) == 1):
        raise ValueError(f"{raw_path}: evaluation window is not contiguous")
    record = dict(raw)
    record["x"] = chain_window(raw["x"])
    record["preprocess_version"] = np.array(VARIANT)
    record["filter"] = np.array("resample_poly_100to125_up5down4_then_shhs_125to100_up4down5_kaiser5_constant"
                                "_on_evaluation_window")
    path = output_root / VARIANT / raw_path.name
    if path.exists():
        raise FileExistsError(f"{path} exists; A6 inputs are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(path, record)
    change = np.abs(record["x"].astype(np.float64) - raw["x"]).max(axis=1) / np.maximum(raw["x"].std(axis=1), 1e-6)
    return {"record_key": raw_path.stem, "raw_sha256": sha256_file(raw_path),
            "output": {"path": path.as_posix(), "sha256": sha256_file(path)},
            "median_relative_max_change": float(np.median(change))}


def prepare(workspace: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    rows = [build_record(p, workspace / SLEEP_EDF)
            for p in sorted((workspace / SLEEP_EDF / SOURCE_VARIANT).glob("SC*.npz"))]
    if len(rows) != 153:
        raise ValueError(f"expected 153 Sleep-EDF records, built {len(rows)}")
    manifest = {"schema_version": 1, "amendment": "A6", "variant": VARIANT, "source_variant": SOURCE_VARIANT,
                "chain": {"up_to_125": UP_TO_125, "shhs_down": SHHS_DOWN, "window": list(WINDOW),
                          "padtype": PADTYPE},
                "net_magnitude_response_db": net_response(),
                "shhs1_resampling_response_db": shhs_response(),
                "route": "stored contiguous paper_raw_v1 evaluation window resampled as one signal",
                "records": len(rows), "rows": rows}
    path = workspace / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"sleep_edf: {len(rows)} records written to {VARIANT}", flush=True)
    return manifest
