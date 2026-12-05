"""Synthetic checks of the Amendment A6 roundtrip inputs, config gate and extra rates (no study data)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from sleeptcn import amendment_a6 as a6
from sleeptcn.amendment_a4_data import _sos, filter_window
from sleeptcn.io.serialization import atomic_savez

ROOT = Path(__file__).resolve().parents[1]
FS = 100.0


def tone(frequency: float, epochs: int = 20) -> np.ndarray:
    t = np.arange(epochs * 3000) / FS
    return np.sin(2 * np.pi * frequency * t).reshape(epochs, 3000)


def interior_gain_db(x: np.ndarray, y: np.ndarray) -> float:
    core = slice(3000, -3000)
    return float(20 * np.log10(np.sqrt(np.mean(y.ravel()[core] ** 2) / np.mean(x.ravel()[core] ** 2))))


def test_roundtrip_keeps_shape_and_low_band():
    for frequency in (0.5, 2.0, 10.0, 30.0, 40.0):
        x = tone(frequency)
        y = a6.roundtrip(x)
        assert y.shape == x.shape and y.dtype == np.float64
        assert abs(interior_gain_db(x, y)) < 0.05


def test_roundtrip_attenuates_like_twice_the_shhs_filter():
    gains = {f: interior_gain_db(tone(f), a6.roundtrip(tone(f))) for f in (46.0, 48.0)}
    assert -2.6 < gains[46.0] < -1.8
    assert -5.2 < gains[48.0] < -4.0


def test_variants_match_their_original_filters_on_low_frequency_content():
    rng = np.random.default_rng(0)
    raw = (np.cumsum(rng.normal(size=12 * 3000)) * 0.1 + 20 * np.sin(2 * np.pi * 1.5 * np.arange(12 * 3000) / FS))
    raw = raw.reshape(12, 3000).astype(np.float32)
    for variant, (original, spec) in a6.VARIANTS.items():
        built = a6.build_variant(raw, variant)
        assert built.dtype == np.float32 and built.shape == raw.shape
        reference = raw if spec is None else filter_window(raw, _sos(*spec))
        assert a6._relative(built, reference, interior=True) < 2e-2, variant


def test_config_matches_module_and_gate_is_enforced(tmp_path):
    config = json.loads((ROOT / a6.A6_CONFIG).read_text(encoding="utf-8"))
    assert set(config["inputs"]["variants"]) == set(a6.VARIANTS)
    assert set(config["inference"]["roundtrip_task"]["arms"].values()) == set(a6.ROUNDTRIP_OF)
    (tmp_path / "configs").mkdir()
    draft = dict(config, status="draft_not_locked")
    (tmp_path / a6.A6_CONFIG).write_text(json.dumps(draft), encoding="utf-8")
    with pytest.raises(ValueError, match="Lock Amendment A6"):
        a6.load_a6_config(tmp_path)
    assert a6.load_a6_config(tmp_path, require_locked=False)[0]["status"] == "draft_not_locked"
    (tmp_path / a6.A6_CONFIG).write_text(json.dumps(dict(config, status=a6.LOCKED_STATUS)), encoding="utf-8")
    assert a6.load_a6_config(tmp_path)[0]["status"] == a6.LOCKED_STATUS


def _stored(x: np.ndarray, version: str) -> dict:
    n = len(x)
    return {"x": x.astype(np.float32), "y": np.arange(n, dtype=np.int8) % 5, "valid_mask": np.ones(n, dtype=bool),
            "original_epoch_index": np.arange(10, 10 + n, dtype=np.int64), "preprocess_version": np.array(version)}


def test_build_record_writes_once_and_keeps_labels(tmp_path):
    rng = np.random.default_rng(1)
    raw = rng.normal(scale=20, size=(8, 3000)).astype(np.float32)
    inputs = tmp_path / "in"
    stored = {"paper_raw_v1": raw, "bandpass_v2": filter_window(raw, _sos("bandpass", (0.5, 30.0))),
              "lowpass_v4": filter_window(raw, _sos("lowpass", 30.0))}
    for version, x in stored.items():
        (inputs / version).mkdir(parents=True)
        atomic_savez(inputs / version / "SC4001E0.npz", _stored(x, version))
    row = a6.build_record(inputs / "paper_raw_v1" / "SC4001E0.npz", inputs, tmp_path / "out")
    assert set(row["outputs"]) == set(a6.VARIANTS)
    assert row["lowpass_v4_reproduction_relative"] < a6.LOWPASS_CHECK_TOLERANCE
    assert 0 < row["rms_fraction_removed"] < 1
    for variant in a6.VARIANTS:
        with np.load(tmp_path / "out" / variant / "SC4001E0.npz", allow_pickle=False) as z:
            assert str(z["preprocess_version"]) == variant
            assert np.array_equal(z["y"], _stored(raw, "")["y"])
            assert np.array_equal(z["original_epoch_index"], np.arange(10, 18))
    with pytest.raises(FileExistsError):
        a6.build_record(inputs / "paper_raw_v1" / "SC4001E0.npz", inputs, tmp_path / "out")
    shutil.rmtree(tmp_path / "out")
    atomic_savez(inputs / "lowpass_v4" / "SC4001E0.npz", _stored(raw, "lowpass_v4"))
    with pytest.raises(ValueError, match="lowpass_v4"):
        a6.build_record(inputs / "paper_raw_v1" / "SC4001E0.npz", inputs, tmp_path / "out")


def test_extra_rates_and_paired_difference():
    spec = importlib.util.spec_from_file_location("a6_analyze", ROOT / "scripts/a6_analyze.py")
    analyze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyze)
    analyze.a3.RESAMPLES = 200
    rng = np.random.default_rng(2)
    matrices = rng.integers(0, 40, size=(9, 5, 5))
    pooled = matrices.sum(axis=0)
    point = analyze.values(matrices)
    assert np.isclose(point["rem_to_n2_rate"], pooled[4, 2] / pooled[4].sum())
    assert np.isclose(point["n1_to_n2_rate"], pooled[1, 2] / pooled[1].sum())
    weights = analyze.a3.bootstrap_weights(len(matrices))
    resampled = analyze.values(matrices, weights)
    explicit = (weights[5] @ matrices.reshape(9, 25)).reshape(5, 5)
    assert np.isclose(resampled["rem_to_n2_rate"][5], explicit[4, 2] / explicit[4].sum())
    same = analyze.difference(matrices, matrices, weights)
    assert all(v["value"] == 0 and v["ci95"] == [0.0, 0.0] for v in same.values())
