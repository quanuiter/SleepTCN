"""The demo's activation and spectrum views must agree with the real pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sleeptcn.demo import DemoModels, DemoRecord, predict_record
from sleeptcn.demo_trace import night_spectrum, trace_encoder, trace_night
from sleeptcn.features import expected_15cnn_keys
from sleeptcn.models import BiLSTMSleepNet, EEGResNet1D, SleepCNN, SleepTCN


def _record(variant: str, epochs: int = 7) -> DemoRecord:
    signal = np.random.default_rng(3).normal(0, 20, (epochs, 3000)).astype(np.float32)
    return DemoRecord("test", signal, None, np.arange(epochs, dtype=np.int32), "test", "test", variant)


def _models(experiment_id: str) -> DemoModels:
    torch.manual_seed(5)
    if experiment_id == "E0":
        extractor = {key: SleepCNN().eval() for key in expected_15cnn_keys()}
        kinds, sequence = ("cnn15", "bilstm"), BiLSTMSleepNet().eval()
    else:
        extractor, kinds, sequence = EEGResNet1D().eval(), ("resnet1d", "tcn"), SleepTCN(128).eval()
    return DemoModels(experiment_id, kinds[0], extractor, kinds[1], sequence, torch.device("cpu"), 0, 1, "test")


@pytest.mark.parametrize("experiment_id,variant", [("E0", "paper_raw_v1"), ("E3", "filtered_v2")])
def test_trace_matches_ordinary_inference(experiment_id, variant):
    record, models = _record(variant), _models(experiment_id)
    before = predict_record(record, models)
    trace = trace_night(record, models)
    np.testing.assert_array_equal(trace.probabilities, before.probabilities)
    # Hooks are removed again, so later predictions are untouched.
    np.testing.assert_array_equal(predict_record(record, models).probabilities, before.probabilities)
    last = torch.from_numpy(np.concatenate(trace.layers, axis=1) if experiment_id == "E0" else trace.layers[-1])
    with torch.inference_mode():
        rebuilt = torch.softmax(models.sequence.classifier(last), dim=-1).numpy()
    np.testing.assert_allclose(rebuilt, before.probabilities, atol=1e-6)
    assert trace.reach == (None if experiment_id == "E0" else 126)


def test_encoder_trace_is_the_path_to_the_embedding():
    record, models = _record("filtered_v2"), _models("E3")
    layers = trace_encoder(record, models, 4)
    assert [layer.shape for layer in layers] == [(32, 301), (64, 301), (128, 151), (128, 76)]
    np.testing.assert_allclose(layers[-1].mean(axis=1), trace_night(record, models).features[4], atol=1e-5)
    with pytest.raises(ValueError):
        trace_encoder(record, models, 7)


def test_baseline_trace_shows_previous_current_next():
    record = _record("paper_raw_v1")
    around = trace_encoder(record, _models("E0"), 3)[0]
    np.testing.assert_array_equal(around, record.x[2:5])


def test_spectrum_peaks_at_the_true_frequency():
    seconds = np.arange(3000) / 100.0
    frequencies, power = night_spectrum(np.sin(2 * np.pi * 10.0 * seconds)[None] * 30)
    assert frequencies[0] == 0.5 and frequencies[-1] == 30.0
    assert abs(frequencies[power[0].argmax()] - 10.0) < 0.4


def test_packed_signal_is_bit_exact():
    pytest.importorskip("streamlit")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
    from theatre import pack_night

    record = _record("paper_raw_v1")
    meta, data = pack_night(record, None)
    entry = meta["directory"]["signal"]
    unpacked = np.frombuffer(data, "<f4", count=record.x.size, offset=entry["at"]).reshape(entry["shape"])
    np.testing.assert_array_equal(unpacked, record.x)
