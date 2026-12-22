"""Read-only views of real signals and activations for the demo.

Nothing here changes preprocessing or models. The spectrum is measured on the recorded
signal, and activations are captured with forward hooks while the unchanged models run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import welch

from .demo import DemoModels, DemoRecord
from .features import MANIPULATIONS, extract_15cnn_features, shift_within_record
from .models import BiLSTMSleepNet, EEGResNet1D, SleepTCN


SPECTRUM_LOW_HZ = 0.5
SPECTRUM_HIGH_HZ = 30.0
SPECTRUM_BINS = 72


def night_spectrum(signal_uv: np.ndarray, sampling_rate_hz: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Welch power of every 30 s epoch, in dB re 1 µV²/Hz, on a square-root frequency grid.

    Values between Welch bins (0.25 Hz apart) are interpolated linearly in dB.
    """

    if signal_uv.ndim != 2 or len(signal_uv) == 0:
        raise ValueError("signal_uv must have shape (epochs, samples)")
    segment = int(round(4 * sampling_rate_hz))
    source, power = welch(
        signal_uv.astype(np.float64), fs=sampling_rate_hz, nperseg=segment, noverlap=segment // 2, axis=1
    )
    decibel = 10.0 * np.log10(np.maximum(power, 1e-6))
    target = np.linspace(SPECTRUM_LOW_HZ**0.5, SPECTRUM_HIGH_HZ**0.5, SPECTRUM_BINS) ** 2
    target[[0, -1]] = SPECTRUM_LOW_HZ, SPECTRUM_HIGH_HZ
    right = np.clip(np.searchsorted(source, target), 1, len(source) - 1)
    weight = (target - source[right - 1]) / (source[right] - source[right - 1])
    values = decibel[:, right - 1] * (1.0 - weight) + decibel[:, right] * weight
    return target.astype(np.float32), values.astype(np.float32)


@dataclass(frozen=True)
class NightTrace:
    """Sequence-model activations for a whole night, one row per epoch."""

    experiment_id: str
    features: np.ndarray  # (epochs, 128) ResNet embedding or (epochs, 75) CNN probabilities
    layers: tuple[np.ndarray, ...]  # TCN blocks (epochs, 128) or BiLSTM directions (epochs, 128)
    probabilities: np.ndarray
    reach: int | None  # epochs seen on each side; None means the whole recording


@torch.inference_mode()
def trace_night(record: DemoRecord, models: DemoModels, *, batch_size: int = 128) -> NightTrace:
    """Run the unchanged models once and keep what the sequence model computed."""

    captured: list[torch.Tensor] = []
    if models.extractor_kind == "cnn15":
        features = extract_15cnn_features(
            record.x, models.extractor, device=models.device, batch_size=batch_size
        )
    else:
        assert isinstance(models.extractor, EEGResNet1D)
        parts = [
            models.extractor.extract_features(
                torch.from_numpy(record.x[start : start + batch_size]).unsqueeze(1).to(models.device)
            ).cpu()
            for start in range(0, len(record.x), batch_size)
        ]
        features = torch.cat(parts).numpy()
    batch = torch.from_numpy(features).unsqueeze(0).to(models.device)
    if models.sequence_kind == "bilstm":
        assert isinstance(models.sequence, BiLSTMSleepNet)
        handle = models.sequence.classifier.register_forward_pre_hook(
            lambda _module, inputs: captured.append(inputs[0].detach().cpu())
        )
        try:
            logits = models.sequence(batch, torch.tensor([len(record.x)], dtype=torch.long))
        finally:
            handle.remove()
        hidden = captured[0][0].numpy()
        half = hidden.shape[1] // 2
        layers = (hidden[:, :half], hidden[:, half:])
        reach = None
    else:
        assert isinstance(models.sequence, SleepTCN)
        handles = [
            block.register_forward_hook(
                lambda _module, _inputs, output: captured.append(output.detach().cpu())
            )
            for block in models.sequence.blocks
        ]
        try:
            logits = models.sequence(batch, padding_mask=None)
        finally:
            for handle in handles:
                handle.remove()
        layers = tuple(value[0].T.numpy() for value in captured)
        reach = (models.sequence.receptive_field - 1) // 2
    return NightTrace(
        experiment_id=models.experiment_id,
        features=features,
        layers=layers,
        probabilities=torch.softmax(logits[0], dim=-1).cpu().numpy().astype(np.float32),
        reach=reach,
    )


@torch.inference_mode()
def trace_encoder(record: DemoRecord, models: DemoModels, position: int) -> list[np.ndarray]:
    """Encoder activations of one epoch.

    ResNet-1D: the outputs of the stem and the three residual stages, each (channels, time).
    15CNN: the three input epochs (previous, current, next) stacked as (3, 3000).
    """

    if not 0 <= position < len(record.x):
        raise ValueError("position is outside the recording")
    if models.extractor_kind == "cnn15":
        order = ("previous", "current", "next")
        assert set(order) == set(MANIPULATIONS)
        return [np.stack([shift_within_record(record.x, name)[position] for name in order])]
    assert isinstance(models.extractor, EEGResNet1D)
    captured: list[np.ndarray] = []
    stages = (models.extractor.stem, models.extractor.layer1, models.extractor.layer2, models.extractor.layer3)
    handles = [
        stage.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output[0].detach().cpu().numpy().copy())
        )
        for stage in stages
    ]
    try:
        models.extractor.extract_features(
            torch.from_numpy(record.x[position : position + 1]).unsqueeze(1).to(models.device)
        )
    finally:
        for handle in handles:
            handle.remove()
    return captured
