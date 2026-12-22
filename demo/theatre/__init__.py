"""The night comparison view: packs real recording data for the browser component."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from sleeptcn.demo import DemoPrediction, DemoRecord
from sleeptcn.demo_trace import NightTrace, night_spectrum


HERE = Path(__file__).resolve().parent
_component = components.declare_component("sleeptcn_night", path=str(HERE / "web"))


def recording_starts(audit_csv: Path) -> dict[str, datetime]:
    """Start times stored in the EDF headers, from the committed metadata audit."""

    if not audit_csv.is_file():
        return {}
    with audit_csv.open(encoding="utf-8-sig", newline="") as handle:
        return {row["record_key"]: datetime.fromisoformat(row["psg_start"]) for row in csv.DictReader(handle)}


class Blob:
    """Little-endian arrays back to back, each aligned to 4 bytes, plus their directory."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.directory: dict[str, dict] = {}
        self.size = 0

    def add(self, name: str, values: np.ndarray, dtype: str) -> None:
        array = np.ascontiguousarray(values, dtype=np.dtype(dtype).newbyteorder("<"))
        data = array.tobytes()
        self.directory[name] = {"at": self.size, "type": dtype, "shape": list(array.shape)}
        data += b"\0" * (-len(data) % 4)
        self.parts.append(data)
        self.size += len(data)

    def bytes(self) -> bytes:
        return b"".join(self.parts)


def pack_night(display: DemoRecord, start: datetime | None) -> tuple[dict, bytes]:
    """The recorded signal in microvolts (exact float32) and its spectrum."""

    frequencies, spectrum = night_spectrum(display.x)
    blob = Blob()
    blob.add("signal", display.x, "float32")
    blob.add("spectrum", spectrum, "float32")
    blob.add("frequencies", frequencies, "float32")
    blob.add("epochs", display.original_epoch_index, "int32")
    clock = None if start is None else start.hour * 3600 + start.minute * 60 + start.second
    return {"directory": blob.directory, "clock": clock, "count": len(display.x)}, blob.bytes()


def pack_prediction(prediction: DemoPrediction, labels: np.ndarray | None) -> tuple[dict, bytes]:
    blob = Blob()
    blob.add("predicted", prediction.predicted, "int8")
    blob.add("probabilities", prediction.probabilities, "float32")
    agreement = None
    if labels is not None:
        blob.add("labels", labels, "int8")
        valid = (labels >= 0) & (prediction.predicted >= 0)
        if valid.any():
            agreement = float(np.mean(prediction.predicted[valid] == labels[valid]))
    return {"directory": blob.directory, "agreement": agreement}, blob.bytes()


def _to_colour(values: np.ndarray) -> np.ndarray:
    """Map one layer onto 0..255 for display, from its own 1st to 99th percentile."""

    low, high = np.percentile(values, [1, 99])
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.round(np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def pack_trace(
    trace: NightTrace, encoder: list[np.ndarray], model_input: np.ndarray, position: int, microvolt_scale: float
) -> tuple[dict, bytes]:
    """Everything the "inside the model" view draws for one epoch."""

    blob = Blob()
    blob.add("input", model_input * np.float32(microvolt_scale), "float32")
    if trace.experiment_id == "E0":
        blob.add("neighbours", encoder[0], "float32")
    else:
        for index, layer in enumerate(encoder):
            blob.add(f"encoder{index}", _to_colour(layer), "uint8")
    blob.add("feature", trace.features[position], "float32")
    count = len(trace.features)
    first, last = 0, count
    if trace.reach is not None:
        first, last = max(0, position - trace.reach), min(count, position + trace.reach + 1)
    for index, layer in enumerate((trace.features, *trace.layers)):
        # Colours are scaled over the whole night so that they do not change with the epoch.
        blob.add(f"sequence{index}", _to_colour(layer)[first:last].T, "uint8")
    blob.add("probabilities", trace.probabilities[position], "float32")
    meta = {
        "directory": blob.directory,
        "position": position,
        "first": first,
        "reach": trace.reach,
        "layers": len(trace.layers) + 1,
        "kind": "cnn15" if trace.experiment_id == "E0" else "resnet",
    }
    return meta, blob.bytes()


def night_view(*, key: str, **arguments):
    """Render the component. Returns what the viewer last asked for, or None."""

    return _component(key=key, default=None, **arguments)


