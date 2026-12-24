"""The demo's EDF stand-in must read exactly what pyedflib reads."""

import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pyedflib
import pytest

SPEC = importlib.util.spec_from_file_location(
    "edf_fallback", Path(__file__).resolve().parents[1] / "demo/compat/pyedflib.py"
)
fallback = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fallback)


def assert_same(path: Path) -> None:
    real, mine = pyedflib.EdfReader(str(path)), fallback.EdfReader(str(path))
    try:
        assert mine.getSignalLabels() == [v.strip() for v in real.getSignalLabels()]
        assert mine.getStartdatetime() == real.getStartdatetime()
        assert mine.getFileDuration() == real.getFileDuration()
        assert np.array_equal(mine.getNSamples(), real.getNSamples())
        for i in range(real.signals_in_file):
            assert mine.getSampleFrequency(i) == real.getSampleFrequency(i)
            assert mine.getPhysicalDimension(i) == real.getPhysicalDimension(i).strip()
            assert np.array_equal(mine.readSignal(i), real.readSignal(i))
        for left, right in zip(mine.readAnnotations(), real.readAnnotations(), strict=True):
            assert np.array_equal(left, right)
    finally:
        real.close()


def write(path: Path) -> None:
    writer = pyedflib.EdfWriter(str(path), 2, file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        for i, label in enumerate(("EEG Fpz-Cz", "EMG")):
            writer.setSignalHeader(
                i,
                {"label": label, "dimension": "uV", "sample_frequency": 100, "physical_min": -187.0 - i,
                 "physical_max": 191.0, "digital_min": -2048, "digital_max": 2047, "transducer": "", "prefilter": ""},
            )
        writer.setStartdatetime(datetime(1989, 5, 18, 16, 30))
        rng = np.random.default_rng(0)
        writer.writeSamples([rng.normal(0, 40, 6000), rng.normal(0, 40, 6000)])
        writer.writeAnnotation(0, 30, "Sleep stage W")
        writer.writeAnnotation(30, 30, "Sleep stage 1")
    finally:
        writer.close()


def test_fallback_matches_pyedflib(tmp_path: Path) -> None:
    write(tmp_path / "a.edf")
    assert_same(tmp_path / "a.edf")


def test_fallback_refuses_damaged_files(tmp_path: Path) -> None:
    write(tmp_path / "a.edf")
    data = (tmp_path / "a.edf").read_bytes()
    for name, broken in (("cut", data[:-100]), ("empty", b""), ("text", b"not an edf" * 100)):
        (tmp_path / name).write_bytes(broken)
        with pytest.raises(OSError):
            fallback.EdfReader(str(tmp_path / name))
