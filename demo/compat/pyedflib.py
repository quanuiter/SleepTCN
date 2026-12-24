"""Stand-in for the part of pyedflib that the demo reads EDF files with.

pyedflib has no Linux wheel for Python 3.13 and later, and the demo host may run those. ``demo/app.py`` puts this
folder on the path only when the real library is missing. ``tests/test_demo_edf_fallback.py`` holds the two to
identical output.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

ANNOTATIONS = "EDF Annotations"
FIELDS = (("label", 16), ("transducer", 80), ("dimension", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8),
          ("prefilter", 80), ("samples", 8), ("reserved", 32))


class EdfReader:
    """Read-only access to a continuous EDF or EDF+ file. Raises OSError for anything else."""

    def __init__(self, file_name: str) -> None:
        data = Path(file_name).read_bytes()
        try:
            self._parse(data)
        except (ValueError, IndexError, ZeroDivisionError) as error:
            raise OSError(f"{file_name}: not a valid EDF file ({error})") from error

    def _parse(self, data: bytes) -> None:
        text = data[:256].decode("latin-1")
        if len(text) < 256 or text[:8].strip() != "0":
            raise ValueError("unsupported version")
        if text[192:197] == "EDF+D":
            raise ValueError("discontinuous recording")
        plus = text[192:197] == "EDF+C"
        day, month, year = (int(v) for v in text[168:176].split("."))
        hour, minute, second = (int(v) for v in text[176:184].split("."))
        self._start = datetime(year + (1900 if year > 84 else 2000), month, day, hour, minute, second)
        header, self._records = int(text[184:192]), int(text[236:244])
        self._record_seconds, count = float(text[244:252]), int(text[252:256])
        if header != 256 * (count + 1) or self._records < 1 or count < 1:
            raise ValueError("inconsistent header")

        fields, at = {}, 256
        for name, width in FIELDS:
            fields[name] = [data[at + i * width : at + (i + 1) * width].decode("latin-1") for i in range(count)]
            at += count * width
        samples = [int(v) for v in fields["samples"]]
        if len(data) != header + 2 * sum(samples) * self._records:
            raise ValueError("file size does not match the header")
        raw = np.frombuffer(data, dtype="<i2", offset=header).reshape(self._records, sum(samples))

        self._signals, self._tals = [], []
        edges = np.cumsum([0, *samples])
        for i in range(count):
            block = raw[:, edges[i] : edges[i + 1]]
            if plus and fields["label"][i].strip() == ANNOTATIONS:
                self._tals.append(block)
                continue
            dmin, dmax = int(fields["dmin"][i]), int(fields["dmax"][i])
            pmin, pmax = float(fields["pmin"][i]), float(fields["pmax"][i])
            unit = (pmax - pmin) / (dmax - dmin)
            self._signals.append(
                {
                    "label": fields["label"][i].strip(),
                    "dimension": fields["dimension"][i].strip(),
                    "samples": samples[i],
                    "unit": unit,
                    "offset": pmax / unit - dmax,
                    "block": block,
                }
            )
        self._annotations = self._read_annotations()

    def _read_annotations(self) -> list[tuple[float, float, str]]:
        found, first = [], None
        for record in range(self._records):
            for index, block in enumerate(self._tals):
                for position, tal in enumerate(block[record].tobytes().split(b"\x00")):
                    if not tal:
                        continue
                    stamp, *texts = tal.split(b"\x14")
                    onset, _, duration = stamp.partition(b"\x15")
                    if first is None:
                        first = float(onset)  # The first stamp gives the fraction of a second the file starts at.
                    if index == 0 and position == 0:
                        texts = texts[1:]  # Time keeping of the record, not an annotation.
                    found += [
                        (float(onset) - first, float(duration) if duration else -1.0, text.decode("utf-8", "replace"))
                        for text in texts
                        if text
                    ]
        return found

    def getSignalLabels(self) -> list[str]:
        return [signal["label"] for signal in self._signals]

    def getSampleFrequency(self, index: int) -> float:
        return self._signals[index]["samples"] / self._record_seconds

    def getPhysicalDimension(self, index: int) -> str:
        return self._signals[index]["dimension"]

    def getNSamples(self) -> np.ndarray:
        return np.array([signal["samples"] * self._records for signal in self._signals])

    def getFileDuration(self) -> float:
        return self._records * self._record_seconds

    def getStartdatetime(self) -> datetime:
        return self._start

    def readSignal(self, index: int) -> np.ndarray:
        signal = self._signals[index]
        return signal["unit"] * (signal["offset"] + signal["block"].reshape(-1).astype(np.float64))

    def readAnnotations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        columns = list(zip(*self._annotations)) or [(), (), ()]
        return np.array(columns[0], float), np.array(columns[1], float), np.array(columns[2], str)

    def close(self) -> None:
        self._signals, self._tals = [], []
