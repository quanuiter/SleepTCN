"""Amendment A6: build the Sleep-EDF roundtrip inputs (CPU, no labels used). See docs/AMENDMENT_A6.md."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sleeptcn.amendment_a6 import prepare  # noqa: E402

if __name__ == "__main__":
    prepare(ROOT)
