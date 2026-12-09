from pathlib import Path

import numpy as np

from sleeptcn.amendment_a6 import load_a6_config, training_targets
from sleeptcn.amendment_a6_data import chain_window, net_response, shhs_response

ROOT = Path(__file__).resolve().parents[1]


def test_chain_keeps_shape_and_passband():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3000)).astype(np.float32)
    y = chain_window(x)
    assert y.shape == x.shape and y.dtype == np.float32
    t = np.arange(5 * 3000) / 100.0
    tone = np.sin(2 * np.pi * 10.0 * t).reshape(5, 3000).astype(np.float32)
    out = chain_window(tone)
    assert np.abs(out[1:-1] - tone[1:-1]).max() < 1e-2


def test_response_matches_shhs_filter_shape():
    chain, shhs = net_response(), shhs_response()
    for f in ("0.5", "10", "30", "40"):
        assert abs(chain[f]) < 0.1 and abs(shhs[f]) < 0.1
    assert -0.8 < shhs["45"] < -0.5 and -3.2 < shhs["48"] < -2.8
    # the chain passes the filter twice, so it attenuates more than SHHS1 itself
    assert chain["45"] < shhs["45"] and chain["48"] < shhs["48"] and chain["49.5"] < shhs["49.5"]


def test_config_lists_fifty_runs():
    config, _ = load_a6_config(ROOT, require_locked=False)
    targets = training_targets(config)
    assert len(targets) == 50
    assert {t.arm for t in targets} == {"E2RS", "E2"}
