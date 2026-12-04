"""CS2 auto-exposure port (post/tonemap.py, FIXES.md #15): histogram L and the
CTonemapSystem controller. CPU only."""
import math
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from counter_strike_render.post import tonemap as tm  # noqa: E402


def _flat(y, h=8, w=8):
    return torch.full((1, h, w, 3), float(y), dtype=torch.float32)


def test_histogram_constant_frame():
    for y in (0.001, 0.02, 0.18, 0.5, 3.0, 100.0):
        L = float(tm.histogram_luminance(_flat(y))[0])
        yy = max(y, tm.HIST_Y_FLOOR)
        v = (math.log2(yy) - tm.HIST_LOG_MIN) * tm.HIST_LOG_SCALE
        b = int(min(max(v, 0.0), 1.0) * 255.0)
        want = 2.0 ** (b * tm.HIST_INV_255 * tm.HIST_LOG_RANGE + tm.HIST_LOG_MIN)
        assert L == pytest.approx(want, rel=1e-5)
        # quantised to 1/255 of a 13-stop range: within half a bin of Y in log2
        if 2.0 ** -8 < yy < 2.0 ** 5:
            assert abs(math.log2(L) - math.log2(yy)) <= 13.0 / 255 + 1e-6


def test_histogram_is_geometric_mean_of_bins():
    a = torch.cat([_flat(0.05, 4, 8), _flat(0.8, 4, 8)], dim=1)
    L = float(tm.histogram_luminance(a)[0])
    la = float(tm.histogram_luminance(_flat(0.05))[0])
    lb = float(tm.histogram_luminance(_flat(0.8))[0])
    assert math.log2(L) == pytest.approx((math.log2(la) + math.log2(lb)) / 2, abs=13 / 255)


def test_controller_band_and_convergence():
    c = tm.EngineExposure(lo=0.8, hi=1.1)
    for _ in range(400):
        e = c.step(0.9, 1 / 128)            # 0.18/0.9 = 0.2 -> pinned at 0.8
    assert e == pytest.approx(0.8)
    c = tm.EngineExposure(lo=0.8, hi=1.1)
    for _ in range(400):
        e = c.step(0.05, 1 / 128)           # 3.6 -> pinned at 1.1
    assert e == pytest.approx(1.1)
    c = tm.EngineExposure(lo=0.8, hi=1.1)
    for _ in range(400):
        e = c.step(0.18 / 0.95, 1 / 128)    # in band -> 0.95
    assert e == pytest.approx(0.95, rel=1e-5)


def test_controller_rate_is_one_stop_per_second():
    c = tm.EngineExposure(lo=0.25, hi=8.0)  # start at 1.0, target 0.25 (2 stops down)
    e = 1.0
    for _ in range(64):                     # 0.5 s at 128 Hz
        e = c.step(0.18 / 0.25, 1 / 128)
    assert math.log2(e) == pytest.approx(-0.5, abs=1 / 128 + 1e-4)


def test_controller_history_weights():
    c = tm.EngineExposure(lo=0.01, hi=100.0, rate_up=0.0)   # rate 0 -> jump to target
    targets = [0.5, 1, 2, 4, 1, 1, 1, 1, 1, 8]
    for t in targets:
        e = c.step(0.18 / t, 1 / 128)
    w = tm.AE_HISTORY_WEIGHTS
    want = sum(wi * ti for wi, ti in zip(w, targets)) / sum(w)
    assert e == pytest.approx(want, rel=1e-5)


def test_first_frame_without_luminance_keeps_initial():
    c = tm.EngineExposure()
    assert c.step(0.0, 1 / 32) == tm.AE_INITIAL
