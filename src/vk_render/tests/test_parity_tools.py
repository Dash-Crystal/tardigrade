"""Pure-numpy tests for vk_render.parity (no GPU, no scipy)."""
import math
import os
import sys
from collections import deque

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import parity  # noqa: E402


def _bfs_largest(mask, conn):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    nb = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    if conn == 8:
        nb += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    best, sizes = 0, []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                q, n = deque([(y, x)]), 0
                seen[y, x] = True
                while q:
                    cy, cx = q.popleft()
                    n += 1
                    for dy, dx in nb:
                        yy, xx = cy + dy, cx + dx
                        if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] \
                                and not seen[yy, xx]:
                            seen[yy, xx] = True
                            q.append((yy, xx))
                sizes.append(n)
                best = max(best, n)
    return best, sorted(sizes)


def test_compare_identical():
    a = np.random.default_rng(0).random((2, 8, 8, 3), dtype=np.float32)
    r = parity.compare("x", a, a.copy())
    assert r["max_abs"] == 0 and r["mean_abs"] == 0 and r["p999_abs"] == 0
    assert r["frac_over_tol"] == 0 and math.isinf(r["psnr"])
    assert r["n"] == a.size and r["error"] is None


def test_compare_known_offset_and_psnr_uint8():
    a = np.full((4, 4, 3), 100, np.uint8)
    b = a.copy()
    b[0, 0, 0] = 110
    r = parity.compare("u8", a, b)
    assert r["max_abs"] == 10
    assert r["frac_over_tol"] == pytest.approx(1 / 48)
    mse = 100 / 48
    assert r["psnr"] == pytest.approx(10 * math.log10(255 ** 2 / mse))


def test_compare_mask_and_shape_mismatch():
    a = np.zeros((1, 2, 2, 3), np.float32)
    b = a.copy()
    b[0, 0, 0] = 5.0
    m = np.array([[[False, True], [True, True]]])
    r = parity.compare("m", a, b, mask=m)
    assert r["max_abs"] == 0 and r["n"] == 9
    r2 = parity.compare("s", a, b[..., :2])
    assert r2["error"] and r2["max_abs"] is None


def test_compare_float_psnr_only_for_unit_range_and_nan():
    a = np.array([0.0, 0.5, 1.0], np.float32)
    assert parity.compare("u", a, a + 0.001)["psnr"] is not None
    assert parity.compare("w", a * 10, a * 10)["psnr"] is None
    n = np.array([np.nan, 1.0], np.float32)
    r = parity.compare("n", n, np.array([0.0, 1.0], np.float32))
    assert r["nan_mismatch"] == 1 and r["max_abs"] == 0


def test_report_prints_table(capsys):
    rows = [parity.compare("alb", np.zeros(4), np.ones(4)),
            parity.compare("bad", np.zeros(4), np.zeros(5))]
    s = parity.report(rows)
    assert "alb" in s and "ERROR" in s
    assert "alb" in capsys.readouterr().out


@pytest.mark.parametrize("conn", [4, 8])
def test_components_match_bfs(conn):
    rng = np.random.default_rng(conn)
    for _ in range(20):
        m = rng.random((23, 31)) < rng.uniform(0.2, 0.6)
        lab = parity.label_components(m, conn)
        best, sizes = _bfs_largest(m, conn)
        assert parity.largest_component(m, conn) == best
        got = sorted(np.bincount(np.unique(lab[lab >= 0],
                                           return_inverse=True)[1]).tolist())
        assert got == sizes
        assert (lab[~m] == -1).all()


def test_components_spiral():
    # a long snake: one component that min-propagation alone would need
    # O(length) sweeps to resolve
    m = np.zeros((41, 41), bool)
    m[::4, :] = True
    for i, y in enumerate(range(0, 37, 4)):
        x = 40 if i % 2 == 0 else 0
        m[y:y + 5, x] = True
    assert parity.largest_component(m, 4) == _bfs_largest(m, 4)[0]


def _noise_pair(shape=(2, 60, 80, 3), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, shape, dtype=np.uint8)
    b = np.clip(a.astype(np.int16) + rng.integers(-1, 2, shape), 0, 255)
    return a, b.astype(np.uint8)


def test_gate_passes_small_noise():
    a, b = _noise_pair()
    g = parity.frame_gate(a, b)
    assert g["pass"], g
    assert g["max_region_over_16"] == 0 and g["frac_over_4"] == 0


def test_gate_region_threshold_is_strictly_greater_than_64():
    a, _ = _noise_pair()
    b = a.copy()
    b[0, 10:18, 10:18, 1] = a[0, 10:18, 10:18, 1] ^ 0x80     # 8x8 = 64 px
    g = parity.frame_gate(a, b, psnr_min=0, frac_max=1)
    assert g["max_region_over_16"] == 64 and g["pass"]
    b[0, 18, 10, 1] = a[0, 18, 10, 1] ^ 0x80                 # 65 px
    g = parity.frame_gate(a, b, psnr_min=0, frac_max=1)
    assert g["max_region_over_16"] == 65 and not g["pass"]


def test_gate_regions_are_per_frame_and_diagonal_connected():
    a = np.zeros((2, 40, 40, 3), np.uint8)
    b = a.copy()
    for i in range(40):                       # a diagonal line, 40 px
        b[1, i, i, 0] = 200
    g = parity.frame_gate(a, b, psnr_min=0, frac_max=1)
    assert g["max_region_over_16"] == 40
    g4 = parity.frame_gate(a, b, psnr_min=0, frac_max=1, connectivity=4)
    assert g4["max_region_over_16"] == 1


def test_gate_fraction_and_psnr():
    a = np.zeros((100, 100, 3), np.uint8)
    b = a.copy()
    b.reshape(-1, 3)[::150, 2] = 10           # 67 isolated px, 0.67%
    g = parity.frame_gate(a, b)
    assert g["frac_over_4"] == pytest.approx(67 / 10000)
    assert not g["pass"] and g["max_region_over_16"] == 0
    c = np.full((10, 10, 3), 128, np.uint8)
    d = c.copy()
    d[...] = 129
    g = parity.frame_gate(c, d)
    assert g["psnr"] == pytest.approx(10 * math.log10(255 ** 2))
    assert g["pass"]
