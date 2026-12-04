"""--engine-exposure on primitives (FIXES.md #15b): exhaustive equality of the
GPU histogram bin and average-luminance kernels with torch's CUDA arithmetic.

ae_frame.comp / test_ae_bin.comp compute the histogram bin with GLSL log2;
ae_lum.comp computes L with GLSL double + exp2. post/tonemap.py
histogram_luminance runs the same steps as torch CUDA ops (log2f, the
double multiply-by-reciprocal, exp2f). Equality is measured here over EVERY
input that can occur:

  bins  every float32 luminance y in [HIST_Y_FLOOR/2, 65504] (the dot product
        of a stored RGBA16F pixel cannot exceed 65504)
  L     every bin sum s in [0, 255 * npx] at the production npx = 960 * 540

GPU-gated: skipped without vkr / CUDA. VKR_ENGINE_EXHAUSTIVE=0 samples instead.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))           # src/
sys.path.append(os.path.join(HERE, ".."))                     # vk_render (vkr last)

torch = pytest.importorskip("torch")
vkr = pytest.importorskip("vkr")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA (torch reference)", allow_module_level=True)

from counter_strike_render.post import tonemap as tm   # noqa: E402

EXHAUSTIVE = os.environ.get("VKR_ENGINE_EXHAUSTIVE", "1") != "0"
CHUNK = 1 << 24


@pytest.fixture(scope="module")
def ctx():
    return vkr.Context(int(os.environ.get("VKR_DEVICE", "0")))


def _torch_bins(y):
    t = torch
    v = ((t.log2(t.clamp(y, min=tm.HIST_Y_FLOOR)) - tm.HIST_LOG_MIN) * tm.HIST_LOG_SCALE)
    return (t.clamp(v, 0.0, 1.0) * 255.0).to(t.int64)


def _float_range(lo, hi):
    a = int(np.float32(lo).view(np.uint32))
    b = int(np.float32(hi).view(np.uint32))
    return a, b


def test_hist_bin_exhaustive(ctx):
    a, b = _float_range(tm.HIST_Y_FLOOR / 2, 65504.0)
    step = 1 if EXHAUSTIVE else 4099
    k = ctx.kernel("test_ae_bin")
    bad = 0
    n_total = 0
    for s in range(a, b + 1, CHUNK * step):
        bits = np.arange(s, min(s + CHUNK * step, b + 1), step, dtype=np.uint32)
        y = bits.view(np.float32)
        yb = ctx.buffer(y)
        ob = ctx.empty((y.size,), "uint32")
        k(groups=((y.size + 255) // 256,), buffers=[yb, ob],
          push=np.uint32(y.size).tobytes())
        got = ob.numpy().astype(np.int64)
        ref = _torch_bins(torch.from_numpy(y).cuda()).cpu().numpy()
        bad += int((got != ref).sum())
        n_total += y.size
    assert n_total > 0
    assert bad == 0, f"{bad} of {n_total} luminances bin differently from torch"


def test_ae_lum_exhaustive(ctx):
    npx = 960 * 540
    smax = 255 * npx
    step = 1 if EXHAUSTIVE else 997
    k = ctx.kernel("ae_lum")
    inv = 1.0 / max(float(npx), 1.0)
    bad = 0
    n_total = 0
    for s0 in range(0, smax + 1, CHUNK * step):
        s = np.arange(s0, min(s0 + CHUNK * step, smax + 1), step, dtype=np.int64)
        sb = ctx.buffer(s.astype(np.uint32))
        lb = ctx.empty((s.size,), "float32")
        k(groups=((s.size + 255) // 256,), buffers=[sb, lb],
          push=np.uint32(0).tobytes() + np.uint32(s.size).tobytes()
          + np.float64(inv).tobytes())
        got = lb.numpy()
        st = torch.from_numpy(s).cuda().to(torch.float64)
        mean = (st / max(float(npx), 1.0)).to(torch.float32)
        ref = torch.exp2(mean * tm.HIST_INV_255 * tm.HIST_LOG_RANGE
                         + tm.HIST_LOG_MIN).cpu().numpy()
        bad += int((got.view(np.uint32) != ref.view(np.uint32)).sum())
        n_total += s.size
    assert bad == 0, f"{bad} of {n_total} bin sums give a different L from torch"


def test_controller_libm_matches_cpp_semantics():
    """EngineExposure uses libm log2f/exp2f (what the C++ port calls)."""
    import ctypes
    import ctypes.util
    lib = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    lib.log2f.restype = ctypes.c_float
    lib.log2f.argtypes = [ctypes.c_float]
    for x in (0.8, 0.95, 1.1, 0.25, 8.0, 0.3333):
        assert tm._log2f(x) == np.float32(lib.log2f(float(np.float32(x))))
