"""vkr -- thin Python wrapper over the `_vkr` Vulkan core (see ../CONTRACT.md).

    ctx  = vkr.Context(device_index=0)
    b    = ctx.buffer(np_or_torch_array)        # upload, dtype/shape remembered
    e    = ctx.empty((n,), "float32")
    k    = ctx.kernel("test_add")               # spv/test_add.comp.spv
    k(groups=(gx, 1, 1), buffers=[a, b, e], push=struct.pack("<Iff", n, 2.0, 1.0))
    rast = ctx.rasterize(pos, tri, H, W)        # nvdiffrast-identical (B,H,W,4) float32
    arr  = rast.numpy()
    ctx.timings()                               # {name: [ms per call, ...]}

Execution is synchronous per call (submit + wait) unless inside `with ctx.batch():`,
in which case kernel/raster calls are recorded into one command buffer (with a full
memory barrier between consecutive calls) and submitted when the block exits.
Uploads/downloads inside a batch flush the batch first.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np

from . import _vkr

__all__ = ["Context", "Buffer", "Kernel", "DTYPES"]

DTYPES = {
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float16),
    "int32": np.dtype(np.int32),
    "uint32": np.dtype(np.uint32),
    "uint8": np.dtype(np.uint8),
}


def _np_dtype(dtype) -> np.dtype:
    """Accept 'float32', np.float32, np.dtype or torch.float32."""
    if isinstance(dtype, str):
        key = dtype
    else:
        key = str(dtype).replace("torch.", "")
        try:
            key = np.dtype(dtype).name
        except TypeError:
            pass
    if key not in DTYPES:
        raise TypeError(f"vkr: unsupported dtype {dtype!r}; supported: {sorted(DTYPES)}")
    return DTYPES[key]


def _to_numpy(arr) -> np.ndarray:
    """numpy or torch (CPU/CUDA) -> C-contiguous numpy array (CUDA goes via .cpu())."""
    if isinstance(arr, np.ndarray):
        a = arr
    elif hasattr(arr, "detach") and hasattr(arr, "cpu"):      # torch.Tensor
        a = arr.detach().cpu().contiguous().numpy()
    else:
        a = np.asarray(arr)
    a = np.ascontiguousarray(a)
    if a.dtype == np.float64:
        raise TypeError("vkr: float64 is not supported; cast to float32 explicitly")
    if a.dtype == np.int64:
        raise TypeError("vkr: int64 is not supported; cast to int32 explicitly")
    if a.dtype == np.bool_:
        a = a.astype(np.uint8)
    _np_dtype(a.dtype)
    return a


def _default_spv_dir() -> str:
    env = os.environ.get("VKR_SPV_DIR")
    if env:
        return env
    return str(Path(__file__).resolve().parent / "spv")


class Buffer:
    """Device SSBO with a remembered numpy shape/dtype (tightly packed, row-major)."""

    def __init__(self, ctx: "Context", raw, shape, dtype):
        self._ctx = ctx
        self._raw = raw
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)

    @property
    def nbytes(self) -> int:
        return int(self._raw.nbytes)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def numpy(self) -> np.ndarray:
        """Blocking download into a fresh numpy array."""
        out = np.empty(self.shape, self.dtype)
        if out.nbytes:
            self._ctx._c.download(self._raw, out.reshape(-1).view(np.uint8))
        return out

    def write(self, arr, offset_bytes: int = 0) -> "Buffer":
        """Overwrite (part of) the buffer with arr's bytes."""
        a = _to_numpy(arr)
        if a.nbytes:
            self._ctx._c.upload(self._raw, a.reshape(-1).view(np.uint8), offset_bytes)
        return self

    def zero_(self) -> "Buffer":
        self._ctx._c.fill_zero(self._raw)
        return self

    def view(self, shape=None, dtype=None) -> "Buffer":
        """Reinterpret shape/dtype (same bytes, no copy)."""
        dt = self.dtype if dtype is None else _np_dtype(dtype)
        shp = self.shape if shape is None else tuple(shape)
        if int(np.prod(shp, dtype=np.int64)) * dt.itemsize != self.nbytes:
            raise ValueError("vkr: view must keep nbytes")
        return Buffer(self._ctx, self._raw, shp, dt)

    def __repr__(self):
        return f"vkr.Buffer(shape={self.shape}, dtype={self.dtype.name})"


class Kernel:
    def __init__(self, ctx: "Context", name: str):
        self._ctx = ctx
        self.name = name
        self._k = ctx._c.load_kernel(name)

    def __call__(self, groups, buffers=(), push: bytes = b""):
        g = tuple(int(x) for x in (groups if hasattr(groups, "__len__") else (groups,)))
        g = g + (1,) * (3 - len(g))
        raws = []
        for b in buffers:
            if not isinstance(b, Buffer):
                raise TypeError(f"vkr: kernel {self.name}: buffers must be vkr.Buffer, got {type(b)}")
            raws.append(b._raw)
        if len(push) > 128:
            raise ValueError(f"vkr: kernel {self.name}: push constants are {len(push)} > 128 bytes")
        self._ctx._c.dispatch(self._k, g[0], g[1], g[2], raws, bytes(push))

    def __repr__(self):
        return f"vkr.Kernel({self.name!r})"


class Context:
    def __init__(self, device_index: int = 0, shader_dir: str | None = None):
        self.spv_dir = shader_dir or _default_spv_dir()
        self._c = _vkr.Context(int(device_index), self.spv_dir)
        self.device_index = int(device_index)
        self.device_name = self._c.device_name
        self.device_uuid = self._c.device_uuid   # compare with torch.cuda.get_device_properties(i).uuid
        self._kernels: dict[str, Kernel] = {}

    # -- buffers --------------------------------------------------------------
    def buffer(self, arr) -> Buffer:
        a = _to_numpy(arr)
        raw = self._c.create_buffer(a.nbytes)
        if a.nbytes:
            self._c.upload(raw, a.reshape(-1).view(np.uint8))
        return Buffer(self, raw, a.shape, a.dtype)

    def empty(self, shape, dtype="float32") -> Buffer:
        shape = (int(shape),) if np.isscalar(shape) else tuple(int(s) for s in shape)
        dt = _np_dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        return Buffer(self, self._c.create_buffer(n), shape, dt)

    def zeros(self, shape, dtype="float32") -> Buffer:
        return self.empty(shape, dtype).zero_()

    # -- kernels --------------------------------------------------------------
    def kernel(self, name: str) -> Kernel:
        k = self._kernels.get(name)
        if k is None:
            k = self._kernels[name] = Kernel(self, name)
        return k

    # -- raster ---------------------------------------------------------------
    def rasterize(self, pos, tri, H: int, W: int, snap: bool = True) -> Buffer:
        """nvdiffrast.torch.rasterize(RasterizeCudaContext(), pos, tri, (H, W))[0].

        pos: (B, V, 4) or (V, 4) float32 clip coords (OpenGL z in [-w, w]);
        tri: (T, 3) int32. Either may be a vkr.Buffer, numpy array or torch tensor.
        Returns a vkr.Buffer (B, H, W, 4) float32 = (u, v, z/w, tri_id + 1), zero
        where uncovered; row 0 is NDC y = -1.

        Visibility follows cudaraster exactly (BUILD.md): u32 depth planes from the
        snapped vertices, nearest wins, the later triangle wins exact ties, and
        frustum-crossing triangles are clipped into re-snapped sub-triangles.
        `snap=False` selects the older hardware-depth path without the 1/16-px snap
        (for experiments only; parity needs the default)."""
        pb = pos if isinstance(pos, Buffer) else self.buffer(_as_f32(pos))
        tb = tri if isinstance(tri, Buffer) else self.buffer(_as_i32(tri))
        if pb.dtype != np.float32 or pb.shape[-1] != 4 or len(pb.shape) not in (2, 3):
            raise ValueError(f"vkr.rasterize: pos must be (B,V,4) float32, got {pb.shape} {pb.dtype}")
        if tb.dtype not in (np.int32, np.uint32) or len(tb.shape) != 2 or tb.shape[1] != 3:
            raise ValueError(f"vkr.rasterize: tri must be (T,3) int32, got {tb.shape} {tb.dtype}")
        B, V = (1, pb.shape[0]) if len(pb.shape) == 2 else pb.shape[:2]
        T = tb.shape[0]
        raw = self._c.rasterize(pb._raw, tb._raw, int(B), int(V), int(T), int(H), int(W), 1 if snap else 0)
        return Buffer(self, raw, (B, H, W, 4), np.float32)

    def raster_overflow(self) -> int:
        """Sub-triangles dropped so far because the clip buffer was full (0 = none)."""
        return int(self._c.raster_overflow())

    # -- execution / timing ---------------------------------------------------
    @contextlib.contextmanager
    def batch(self):
        """Record kernel/raster calls into one submission (flushed on exit)."""
        if self._c.in_batch:
            yield self
            return
        self._c.begin_batch()
        try:
            yield self
        finally:
            self._c.end_batch()

    def sync(self):
        self._c.flush()

    def timings(self, reset: bool = True) -> dict:
        """GPU time per call, grouped by kernel name ('raster', 'raster_resolve' for
        rasterize): {name: [ms, ...]} in call order. Clears the log unless reset=False."""
        out: dict[str, list[float]] = {}
        for name, ms in self._c.timings(reset):
            out.setdefault(name, []).append(ms)
        return out

    def __repr__(self):
        return f"vkr.Context({self.device_index}: {self.device_name})"


def _as_f32(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a).astype(np.float32, copy=False))


def _as_i32(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a).astype(np.int32, copy=False))
