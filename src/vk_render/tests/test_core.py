"""vk_render core tests: buffers, kernels, push constants, timings, batching and
raster parity against nvdiffrast.

Run (see ../BUILD.md):  PYTHONPATH=build/python python -m pytest -q src/vk_render/tests/test_core.py
GPU tests skip when vkr cannot be imported or no NVIDIA Vulkan device exists; nvdiffrast
parity tests skip without CUDA/nvdiffrast; the world test also needs the de_inferno pack
(VKR_WORLD / VKR_CAMERA override the ws-2 default paths). Use VKR_DEVICE to pick the
Vulkan device index (default 0) and CUDA_VISIBLE_DEVICES for the matching CUDA device.
"""
import json
import math
import os
import struct
import time

import numpy as np
import pytest

vkr = pytest.importorskip("vkr")

DEVICE = int(os.environ.get("VKR_DEVICE", "0"))


@pytest.fixture(scope="module")
def ctx():
    try:
        c = vkr.Context(DEVICE)
    except Exception as e:  # no Vulkan / no NVIDIA device
        pytest.skip(f"no Vulkan device: {e}")
    c.timings()
    return c


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _nvdr():
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return None
    try:
        import nvdiffrast.torch as dr
    except ImportError:
        return None
    return dr


# ------------------------------------------------------------------ buffers
@pytest.mark.parametrize("dtype", ["float32", "float16", "int32", "uint32", "uint8"])
def test_buffer_roundtrip(ctx, dtype):
    rng = np.random.default_rng(0)
    if dtype.startswith("float"):
        a = rng.normal(size=(3, 5, 7)).astype(dtype)
    else:
        info = np.iinfo(dtype)
        a = rng.integers(info.min, info.max, size=(3, 5, 7), dtype=dtype, endpoint=True)
    b = ctx.buffer(a)
    assert b.shape == a.shape and b.dtype == np.dtype(dtype)
    out = b.numpy()
    assert out.dtype == a.dtype and out.shape == a.shape
    assert np.array_equal(out.view(np.uint8), a.view(np.uint8))
    e = ctx.empty((4, 3), dtype)
    assert e.numpy().shape == (4, 3) and e.numpy().dtype == np.dtype(dtype)
    assert not ctx.zeros((5,), dtype).numpy().any()


def test_buffer_odd_sizes_and_write(ctx):
    a = np.arange(13, dtype=np.uint8)            # not a multiple of 4 bytes
    b = ctx.buffer(a)
    assert np.array_equal(b.numpy(), a)
    b.write(np.full(5, 200, np.uint8), offset_bytes=4)
    exp = a.copy(); exp[4:9] = 200
    assert np.array_equal(b.numpy(), exp)
    z = ctx.empty((0,), "float32")
    assert z.numpy().shape == (0,)


def test_buffer_large(ctx):
    a = np.random.default_rng(1).integers(0, 2**31, size=(80 << 20) // 4, dtype=np.int32)  # 80 MB
    assert np.array_equal(ctx.buffer(a).numpy(), a)


def test_buffer_torch(ctx):
    torch = _torch()
    if torch is None:
        pytest.skip("torch not installed")
    for dt, npdt in [(torch.float32, np.float32), (torch.float16, np.float16),
                     (torch.int32, np.int32), (torch.uint8, np.uint8)]:
        t = (torch.arange(24) % 250).to(dt).reshape(2, 3, 4)
        b = ctx.buffer(t)
        assert b.dtype == np.dtype(npdt) and b.shape == (2, 3, 4)
        assert np.array_equal(b.numpy(), t.numpy())
        if torch.cuda.is_available():
            assert np.array_equal(ctx.buffer(t.cuda()).numpy(), t.numpy())
    # non-contiguous input is made contiguous
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert np.array_equal(ctx.buffer(t).numpy(), t.contiguous().numpy())
    with pytest.raises(TypeError):
        ctx.buffer(np.zeros(3, np.float64))


# ------------------------------------------------------------------ kernels
def test_kernel_add_push(ctx):
    n = 100_003
    rng = np.random.default_rng(2)
    a = rng.normal(size=n).astype(np.float32)
    b = rng.normal(size=n).astype(np.float32)
    A, B, C = ctx.buffer(a), ctx.buffer(b), ctx.empty((n,), "float32")
    k = ctx.kernel("test_add")
    k(groups=((n + 255) // 256, 1, 1), buffers=[A, B, C], push=struct.pack("<Iff", n, 3.0, -0.25))
    np.testing.assert_allclose(C.numpy(), a + b * 3.0 - 0.25, rtol=1e-6, atol=1e-6)
    # binding order follows list order
    k(groups=((n + 255) // 256,), buffers=[B, A, C], push=struct.pack("<Iff", n, 1.0, 0.0))
    np.testing.assert_allclose(C.numpy(), a + b, rtol=1e-6, atol=1e-6)
    assert ctx.kernel("test_add") is k


def test_push_128_bytes(ctx):
    words = (np.arange(32, dtype=np.uint64) * 2654435761 % (2**32)).astype(np.uint32)
    o = ctx.empty((32,), "uint32")
    ctx.kernel("test_push128")(groups=(1, 1, 1), buffers=[o], push=words.astype("<u4").tobytes())
    assert np.array_equal(o.numpy(), words.astype(np.uint32))
    with pytest.raises(ValueError):
        ctx.kernel("test_push128")(groups=(1,), buffers=[o], push=bytes(132))


def test_missing_kernel(ctx):
    with pytest.raises(RuntimeError):
        ctx.kernel("does_not_exist_kernel")


def test_timings_and_batch(ctx):
    n = 1 << 20
    a = np.ones(n, np.float32)
    A, B, C = ctx.buffer(a), ctx.buffer(a), ctx.empty((n,), "float32")
    k = ctx.kernel("test_add")
    g = ((n + 255) // 256,)
    ctx.timings()  # clear
    with ctx.batch():
        # C = A + B ; A = C + B ; C = A + B  -> dependent chain inside one submission
        k(groups=g, buffers=[A, B, C], push=struct.pack("<Iff", n, 1.0, 0.0))
        k(groups=g, buffers=[C, B, A], push=struct.pack("<Iff", n, 1.0, 0.0))
        k(groups=g, buffers=[A, B, C], push=struct.pack("<Iff", n, 1.0, 0.0))
    assert np.all(C.numpy() == 4.0)
    t = ctx.timings()
    assert list(t) == ["test_add"] and len(t["test_add"]) == 3
    assert all(0.0 < ms < 1000.0 for ms in t["test_add"])
    assert ctx.timings() == {}


# ------------------------------------------------------------------ raster
def _rast_pair(ctx, dr, pos, tri, H, W):
    import torch
    glctx = dr.RasterizeCudaContext()
    ref = dr.rasterize(glctx, torch.from_numpy(pos).cuda(), torch.from_numpy(tri).cuda(), (H, W))[0]
    ref = ref.cpu().numpy()
    got = ctx.rasterize(pos, tri, H, W).numpy()
    return ref, got


def raster_stats(ref, got):
    rid, gid = ref[..., 3], got[..., 3]
    cov = (rid > 0) | (gid > 0)
    same = rid == gid
    eq = same & (rid > 0)
    d = np.abs(ref - got)
    return dict(
        covered=int(cov.sum()),
        id_match=float(same[cov].mean()) if cov.any() else 1.0,
        cov_mismatch=int(((rid > 0) != (gid > 0)).sum()),
        max_duv=float(d[..., :2][eq].max()) if eq.any() else 0.0,
        max_dz=float(d[..., 2][eq].max()) if eq.any() else 0.0,
        zero_outside=bool(np.all(got[gid == 0] == 0)),
    )


def test_raster_conventions(ctx):
    """Conventions measured on nvdiffrast 0.4.0 (see BUILD.md), checked without CUDA."""
    H, W = 8, 16
    v = np.array([[[-1, -1, 0.2, 1], [3, -1, 0.4, 1], [-1, 3, 0.6, 1]]], np.float32)
    o = ctx.rasterize(v, np.array([[0, 1, 2]], np.int32), H, W).numpy()
    px, py = 3, 2
    u, vv, zw, t = o[0, py, px]
    x, y = (px + 0.5) / W * 2 - 1, (py + 0.5) / H * 2 - 1        # pixel centres, row 0 = NDC y=-1
    p = u * v[0, 0, :2] + vv * v[0, 1, :2] + (1 - u - vv) * v[0, 2, :2]
    assert np.allclose(p, [x, y], atol=1e-6) and t == 1.0
    assert abs(zw - (u * 0.2 + vv * 0.4 + (1 - u - vv) * 0.6)) < 1e-6
    # bottom-half triangle lands in rows 0..3
    v2 = np.array([[[-1, -1, 0, 1], [1, -1, 0, 1], [-1, -0.01, 0, 1]]], np.float32)
    o = ctx.rasterize(v2, np.array([[0, 1, 2]], np.int32), H, W).numpy()
    assert set(np.nonzero(o[0, :, :, 3])[0]) == {0, 1, 2, 3}
    # equal depth: the later triangle wins; back faces are not culled
    o = ctx.rasterize(v, np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], np.int32), H, W).numpy()
    assert set(np.unique(o[..., 3])) == {3.0}
    o = ctx.rasterize(v, np.array([[0, 2, 1]], np.int32), H, W).numpy()
    assert (o[..., 3] > 0).sum() == H * W
    # nearest wins (smaller z/w)
    v3 = np.concatenate([v[0] * [1, 1, 0, 1] + [0, 0, 0.5, 0], v[0] * [1, 1, 0, 1] + [0, 0, 0.2, 0]])[None]
    o = ctx.rasterize(v3.astype(np.float32), np.array([[0, 1, 2], [3, 4, 5]], np.int32), H, W).numpy()
    assert set(np.unique(o[..., 3])) == {2.0}
    # fully beyond the far plane -> nothing
    v4 = v.copy(); v4[..., 2] = 1.5
    assert not ctx.rasterize(v4, np.array([[0, 1, 2]], np.int32), H, W).numpy().any()
    # top-left fill rule on pixel-centre edges: vertical edge -> right tri, horizontal -> upper tri
    xe = 4.5 / W * 2 - 1
    vv4 = np.array([[[-1, -1, 0, 1], [xe, -1, 0, 1], [xe, 1, 0, 1], [-1, 1, 0, 1], [1, -1, 0, 1], [1, 1, 0, 1]]], np.float32)
    o = ctx.rasterize(vv4, np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], np.int32), H, W).numpy()
    assert o[0, 3, 4, 3] in (3.0, 4.0) and o[0, 3, 3, 3] in (1.0, 2.0)
    ye = 3.5 / H * 2 - 1
    vv5 = np.array([[[-1, -1, 0, 1], [1, -1, 0, 1], [1, ye, 0, 1], [-1, ye, 0, 1], [-1, 1, 0, 1], [1, 1, 0, 1]]], np.float32)
    o = ctx.rasterize(vv5, np.array([[0, 1, 2], [0, 2, 3], [3, 2, 5], [3, 5, 4]], np.int32), H, W).numpy()
    assert o[0, 3, 5, 3] in (3.0, 4.0) and o[0, 2, 5, 3] in (1.0, 2.0)


def _random_tris(rng, T, scale, wlo, zr=1.3, cr=1.2):
    c = rng.uniform(-cr, cr, (T, 1, 2))
    xy = c + rng.normal(0, scale, (T, 3, 2))
    w = rng.uniform(wlo, 2.0, (T, 3, 1))
    z = rng.uniform(-zr, zr, (T, 3, 1))
    pos = np.concatenate([xy * np.abs(w), z * np.abs(w) if wlo > 0 else z, w], -1)
    return pos.reshape(1, -1, 4).astype(np.float32), np.arange(T * 3, dtype=np.int32).reshape(T, 3)


# (name, T, scale, w_low, z_range, min identical-id fraction on covered px).
# The default path reproduces cudaraster's visibility exactly (u32 depth planes, tie
# rule, clipper; BUILD.md), so every case is required to be bit-identical.
SYNTH = [
    ("inside_overlapping", 300, 0.6, 0.5, 0.9, 1.0),
    ("big_overlapping_clipped_xy_z", 300, 1.0, 0.5, 1.3, 1.0),
    ("small", 20000, 0.05, 0.5, 1.3, 1.0),
    ("subpixel", 200000, 0.004, 0.5, 1.3, 1.0),
    ("behind_camera_w_neg", 2000, 1.5, -1.0, 1.3, 1.0),
]


@pytest.mark.parametrize("name,T,scale,wlo,zr,min_match", SYNTH, ids=[s[0] for s in SYNTH])
def test_raster_parity_synthetic(ctx, name, T, scale, wlo, zr, min_match):
    dr = _nvdr()
    if dr is None:
        pytest.skip("nvdiffrast/CUDA not available")
    rng = np.random.default_rng(hash(name) % 2**32)
    pos, tri = _random_tris(rng, T, scale, wlo, zr)
    ref, got = _rast_pair(ctx, dr, pos, tri, 270, 480)
    s = raster_stats(ref, got)
    print(name, s)
    assert s["id_match"] >= min_match and s["cov_mismatch"] == 0
    assert s["max_duv"] == 0.0 and s["max_dz"] == 0.0
    assert s["zero_outside"]


def _dup_tris(rng, T, orders):
    c = rng.uniform(-1.1, 1.1, (T, 1, 2))
    xy = c + rng.normal(0, 0.5, (T, 3, 2))
    w = rng.uniform(0.4, 2.0, (T, 3, 1))
    z = rng.uniform(-0.95, 0.95, (T, 3, 1))
    v = np.concatenate([xy * w, z * w, w], -1).reshape(1, -1, 4).astype(np.float32)
    base = np.arange(T * 3, dtype=np.int32).reshape(T, 3)
    return v, np.concatenate([base[:, o] for o in orders]).astype(np.int32)


@pytest.mark.parametrize("orders", [
    [[0, 1, 2], [0, 2, 1]],                                              # reversed-winding pairs
    [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]],  # every rotation/winding
], ids=["reversed_winding_pairs", "six_orders_shuffled"])
def test_raster_parity_coplanar_duplicates(ctx, orders):
    """Coplanar duplicates (double-sided meshes) tie EXACTLY in cudaraster's u32 depth
    plane only when the plane is computed from the same snapped vertices in the same
    order after its area-sign swap, and the tie then goes to the later triangle. The
    old float-depth path matched 48% / 18% here; the surf_fam f0 gate failure was this."""
    dr = _nvdr()
    if dr is None:
        pytest.skip("nvdiffrast/CUDA not available")
    rng = np.random.default_rng(len(orders))
    pos, tri = _dup_tris(rng, 400, orders)
    if len(orders) > 2:
        tri = tri[rng.permutation(len(tri))]
    tri = np.ascontiguousarray(tri)
    ref, got = _rast_pair(ctx, dr, pos, tri, 270, 480)
    s = raster_stats(ref, got)
    print("dups", len(orders), s)
    assert s["id_match"] == 1.0 and s["cov_mismatch"] == 0
    assert s["max_duv"] == 0.0 and s["max_dz"] == 0.0
    assert ctx.raster_overflow() == 0


def test_raster_parity_isolated_subpixel_exact(ctx):
    """Non-overlapping sub-pixel triangles inside the frustum: coverage is decided on
    cudaraster's 1/16-px lattice with the same tie rule -> bit-identical ids."""
    dr = _nvdr()
    if dr is None:
        pytest.skip("nvdiffrast/CUDA not available")
    rng = np.random.default_rng(1)
    B, per = 50, 400
    c = rng.uniform(-0.95, 0.95, (B * per, 1, 2))
    xy = c + rng.normal(0, 0.004, (B * per, 3, 2))
    w = rng.uniform(0.5, 2.0, (B * per, 3, 1))
    z = rng.uniform(-0.9, 0.9, (B * per, 3, 1))
    pos = np.concatenate([xy * w, z * w, w], -1).reshape(B, per * 3, 4).astype(np.float32)
    tri = np.arange(per * 3, dtype=np.int32).reshape(per, 3)
    ref, got = _rast_pair(ctx, dr, pos, tri, 270, 480)
    s = raster_stats(ref, got)
    assert s["covered"] > 1000 and s["id_match"] == 1.0 and s["cov_mismatch"] == 0
    assert s["max_duv"] <= 1e-6


def test_raster_parity_mesh_batch(ctx):
    """Jittered grid mesh (shared edges through pixel centres), batch of 2 frames."""
    dr = _nvdr()
    if dr is None:
        pytest.skip("nvdiffrast/CUDA not available")
    rng = np.random.default_rng(3)
    n = 64
    gx, gy = np.meshgrid(np.linspace(-1.1, 1.1, n + 1), np.linspace(-1.1, 1.1, n + 1))
    v = np.stack([gx.ravel(), gy.ravel(), rng.uniform(-0.5, 0.5, gx.size), np.ones(gx.size)], -1)
    v[:, :2] += rng.normal(0, 0.002, (gx.size, 2))
    q = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, d], -1), np.stack([a, d, c], -1)]).astype(np.int32)
    pos = np.stack([v, v * [1.1, 0.9, 1, 1]]).astype(np.float32)
    ref, got = _rast_pair(ctx, dr, pos, tri, 270, 480)
    s = raster_stats(ref, got)
    print("mesh", s)
    assert s["id_match"] == 1.0 and s["cov_mismatch"] == 0
    assert s["max_duv"] == 0.0 and s["max_dz"] == 0.0


# ------------------------------------------------------------------ world parity
WORLD = os.path.expanduser(os.environ.get("VKR_WORLD", "~/tardigrade-render/content/worlds/de_inferno.pt"))
CAMERA = os.path.expanduser(os.environ.get("VKR_CAMERA", "~/tardigrade-render/inputs/p0_ego.camera.json"))
S_UNITS = 0.0254  # stages/00_imports.py:213


def view_matrix(row):
    """stages/06_part.py:1355 view_matrix (eye_dz = yaw/pitch offsets = punch = 0)."""
    eye = np.array([row["y"] * S_UNITS, row["eye_z"] * S_UNITS, row["x"] * S_UNITS], dtype=np.float32)
    yaw, pitch = math.radians(row["yaw_degrees"]), math.radians(row["pitch_degrees"])
    f_src = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    f = np.array([f_src[1], f_src[2], f_src[0]])
    zaxis = -f / np.linalg.norm(f)
    xaxis = np.cross([0.0, 1.0, 0.0], zaxis); xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(zaxis, xaxis)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = xaxis, yaxis, zaxis
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def projection(width, height, hfov_deg=106.2602, near=0.05, far=800.0):
    """stages/06_part.py:1381 projection."""
    hf = math.radians(hfov_deg) / 2
    right = near * math.tan(hf)
    top = right * height / width
    p = np.zeros((4, 4), dtype=np.float32)
    p[0, 0], p[1, 1] = near / right, near / top
    p[2, 2] = -(far + near) / (far - near)
    p[2, 3] = -2 * far * near / (far - near)
    p[3, 2] = -1.0
    return p


@pytest.mark.skipif(not (os.path.exists(WORLD) and os.path.exists(CAMERA)), reason="world pack not present")
def test_raster_parity_world(ctx):
    dr = _nvdr()
    if dr is None:
        pytest.skip("nvdiffrast/CUDA not available")
    import torch
    data = torch.load(WORLD, map_location="cpu", weights_only=True)
    verts, faces = data["vertices"].float(), data["faces"].int().contiguous()
    del data
    rows = json.load(open(CAMERA))["ticks"][:8]
    W, H = 960, 540
    proj = projection(W, H)
    mvp = torch.from_numpy(np.stack([proj @ view_matrix(r) for r in rows])).cuda()
    vh = torch.cat([verts, torch.ones_like(verts[:, :1])], 1).cuda()
    clip = torch.einsum("bij,nj->bni", mvp, vh).contiguous()
    del vh
    tri = faces.cuda()
    glctx = dr.RasterizeCudaContext()
    ref = dr.rasterize(glctx, clip, tri, (H, W))[0]
    torch.cuda.synchronize()
    wall = []
    for _ in range(5):
        t0 = time.perf_counter()
        dr.rasterize(glctx, clip, tri, (H, W))
        torch.cuda.synchronize()
        wall.append(time.perf_counter() - t0)
    ref = ref.cpu().numpy()

    pb, tb = ctx.buffer(clip), ctx.buffer(tri)
    del clip
    got = ctx.rasterize(pb, tb, H, W).numpy()
    ctx.timings()
    for _ in range(5):
        ctx.rasterize(pb, tb, H, W)
    tm = ctx.timings()
    s = raster_stats(ref, got)
    vk_ms = min(tm["raster"]) + min(tm["raster_resolve"])
    print(f"\nworld {len(rows)}x{H}x{W}, {len(verts)} verts {len(faces)} tris: {s}")
    print(f"nvdiffrast {min(wall) * 1e3 / len(rows):.3f} ms/frame (wall, synced); "
          f"vkr raster {min(tm['raster']):.3f} + resolve {min(tm['raster_resolve']):.3f} ms "
          f"= {vk_ms / len(rows):.3f} ms/frame (GPU timestamps)")
    # cudaraster-exact visibility: the whole (u, v, z/w, id) output is bit-identical.
    assert s["id_match"] == 1.0 and s["cov_mismatch"] == 0
    assert np.array_equal(ref, got)
