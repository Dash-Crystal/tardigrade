"""GPU parity of the geometry half (passes_geom.py) against a torch AOV dump.

Needs a Vulkan device, the built `vkr` module and a dump made with the
wave-2 capture sites (AOVS.md "Geometry, wave 2"), by default
`~/tardigrade-render/aov/inferno_p0_ego_geom/` (override: VKR_GEOM_DUMP).
Skips cleanly when any of them is missing.

Each pass is first run ISOLATED, fed the torch tensors it gets in torch
(so the kernel alone is measured), then the raster->blend chain runs on the
Vulkan raster with the raster's id mismatches excluded. Tolerances are the
measured ones (KERNELS.md "Wave 2 parity: geometry half"):
bit-exact everywhere, except hdr_store at exact float32 ties.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build/python \
        python -m pytest -q -s src/vk_render/tests/test_val_geom.py
"""
import json
import os
import struct
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
# appended, so a built vkr on PYTHONPATH wins over the source package
sys.path.append(os.path.dirname(HERE))                        # src/vk_render
sys.path.append(os.path.dirname(os.path.dirname(HERE)))       # src

vkr = pytest.importorskip("vkr")
DUMP = os.path.expanduser(os.environ.get(
    "VKR_GEOM_DUMP", "~/tardigrade-render/aov/inferno_p0_ego_geom/"))
if not os.path.isfile(os.path.join(DUMP, "chunk0000.npz")):
    pytest.skip(f"no geometry AOV dump at {DUMP}", allow_module_level=True)

import passes_geom as pg                                       # noqa: E402
from vk_render import parity as P                              # noqa: E402

GEO = ("clip", "uv_attr", "uv2_attr", "vc_attr", "vpaint_attr", "vpos_attr",
       "tri_o", "tri_k", "tri_b", "tri_mat_o", "tri_mat2_o", "tri_has2_o",
       "tri_params_o", "tri_norm_o", "tri_mid_o", "tri_mat_k", "tri_cut_k",
       "tri_norm_k", "tri_mid_k", "tri_mat_b", "tri_mat2_b", "tri_has2_b",
       "tri_params_b", "tri_norm_b", "tri_mid_b")
NS_GLOBALS = ("H", "W", "S", "PROJ_NEAR", "PROJ_FAR", "MAT_FAM", "MAT_EXT2",
              "EXT2_NAMES", "EXT2_COLS", "SKY_CUBE", "SKY_LEVEL",
              "FAM_UNATTRIBUTED", "FAM_EFFECTS", "FAM_WATER_FANCY")
NS_GEO = ("textures", "FAMTEX", "T_SF_FX", "sf_fogcb", "sf_fx_flags")


@pytest.fixture(scope="module")
def dump():
    z = np.load(os.path.join(DUMP, "chunk0000.npz"), mmap_mode="r")
    g = np.load(os.path.join(DUMP, "globals.npz"), mmap_mode="r")
    if "tri_params_o" not in z.files:
        pytest.skip("dump predates the wave-2 geometry capture sites")
    return z, g


@pytest.fixture(scope="module")
def ctx():
    try:
        return vkr.Context(int(os.environ.get("VKR_DEVICE", "0")))
    except Exception as e:                                     # noqa: BLE001
        pytest.skip(f"no Vulkan device: {e}")


def make_ns(z, g):
    args = json.loads(str(g["args_json"]))
    args["vk_check"] = False
    ns = {"args": types.SimpleNamespace(**args)}
    for k in NS_GLOBALS:
        if k in g.files:
            ns[k] = np.asarray(g[k])
    for k in NS_GEO:
        if k in z.files:
            ns[k] = np.asarray(z[k])
    return ns


def make_st(ctx, z, g):
    pg.register({k: None for k in pg.PASSES}, make_ns(z, g))
    st = {"ctx": ctx, "check": True, "aov": {}}
    for k in ("mvp", "eye", "fwd", "tsec"):
        st[k] = np.asarray(z[k]) if k in z.files else None
    for k in GEO:
        if k in z.files:
            st[k] = np.asarray(z[k])
    return st


def A(z, k):
    return np.ascontiguousarray(z[k])


def n_ne(ref, got, mask=None):
    d = np.asarray(ref) != np.asarray(got)
    if mask is not None:
        m = np.asarray(mask, bool)
        d = d & m.reshape(m.shape + (1,) * (d.ndim - m.ndim))
    return int(d.sum())


def exact(st, z, names, mask=None):
    rows = []
    for k in names:
        ref, got = A(z, k), st["aov"][k]
        rows.append(P.compare(k, ref, got.reshape(ref.shape), mask=mask, tol=0))
        assert n_ne(ref, got.reshape(ref.shape), mask) == 0, k
    P.report(rows)


# ------------------------------------------------------------ isolated ----
def test_raster_and_interpolate(ctx, dump):
    z, g = dump
    st = make_st(ctx, z, g)
    pg.pass_raster(st)
    for c, max_frac in (("o", 1e-3), ("k", 3e-3), ("b", 3e-3)):
        ref, got = A(z, "rast_" + c), st["aov"]["rast_" + c]
        same = ref[..., 3] == got[..., 3]
        cov = (ref[..., 3] > 0) | (got[..., 3] > 0)
        frac = (~same).sum() / max(cov.sum(), 1)
        print(f"raster {c}: id differ {(~same).sum()} px = {frac:.4%} of covered")
        assert frac <= max_frac
        # (u, v, z/w) bit-exact wherever the triangle id agrees
        assert n_ne(ref[..., :3], got[..., :3], same & (ref[..., 3] > 0)) == 0
    # interpolate on the TORCH raster: bit-exact
    B, H, W = z["rast_o"].shape[:3]
    npix = B * H * W
    ro, to = ctx.buffer(A(z, "rast_o")), ctx.buffer(A(z, "tri_o"))
    for attr, ref in (("uv_attr", "uv_rast_o"), ("uv2_attr", "uv2_o"),
                      ("vc_attr", "vc_o"), ("vpaint_attr", "vp_o")):
        got = pg._interp(ctx, ro, A(z, attr), to, npix, (B, H, W)).numpy()
        assert n_ne(A(z, ref), got.reshape(A(z, ref).shape)) == 0, ref


def test_albedo_opaque(ctx, dump):
    z, g = dump
    st = make_st(ctx, z, g)
    pg.pass_raster(st)
    st["rast_o"] = ctx.buffer(A(z, "rast_o"))           # isolate from raster
    st["uv_o"] = ctx.buffer(A(z, "uv_o"))
    pg.pass_albedo(st)
    exact(st, z, ("alb_shade", "vp_o", "uv2_o", "vc_o", "i_o", "mid_o",
                  "depth_o", "fg_o"))
    exact(st, z, ("w_eff",), mask=A(z, "fg_o"))
    # fam_pix / own_o before surface_pbr (which leaves them alone)
    assert n_ne(A(z, "fam_pix_opaque"), st["fam_pix"].numpy()) == 0
    assert n_ne(A(z, "own_o_opaque"), st["own_o"].numpy()) == 0


def _torch_state(ctx, st, z, suffix, keys):
    for k in keys:
        st[k] = ctx.buffer(A(z, f"{k}_{suffix}"))


def test_mask_class(ctx, dump):
    z, g = dump
    st = make_st(ctx, z, g)
    pg.pass_raster(st)
    st["rast_k"], st["uv_k"] = ctx.buffer(A(z, "rast_k")), ctx.buffer(A(z, "uv_k"))
    _torch_state(ctx, st, z, "opaque",
                 ("alb", "nrm", "depth", "fg", "fam_pix", "own_o"))
    pg.pass_mask_class(st)
    exact(st, z, ("alb_mask", "nrm_mask", "depth_mask", "fg_mask",
                  "fam_pix_mask", "own_o_mask"))


def _torch_blend_families(ctx, z, called):
    """Stand-in for passes_surf.blend_families (effects + water; validated
    in test_val_surf.py): alb_b after them is torch's rgb_b / a_raw_b."""
    def blend_families(s):
        called.append(1)
        s["alb_b"] = ctx.buffer(np.ascontiguousarray(np.concatenate(
            [A(z, "rgb_b"), A(z, "a_raw_b")[..., None]], -1)))
    return blend_families


def test_blend_class(ctx, dump):
    z, g = dump
    st = make_st(ctx, z, g)
    pg.pass_raster(st)
    st["rast_b"], st["uv_b"] = ctx.buffer(A(z, "rast_b")), ctx.buffer(A(z, "uv_b"))
    st["rast_o"] = ctx.buffer(A(z, "rast_o"))
    st["uv_o"] = ctx.buffer(A(z, "uv_o"))
    pg.pass_albedo(st)
    _torch_state(ctx, st, z, "mask", ("alb", "nrm", "depth", "fg",
                                      "fam_pix", "own_o"))
    # effects + water (passes_surf.blend_families, validated in
    # test_val_surf.py) are fed torch's result here: rgb_b / a_raw_b are
    # alb_b after them; this test checks the class around them.
    called = []
    st["blend_families"] = _torch_blend_families(ctx, z, called)
    pg.pass_blend_class(st)
    assert called == [1]                     # effects/water run exactly once
    fg_b = A(z, "rast_b")[..., 3] > 0
    exact(st, z, ("vp_b",))
    exact(st, z, ("alb_b",), mask=fg_b)
    exact(st, z, ("alb_blend", "nrm_blend", "fg_blend", "fam_pix_blend",
                  "own_o_blend", "zfc"))


def test_output_tail(ctx, dump):
    z, g = dump
    st = make_st(ctx, z, g)
    B, H, W = z["fg"].shape
    st["dims"] = (B, H, W)
    ctx.timings(reset=True)
    st["composed"] = A(z, "composed")
    st["fg"] = ctx.buffer(A(z, "fg"))
    pg.pass_sky_pass(st)
    exact(st, z, ("sky", "scene_rgb"))
    st["scene_rgb"] = ctx.buffer(A(z, "scene_rgb"))
    pg.pass_hdr_store(st)
    # torch quantises the FLOAT64 composite: at an exact float32 tie between
    # two halves the f64 value decides; the f32 port cannot. Only ties differ.
    ref, got, s = A(z, "hdr"), st["aov"]["hdr"], A(z, "scene_rgb")
    bad = ref != got
    tie = (s.view(np.uint32) & 0x1FFF) == 0x1000
    print(f"hdr: {bad.sum()} elems differ, all at f32 ties: {tie[bad].all()}")
    assert tie[bad].all() and bad.mean() < 1e-4
    st["hdr"] = ctx.buffer(ref)                       # isolate tone_encode
    pg.pass_tone_encode(st)
    exact_tone(st, ref)
    st["pre_blur_u8"] = A(z, "pre_blur_u8")
    pg.pass_b3_blur(st)
    exact(st, z, ("post_blur_u8",))
    assert st["frame"].shape == (B, H, W, 3) and st["frame"].dtype == np.uint8
    for name, ms in sorted(ctx.timings(reset=True).items()):
        print(f"  gpu {name:18s} {sum(ms) / B:.3f} ms/frame ({len(ms)} calls)")


def exact_tone(st, hdr):
    """tone_encode vs torch's CURRENT arithmetic on the same hdr: since
    FIXES.md #1 the tail is float32, so the reference is
    `hdr.clamp(0, 1) ** (1 / 2.2)` on a float32 CUDA tensor (libdevice powf)
    and `(x * 255).to(uint8)`. Dumps made before that fix hold the float64
    encode and are not the reference any more."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA for torch's powf")
    h = torch.from_numpy(np.ascontiguousarray(hdr, dtype=np.float32)).cuda()
    e = h.clamp(0, 1) ** (1 / 2.2)
    u = (e * 255).to(torch.uint8)
    got_e = np.asarray(st["aov"]["encoded"]).reshape(hdr.shape)
    got_u = np.asarray(st["post_encode_u8"].numpy()
                       if hasattr(st["post_encode_u8"], "numpy")
                       else st["post_encode_u8"]).reshape(hdr.shape)
    assert n_ne(e.cpu().numpy(), got_e) == 0, "encoded"
    assert n_ne(u.cpu().numpy(), got_u) == 0, "post_encode_u8"


def test_tone_lut_matches_torch_float64():
    torch = pytest.importorskip("torch")
    lf, lu = pg.tone_lut()
    h = np.arange(pg.HALF_ONE + 1, dtype=np.uint16).view(np.float16).astype(np.float64)
    t = torch.from_numpy(h)
    if torch.cuda.is_available():
        t = t.cuda()
    e = t.clamp(0, 1) ** (1 / 2.2)
    assert (e.float().cpu().numpy() == lf).all()
    assert ((e * 255).to(torch.uint8).cpu().numpy() == lu).all()


def test_flip_rows(ctx):
    a = np.random.default_rng(0).random((2, 5, 7, 3), dtype=np.float32)
    got = pg._flip_rows(ctx, ctx.buffer(a), 2, 5, 7 * 3 * 4).numpy()
    assert (got == a[:, ::-1]).all()
    m = (np.random.default_rng(1).random((2, 6, 8)) > 0.5).astype(np.uint8)
    assert (pg._flip_rows(ctx, ctx.buffer(m), 2, 6, 8).numpy() == m[:, ::-1]).all()
    m3 = m[:, :, :7].copy()                             # row not word-aligned
    assert (pg._flip_rows(ctx, ctx.buffer(m3), 2, 6, 7).numpy() == m3[:, ::-1]).all()


# --------------------------------------------------------------- chain ----
def test_chain_on_vulkan_raster(ctx, dump):
    """raster -> albedo -> (torch surface_pbr state) mask -> blend on the
    Vulkan raster; pixels whose triangle id differs in any class are
    excluded and counted. Reports GPU ms per kernel per 960x540 frame."""
    z, g = dump
    st = make_st(ctx, z, g)
    ctx.timings(reset=True)
    pg.pass_raster(st)
    pg.pass_albedo(st)
    t = ctx.timings(reset=True)
    ids = np.ones(z["fg"].shape, bool)
    for c in "okb":
        ids &= A(z, "rast_" + c)[..., 3] == st["aov"]["rast_" + c][..., 3]
    print(f"chain: {(~ids).sum()} px excluded for raster id mismatch "
          f"({(~ids).mean():.4%})")
    for k in ("alb_shade", "uv_rast_o", "fam_pix_opaque"):
        ref = A(z, k)
        got = st["aov"].get(k, st["fam_pix"].numpy() if k == "fam_pix_opaque" else None)
        assert n_ne(ref, got.reshape(ref.shape), ids) == 0, k
    # surface_pbr is another pass: hand mask_class the torch opaque state
    # on id-equal pixels only (mask/blend read their own Vulkan rasters)
    _torch_state(ctx, st, z, "opaque", ("alb", "nrm", "depth", "fg",
                                        "fam_pix", "own_o"))
    pg.pass_mask_class(st)
    st["blend_families"] = _torch_blend_families(ctx, z, [])  # id-equal px only
    pg.pass_blend_class(st)
    t2 = ctx.timings(reset=True)
    for k in ("alb_mask", "depth_mask", "fg_mask", "alb_blend", "fg_blend",
              "nrm_blend", "fam_pix_blend", "own_o_blend"):
        ref = A(z, k)
        nd = n_ne(ref, st["aov"][k].reshape(ref.shape), ids)
        print(f"  {k:14s} differ on id-equal px: {nd}")
        assert nd == 0, k
    B = z["fg"].shape[0]
    for k, v in t2.items():
        t.setdefault(k, []).extend(v)
    for name, ms in sorted(t.items()):
        print(f"  gpu {name:18s} {sum(ms) / B:.3f} ms/frame ({len(ms)} calls)")


# ------------------------------------------- production-shaped dump ----
PROD = os.path.expanduser(os.environ.get(
    "VKR_PROD_DUMP", "~/tardigrade-render/aov/inferno_p0_ego_prodw5/"))


@pytest.mark.skipif(not os.path.isfile(os.path.join(PROD, "chunk0003.npz")),
                    reason="no production-shaped dump")
def test_prod_lod_per_frame(ctx):
    """--lod-per-frame + players (REFERENCE_DUMPS.md, `_prodw5` = after the
    FIXES.md renderer fixes incl. #6): raster/interpolate per inner chunk, and the
    tail. sky_pass uses each inner chunk's own camera (GEMM einsum for a
    batch of one); the frame-0 sky quirk is fixed (FIXES.md #2)."""
    z = np.load(os.path.join(PROD, "chunk0003.npz"), mmap_mode="r")
    g = np.load(os.path.join(PROD, "globals.npz"), mmap_mode="r")
    pg.register({k: None for k in pg.PASSES}, make_ns(z, g))
    assert pg._STATE["ns"]["args"].lod_per_frame
    for j, (c0, c1) in enumerate(np.asarray(z["world_rows"])):
        sfx = "" if j == 0 else f"@{j}"
        clip, tri = A(z, "clip" + sfx), A(z, "tri_o" + sfx)
        ref = np.asarray(z["rast_o"][c0:c1])
        got = ctx.rasterize(clip, tri, ref.shape[1], ref.shape[2]).numpy()
        same = ref[..., 3] == got[..., 3]
        assert (~same).mean() < 1e-3
        assert n_ne(ref[..., :3], got[..., :3], same) == 0
        uv = pg._interp(ctx, ctx.buffer(np.ascontiguousarray(ref)),
                        z["uv_attr" + sfx], ctx.buffer(tri),
                        ref[..., 0].size, ref.shape[:3]).numpy()
        assert n_ne(np.asarray(z["uv_rast_o"][c0:c1]),
                    uv.reshape(ref.shape[:3] + (2,))) == 0
    fg = A(z, "fg")
    B, H, W = fg.shape
    # the sky runs per INNER chunk with that chunk's own cameras, exactly as
    # torch's _post_chain does under --lod-per-frame (FIXES.md #2)
    mvp, comp = A(z, "mvp"), A(z, "composed")
    sky_ref, scene_ref = A(z, "sky"), A(z, "scene_rgb")
    for c0, c1 in np.asarray(z["world_rows"]):
        sc = {"ctx": ctx, "check": True, "aov": {}, "dims": (c1 - c0, H, W),
              "mvp": np.ascontiguousarray(mvp[c0:c1]),
              "composed": np.ascontiguousarray(comp[c0:c1]),
              "fg": ctx.buffer(np.ascontiguousarray(fg[c0:c1]))}
        pg.pass_sky_pass(sc)
        assert n_ne(sky_ref[c0:c1], np.asarray(sc["aov"]["sky"])
                    .reshape(sky_ref[c0:c1].shape)) == 0, "sky"
        assert n_ne(scene_ref[c0:c1], np.asarray(sc["aov"]["scene_rgb"])
                    .reshape(scene_ref[c0:c1].shape)) == 0, "scene_rgb"
    st = {"ctx": ctx, "check": True, "aov": {}, "dims": (B, H, W)}
    st["hdr"] = ctx.buffer(A(z, "hdr"))
    pg.pass_tone_encode(st)
    exact(st, z, ("encoded", "post_encode_u8"))
    st["pre_blur_u8"] = A(z, "pre_blur_u8")             # players drawn
    pg.pass_b3_blur(st)
    exact(st, z, ("post_blur_u8",))
