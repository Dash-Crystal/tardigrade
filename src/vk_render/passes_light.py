"""Lighting passes of the Vulkan backend (VK_PASSES in stages/81_vk_backend.py).

Two layers:

* `LightEnv` + `k_*` functions: one thin wrapper per compute kernel
  (push-constant packing, buffer order, dispatch size).  They take vkr
  Buffers or numpy/torch arrays and return vkr Buffers.  The validation
  tests (tests/test_val_light.py) call exactly these on the torch AOV
  dumps, so what is validated is what the passes run.
* `pass_*` functions with the `fn(st)` contract of VK_PASSES, registered
  by `register(VK_PASSES, G)` where `G` is the renderer's shared namespace
  (globals() of the stage files: args, SUN_COLOR, GT_CSM, PROBE_T, ...).

Per-batch state `st` (CONTRACT.md): every value is keyed by its AOV name
(src/vk_render/AOVS.md) and may be a vkr.Buffer, numpy array or torch
tensor; outputs are stored as vkr.Buffers.  When `st["aov_on"]` is true
(the driver sets it under --vk-check) every output is also downloaded into
`st["aov"][name]` so the check can compare it by name.

Inputs the lighting passes READ from earlier (non-lighting) passes, by AOV
name:  rast_o, tri_o (+ "lm_attr_used": lmattr[used], or lm_interp
directly), fg, fam_pix, depth, wpos, n_geo (dirocc_n_ref), nrm, alb,
rough, metal, ao, view, vc_o, uv_o, mid_o, own_o, unlit (optional),
env_spec (gt_spec_cube, ported by another agent), hgt (optional).
Missing inputs raise KeyError naming the pass and the key.

Pass order and what each writes (AOV names):
  lightmap_uv      lm_interp, lm_ok, lm_u, lm_v, indirect
  dirocc           zfc, dirocc_dep_rt, dirocc_occ_rt, dirocc
  ss_shadow        ss_shadow_rt, ss_shadow
  weather          wet_f0, wet_scatter; rewrites alb, nrm, rough, ao
                   (and dirocc when ao is absent) exactly as render_window
  gt_baked         baked_probe, baked_probe_w, baked, baked_occ
  gt_baked_probe   (no-op marker: gt_baked runs the probe it depends on)
  gt_csm_shadow    csm
  gt_compose       ndl, env_spec (zeros, if no pass set it), gt_rgb
  lmg_family_shade lmg_rgb, lmg_alpha  (copy of gt_rgb when LMG is not live)
  sun_specular     composed (post_chain_tail.comp: sun GGX + emissive + unlit)
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np

__all__ = ["LightEnv", "register", "LIGHT_PASSES", "build_csm_depth"]

WG = 256


# --------------------------------------------------------------- helpers ----
def _np(v):
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach()
        if str(v.dtype) == "torch.bool":
            v = v.to(dtype=__import__("torch").uint8)
        return v.cpu().numpy()
    return np.asarray(v)


def _is_buf(x):
    return hasattr(x, "_raw") and hasattr(x, "numpy")


def as_buf(ctx, x, dtype=None):
    """vkr.Buffer as-is; numpy/torch uploaded (int64 -> int32, float64 ->
    float32, bool -> uint8; byte buffers padded to a multiple of 4)."""
    if _is_buf(x):
        return x
    a = _np(x)
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    elif a.dtype == np.float64:
        a = a.astype(np.float32)
    elif a.dtype == np.int64:
        a = a.astype(np.int32)
    elif a.dtype == np.bool_:
        a = a.astype(np.uint8)
    a = np.ascontiguousarray(a)
    if not a.flags.writeable or isinstance(a, np.memmap):
        a = np.array(a)                  # nanobind wants a writable ndarray
    if a.dtype.itemsize == 1 and a.nbytes % 4:
        pad = np.zeros(a.size + (4 - a.nbytes % 4), np.uint8)
        pad[:a.size] = a.reshape(-1).view(np.uint8)
        b = ctx.buffer(pad)
        return b.view(shape=(pad.size,), dtype="uint8")
    return ctx.buffer(a)


def _groups(n):
    return (max(1, (int(n) + WG - 1) // WG), 1, 1)


def _copy_into(ctx, src, dst):
    """dst[:] = src; on the device when src is a vkr.Buffer (copy_words.comp),
    no host round trip."""
    if not _is_buf(src):
        dst.write(_np(src))
        return dst
    n = dst.nbytes // 4
    ctx.kernel("copy_words")(_groups(n),
                             [src.view(shape=(n,), dtype="uint32"),
                              dst.view(shape=(n,), dtype="uint32")],
                             struct.pack("<3I", n, 0, 0))
    return dst


def _v4(x, w=0.0):
    x = [float(t) for t in np.asarray(_np(x), dtype=np.float32).reshape(-1)]
    x = (x + [w] * 4)[:4] if len(x) < 4 else x[:4]
    return x


class _Args:
    """Uniform access to argparse.Namespace or a dict (dump args_json)."""

    def __init__(self, a):
        self._a = a

    def __getattr__(self, k):
        a = self.__dict__["_a"]
        if isinstance(a, dict):
            return a.get(k)
        return getattr(a, k, None)


class LightEnv:
    """Constants and resident pages of the lighting kernels.

    `G` is any mapping with the renderer's globals (the stage namespace, or
    globals.npz of an AOV dump); `args` an argparse.Namespace or dict.
    Large pages are uploaded once, lazily, and cached on the env.
    """

    def __init__(self, ctx, G, args=None, extra=None):
        self.ctx = ctx
        self.G = G
        if args is None:
            args = G.get("args")
            if args is None and "args_json" in G:
                args = json.loads(str(G["args_json"]))
        self.args = _Args(args)
        self.extra = dict(extra or {})     # overrides / dump-only pages
        self._bufs = {}

    # -- globals --------------------------------------------------------
    def g(self, name, default=None):
        if name in self.extra:
            return self.extra[name]
        try:
            v = self.G[name]
        except (KeyError, IndexError):
            return default
        return default if v is None else v

    def gnp(self, name, default=None):
        v = self.g(name)
        return default if v is None else _np(v)

    def gf(self, name, default=0.0):
        v = self.g(name)
        return default if v is None else float(np.asarray(_np(v)).reshape(-1)[0])

    def gi(self, name, default=-1):
        v = self.g(name)
        return default if v is None else int(np.asarray(_np(v)).reshape(-1)[0])

    def fam_names(self):
        v = self.g("FAM_NAMES")
        return [str(x) for x in (list(v) if v is not None else [])]

    def fam_index(self, name):
        n = self.fam_names()
        return n.index(name) if name in n else -1

    def buf(self, key, make):
        b = self._bufs.get(key)
        if b is None:
            b = make()
            if not _is_buf(b):
                b = as_buf(self.ctx, b)
            self._bufs[key] = b
        return b

    def dummy(self):
        return self.buf("_dummy", lambda: np.zeros(4, np.float32))

    def K(self, name):
        return self.ctx.kernel(name)


# ============================================================ kernels ======
# Each k_* takes the env, inputs (Buffers or arrays) and sizes, and returns
# output Buffer(s).  Sizes: N = B*H*W pixels.

def k_irr_mip(env, src, levels):
    """03_part.py:1327-1329: `levels` 2x2 box mips of IRRMAP (H, W, C)."""
    ctx = env.ctx
    a = src
    H, W, C = (src.shape if not _is_buf(src) else src.shape)
    b = as_buf(ctx, a, np.float32)
    for _ in range(int(levels)):
        out = ctx.empty((H // 2, W // 2, C), "float32")
        env.K("irr_mip_downsample")(_groups((H // 2) * (W // 2) * C), [b, out],
                                    struct.pack("<3i", H, W, C))
        b, H, W = out, H // 2, W // 2
    return b


def k_lm_atlas(env, lm, irr, N):
    """80_render_window.py:2443-2479 `_atlas(IRRMAP)`, nearest."""
    ctx = env.ctx
    H, W, C = irr.shape
    out = ctx.empty((N, C), "float32")
    env.K("lm_atlas")(_groups(N), [as_buf(ctx, lm), as_buf(ctx, irr), out],
                      struct.pack("<5i", N, H, W, C, int(bool(env.args.lm_flip_v))))
    return out


def k_gt_bicubic4(env, page, uv, N, bicubic=True):
    ctx = env.ctx
    H, W = page.shape[0], page.shape[1]
    C = page.shape[2] if len(page.shape) > 2 else 1
    out = ctx.empty((N, C), "float32")
    env.K("gt_bicubic4")(_groups(N), [as_buf(ctx, page, np.float32),
                                      as_buf(ctx, uv, np.float32), out],
                         struct.pack("<6i2f", N, H, W, C, int(bicubic), 0,
                                     np.float32(1.0 / W), np.float32(1.0 / H)))
    return out


def _probe_pages(env):
    PT = env.gnp("PROBE_T").astype(np.float32)

    def rot():
        r = np.zeros((PT.shape[0], 2), np.float32)
        for i, yaw in enumerate(PT[:, 28]):
            a = float(yaw) * math.pi / 180.0          # Python double, as torch
            r[i] = (math.cos(a), math.sin(a))
        return r
    pt = env.buf("PROBE_T", lambda: PT)
    pr = env.buf("probe_rot", rot)
    atl = env.buf("PROBE_ATLAS", lambda: env.gnp("PROBE_ATLAS").astype(np.float32))
    sh = env.g("GT_AMB_SH")
    sh = env.buf("GT_AMB_SH", lambda: (np.zeros((3, 4), np.float32) if sh is None
                                        else _np(sh).astype(np.float32)))
    return PT, pt, pr, atl, sh


def k_gt_baked_probe(env, wpos, normal, N):
    """72_scope.py:843-1066 gt_baked_probe -> (irr (N,3), W (N))."""
    ctx = env.ctx
    PT, pt, pr, atl, sh = _probe_pages(env)
    D, Hh, Ww = atl.shape[0], atl.shape[1], atl.shape[2]
    out_irr = ctx.empty((N, 3), "float32")
    out_w = ctx.empty((N,), "float32")
    S = np.float32(env.gf("S", 0.0254))
    inv_S = np.float32(np.float32(1.0) / S)
    nearest = int(str(env.args.probe_filter) == "nearest")
    env.K("gt_baked_probe")(
        _groups(N), [as_buf(ctx, wpos), as_buf(ctx, normal), pt, pr, atl, sh,
                     out_irr, out_w],
        struct.pack("<6ifi", N, PT.shape[0], D, Hh, Ww, env.gi("PROBE_BAND"),
                    float(inv_S), nearest))
    return out_irr, out_w


def lm_occ_page(env):
    """GT_LM_OCC: (Ho, Wo, 4) uint8 page (kept as bytes, /255 in-kernel,
    4x less VRAM) or float32 if the source is float.  Returns (buf, Ho, Wo, u8)."""
    def make():
        p = env.g("GT_LM_OCC_U8")
        src = env.args.gt_lm_occlusion
        if p is None and isinstance(src, str) and src.endswith(".npy"):
            q = np.load(src, mmap_mode="r")
            if q.dtype == np.uint8:          # bytes; /255 in-kernel, 4x less VRAM
                p = q
        if p is None:
            p = env.g("GT_LM_OCC")
        if p is None:
            return None
        return _np(p)
    key = "GT_LM_OCC"
    if key not in env._bufs:
        p = make()
        if p is None:
            env._bufs[key] = (None, 0, 0, 0)
        else:
            u8 = p.dtype == np.uint8
            b = as_buf(env.ctx, p if u8 else p.astype(np.float32))
            env._bufs[key] = (b, int(p.shape[0]), int(p.shape[1]), int(u8))
    return env._bufs[key]


def k_gt_baked(env, lm, probe_irr, irrmap, N, mode=0):
    """50_lighting_csm.py:1312-1371 gt_baked (+72_scope gt_baked_lightmap).
    -> (irr (N,3), occ (N,4), lmuv (N,2))."""
    ctx = env.ctx
    Hi, Wi = irrmap.shape[0], irrmap.shape[1]
    occ, Ho, Wo, u8 = lm_occ_page(env)
    q = int(env.args.shader_quality or 0)
    bic = int(q != 0 and str(env.args.gt_lm_bicubic) == "on")
    out_irr = ctx.empty((N, 3), "float32")
    out_occ = ctx.empty((N, 4), "float32")
    out_uv = ctx.empty((N, 2), "float32")
    env.K("gt_baked")(
        _groups(N), [as_buf(ctx, lm), as_buf(ctx, irrmap),
                     occ if occ is not None else env.dummy(),
                     as_buf(ctx, probe_irr) if probe_irr is not None else env.dummy(),
                     out_irr, out_occ, out_uv],
        struct.pack("<8i2ffii", N, int(mode), Hi, Wi, Ho, Wo,
                    int(occ is not None), bic,
                    np.float32(1.0 / max(Wo, 1)), np.float32(1.0 / max(Ho, 1)),
                    np.float32(env.gf("LM_OK_T", 0.999)),
                    int(bool(env.args.lm_flip_v)), u8))
    return out_irr, out_occ, out_uv


def csm_mats(env):
    m = env.g("GT_CSM")
    if m is not None and len(m):
        mats = np.stack([_np(a).astype(np.float32) for a, _ in m])
        ext = [float(_np(e)) if not isinstance(e, (int, float)) else float(e)
               for _, e in m]
        return mats, ext
    mats, ext = [], []
    i = 0
    while env.g(f"GT_CSM_MVP{i}") is not None:
        mats.append(env.gnp(f"GT_CSM_MVP{i}").astype(np.float32))
        ext.append(env.gf(f"GT_CSM_EXT{i}"))
        i += 1
    return (np.stack(mats) if mats else None), ext


def k_gt_csm_shadow(env, wpos, eye, B, H, W, depth=None):
    """50_lighting_csm.py:441-583 gt_csm_shadow -> (B,H,W).  `depth` = a
    (C,res,res) GT_CSM_DEPTH Buffer (default: the env's)."""
    ctx = env.ctx
    N = B * H * W
    mats, ext = csm_mats(env)
    if mats is None:
        out = ctx.buffer(np.ones((B, H, W), np.float32))
        return out
    C = mats.shape[0]
    if depth is None:
        depth = env.buf("GT_CSM_DEPTH",
                        lambda: env.gnp("GT_CSM_DEPTH").astype(np.float32))
    res = int(depth.shape[-1])
    a = env.args
    pw = list(a.gt_pcf_weights or (0.0625, 0.125, 0.25))
    m17, m18 = a.gt_csm_fade
    df = a.gt_csm_distance_fade or (-19.0, 0.008219 / _pyfloat(env, "S", 0.0254))
    sx = np.float32(1.0 / max(res - 1, 1))
    has_eye = eye is not None
    push = struct.pack(
        "<16f2I5i",
        *(ext + [1.0] * 4)[:4], *pw[:3], 0.0,
        float(m17), float(m18), float(a.gt_csm_bias), float(sx),
        float(df[0]), float(df[1]), 0.0, 0.0,
        N, H * W, C, res, int(a.shader_quality or 0),
        int(bool(a.gt_pcf_early_out)), int(has_eye))
    out = ctx.empty((B, H, W), "float32")
    env.K("gt_csm_shadow")(
        _groups(N), [as_buf(ctx, wpos), as_buf(ctx, eye) if has_eye else env.dummy(),
                     env.buf("csm_mats", lambda: mats), depth, out], push)
    return out


def k_gt_direct(env, normal, view, f0, rough, atten, N):
    ctx = env.ctx
    diff = ctx.empty((N, 3), "float32")
    spec = ctx.empty((N, 3), "float32")
    env.K("gt_direct")(_groups(N), [as_buf(ctx, x) for x in
                                    (normal, view, f0, rough, atten)] + [diff, spec],
                       struct.pack("<12fIi", *_v4(env.g("sun_dir")),
                                   *_v4(env.g("SUN_COLOR")),
                                   *_v4(env.g("SUN_AMBIENT")), N,
                                   int(env.args.shader_quality or 0)))
    return diff, spec


def dfg_lut(env):
    def make():
        v = env.g("GT_DFG_LUT")
        if v is None:
            v = env.g("gt_dfg_lut")
        if v is None and callable(env.g("_gt_build_dfg_lut")):
            # renderer namespace: build it with torch's own builder once
            # (setup, not per frame) so the table is torch's bit for bit
            v = env.g("_gt_build_dfg_lut")()
            try:
                env.G["GT_DFG_LUT"] = v
            except TypeError:
                pass
        if v is None:
            raise KeyError("gt_compose needs GT_DFG_LUT (64,64,2): the torch "
                           "_gt_build_dfg_lut() table (run gt_env_brdf once or "
                           "load the dumped gt_dfg_lut)")
        return _np(v).astype(np.float32)
    return env.buf("GT_DFG_LUT", make)


def k_gt_compose(env, albedo, normal, view, rough, metal, b_irr, b_occ,
                 dirocc, csm, env_spec, N, ao=None, ss=None, shadow=None):
    """17_part.py:3-84 (q1) + 40_post_chain.py prologue -> rgb (N,3)."""
    ctx = env.ctx
    lut = dfg_lut(env)
    alb_c = int(albedo.shape[-1])
    a = env.args
    flags = 0
    if ao is not None and env.g("AO_PAGES", True) is not None \
            and str(a.ao_page_product) != "off":
        flags |= 1
    if ss is not None:
        flags |= 2
    if shadow is not None:
        flags |= 4
    if a.gt_lm_tint:
        flags |= 8
    d = env.dummy()
    out = ctx.empty((N, 3), "float32")
    env.K("gt_compose")(
        _groups(N),
        [as_buf(ctx, albedo), as_buf(ctx, normal), as_buf(ctx, view),
         as_buf(ctx, rough), as_buf(ctx, metal), as_buf(ctx, b_irr),
         as_buf(ctx, b_occ), as_buf(ctx, dirocc),
         as_buf(ctx, ao) if flags & 1 else d, as_buf(ctx, csm),
         as_buf(ctx, ss) if flags & 2 else d,
         as_buf(ctx, shadow) if flags & 4 else d,
         as_buf(ctx, env_spec), lut, out],
        struct.pack("<16f2I2iI", *_v4(env.g("sun_dir")), *_v4(env.g("SUN_COLOR")),
                    *_v4(env.g("SUN_AMBIENT")),
                    *_v4(a.gt_sun_occ_mask or (1, 0, 0, 0)),
                    N, alb_c, lut.shape[1], lut.shape[0], flags))
    return out


def k_post_chain_ndl(env, normal, N, wet_scatter=None, ss=None):
    """40_post_chain.py:41-126 ndl (post_chain_ndl.comp, kernel wave 2)."""
    ctx = env.ctx
    out = ctx.empty((N,), "float32")
    flags = (1 if wet_scatter is not None else 0) | (2 if ss is not None else 0)
    d = env.dummy()
    env.K("post_chain_ndl")(_groups(N), [as_buf(ctx, normal),
                                         as_buf(ctx, wet_scatter) if flags & 1 else d,
                                         as_buf(ctx, ss) if flags & 2 else d, out],
                            struct.pack("<4f2I", *_v4(env.g("sun_dir")), N, flags))
    return out


def k_gt_spec_cube(env, N):
    """gt_spec_cube in production (CUBE/SH None): zeros (gt_spec_cube.comp)."""
    if env.g("CUBE") is not None or env.g("SH") is not None:
        raise SystemExit("REFUSED: vk gt_spec_cube ports only CUBE=SH=None")
    out = env.ctx.empty((N, 3), "float32")
    env.K("gt_spec_cube")(_groups(3 * N), [out], struct.pack("<I", 3 * N))
    return out


def k_post_chain_tail(env, rgb, albedo, normal, view, rough, metal, ndl, N,
                      wet_f0=None, pbr_mask=None, emis=None, unlit=None):
    """40_post_chain.py:765-839 (post_chain_tail.comp): legacy sun GGX lobe
    + emissive + unlit mix; rgb in/out (lmg_rgb -> composed)."""
    ctx = env.ctx
    flags = ((1 if wet_f0 is not None else 0) | (2 if pbr_mask is not None else 0)
             | (4 if emis is not None else 0) | (8 if unlit is not None else 0)
             | (16 if view is not None else 0))
    d = env.dummy()
    rgb = as_buf(ctx, rgb)
    env.K("post_chain_tail")(
        _groups(N),
        [rgb, as_buf(ctx, albedo), as_buf(ctx, normal),
         as_buf(ctx, view) if view is not None else d,
         as_buf(ctx, rough), as_buf(ctx, metal), as_buf(ctx, ndl),
         as_buf(ctx, wet_f0) if flags & 1 else d,
         as_buf(ctx, pbr_mask, np.uint8) if flags & 2 else d,
         as_buf(ctx, emis) if flags & 4 else d,
         as_buf(ctx, unlit) if flags & 8 else d],
        struct.pack("<8f3I3f", *_v4(env.g("sun_dir")), *_v4(env.g("SUN_COLOR")),
                    N, int(albedo.shape[-1]), flags,
                    env.gf("SUN_ANGULAR_W", 0.04), float(env.args.spec_gain or 1.0),
                    float(env.args.emissive_gain if env.args.emissive_gain is not None else 1.0)))
    return rgb


def lmg_tables(env):
    """Per-material tables lmg_family_shade reads (or None when absent)."""
    EXT2 = env.g("EXT2")
    if EXT2 is None and env.g("EXT2_NAMES") is not None:
        EXT2 = dict(zip([str(x) for x in env.gnp("EXT2_NAMES")],
                        [int(x) for x in env.gnp("EXT2_COLS")]))
    X = env.gnp("MAT_EXT2")
    M = X.shape[0]
    cols = []
    for k in ("lmg_metalness", "lmg_vcol_opacity_scale", "has_l1ao",
              "lmg_normalmap_strength"):
        cols.append(X[:, EXT2[k]] if (EXT2 and k in EXT2)
                    else np.zeros(M, np.float32))
    mat_lmg = np.stack(cols, -1).astype(np.float32)
    ct = env.gnp("MAT_CTINT2")
    ct = np.ones((M, 3), np.float32) if ct is None else ct.astype(np.float32)
    return mat_lmg, ct


def k_lmg_family_shade(env, rgb, albedo, mid, uv, ndl, baked, fg, N,
                       vcol=None, ssao=None, ao=None):
    """52_lightmap_shading.py:152-240; rgb in/out.  -> (rgb, alpha)."""
    ctx = env.ctx
    mat_lmg, ct = env.buf("lmg_tab", lambda: lmg_tables(env)[0]), \
        env.buf("lmg_ct", lambda: lmg_tables(env)[1])
    famtex = env.g("FAMTEX")
    TF = int(famtex.shape[1]) if famtex is not None else 1
    l1ao, l1nr = env.g("T_L1AO"), env.g("T_L1NR")
    flags = ((1 if vcol is not None else 0) | (2 if ssao is not None else 0)
             | (4 if ao is not None else 0)
             | (8 if (l1ao is not None and famtex is not None) else 0)
             | (16 if (l1nr is not None and famtex is not None) else 0))
    d = env.dummy()
    i32 = np.int32
    rgb = as_buf(ctx, rgb)
    alpha = ctx.empty((N,), "float32")
    env.K("lmg_family_shade")(
        _groups(N),
        [rgb, alpha, as_buf(ctx, albedo), as_buf(ctx, mid, i32),
         env.buf("MAT_FAM", lambda: env.gnp("MAT_FAM").astype(i32)), ct, mat_lmg,
         env.buf("T_L1AO", lambda: _np(l1ao).astype(i32)) if flags & 8 else d,
         env.buf("T_L1NR", lambda: _np(l1nr).astype(i32)) if flags & 16 else d,
         env.buf("FAMTEX", lambda: _np(famtex)) if flags & 24 else d,
         as_buf(ctx, uv), as_buf(ctx, vcol) if flags & 1 else d,
         as_buf(ctx, ndl), as_buf(ctx, baked),
         as_buf(ctx, ssao) if flags & 2 else d, as_buf(ctx, ao) if flags & 4 else d,
         as_buf(ctx, fg, np.uint8)],
        struct.pack("<8f2I4iI", *_v4(env.g("SUN_COLOR")), *_v4(env.g("SUN_AMBIENT")),
                    N, int(albedo.shape[-1]), TF,
                    env.gi("FAM_LIGHTMAPPEDGENERIC"), env.gi("FAM_IMPORTED"),
                    env.gi("FAM_GENERIC"), flags))
    return rgb, alpha


# -- screen-space ----------------------------------------------------------
def _pyfloat(env, name, default):
    """A renderer Python-float constant.  The torch code does its p22/p23
    arithmetic in DOUBLE from the Python floats PROJ_NEAR/PROJ_FAR; a dump
    stores them as float32, so recover the double from the shortest repr
    (0.05f -> 0.05)."""
    v = env.g(name)
    if v is None:
        return float(default)
    if isinstance(v, float):
        return v
    return float(str(np.float32(np.asarray(_np(v)).reshape(-1)[0])))


def _p22_p23(env):
    n, f = _pyfloat(env, "PROJ_NEAR", 0.05), _pyfloat(env, "PROJ_FAR", 800.0)
    p22 = -(f + n) / (f - n)
    p23 = -2.0 * f * n / (f - n)
    return p22, p23


def k_frag_depth(env, depth, fg, N):
    ctx = env.ctx
    out = ctx.empty(depth.shape, "float32")
    env.K("frag_depth")(_groups(N), [as_buf(ctx, depth), as_buf(ctx, fg, np.uint8), out],
                        struct.pack("<I", N))
    return out


def k_ss_shadow_target(env, wpos, zfc, fg, mvp, B, H, W):
    ctx = env.ctx
    a = env.args
    S = env.gi("SS_S", 1)
    SH, SW = env.gi("SS_H", H), env.gi("SS_W", W)
    nst = max(1, int(a.ss_shadow_steps))
    steps = np.array([a.ss_shadow_len * k / nst for k in range(1, nst + 1)],
                     np.float64).astype(np.float32)
    p22, p23 = _p22_p23(env)
    rt = ctx.empty((B, SH, SW, 4), "float32")
    env.K("ss_shadow_target")(
        _groups(B * SH * SW),
        [as_buf(ctx, wpos), as_buf(ctx, zfc), as_buf(ctx, fg, np.uint8),
         as_buf(ctx, mvp, np.float32), as_buf(ctx, steps), rt],
        struct.pack("<4f7I4f", *_v4(env.g("sun_dir")), B, H, W, S, SH, SW, nst,
                    np.float32(2.0 / p23), np.float32((p22 - 1.0) / p23),
                    float(a.ss_shadow_bias), float(a.ss_shadow_thickness)))
    return rt


def k_ss_shadow_read(env, rt, B, H, W):
    ctx = env.ctx
    SH, SW = rt.shape[1], rt.shape[2]
    inv = env.gnp("RTV_INVVP")
    if inv is None:
        inv = np.array([1.0 / W, 1.0 / H], np.float32)
    out = ctx.empty((B, H, W), "float32")
    env.K("ss_shadow_read")(_groups(B * H * W), [as_buf(ctx, rt), out],
                            struct.pack("<5I2f", B, H, W, SH, SW,
                                        float(inv[0]), float(inv[1])))
    return out


def k_dirocc_depth_target(env, zfc, B, H, W):
    ctx = env.ctx
    S = env.gi("DIROCC_S", 2)
    DH, DW = env.gi("DIROCC_H", -(-H // S)), env.gi("DIROCC_W", -(-W // S))
    out = ctx.empty((B, DH, DW), "float32")
    env.K("dirocc_depth_target")(_groups(B * DH * DW), [as_buf(ctx, zfc), out],
                                 struct.pack("<6I", B, H, W, S, DH, DW))
    return out


def aoproxy_arrays(proxies):
    """AOPROXY_SET dict -> (spheres (NS,4) [c, rad^2 in double], boxes (NB,8))."""
    sph = np.array([list(p["center"]) + [float(p.get("radius", 1.0)) ** 2]
                    for p in proxies.get("spheres", [])],
                   np.float64).reshape(-1, 4).astype(np.float32)
    box = np.array([list(p["center"]) + [0.0] + list(p["ext"]) + [0.0]
                    for p in proxies.get("boxes", [])],
                   np.float64).reshape(-1, 8).astype(np.float32)
    return sph, box


def k_aoproxy_splat(env, zfc, wpos, eye, fwd, sph, box, B, H, W, basis=None):
    ctx = env.ctx
    S = env.gi("DIROCC_S", 2)
    DH, DW = env.gi("DIROCC_H", -(-H // S)), env.gi("DIROCC_W", -(-W // S))
    p22, _ = _p22_p23(env)
    bas = basis if basis is not None else env.gnp("DIROCC_B")
    out = ctx.empty((B, DH, DW, 4), "float32")
    sph = np.asarray(sph, np.float32).reshape(-1, 4)
    box = np.asarray(box, np.float32).reshape(-1, 8)
    env.K("aoproxy_splat")(
        _groups(B * DH * DW),
        [as_buf(ctx, zfc), as_buf(ctx, wpos), as_buf(ctx, eye, np.float32),
         as_buf(ctx, fwd, np.float32),
         as_buf(ctx, sph if len(sph) else np.zeros((1, 4), np.float32)),
         as_buf(ctx, box if len(box) else np.zeros((1, 8), np.float32)),
         as_buf(ctx, np.asarray(_np(bas), np.float32)), out],
        struct.pack("<9I2f", B, H, W, S, DH, DW, len(sph), len(box), 1,
                    np.float32((p22 - 1.0) / 2.0), np.float32(math.pi)))
    return out


def k_dirocc_resolve(env, occ, dep, zfc, n_ref, fg, fam_pix, B, H, W):
    ctx = env.ctx
    DH, DW = occ.shape[1], occ.shape[2]
    consts = env.buf("dirocc_consts", lambda: np.concatenate(
        [env.gnp("DIROCC_VW").reshape(-1), env.gnp("DIROCC_BT").reshape(-1),
         env.gnp("DIROCC_B").reshape(-1)]).astype(np.float32))
    fam_on = fam_pix is not None
    m15 = env.gnp("RTV_M15")
    m15 = np.float32(1.0 / env.gi("DIROCC_S", 2)) if m15 is None else np.float32(m15)
    out = ctx.empty((B, H, W), "float32")
    env.K("dirocc_resolve")(
        _groups(B * H * W),
        [as_buf(ctx, occ), as_buf(ctx, dep), as_buf(ctx, zfc), as_buf(ctx, n_ref),
         as_buf(ctx, fg, np.uint8), consts,
         as_buf(ctx, fam_pix, np.int32) if fam_on else env.dummy(), out],
        struct.pack("<5I2fI2i", B, H, W, DH, DW, float(m15),
                    float(env.args.dirocc_eps), int(fam_on),
                    env.gi("FAM_OVERLAY", -1), env.fam_index("csgo_glass.vfx")))
    return out


def ripple(env):
    return env.buf("RIPPLE", lambda: env.gnp("RIPPLE").astype(np.float32))


def weather_refuse(env):
    a = env.args
    if float(a.weather_wind or 0) > 0 and float(a.weather_flow_strength or 0) > 0:
        raise SystemExit("REFUSED: vk weather_wet does not port the wind/flow "
                         "branch (--weather-wind > 0); see KERNELS.md")
    if float(a.weather_ripple_strength or 0) * float(a.weather_rain or 0) ** 2 > 0:
        raise SystemExit("REFUSED: vk weather_wet does not port the rain-ring "
                         "branch (--weather-rain > 0); see KERNELS.md")


def k_weather_wet(env, wpos, n_ref, vc, hgt, ao, rough, alb, fg, fam_pix,
                  nrm_shade, dirocc, B, H, W, dirocc_mul=False, rip=None):
    """Pass 1 + pass 2 of weather_wet with render_window's _h116 select.
    -> dict(alb, nrm, ao, f0, sc, rough); dirocc multiplied in place when
    dirocc_mul."""
    weather_refuse(env)
    ctx = env.ctx
    a = env.args
    N = B * H * W
    vc_ch = int(vc.shape[-1])
    wet = min(max(float(a.weather_wetness), 0.0), 1.0)
    snowcut = 1.0 - min(max(float(a.weather_snow) - 0.5, 0.0), 1.0) * 2.0
    base_max = min(wet, snowcut)
    edge = max(0.001, float(a.weather_edge))
    f0w = float(a.weather_f0)
    gate_on = not (int(a.weather_enable if a.weather_enable is not None else 1) == 0
                   or (float(a.weather_wet_strength) + float(a.weather_cover_strength)) <= 0.0)
    fam_on = fam_pix is not None
    flags = int(gate_on) | (2 if fam_on else 0) | (4 if dirocc_mul else 0)
    S = np.float32(env.gf("S", 0.0254))
    fe_b = env.fam_index("csgo_environment_blend.vfx")
    fe = env.fam_index("csgo_environment.vfx")
    o = {k: ctx.empty(s, "float32") for k, s in (
        ("alb", (B, H, W, 4)), ("nrm", (B, H, W, 3)), ("ao", (B, H, W)),
        ("f0", (B, H, W)), ("sc", (B, H, W)), ("nwet", (B, H, W, 3)),
        ("wscr", (B, H, W, 2)), ("rough", (B, H, W)))}
    rip = ripple(env) if rip is None else as_buf(ctx, rip, np.float32)
    rough_b = as_buf(ctx, rough)
    fam_b = as_buf(ctx, fam_pix, np.int32) if fam_on else env.dummy()
    env.K("weather_wet")(
        _groups(N),
        [as_buf(ctx, wpos), as_buf(ctx, n_ref), as_buf(ctx, vc), as_buf(ctx, hgt),
         as_buf(ctx, ao), rough_b, as_buf(ctx, alb), as_buf(ctx, fg, np.uint8),
         rip, fam_b, as_buf(ctx, nrm_shade), o["alb"], o["nrm"], o["ao"], o["f0"],
         o["sc"], o["nwet"], as_buf(ctx, dirocc) if dirocc is not None else env.dummy(),
         o["wscr"]],
        struct.pack("<4f4I13f2i", *_v4(env.g("WEATHER_TINT")), N, vc_ch,
                    int(rip.shape[0]), flags, float(np.float32(1.0) / S),
                    base_max, float(a.weather_height_offset), edge,
                    float(np.float32(edge * 2.0)), float(a.weather_damp_strength),
                    float(a.weather_wet_strength), float(a.weather_drip_offset),
                    float(a.weather_drip_strength), float(a.weather_cover_strength),
                    1.0 - min(1.0, max(0.0, float(a.weather_snow) * 2.0)), f0w,
                    float(np.float32(0.0350000001490116119384765625 - f0w)),
                    fe_b, fe))
    env.K("weather_wet_fwidth")(
        _groups(N), [o["nwet"], rough_b, o["wscr"], fam_b, o["rough"]],
        struct.pack("<4If2i", B, H, W, flags, float(a.weather_rough_wet), fe_b, fe))
    return o


# ------------------------------------------------------- CSM depth raster --
def csm_clip(vertices_h, mat):
    """clip = (mat @ vertices_h.T).T exactly as torch computes it (cuBLAS)
    when torch+CUDA is available, else numpy float32."""
    try:
        import torch
        if torch.is_tensor(vertices_h) or torch.cuda.is_available():
            v = vertices_h if torch.is_tensor(vertices_h) else \
                torch.from_numpy(np.ascontiguousarray(vertices_h)).cuda()
            m = mat if torch.is_tensor(mat) else torch.from_numpy(mat).to(v.device)
            return (m @ v.T).T.contiguous()
    except ImportError:
        pass
    return (np.asarray(mat, np.float32) @ np.asarray(vertices_h, np.float32).T).T


def build_csm_depth(env, vertices_h, f_use, bias_cls, mats, res, bias_pass,
                    bias_mat, disable_depth_bias=False):
    """gt_build_csm's depth-only pass (50_lighting_csm.py:300-354) on the vkr
    raster: Context.rasterize (nvdiffrast semantics) per cascade, then
    csm_bias.comp.  Returns a (C,res,res) float32 Buffer (GT_CSM_DEPTH)."""
    ctx = env.ctx
    C = len(mats)
    tri = as_buf(ctx, np.asarray(_np(f_use), np.int32))
    cls = as_buf(ctx, np.asarray(_np(bias_cls), np.uint8))
    db, ss, cl = [float(x) for x in bias_mat]
    unit = 1.0 / (1 << 24)
    out = ctx.empty((C, res, res), "float32")
    for i in range(C):
        clip = _np(csm_clip(vertices_h, mats[i])).astype(np.float32)
        rast = ctx.rasterize(clip[None], tri, res, res)
        dst = ctx.empty((res, res), "float32")
        env.K("csm_bias")(_groups(res * res), [rast, cls, dst],
                          struct.pack("<2I4f", res, int(not disable_depth_bias),
                                      float(bias_pass), float(np.float32(db * unit)),
                                      float(ss), float(cl)))
        out.write(dst.numpy(), i * res * res * 4)
        del rast
    return out


# ================================================================ passes ====
def _get(st, key, who):
    if key not in st or st[key] is None:
        raise KeyError(f"vk pass {who!r} needs st[{key!r}] (an earlier pass "
                       f"must produce it; see passes_light.py docstring)")
    return st[key]


def _opt(st, key):
    v = st.get(key)
    return v


def _put(st, name, buf, shape=None):
    if shape is not None and _is_buf(buf) and tuple(buf.shape) != tuple(shape):
        buf = buf.view(shape=shape)
    st[name] = buf
    if st.get("aov_on"):
        st.setdefault("aov", {})[name] = buf.numpy() if _is_buf(buf) else _np(buf)


def _dims(st):
    fg = st.get("fg")
    if fg is None:
        fg = st.get("fg_o")
    B, H, W = (int(s) for s in fg.shape[:3])
    return B, H, W


class _Passes:
    def __init__(self, G):
        self.G = G
        self.env = None

    def E(self, st):
        if self.env is None or self.env.ctx is not st["ctx"]:
            self.env = LightEnv(st["ctx"], self.G)
        if "aov_on" not in st:              # --vk-check compares st["aov"]
            st["aov_on"] = bool(self.env.args.vk_check)
        return self.env

    # ---------------------------------------------------- lightmap_uv ----
    def lightmap_uv(self, st):
        env = self.E(st)
        B, H, W = _dims(st)
        N = B * H * W
        lm = st.get("lm_interp")
        if lm is None:
            attr = _get(st, "lm_attr_used", "lightmap_uv")
            rast = _get(st, "rast_o", "lightmap_uv")
            tri = _get(st, "tri_o", "lightmap_uv")
            ctx = env.ctx
            lm = ctx.empty((B, H, W, 3), "float32")
            attr = as_buf(ctx, attr, np.float32)
            env.K("interpolate")(_groups(N), [as_buf(ctx, rast), attr,
                                              as_buf(ctx, tri, np.int32), lm],
                                 struct.pack("<2I", N, 3))
            _put(st, "lm_interp", lm)
        irr = env.buf("IRRMAP", lambda: env.gnp("IRRMAP").astype(np.float32))
        _put(st, "indirect", k_lm_atlas(env, lm, irr, N), (B, H, W, 3))

    # --------------------------------------------------------- dirocc ----
    def dirocc(self, st):
        env = self.E(st)
        B, H, W = _dims(st)
        N = B * H * W
        fg = _get(st, "fg", "dirocc")
        zfc = k_frag_depth(env, _get(st, "depth", "dirocc"), fg, N)
        _put(st, "zfc", zfc, (B, H, W))
        if not env.args.dirocc:
            return
        if not env.args.aoproxy_splat:
            raise SystemExit("REFUSED: vk dirocc ports only --aoproxy-splat 1")
        wpos = _get(st, "wpos", "dirocc")
        ap = env.g("AOPROXY_SET")
        if ap is None:
            fn = env.g("_aoproxy_set_for")
            ap = fn(st["wpos_torch"]) if (fn and "wpos_torch" in st) else None
        if ap is None:
            raise KeyError("dirocc needs AOPROXY_SET (built by torch "
                           "_aoproxy_set_for from the first chunk's wpos)")
        sph, box = aoproxy_arrays(ap)
        basis = ap.get("basis")
        eye, fwd = _np(st["eye"]), _np(st["fwd"])
        occ = k_aoproxy_splat(env, zfc, wpos, eye, fwd, sph, box, B, H, W,
                              None if basis is None else np.asarray(basis, np.float32))
        dep = k_dirocc_depth_target(env, zfc, B, H, W)
        n_ref = st.get("n_geo") if st.get("n_geo") is not None else _get(st, "nrm", "dirocc")
        _put(st, "dirocc_occ_rt", occ)
        _put(st, "dirocc_dep_rt", dep)
        _put(st, "dirocc", k_dirocc_resolve(env, occ, dep, zfc, n_ref, fg,
                                            st.get("fam_pix"), B, H, W))

    # ------------------------------------------------------ ss_shadow ----
    def ss_shadow(self, st):
        env = self.E(st)
        if not env.args.ss_shadow:
            return
        B, H, W = _dims(st)
        rt = k_ss_shadow_target(env, _get(st, "wpos", "ss_shadow"),
                                _get(st, "zfc", "ss_shadow"), st["fg"],
                                _np(st["mvp"]).astype(np.float32), B, H, W)
        _put(st, "ss_shadow_rt", rt)
        _put(st, "ss_shadow", k_ss_shadow_read(env, rt, B, H, W))

    # -------------------------------------------------------- weather ----
    def weather(self, st):
        env = self.E(st)
        if not env.args.weather or env.g("RIPPLE") is None:
            return
        B, H, W = _dims(st)
        ctx = env.ctx
        fam = st.get("fam_pix")
        if fam is None:
            fn = env.g("_weather_needs_famside")
            if fn:
                fn()
            return
        hgt = st.get("hgt")
        if hgt is None:
            hgt = np.full((B, H, W), 0.5, np.float32)
        ao_in = st.get("ao")
        rough = st.get("rough")
        rgh_in = rough if rough is not None else \
            np.full((B, H, W), float(env.args.roughness), np.float32)
        nrm = _get(st, "nrm", "weather")
        n_ref = st.get("n_geo") if st.get("n_geo") is not None else nrm
        vc = _get(st, "vc_o", "weather")
        dir_mul = ao_in is None and bool(env.args.dirocc) and st.get("dirocc") is not None
        o = k_weather_wet(env, _get(st, "wpos", "weather"), n_ref, vc, hgt,
                          ao_in if ao_in is not None else np.ones((B, H, W), np.float32),
                          rgh_in, _get(st, "alb", "weather"), st["fg"], fam, nrm,
                          st.get("dirocc") if dir_mul else None, B, H, W,
                          dirocc_mul=dir_mul)
        _put(st, "wet_f0", o["f0"])
        _put(st, "wet_scatter", o["sc"])
        st["alb"], st["nrm"] = o["alb"], o["nrm"]
        if rough is not None:
            st["rough"] = o["rough"]
        if ao_in is not None:
            st["ao"] = o["ao"]
        del ctx

    # ------------------------------------------------------- gt_baked ----
    def gt_baked(self, st):
        env = self.E(st)
        if not env.args.gt_lighting:
            return
        B, H, W = _dims(st)
        N = B * H * W
        lm = st.get("lm_interp")
        mode = _baked_mode(env, lm)
        pirr = None
        if mode != 1:
            pirr, pw = k_gt_baked_probe(env, _get(st, "wpos", "gt_baked"),
                                        _get(st, "nrm", "gt_baked"), N)
            _put(st, "baked_probe", pirr, (B, H, W, 3))
            _put(st, "baked_probe_w", pw, (B, H, W))
        if mode == 2:
            irr, occ = pirr, env.ctx.zeros((B, H, W, 4), "float32")
        else:
            irrmap = env.buf("IRRMAP", lambda: env.gnp("IRRMAP").astype(np.float32))
            irr, occ, uv = k_gt_baked(env, lm, pirr, irrmap, N, mode)
        _put(st, "baked", irr, (B, H, W, 3))
        _put(st, "baked_occ", occ, (B, H, W, 4))

    def gt_baked_probe(self, st):
        """No-op marker: gt_baked (which runs first in VK_PASSES and needs
        the probe irradiance for its auto select) already ran it."""
        return None

    # -------------------------------------------------- gt_csm_shadow ----
    def gt_csm_shadow(self, st):
        env = self.E(st)
        if not env.args.gt_lighting:
            return
        B, H, W = _dims(st)
        _put(st, "csm", k_gt_csm_shadow(env, _get(st, "wpos", "gt_csm_shadow"),
                                        _np(st["eye"]).astype(np.float32), B, H, W))

    # ----------------------------------------------------- gt_compose ----
    def gt_compose(self, st):
        env = self.E(st)
        B, H, W = _dims(st)
        N = B * H * W
        ndl = k_post_chain_ndl(env, _get(st, "nrm", "gt_compose"), N,
                               st.get("wet_scatter"), st.get("ss_shadow"))
        _put(st, "ndl", ndl, (B, H, W))
        if not env.args.gt_lighting:
            raise SystemExit("REFUSED: vk gt_compose ports only --gt-lighting 1")
        alb = _get(st, "alb", "gt_compose")
        rough = st.get("rough")
        if rough is None:
            rough = np.full((B, H, W), float(env.args.roughness), np.float32)
        metal = st.get("metal")
        if metal is None:
            metal = np.zeros((B, H, W), np.float32)
        view = _get(st, "view", "gt_compose")
        dirocc = st.get("dirocc")
        if dirocc is None:
            raise SystemExit("REFUSED: vk gt_compose ports only the --dirocc gao")
        env_spec = st.get("env_spec")
        if env_spec is None:
            env_spec = k_gt_spec_cube(env, N)
            _put(st, "env_spec", env_spec, (B, H, W, 3))
        rgb = k_gt_compose(env, alb, st["nrm"], view, rough, metal,
                           _get(st, "baked", "gt_compose"), st["baked_occ"],
                           dirocc, _get(st, "csm", "gt_compose"),
                           env_spec, N,
                           ao=st.get("ao"), ss=st.get("ss_shadow"))
        _put(st, "gt_rgb", rgb, (B, H, W, 3))

    # ----------------------------------------------- lmg_family_shade ----
    def lmg_family_shade(self, st):
        env = self.E(st)
        B, H, W = _dims(st)
        N = B * H * W
        alb = _get(st, "alb", "lmg_family_shade")
        rgb = _get(st, "gt_rgb", "lmg_family_shade")
        if not (env.g("LMG_LIVE") and env.g("PBR")):
            ctx = env.ctx
            out = ctx.empty((B, H, W, 3), "float32")
            _copy_into(ctx, rgb, out)
            _put(st, "lmg_rgb", out)
            return
        # --lmg-baked auto on the gt path: baked = b_irr (40_post_chain:669-694)
        if str(env.args.lmg_baked) not in ("auto", "lightmap", "none"):
            raise SystemExit(f"REFUSED: vk lmg ports --lmg-baked auto/lightmap/none, "
                             f"not {env.args.lmg_baked}")
        ctx = env.ctx
        out = ctx.empty((B, H, W, 3), "float32")
        _copy_into(ctx, rgb, out)
        rgb2, a2 = k_lmg_family_shade(env, out, alb, _get(st, "mid_o", "lmg"),
                                      _get(st, "uv_o", "lmg"), st["ndl"],
                                      st["baked"], st["fg"], N,
                                      vcol=st.get("vc_o"), ssao=st.get("ssao"),
                                      ao=st.get("ao"))
        _put(st, "lmg_rgb", rgb2)
        _put(st, "lmg_alpha", a2, (B, H, W))

    # --------------------------------------------------- sun_specular ----
    def sun_specular(self, st):
        env = self.E(st)
        B, H, W = _dims(st)
        N = B * H * W
        ctx = env.ctx
        src = _get(st, "lmg_rgb", "sun_specular")
        rgb = ctx.empty((B, H, W, 3), "float32")
        _copy_into(ctx, src, rgb)
        rough = st.get("rough")
        if rough is None:
            rough = np.full((B, H, W), float(env.args.roughness), np.float32)
        metal = st.get("metal")
        if metal is None:
            metal = np.zeros((B, H, W), np.float32)
        rgb = k_post_chain_tail(env, rgb, _get(st, "alb", "sun_specular"),
                                st["nrm"], st.get("view"), rough, metal, st["ndl"], N,
                                wet_f0=st.get("wet_f0"), pbr_mask=st.get("own_o"),
                                emis=st.get("emis"), unlit=st.get("unlit"))
        _put(st, "composed", rgb)


def _baked_mode(env, lm_interp):
    """gt_select_baked (50_lighting_csm.py:1189-1212) evaluated on the host:
    0 auto, 1 lightmap, 2 probe."""
    m = str(env.args.baked_lighting or "auto")
    has_lm = env.g("IRRMAP") is not None and lm_interp is not None
    has_probe = env.g("PROBE_T") is not None
    if m == "lightmap":
        return 1
    if m == "probe":
        return 2
    if m == "auto":
        if has_lm and has_probe:
            return 0
        if has_lm:
            return 1
        if has_probe:
            return 2
    raise SystemExit(f"REFUSED: vk gt_baked ports --baked-lighting "
                     f"auto/lightmap/probe with IRRMAP/PROBE pages, got {m!r}")


LIGHT_PASSES = ("lightmap_uv", "dirocc", "ss_shadow", "weather", "gt_baked",
                "gt_baked_probe", "gt_csm_shadow", "gt_compose",
                "lmg_family_shade", "sun_specular")


def register(VK_PASSES, G):
    """Fill the lighting entries of VK_PASSES.  `G` = the renderer's shared
    namespace (globals() of the stage files)."""
    p = _Passes(G)
    for name in LIGHT_PASSES:
        if name not in VK_PASSES:
            raise KeyError(f"VK_PASSES has no entry {name!r}")
        VK_PASSES[name] = getattr(p, name)
    return p
