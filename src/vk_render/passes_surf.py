"""Surface / family passes of the Vulkan backend (VK_PASSES in stages/81_vk_backend.py).

Kernels (validated against the torch AOVs, tests/test_val_surf.py):
  gt_ref_normal_rough  80_render_window.py:608-640, :1006-1015   (opaque)
  apply_normal_map     80_render_window.py:597-678, :882        (opaque)
  simple_dispatch      80_render_window.py:1201-1216            (opaque)
  sf_effects_shade     80_render_window.py:1629-1651            (blend class)
  water_fancy_shade    80_render_window.py:1743-1770            (blend class)
  sf_black_unlit_shade 80_render_window.py SFAM block           (after weather)
  sf_vertexlit_shade   80_render_window.py SFAM block           (after weather)

Same two layers as passes_light.py, whose LightEnv / as_buf / _put are reused:
  * `k_*`  one wrapper per kernel (push packing, buffer order, dispatch).
           The tests call exactly these on the dumped torch inputs.
  * passes with the `fn(st)` contract:
      surface_pbr(st)     VK_PASSES["surface_pbr"]
      sfam(st)            VK_PASSES["sfam"] (inserted after "weather" by
                          register(); torch runs the SFAM block after
                          weather_wet and before _post_chain)
      blend_families(st)  NOT a registry entry: torch runs effects and water
                          INSIDE _shade_blend, between the blend class's
                          shade_albedo and its composite, so the blend_class
                          pass must call `st["blend_families"](st)` (put in
                          st by surface_pbr) after writing st["alb_b"].

State keys (AOV names, AOVS.md):
  surface_pbr  in : rast_o, tri_o, tri_mid_o (f_mid = sub_mid[m_op]), fg_o,
                    uv_o, uv2_o, vc_o, w_eff, alb, eye;
                    n_geo_raw / tan4 / wpos_o, or the per-vertex attributes
                    st["vnrm_used"|"vtan_used"|"vpos_used"] (VS_VNRM[used] ...)
                    to interpolate them here
               out: nmap, ref_rough, mid_o, n_geo (= n_geo_o, _nrm'd), nrm,
                    view (= view_o), wpos_o, tan4, fam_pix, alb (rgb
                    rewritten), rough, metal (zeros), ao, emis (only when a
                    s3lp pixel is in the batch, like torch's emis None)
  blend_families in: rast_b, tri_b-side tables f_mid_b (sub_mid[m_bl]),
                    f_norm_b (sub_norm[m_bl]), uv_b, blend_wpos (VS_VPOS on
                    rast_b), blend_vcb, alb_b (IN/OUT), depth_o, fg_o
                    (effects' _zl), depth / fg / alb after the MASK class
                    (water's scene), eye, fwd, tsec
  sfam         in : wpos (or wpos_o), alb, mid_o, uv_o, uv2_o, nmap, tan4,
                    n_geo, vc_o, indirect, dirocc, ss_shadow, nrm, view, unlit
               out: alb, unlit
"""
from __future__ import annotations

import json
import os
import re
import struct

import numpy as np

from passes_light import LightEnv, as_buf, _groups, _is_buf, _np, _put, _get

WG = 256
_HERE = os.path.dirname(os.path.abspath(__file__))

SIMPLE_COLS = ("has_simple_ao", "f_simple_metal_tex", "simple_metalness",
               "f_s3lp_secondary_uv", "layer1_offset", "s3lp_refract1",
               "has_s3lp_refract1", "layer2_offset", "s3lp_refract2",
               "has_s3lp_refract2", "has_l0mask", "f_s3lp_tint_mask",
               "has_s3lp_tint", "has_s3lp_layer2_fresnel",
               "s3lp_layer2_fresnel", "f_s3lp_layer2_cube",
               "has_s3lp_layer2_cube", "layer2_emissive", "layer1_emissive",
               "f_s3lp_transmissive")
EFFECTS_COLS = (("sf_fx_opacity_scale", "sf_fx_fresnel_exp",
                 "sf_fx_fresnel_falloff", "sf_fx_fresnel_min",
                 "sf_fx_fresnel_max", "sf_fx_feather_dist",
                 "sf_fx_feather_falloff", "sf_fx_fade_dist",
                 "sf_fx_fade_falloff", "sf_fx_fade_min", "sf_fx_fade_max",
                 "sf_fx_color_boost", "sf_fx_has_tintmask", "sf_fx_has_mask1",
                 "sf_fx_has_mask2", "sf_fx_has_mask3")
                + tuple(f"sf_fx_m{i}_{s}" for i in (1, 2, 3)
                        for s in ("pu", "pv", "su", "sv")))
VERTEXLIT_COLS = ("sf_vl_ao_scale", "sf_vl_has_ao", "sf_vl_has_metal",
                  "sf_vl_detail_to_full", "sf_vl_detail_blend", "sf_vl_detail",
                  "sf_vl_has_detmask", "sf_vl_has_tintmask",
                  "sf_vl_tintmask_bias", "sf_vl_tint_mask",
                  "sf_vl_reflectance", "sf_vl_spec_indirect",
                  "sf_vl_spec_direct", "sf_vl_translucent",
                  "sf_vl_opacity_scale", "sf_vl_alpha_test",
                  "sf_vl_fog_enabled",
                  # S_DECAL_TEXTURE / S_SELF_ILLUM (ported for de_dust2)
                  "sf_vl_decal_mode", "sf_vl_has_decal", "sf_vl_decal",
                  "sf_vl_si_scroll_u", "sf_vl_si_scroll_v", "sf_vl_si_tint_r",
                  "sf_vl_si_tint_g", "sf_vl_si_tint_b", "sf_vl_has_selfillum",
                  "sf_vl_self_illum", "sf_vl_si_albedo")
BLACK_UNLIT_COLS = ("sf_bu_fog_enabled",)


def _water_cols():
    """The K_* key order of water_fancy_shade.comp (parsed from the shader,
    so the two cannot drift)."""
    src = open(os.path.join(_HERE, "shaders", "water_fancy_shade.comp")).read()
    rows = re.findall(r"#define K_\w+\s+(\d+)\s*//\s*(\w+)", src)
    keys = [None] * len(rows)
    for i, k in rows:
        keys[int(i)] = k
    assert None not in keys and len(keys) == 97, "water K_* table"
    return tuple(keys)


WATER_COLS = _water_cols()


# ----------------------------------------------------------------- env ----
def ext2_index(env):
    """{column name: index} of MAT_EXT2 (live EXT2 dict or the dump's
    EXT2_NAMES/EXT2_COLS)."""
    def make():
        e = env.g("EXT2")
        if isinstance(e, dict):
            return {k: int(v) for k, v in e.items()}
        names, cols = env.g("EXT2_NAMES"), env.g("EXT2_COLS")
        return {str(n): int(c) for n, c in zip(list(names), list(_np(cols)))}
    if "_ext2_index" not in env.extra:
        env.extra["_ext2_index"] = make()
    return env.extra["_ext2_index"]


def cols_buf(env, keys):
    idx = ext2_index(env)
    missing = [k for k in keys if k not in idx]
    if missing:
        raise SystemExit(f"REFUSED: MAT_EXT2 lacks columns {missing}")
    return env.buf(("cols",) + tuple(keys),
                   lambda: np.array([idx[k] for k in keys], np.int32))


def _tab(env, name, M):
    v = env.g(name)
    if v is None:
        return np.zeros(M, np.int32)
    return np.asarray(_np(v)).astype(np.int32).reshape(M)


def ttab_buf(env, names):
    M = nmat(env)
    return env.buf(("ttab",) + tuple(names),
                   lambda: np.stack([_tab(env, n, M) for n in names]).astype(np.int32))


def nmat(env):
    return int(env.g("MAT_FAM").shape[0])         # shape only: no D2H


def _host_g(env, name, dtype=None):
    """numpy copy of a static renderer global, made once per env."""
    c = env.__dict__.setdefault("_host_cache", {})
    if name not in c:
        a = np.asarray(_np(env.g(name)))
        c[name] = a.astype(dtype) if dtype is not None else a
    return c[name]


def seen_mids(env, rast, f_mid, include_uncovered):
    """Sorted material ids owning >= 1 pixel of `rast` (face_seen.comp,
    keyed by the class's per-face f_mid); with include_uncovered, face 0's
    too when a pixel is uncovered (torch's `(rast[...,3].long()-1)
    .clamp(min=0)`). Reads back one word per material."""
    ctx = env.ctx
    rb = rast if _is_buf(rast) else _f(ctx, rast)
    B, H, W = (int(x) for x in rb.shape[:3])
    M = nmat(env)
    seen = ctx.zeros((M,), "uint32")
    env.K("face_seen")(_groups(B * H * W), [rb, _i32(ctx, f_mid), seen],
                       struct.pack("<2I", B * H * W, 1 if include_uncovered else 0))
    return np.nonzero(seen.numpy())[0]


def ext2_buf(env):
    return env.buf("MAT_EXT2", lambda: np.asarray(_np(env.g("MAT_EXT2")), np.float32))


def ncol(env):
    return int(env.g("MAT_EXT2").shape[1])


def matfam_buf(env):
    return env.buf("MAT_FAM", lambda: np.asarray(_np(env.g("MAT_FAM"))).astype(np.int32))


def famtex_buf(env):
    return env.buf("FAMTEX", lambda: _u8_words(env.g("FAMTEX")))


def _u8_words(t):
    a = np.ascontiguousarray(np.asarray(_np(t)).astype(np.uint8))
    return a.view(np.uint32).reshape(a.shape[:-1])


def tf_edge(env):
    return int(env.g("FAMTEX").shape[1])


def fam_id(env, glob, fname):
    v = env.g(glob)
    if v is not None:
        return int(np.asarray(_np(v)).reshape(-1)[0])
    return env.fam_index(fname)


def inv_s(env):
    s = np.float32(env.gf("S", 0.0254))
    return float(np.float32(1.0) / s)


def lin_sc_bi(env):
    """_recip_depth_scale_bias (13_part.py:255): python doubles -> f32."""
    n = float(env.gf("PROJ_NEAR", 0.05))
    f = float(env.gf("PROJ_FAR", 800.0))
    p22 = -(f + n) / (f - n)
    p23 = -2.0 * f * n / (f - n)
    return float(np.float32(2.0 / p23)), float(np.float32((p22 - 1.0) / p23))


def fog_cb(env):
    """_sf_fog_cb() (55_water.py:996), evaluated in double then float32,
    + FOG_COLOR -> the 26-float SSBO of common/sf_fog.glsl."""
    def make():
        fn = env.g("_sf_fog_cb")
        if callable(fn):
            d = fn()
        else:
            a = env.args
            e = max(a.fog_end - a.fog_start, 1e-6)
            eh = a.fog_end_height - a.fog_start_height
            eh = eh if abs(eh) > 1e-6 else 1e-6
            ce = max(a.sf_cube_fog_end - a.sf_cube_fog_start, 1e-6)
            d = dict(m0x=-a.fog_start / e, m0y=a.fog_end_height / eh,
                     m0z=1.0 / e, m0w=-1.0 / eh, m1x=a.fog_exponent,
                     m1y=a.fog_vertical_exponent,
                     m2w=min(a.fog_strength, a.fog_max_opacity),
                     m3x=a.fog_start * a.fog_start, m3y=a.fog_end_height,
                     m3z=1.0, m4x=-a.sf_cube_fog_start / ce, m4y=1.0 / ce,
                     m4z=a.sf_cube_fog_lod_bias, m4w=a.sf_cube_fog_exponent,
                     m5x=a.sf_cube_fog_height_bias,
                     m5y=a.sf_cube_fog_height_scale,
                     m5z=a.sf_cube_fog_height_exponent,
                     m5w=a.sf_cube_fog_lod,
                     m7x=a.sf_cube_fog_start * a.sf_cube_fog_start,
                     m7y=a.sf_cube_fog_height_cutoff, m7z=1.0,
                     m7w=a.sf_cube_fog_strength, m8x=a.sf_cube_fog_gain)
        keys = ("m0x m0y m0z m0w m1x m1y m2w m3x m3y m3z m4x m4y m4z m4w "
                "m5x m5y m5z m5w m7x m7y m7z m7w m8x").split()
        fc = np.asarray(_np(env.g("FOG_COLOR")), np.float32).reshape(3)
        return np.array([float(d[k]) for k in keys] + list(fc), np.float32)
    return env.buf("fogcb", make)


def _v3(x):
    return [float(t) for t in np.asarray(_np(x), np.float32).reshape(-1)[:3]]


def _f32(x):
    return float(np.float32(x))


def _i32(ctx, x):
    return as_buf(ctx, x, np.int32)


def _f(ctx, x):
    return as_buf(ctx, x, np.float32)


def sf_combo(env):
    c = env.g("SF_COMBO")
    if isinstance(c, dict):
        return c
    j = env.g("SF_COMBO_json")
    return json.loads(str(j)) if j is not None else {}


# ============================================================= kernels ====
def k_gt_ref_normal_rough(env, rast_o, uv_o, w_eff, f_mid, N):
    ctx = env.ctx
    shp = tuple(rast_o.shape[:3])
    nrm_pages = env.buf("NRM_PAGES", lambda: _u8_words(env.g("NRM_PAGES")))
    ao_pages = env.buf("AO_PAGES", lambda: _u8_words(env.g("AO_PAGES")))
    nmap = ctx.empty(shp + (4,), "float32")
    rr = ctx.empty(shp, "float32")
    ao = ctx.empty(shp, "float32")
    mid = ctx.empty(shp, "int32")
    M = nmat(env)
    env.K("gt_ref_normal_rough")(_groups(N), [
        _f(ctx, rast_o), _f(ctx, uv_o), _f(ctx, w_eff), _i32(ctx, f_mid),
        env.buf("MAT_NRM1", lambda: _tab(env, "MAT_NRM1", M)),
        env.buf("MAT_NRM2", lambda: _tab(env, "MAT_NRM2", M)),
        env.buf("MAT_AO", lambda: _tab(env, "MAT_AO", M)),
        nrm_pages, ao_pages, nmap, rr, ao, mid],
        struct.pack("<Iii", N, env.gi("NRM_EDGE", 64), env.gi("AO_EDGE", 64)))
    return nmap, rr, ao, mid


def k_apply_normal_map(env, n_geo_raw, tan4, nmap, wpos_o, eye, N, hw):
    ctx = env.ctx
    shp = tuple(nmap.shape[:3]) + (3,)
    ngo, nrm, view = (ctx.empty(shp, "float32") for _ in range(3))
    env.K("apply_normal_map")(_groups(N), [
        _f(ctx, n_geo_raw), _f(ctx, tan4), _f(ctx, nmap), _f(ctx, wpos_o),
        _f(ctx, eye), ngo, nrm, view],
        struct.pack("<IIf", N, hw, _f32(env.args.normal_strength
                                        if env.args.normal_strength is not None
                                        else 1.0)))
    return ngo, nrm, view


_AXES = {"0": 0, "1": 1, "auto": 2}


def _axis_bits(args):
    names = ("simple_metalness_texture", "s3lp_secondary_uv", "s3lp_tint_mask",
             "s3lp_metalness_texture", "s3lp_second_layer_cubemap",
             "s3lp_transmissive")
    v = 0
    for i, n in enumerate(names):
        s = str(getattr(args, n) if getattr(args, n) is not None else "auto")
        v |= _AXES[s] << (2 * i)
    return v


def k_simple_dispatch(env, rast_o, f_mid, fam_pix, uv_o, uv2_o, vc_o, nmap,
                      n_geo_raw, tan4, wpos_o, eye, alb, rough, metal, ao,
                      B, H, W):
    """In place on alb/rough/metal/ao (vkr Buffers). Returns emis (Buffer)
    or None when the batch holds no s3lp pixel (torch's emis stays None)."""
    ctx = env.ctx
    N = B * H * W
    a = env.args
    fs = fam_id(env, "FAM_SIMPLE", "csgo_simple.vfx")
    f3 = fam_id(env, "FAM_SIMPLE_3LP", "csgo_simple_3layer_parallax.vfx")
    # host reductions (torch: bool((fam_pix == id).any())): covered
    # pixels' fam_pix = MAT_FAM[mid of their face] -> the set of materials
    # the opaque raster shows (face_seen.comp, one word per material back)
    fv = _host_g(env, "MAT_FAM").astype(np.int32)[
        seen_mids(env, rast_o, f_mid, False)]
    simple_any = bool((fv == fs).any())
    s3lp_any = bool((fv == f3).any())
    simple_on = bool(a.simple_shading if a.simple_shading is not None else 1)
    s3lp_on = bool(a.s3lp_shading if a.s3lp_shading is not None else 1)
    flags = (simple_on * 1 | s3lp_on * 2 | simple_any * 4 | s3lp_any * 8
             | (str(a.simple_ao_texture) == "0") * 16)
    M = nmat(env)
    emis = ctx.zeros((B, H, W, 3), "float32") if (s3lp_on and s3lp_any) else None
    uvs = env.buf("MAT_UVSCALE", lambda: np.asarray(_np(env.g("MAT_UVSCALE")), np.float32))
    l1 = env.buf("MAT_L1EM", lambda: np.asarray(_np(env.g("MAT_L1EM")), np.float32).reshape(M, 3))
    l2 = env.buf("MAT_L2EM", lambda: (np.zeros((M, 3), np.float32) if env.g("MAT_L2EM") is None
                                      else np.asarray(_np(env.g("MAT_L2EM")), np.float32).reshape(M, 3)))
    push = struct.pack("<4f4f10I4f", *_v3(env.g("sun_dir")), 0.0,
                       *_v3(env.g("SUN_COLOR")), 0.0,
                       N, W, H, tf_edge(env), ncol(env), M, fs, f3, flags,
                       _axis_bits(a),
                       _f32(a.s3lp_refract1 or 0.0), _f32(a.s3lp_refract2 or 0.0),
                       _f32(a.s3lp_layer2_fresnel if a.s3lp_layer2_fresnel is not None else 1.0),
                       _f32(a.s3lp_depth_scale if a.s3lp_depth_scale is not None else 0.0254))
    env.K("simple_dispatch")(_groups(N), [
        _f(ctx, rast_o), _i32(ctx, f_mid), _i32(ctx, fam_pix), ext2_buf(env),
        cols_buf(env, SIMPLE_COLS), _f(ctx, uv_o), _f(ctx, uv2_o),
        _f(ctx, vc_o), _f(ctx, nmap), _f(ctx, n_geo_raw), _f(ctx, tan4),
        _f(ctx, wpos_o), _f(ctx, eye), uvs,
        ttab_buf(env, ("T_SIMPAO", "T_L1COL", "T_L2COL", "T_L0MASK",
                       "T_S3TINT", "T_L2CUBE")), l1, l2, famtex_buf(env),
        alb, rough, metal, ao, emis if emis is not None else env.dummy()],
        push)
    return emis


def _refuse_sf(env, fam):
    a = env.args
    if a.sf_tools_vis not in (None, 0, "0"):
        raise SystemExit("REFUSED: vk families do not port --sf-tools-vis")
    if fam == "vertexlit":
        c = sf_combo(env).get("vertexlit", {})
        bad = [k for k in ("additive", "opaque_fade") if c.get(k)]
        if bad:
            raise SystemExit(f"REFUSED: sf_vertexlit_shade does not port {bad}")


def k_sf_effects(env, rast_b, f_norm, f_mid, uv_b, wp_e, vcb, zl, eye, fwd,
                 tsec, alb_b, B, H, W):
    """In place on alb_b (vkr Buffer)."""
    ctx = env.ctx
    _refuse_sf(env, "effects")
    N = B * H * W
    c = sf_combo(env).get("effects", {})
    flags = (bool(c.get("backfaces")) * 1 | bool(c.get("depth_feather")) * 2
             | bool(c.get("tint_mask")) * 4 | bool(c.get("fog")) * 8
             | bool(c.get("additive")) * 16)
    sc, bi = lin_sc_bi(env)
    ts = np.zeros(B, np.float32) if tsec is None else np.asarray(_np(tsec), np.float32).reshape(B)
    env.K("sf_effects_shade")(_groups(N), [
        _f(ctx, rast_b), _f(ctx, f_norm), _i32(ctx, f_mid), matfam_buf(env),
        ext2_buf(env), cols_buf(env, EFFECTS_COLS),
        ttab_buf(env, ("T_SF_FXM1", "T_SF_FXM2", "T_SF_FXM3", "T_SF_FXTINT")),
        famtex_buf(env), _f(ctx, uv_b), _f(ctx, wp_e), _f(ctx, vcb),
        _f(ctx, zl), _f(ctx, eye), _f(ctx, fwd), _f(ctx, ts), fog_cb(env),
        alb_b],
        struct.pack("<4Ii2i3f", N, H * W, ncol(env), nmat(env), tf_edge(env),
                    fam_id(env, "FAM_EFFECTS", "csgo_effects.vfx"), flags,
                    inv_s(env), sc, bi))


def water_counts(env, rast_b, f_mid):
    """Host reductions of water_fancy_shade: n_iter (:153-156), ssr_n
    (:635-637) over x = MAT_EXT2[mid_b] (all pixels), and the rain gate."""
    fm = np.asarray(_np(f_mid)).astype(np.int64)
    ext = _host_g(env, "MAT_EXT2", np.float32)
    idx = ext2_index(env)
    wr = float(env.args.water_rain or 0.0)

    def counts(mids):
        col = lambda k: ext[mids, idx[k]]
        return (max(1, min(int(float(max(col("wf_wave_iter").max(), 1.0))), 16)),
                max(1, min(int(float(max(col("wf_ssr_steps").max(), 1.0))), 64)),
                float(col("wf_rain_strength").max()) * wr)
    # Exact shortcut: the pixel set's mids are a subset of the class's face
    # mids, and every quantity is clamp(max(...)) from below; if the bound
    # over ALL faces is already at the floor (1, 1, 0) it is the answer.
    um = np.unique(fm)
    bound = counts(um)
    if bound == (1, 1, 0.0):
        return bound
    return counts(seen_mids(env, rast_b, f_mid, True))


def k_water_fancy(env, rast_b, f_mid, f_norm, wpos, vcb, scene, scene_z,
                  eye, fwd, tsec, alb_b, B, H, W, proj=None):
    """In place on alb_b (two dispatches, pass 0 then pass 1)."""
    ctx = env.ctx
    N = B * H * W
    n_iter, ssr_n, rain = water_counts(env, rast_b, f_mid)
    if rain > 0:
        raise SystemExit("REFUSED: water_fancy_shade does not port the rain loop")
    ov = env.g("WATER_OV")
    if isinstance(ov, dict) and any(v for v in ov.values()):
        raise SystemExit("REFUSED: water_fancy_shade does not port WATER_OV overrides")
    M = nmat(env)
    slots = env.buf("water_slots", lambda: np.stack(
        [_tab(env, n, M) for n in ("T_WWAVES", "T_WFOAM", "T_WDEBRIS",
                                   "T_WDEBRISN", "T_WEFFECT")], 1).astype(np.int32))
    weff = env.buf("WEFFECT", lambda: np.asarray(_np(env.g("WEFFECT")), np.float32))
    noise = env.buf("_WATER_NOISE", lambda: np.asarray(_np(env.g("_WATER_NOISE")), np.float32))
    weff_n = int(np.asarray(_np(env.g("WEFFECT"))).shape[0])
    e = np.asarray(_np(eye), np.float32).reshape(B, 3)
    fw = np.asarray(_np(fwd), np.float32).reshape(B, 3)
    ts = np.zeros(B, np.float32) if tsec is None else np.asarray(_np(tsec), np.float32).reshape(B)
    frame = np.concatenate([e, fw, ts[:, None]], 1).astype(np.float32)
    if proj is None:
        proj = env.g("proj")
    P = np.asarray(_np(proj), np.float32)
    sc, bi = lin_sc_bi(env)
    sx = _f32(float(P[0, 0]) * 0.5)
    sy = _f32(float(P[1, 1]) * 0.5)
    sc4 = scene
    if _is_buf(scene) or scene.shape[-1] == 4:
        pass
    else:   # (B,H,W,3) -> (B,H,W,4)
        s = np.asarray(_np(scene), np.float32)
        sc4 = np.concatenate([s, np.ones_like(s[..., :1])], -1)
    cx = ctx.empty((B, H, W), "float32")
    bufs = [_f(ctx, rast_b), _i32(ctx, f_mid), _f(ctx, f_norm), matfam_buf(env),
            ext2_buf(env), cols_buf(env, WATER_COLS), slots, famtex_buf(env),
            weff, noise, _f(ctx, wpos), _f(ctx, vcb), _f(ctx, sc4),
            _f(ctx, scene_z), _f(ctx, frame), cx, alb_b, env.dummy()]
    for pid in (0, 1):
        push = struct.pack("<I8iI16f", N, H, W, ncol(env), tf_edge(env), weff_n,
                           fam_id(env, "FAM_WATER_FANCY", "csgo_water_fancy.vfx"),
                           n_iter, ssr_n, pid,
                           _f32(np.float32(1) / np.float32(W)),
                           _f32(np.float32(1) / np.float32(H)),
                           _f32(np.float32(1) / np.float32(ssr_n)), sc, bi, sx, sy,
                           *_v3(env.g("sun_dir")), *_v3(env.g("SUN_COLOR")),
                           *_v3(env.g("SKY_TOP")))
        env.K("water_fancy_shade")(_groups(N), bufs, push)


def k_sf_black_unlit(env, wpos, eye, mid, alb, unlit, B, H, W):
    ctx = env.ctx
    _refuse_sf(env, "black_unlit")
    N = B * H * W
    env.K("sf_black_unlit_shade")(_groups(N), [
        _f(ctx, wpos), _f(ctx, eye), _i32(ctx, mid), matfam_buf(env),
        ext2_buf(env), cols_buf(env, BLACK_UNLIT_COLS), fog_cb(env), alb, unlit],
        struct.pack("<3Iif", N, H * W, ncol(env),
                    fam_id(env, "FAM_BLACK_UNLIT", "csgo_black_unlit.vfx"),
                    inv_s(env)))


def k_sf_vertexlit(env, uv, uv2, mid, alb_src, nmap, wpos, eye, n_geo, tan4,
                   vc, indirect, dirocc, ss88, nrm, view, alb, unlit, B, H, W,
                   tsec=None):
    ctx = env.ctx
    _refuse_sf(env, "vertexlit")
    N = B * H * W
    c = sf_combo(env).get("vertexlit", {})
    if str(c.get("baked", "lightmap")) not in ("lightmap", "auto"):
        raise SystemExit(f"REFUSED: sf_vertexlit_shade ports baked=lightmap only, got {c.get('baked')!r}")
    flags = ((indirect is not None) * 1 | (dirocc is not None) * 2
             | (ss88 is not None) * 4 | bool(c.get("detail")) * 8
             | bool(c.get("tint_mask")) * 16 | bool(c.get("spec_indirect")) * 32
             | bool(c.get("spec_direct")) * 64 | bool(c.get("translucent")) * 128
             | bool(c.get("alpha_test")) * 256
             | bool(c.get("decal") and env.g("T_DECAL") is not None) * 512
             | bool(c.get("self_illum")) * 1024)
    # torch's `_sft` = float(tsec[c0]) (80_render_window.py:3167): ONE
    # python float per chunk, the chunk's first frame; 0.0 without tsec.
    sft = 0.0 if tsec is None else float(np.asarray(_np(tsec), np.float32).reshape(-1)[0])
    d = env.dummy()
    env.K("sf_vertexlit_shade")(_groups(N), [
        _f(ctx, uv), _f(ctx, uv2), _i32(ctx, mid), matfam_buf(env), ext2_buf(env),
        cols_buf(env, VERTEXLIT_COLS),
        ttab_buf(env, ("T_SF_VLTINT", "T_SF_VLAO", "T_SF_VLMETAL", "T_DETAIL",
                       "T_SF_VLDETMASK", "T_DECAL", "T_SF_VLSELFILLUM")),
        famtex_buf(env), _f(ctx, alb_src), _f(ctx, nmap), _f(ctx, wpos),
        _f(ctx, eye), _f(ctx, n_geo), _f(ctx, tan4), _f(ctx, vc),
        _f(ctx, indirect) if indirect is not None else d,
        _f(ctx, dirocc) if dirocc is not None else d,
        _f(ctx, ss88) if ss88 is not None else d,
        _f(ctx, nrm), _f(ctx, view), fog_cb(env), alb, unlit, d],
        struct.pack("<6IiIf13f", N, H * W, W, ncol(env), nmat(env),
                    tf_edge(env), fam_id(env, "FAM_VERTEXLIT", "csgo_vertexlitgeneric.vfx"),
                    flags, inv_s(env), *_v3(env.g("sun_dir")),
                    *_v3(env.g("SUN_COLOR")),
                    *_v3(env.g("AMBIENT_GROUND", np.zeros(3))),
                    *_v3(env.g("AMBIENT_SKY", np.zeros(3))), _f32(sft)))


def k_interpolate(env, rast, attr, tri, C):
    ctx = env.ctx
    B, H, W = (int(s) for s in rast.shape[:3])
    out = ctx.empty((B, H, W, C), "float32")
    env.K("interpolate")(_groups(B * H * W), [_f(ctx, rast), _f(ctx, attr),
                                              _i32(ctx, tri), out],
                         struct.pack("<2I", B * H * W, C))
    return out


def k_frag_depth(env, depth, fg, N):
    from passes_light import k_frag_depth as _kfd
    return _kfd(env, depth, fg, N)


def copy_buf(ctx, x, dtype="float32"):
    """A fresh device copy (vkr Buffer) of x (on the device when x is a
    Buffer of that dtype: copy_words.comp, no host round trip)."""
    if _is_buf(x) and np.dtype(x.dtype) == np.dtype(dtype) and x.nbytes % 4 == 0:
        from passes_light import _copy_into
        return _copy_into(ctx, x, ctx.empty(x.shape, dtype))
    a = x.numpy() if _is_buf(x) else np.asarray(_np(x))
    return ctx.buffer(np.ascontiguousarray(a.astype(dtype, copy=False)))


# ============================================================== passes ====
class _Passes:
    def __init__(self, G):
        self.G = G
        self.env = None

    def E(self, st):
        if self.env is None or self.env.ctx is not st["ctx"]:
            self.env = LightEnv(st["ctx"], self.G)
        if "aov_on" not in st:
            st["aov_on"] = bool(self.env.args.vk_check)
        return self.env

    def _attr(self, st, key, src_key, glob, C, who):
        v = st.get(key)
        if v is not None:
            return v
        env = self.env
        attr = st.get(src_key)
        if attr is None:
            used = _get(st, "used", who)
            attr = _np(env.g(glob))[_np(used)]
        return k_interpolate(env, _get(st, "rast_o", who), attr,
                             _get(st, "tri_o", who), C)

    # ------------------------------------------------------ surface_pbr ----
    def surface_pbr(self, st):
        env = self.E(st)
        ctx = env.ctx
        who = "surface_pbr"
        if env.args.metal_mode not in (None, "zero"):
            raise SystemExit("REFUSED: vk surface_pbr ports --metal-mode zero only")
        rast = _get(st, "rast_o", who)
        B, H, W = (int(s) for s in rast.shape[:3])
        N = B * H * W
        st["blend_families"] = self.blend_families
        f_mid = _get(st, "tri_mid_o", who)
        if _is_buf(st.get("tri_mid_o_dev")):    # passes_frame's device copy
            f_mid = st["tri_mid_o_dev"]
        nmap, rr, ao, mid = k_gt_ref_normal_rough(
            env, rast, _get(st, "uv_o", who), _get(st, "w_eff", who), f_mid, N)
        for k, v in (("nmap", nmap), ("ref_rough", rr), ("mid_o", mid)):
            _put(st, k, v)
        n_raw = self._attr(st, "n_geo_raw", "vnrm_used", "VS_VNRM", 3, who)
        tan4 = self._attr(st, "tan4", "vtan_used", "VS_VTAN", 4, who)
        wpos_o = self._attr(st, "wpos_o", "vpos_used", "VS_VPOS", 3, who)
        eye = np.asarray(_np(st["eye"]), np.float32).reshape(B, 3)
        ngo, nrm, view = k_apply_normal_map(env, n_raw, tan4, nmap, wpos_o,
                                            eye, N, H * W)
        for k, v in (("n_geo", ngo), ("nrm", nrm), ("view", view),
                     ("wpos_o", wpos_o), ("tan4", tan4), ("n_geo_raw", n_raw)):
            _put(st, k, v)
        # fam_pix (80:575) and metal = 0 (--metal-mode zero): host ops
        if _is_buf(st.get("fam_pix")):
            # passes_geom.opaque_init already wrote exactly this (80:575)
            fp = st["fam_pix"]
        else:
            fg = np.asarray(_np(_get(st, "fg_o", who)) if not _is_buf(st["fg_o"])
                            else st["fg_o"].numpy()).astype(bool)
            mf = _host_g(env, "MAT_FAM").astype(np.int32)
            fp = np.where(fg, mf[mid.numpy()],
                          np.int32(env.gi("FAM_UNATTRIBUTED", -1))).astype(np.int32)
        alb = copy_buf(ctx, _get(st, "alb", who))
        rough = copy_buf(ctx, rr)   # rough = ref_rough (:886-894), rewritten in place
        metal = ctx.zeros((B, H, W), "float32")
        emis = k_simple_dispatch(env, rast, f_mid, fp, st["uv_o"],
                                 _get(st, "uv2_o", who), _get(st, "vc_o", who),
                                 nmap, n_raw, tan4, wpos_o, eye, alb, rough,
                                 metal, ao, B, H, W)
        _put(st, "fam_pix", fp if _is_buf(fp) else ctx.buffer(fp))
        for k, v in (("alb", alb), ("rough", rough), ("metal", metal), ("ao", ao)):
            _put(st, k, v)
        if emis is not None:
            _put(st, "emis", emis)

    # --------------------------------------------------- blend_families ----
    def blend_families(self, st):
        """effects then water on st["alb_b"] (in place), between the blend
        class's shade_albedo and its composite (80:1629-1770)."""
        env = self.E(st)
        ctx = env.ctx
        who = "blend_families"
        a = env.args
        rast_b = _get(st, "rast_b", who)
        B, H, W = (int(s) for s in rast_b.shape[:3])
        N = B * H * W
        alb_b = st["alb_b"] = copy_buf(ctx, _get(st, "alb_b", who))
        f_mid = _get(st, "f_mid_b", who)
        f_norm = _get(st, "f_norm_b", who)
        eye = np.asarray(_np(st["eye"]), np.float32).reshape(B, 3)
        fwd = np.asarray(_np(st["fwd"]), np.float32).reshape(B, 3)
        tsec = st.get("tsec")
        wp = _get(st, "blend_wpos", who)
        vcb = _get(st, "blend_vcb", who)
        if a.sf_effects and fam_id(env, "FAM_EFFECTS", "csgo_effects.vfx") >= 0:
            zl = k_frag_depth(env, _get(st, "depth_o", who), _get(st, "fg_o", who), N)
            k_sf_effects(env, rast_b, f_norm, f_mid, _get(st, "uv_b", who), wp,
                         vcb, zl, eye, fwd, tsec, alb_b, B, H, W)
        if a.water_fancy:
            sz = k_frag_depth(env, _get(st, "depth_mask", who),
                              _get(st, "fg_mask", who), N)
            k_water_fancy(env, rast_b, f_mid, f_norm, wp, vcb,
                          _get(st, "alb_mask", who), sz, eye, fwd, tsec,
                          alb_b, B, H, W)
        _put(st, "alb_b", alb_b)

    # ------------------------------------------------------------- sfam ----
    def sfam(self, st):
        env = self.E(st)
        ctx = env.ctx
        who = "sfam"
        a = env.args
        mid = _get(st, "mid_o", who)
        B, H, W = (int(s) for s in mid.shape[:3])
        wpos = st.get("wpos") if st.get("wpos") is not None else _get(st, "wpos_o", who)
        eye = np.asarray(_np(st["eye"]), np.float32).reshape(B, 3)
        alb_src = _get(st, "alb", who)
        alb = copy_buf(ctx, alb_src)
        u = st.get("unlit")
        unlit = copy_buf(ctx, u) if u is not None else ctx.zeros((B, H, W), "float32")
        ran = False
        if a.sf_black_unlit and fam_id(env, "FAM_BLACK_UNLIT", "csgo_black_unlit.vfx") >= 0:
            k_sf_black_unlit(env, wpos, eye, mid, alb, unlit, B, H, W)
            ran = True
        if a.sf_vertexlit and fam_id(env, "FAM_VERTEXLIT", "csgo_vertexlitgeneric.vfx") >= 0:
            k_sf_vertexlit(env, _get(st, "uv_o", who), _get(st, "uv2_o", who), mid,
                           alb_src, _get(st, "nmap", who), wpos, eye,
                           _get(st, "n_geo", who), _get(st, "tan4", who),
                           _get(st, "vc_o", who), st.get("indirect"),
                           st.get("dirocc"), st.get("ss_shadow"),
                           _get(st, "nrm", who), _get(st, "view", who),
                           alb, unlit, B, H, W, tsec=st.get("tsec"))
            ran = True
        if ran:
            _put(st, "alb", alb)
            _put(st, "unlit", unlit)


SURF_PASSES = ("surface_pbr", "sfam")


# Registry entries this module ADDS, and the entry each goes right after
# (the SFAM block's place in render_window). A literal, so the bundle
# exporter can read the pass order statically (export_bundle.pass_inserts)
# without importing this module.
INSERT_AFTER = {"sfam": "weather"}


def insert_entries(VK_PASSES):
    """Insert this module's extra registry entries (value None) in place."""
    for name, after in INSERT_AFTER.items():
        if name in VK_PASSES:
            continue
        items = list(VK_PASSES.items())
        VK_PASSES.clear()
        for k, v in items:
            VK_PASSES[k] = v
            if k == after:
                VK_PASSES[name] = None
        VK_PASSES.setdefault(name, None)


def register(VK_PASSES, G):
    """Fill VK_PASSES["surface_pbr"] and insert VK_PASSES["sfam"] right
    after "weather" (the SFAM block's place in render_window)."""
    p = _Passes(G)
    if "surface_pbr" not in VK_PASSES:
        raise KeyError("VK_PASSES has no entry 'surface_pbr'")
    VK_PASSES["surface_pbr"] = p.surface_pbr
    insert_entries(VK_PASSES)
    VK_PASSES["sfam"] = p.sfam
    return p
