"""Vulkan backend passes, first half: raster -> albedo -> mask -> blend, and
the output tail sky -> hdr -> tone -> b3 blur.

`register(VK_PASSES, ns)` fills these entries of the registry in
stages/81_vk_backend.py:

    raster       ctx.rasterize + interpolate(uv)   57_simple3lp.py `_raster`
    albedo       opaque class: interpolate(uv2, vc, vpaint) -> shade_albedo
                 -> opaque_init                     80_render_window.py:183-640
    mask_class   mask_class.comp                    80_render_window.py:1400-1600
    blend_class  interpolate(vpaint) -> shade_albedo -> shade_blend.comp
                                                    80_render_window.py:1600-2330
    sky_pass     flip_rows(composed, fg) -> sky_pass.comp   40_post_chain.py:877-893
    hdr_store    hdr_store.comp                     40_post_chain.py:974
    tone_encode  tone_encode.comp (exact fp16 LUT)  72_scope.py:185 + 40:963
    b3_blur      b3_blur.comp                       80_render_window.py:3496-3510

Contract (CONTRACT.md / 81_vk_backend.py): each pass is `fn(st)`; `st` is the
per-batch dict the driver threads through. Values are looked up in `st`
first, then in the renderer namespace `ns` given to register() (the shared
stage globals: args, H, W, textures, MAT_FAM, SKY_CUBE, SKY_LEVEL,
FAM_UNATTRIBUTED, FAM_EFFECTS, FAM_WATER_FANCY). Everything a pass writes
is a `vkr.Buffer` stored under its AOV name (AOVS.md), so the next pass can
use it without a host round trip. Under `--vk-check` (or `st["check"]`)
each pass also downloads its AOVs into `st["aov"]` for parity.compare.

INPUTS this half needs from the passes before it (`lod_select`), under the
AOV names of AOVS.md "Geometry" -- numpy, torch (CPU/CUDA) or vkr.Buffer:
    clip (B,V,4) f32         uv_attr (V,2)     uv2_attr (V,2)  vc_attr (V,4)
    vpaint_attr (V,)         tri_o / tri_k / tri_b (T,3) int
    tri_mat_o tri_mat2_o tri_has2_o tri_params_o tri_norm_o tri_mid_o
    tri_mat_k tri_cut_k tri_norm_k tri_mid_k
    tri_mat_b tri_mat2_b tri_has2_b tri_params_b tri_norm_b tri_mid_b
and from the lighting half: `composed` (B,H,W,3) f32, raster orientation,
before sky_pass. `pre_blur_u8` (playermodels) is used by b3_blur when
present, else `post_encode_u8`. Orientation: everything up to `composed`
is bottom-up (row 0 = NDC y = -1); sky_pass flips, so `scene_rgb`, `hdr`,
`post_encode_u8` and the frame are top-down, as in torch.

OUTPUTS (vkr.Buffer unless noted): rast_o/k/b, uv_rast_o (= uv_o), uv_k,
uv_b; uv2_o, vc_o, vp_o, w_eff, alb_shade; the opaque state alb, nrm, fg
(u8), depth, fam_pix (i32), own_o (u8), mid_o, i_o -- updated in place by
mask_class / blend_class; zl_o (effects scene depth), zfc
(= _frag_depth(depth, fg) after the blend class, read by dirocc/ss-shadow
and passes_players), unlit (zeros unless the SFAM block set it), alb_b;
scene_rgb, hdr (in place), post_encode_u8 (input of passes_players),
post_blur_u8, and st["frame"] (numpy uint8 (B,H,W,3), top row first).
b3_blur reads st["pre_blur_u8"] (written by passes_players) if present.

Not wired here: water_fancy_shade (never draws in any current dump) and
the SFAM block (sf_black_unlit_shade / sf_vertexlit_shade, which need the
lighting-side inputs); both are unvalidated. raster..blend_class use ONE
geometry set for all B frames in st; under --lod-per-frame (production)
the driver/lod_select must run them per inner chunk (one frame each) and
concatenate, while sky_pass gets the whole batch's st["mvp"] (it then
reproduces torch's frame-0 sky camera itself).

Measured parity (inferno_p0_ego_geom, KERNELS.md "Wave 2 parity"): every
kernel here is bit-exact on the torch inputs, except hdr_store at exact
float32 ties (torch quantises a float64 value there).
"""
import struct

import numpy as np

import vkr

GEOM_PASSES = ("raster", "albedo", "mask_class", "blend_class",
               "sky_pass", "hdr_store", "tone_encode", "b3_blur")
FAR = 1e9
HALF_ONE = 0x3C00                       # float16 1.0

_STATE = {"ns": {}, "cache": {}, "checked": False, "warned": set()}


# ------------------------------------------------------------- helpers ----
def _g(st, name, default=KeyError):
    if name in st and st[name] is not None:
        return st[name]
    ns = _STATE["ns"]
    if name in ns and ns[name] is not None:
        return ns[name]
    if default is KeyError:
        raise KeyError(f"vk passes_geom: '{name}' is in neither the pass "
                       f"state nor the renderer namespace")
    return default


def _args(st):
    return _g(st, "args", None)


def _flag(st, name, default=None):
    a = _args(st)
    return getattr(a, name, default) if a is not None else default


def _np(x, dtype=None):
    """numpy view of a host/torch value, with the AOVS.md dtype rules."""
    if isinstance(x, vkr.Buffer):
        x = x.numpy()
    elif hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    elif a.dtype == np.float64:
        a = a.astype(np.float32)
    elif a.dtype == np.int64:
        a = a.astype(np.int32)
    elif a.dtype == np.bool_:
        a = a.astype(np.uint8)
    return np.ascontiguousarray(a)


def _buf(ctx, x, dtype=None):
    if isinstance(x, vkr.Buffer):
        return x
    return ctx.buffer(_np(x, dtype))


def _n(x):
    return int(x.shape[0]) if x is not None else 0


def _groups(n):
    return ((int(n) + 255) // 256, 1, 1)


def _checking(st):
    return bool(st.get("check")) or bool(_flag(st, "vk_check", False))


def _record(st, **bufs):
    if not _checking(st):
        return
    aov = st.setdefault("aov", {})
    for k, v in bufs.items():
        if v is not None:
            aov[k] = _np(v) if not isinstance(v, np.ndarray) else v


def _dims(st):
    if "dims" in st:
        return st["dims"]
    clip = st["clip"]
    B = int(clip.shape[0]) if len(clip.shape) == 3 else 1
    H, W = int(_g(st, "H")), int(_g(st, "W"))
    st["dims"] = (B, H, W)
    return st["dims"]


def _cached(ctx, key, make):
    c = _STATE["cache"].setdefault(id(ctx), {})
    if key not in c:
        c[key] = make()
    return c[key]


def _textures(st):
    ctx = st["ctx"]
    tex = _g(st, "textures")

    def make():
        a = _np(tex, np.uint8)
        if a.ndim != 4 or a.shape[3] != 4 or a.shape[1] != a.shape[2]:
            raise ValueError(f"textures must be (M,T,T,4) uint8, got {a.shape}")
        return ctx.buffer(a.view(np.uint32).reshape(a.shape[:3])), int(a.shape[1])
    return _cached(ctx, ("textures", id(tex)), make)


def _mat_fam(st, mids):
    fam = _g(st, "MAT_FAM", None)
    if fam is None:
        return None
    c = _STATE["cache"].setdefault("mat_fam_np", {})
    if id(fam) not in c:                  # static table: one D2H per run
        c.clear()
        c[id(fam)] = (fam, _np(fam, np.int32))
    m = mids if isinstance(mids, np.ndarray) else _np(mids, np.int32)
    return c[id(fam)][1][m]


def _face_fam_dev(st, c, mids):
    """(f_fam, f_mid) device buffers for class c: the per-face tables
    passes_frame gathered on the device (tri_fam_<c>_dev / tri_mid_<c>_dev,
    = MAT_FAM[sub_mid] / sub_mid), else built here from the host mids."""
    ctx = st["ctx"]
    fd, md = st.get(f"tri_fam_{c}_dev"), st.get(f"tri_mid_{c}_dev")
    if fd is not None and md is not None and \
            _g(st, "MAT_FAM", None) is not None:
        return fd, md
    f_fam = _mat_fam(st, mids)
    md = _buf(ctx, mids, np.int32)
    return (ctx.buffer(f_fam) if f_fam is not None else None), md


def _interp(ctx, rast, attr, tri, npix, dims):
    a = _buf(ctx, attr, np.float32)     # vkr.Buffer stays on the device
    C = 1 if len(a.shape) == 1 else int(a.shape[1])
    out = ctx.empty(dims + (C,), "float32")
    ctx.kernel("interpolate")(groups=_groups(npix),
                              buffers=[rast, a, tri, out],
                              push=struct.pack("<II", npix, C))
    return out


def _flip_rows(ctx, src, B, H, row_bytes):
    """torch .flip(1) on a (B,H,...) buffer (flip_rows.comp)."""
    if row_bytes % 4:
        a = src.numpy()
        return ctx.buffer(np.ascontiguousarray(a[:, ::-1]))
    rw = row_bytes // 4
    dst = ctx.empty(src.shape, src.dtype)
    ctx.kernel("flip_rows")(groups=_groups(B * H * rw),
                            buffers=[src.view((src.nbytes // 4,), "uint32"),
                                     dst.view((dst.nbytes // 4,), "uint32")],
                            push=struct.pack("<III", B, H, rw))
    return dst


# Production assumptions (KERNELS.md "Production configuration"). A run
# that leaves them gets a refusal instead of silently different pixels.
_REQUIRE = (("mip", "off"), ("secondary_uv", "off"), ("cc_mode", "tint"),
            ("model_tint", "always"), ("blend_weight", "vpaint"),
            ("mboit", "off"), ("overlay_blend", False),
            ("mask_normals", False), ("foliage", False), ("glass", False),
            ("water", False), ("translucent", False),
            ("additive_blend", False), ("opaque_fade", False),
            ("paint_vertex_colors", False), ("complex_tint", False),
            ("fam_only", None), ("layer3", False), ("detail_texture", False),
            ("texture_animation", False), ("tonemap", "off"),
            ("bloom", False), ("supersample", 1), ("cmaa", "off"),
            ("srgb_encode", "pow22"), ("fog", False),
            ("hdr_scene_format", "VK_FORMAT_R16G16B16A16_SFLOAT"))


def _check_flags(st):
    if _STATE["checked"]:
        return
    a = _args(st)
    if a is not None:
        bad = [f"--{k.replace('_', '-')}={getattr(a, k)!r} (ported: {v!r})"
               for k, v in _REQUIRE if hasattr(a, k) and getattr(a, k) != v]
        if (getattr(a, "depth_bias", 0) or 0) > 0:
            bad.append("--depth-bias > 0")
        if bad:
            raise SystemExit("REFUSED: vulkan passes_geom ports the production "
                             "flag set only; this run differs in: "
                             + ", ".join(bad))
    _STATE["checked"] = True


# -------------------------------------------------------------- passes ----
def pass_raster(st):
    """_raster for the three alpha classes: rasterize + interpolate(uv_attr)."""
    _check_flags(st)
    ctx = st["ctx"]
    B, H, W = _dims(st)
    npix = B * H * W
    clip = _buf(ctx, st["clip"], np.float32)
    st["clip"] = clip
    uv_attr = _g(st, "uv_attr")
    uvb = None
    for c in "okb":
        tri = _g(st, "tri_" + c, None)
        if tri is None or _n(tri) == 0:          # empty class: torch zeros
            st["rast_" + c] = ctx.zeros((B, H, W, 4), "float32")
            st["uv_" + c] = ctx.zeros((B, H, W, 2), "float32")
            st["tri_" + c] = None
            continue
        tb = _buf(ctx, tri, np.int32)
        st["tri_" + c] = tb
        r = ctx.rasterize(clip, tb, H, W)
        st["rast_" + c] = r
        if uvb is None:
            uvb = _buf(ctx, uv_attr, np.float32)
        out = ctx.empty((B, H, W, 2), "float32")
        ctx.kernel("interpolate")(groups=_groups(npix),
                                  buffers=[r, uvb, tb, out],
                                  push=struct.pack("<II", npix, 2))
        st["uv_" + c] = out
    st["uv_rast_o"] = st["uv_o"]
    _record(st, rast_o=st["rast_o"], rast_k=st["rast_k"], rast_b=st["rast_b"],
            uv_rast_o=st["uv_o"], uv_k=st["uv_k"], uv_b=st["uv_b"])


def pass_albedo(st):
    """Opaque class: per-pixel attributes, shade_albedo, opaque state."""
    ctx = st["ctx"]
    B, H, W = _dims(st)
    dims, npix = (B, H, W), B * H * W
    rast, tri = st["rast_o"], st["tri_o"]
    fam_unattr = int(_g(st, "FAM_UNATTRIBUTED", -1))
    has_fam = _g(st, "MAT_FAM", None) is not None
    if tri is None:                               # empty opaque class (#83)
        st["alb"] = ctx.zeros(dims + (4,), "float32")
        st["w_eff"] = ctx.zeros(dims, "float32")
        st["nrm"] = ctx.zeros(dims + (3,), "float32")
        st["fg"] = ctx.zeros(dims, "uint8")
        st["own_o"] = ctx.zeros(dims, "uint8")
        st["depth"] = ctx.buffer(np.full(dims, FAR, np.float32))
        st["fam_pix"] = ctx.buffer(np.full(dims, fam_unattr, np.int32)) \
            if has_fam else None
        st["mid_o"] = st["i_o"] = ctx.zeros(dims, "int32")
        return
    for name, attr in (("uv2_o", "uv2_attr"), ("vc_o", "vc_attr")):
        a = _g(st, attr, None)
        st[name] = _interp(ctx, rast, a, tri, npix, dims) if a is not None \
            else None
    vpa = _g(st, "vpaint_attr", None)
    if vpa is None:
        raise SystemExit("REFUSED: vulkan albedo needs VPAINT (vpaint_attr): "
                         "--blend-weight vpaint is the only ported weight")
    vp = _interp(ctx, rast, vpa, tri, npix, dims)
    st["vp_o"] = vp.view(dims)
    texb, T = _textures(st)
    alb = ctx.empty(dims + (4,), "float32")
    weff = ctx.empty(dims, "float32")
    remap = 1 if _flag(st, "vpaint_remap", 1) else 0
    ctx.kernel("shade_albedo")(groups=_groups(npix), buffers=[
        rast, st["uv_o"], vp,
        _buf(ctx, _g(st, "tri_mat_o"), np.int32),
        _buf(ctx, _g(st, "tri_mat2_o"), np.int32),
        _buf(ctx, _g(st, "tri_has2_o"), np.float32),
        _buf(ctx, _g(st, "tri_params_o"), np.float32), texb, alb, weff],
        push=struct.pack("<IiI", npix, T, remap))
    st["alb"], st["w_eff"] = alb, weff
    _record(st, uv_o=st["uv_o"], uv2_o=st["uv2_o"], vc_o=st["vc_o"],
            vp_o=st["vp_o"], w_eff=weff, alb_shade=alb)
    # opaque state (80_render_window.py:208-214, 583-640)
    mids = _g(st, "tri_mid_o")
    f_fam_b, f_mid = _face_fam_dev(st, "o", mids)
    outs = {"fg": ctx.empty(dims, "uint8"), "depth": ctx.empty(dims, "float32"),
            "nrm": ctx.empty(dims + (3,), "float32"),
            "fam_pix": ctx.empty(dims, "int32"),
            "own_o": ctx.empty(dims, "uint8"), "mid_o": ctx.empty(dims, "int32"),
            "i_o": ctx.empty(dims, "int32")}
    ctx.kernel("opaque_init")(groups=_groups(npix), buffers=[
        rast, _buf(ctx, _g(st, "tri_norm_o"), np.float32),
        f_fam_b if f_fam_b is not None else f_mid, f_mid,
        outs["fg"], outs["depth"], outs["nrm"], outs["fam_pix"],
        outs["own_o"], outs["mid_o"], outs["i_o"]],
        push=struct.pack("<IiI", npix, fam_unattr, 1 if has_fam else 0))
    if not has_fam:
        outs["fam_pix"] = None
    st.update(outs)
    st["fg_o"], st["depth_o"] = outs["fg"], outs["depth"]
    # sf_effects' scene depth is _frag_depth(depth_o, fg_o) of the OPAQUE
    # class (80_render_window.py:1707), so take it before mask_class
    # updates depth/fg in place.
    zl = ctx.empty(dims, "float32")
    ctx.kernel("frag_depth")(groups=_groups(npix),
                             buffers=[outs["depth"], outs["fg"], zl],
                             push=struct.pack("<I", npix))
    st["zl_o"] = zl
    _record(st, fg_o=outs["fg"], depth_o=outs["depth"], i_o=outs["i_o"],
            mid_o=outs["mid_o"])


def pass_mask_class(st):
    """MASK class resolve (alpha test) into the opaque state, in place."""
    ctx = st["ctx"]
    B, H, W = _dims(st)
    npix = B * H * W
    _record(st, alb_opaque=st["alb"], fg_opaque=st["fg"], nrm_opaque=st["nrm"],
            depth_opaque=st["depth"], fam_pix_opaque=st.get("fam_pix"),
            own_o_opaque=st["own_o"])
    if st.get("tri_k") is None:
        return
    texb, T = _textures(st)
    f_fam, _ = _face_fam_dev(st, "k", _g(st, "tri_mid_k"))
    fam_pix = st.get("fam_pix")
    has_fam = f_fam is not None and fam_pix is not None
    f_mat = _buf(ctx, _g(st, "tri_mat_k"), np.int32)
    ctx.kernel("mask_class")(groups=_groups(npix), buffers=[
        st["rast_k"], st["uv_k"], f_mat,
        _buf(ctx, _g(st, "tri_cut_k"), np.float32),
        _buf(ctx, _g(st, "tri_norm_k"), np.float32),
        f_fam if has_fam else f_mat, texb,
        st["alb"], st["nrm"], st["depth"], st["fg"],
        fam_pix if has_fam else st["depth"], st["own_o"]],
        push=struct.pack("<IiI", npix, T, 1 if has_fam else 0))
    _record(st, alb_mask=st["alb"], fg_mask=st["fg"], depth_mask=st["depth"],
            nrm_mask=st["nrm"], fam_pix_mask=fam_pix, own_o_mask=st["own_o"])


def pass_blend_class(st):
    """BLEND class: two-layer albedo on rast_b, then the alpha-over composite."""
    ctx = st["ctx"]
    B, H, W = _dims(st)
    dims, npix = (B, H, W), B * H * W
    if st.get("tri_b") is None:
        _record(st, alb_blend=st["alb"], fg_blend=st["fg"], nrm_blend=st["nrm"])
        _zfc(st)
        _unlit_init(st)
        return
    rast, tri = st["rast_b"], st["tri_b"]
    mids = _np(_g(st, "tri_mid_b"), np.int32)
    f_fam = _mat_fam(st, mids)
    _warn_census(st, f_fam)
    vp = _interp(ctx, rast, _g(st, "vpaint_attr"), tri, npix, dims)
    texb, T = _textures(st)
    alb_b = ctx.empty(dims + (4,), "float32")
    wb = ctx.empty(dims, "float32")
    remap = 1 if _flag(st, "vpaint_remap", 1) else 0
    ctx.kernel("shade_albedo")(groups=_groups(npix), buffers=[
        rast, st["uv_b"], vp,
        _buf(ctx, _g(st, "tri_mat_b"), np.int32),
        _buf(ctx, _g(st, "tri_mat2_b"), np.int32),
        _buf(ctx, _g(st, "tri_has2_b"), np.float32),
        _buf(ctx, _g(st, "tri_params_b"), np.float32), texb, alb_b, wb],
        push=struct.pack("<IiI", npix, T, remap))
    st["alb_b"] = alb_b
    _record(st, vp_b=vp.view(dims), alb_b=alb_b)
    _sf_effects(st, rast, tri, mids, f_fam, alb_b, npix, dims)
    fam_pix = st.get("fam_pix")
    has_fam = f_fam is not None and fam_pix is not None
    nb = _buf(ctx, _g(st, "tri_norm_b"), np.float32)
    ctx.kernel("shade_blend")(groups=_groups(npix), buffers=[
        rast, alb_b, nb, ctx.buffer(f_fam) if has_fam else nb,
        st["alb"], st["nrm"], st["depth"], st["fg"],
        fam_pix if has_fam else st["depth"], st["own_o"]],
        push=struct.pack("<II", npix, 1 if has_fam else 0))
    _record(st, alb_blend=st["alb"], fg_blend=st["fg"], nrm_blend=st["nrm"],
            fam_pix_blend=fam_pix, own_o_blend=st["own_o"])
    _zfc(st)
    _unlit_init(st)


def _unlit_init(st):
    """unlit_o is None in torch until the SFAM block writes it; the Vulkan
    SFAM kernels max() into it, so it starts as zeros (KERNELS.md item 3)."""
    if st.get("unlit") is None:
        B, H, W = _dims(st)
        st["unlit"] = st["ctx"].zeros((B, H, W), "float32")


def _zfc(st):
    """zfc_o = _frag_depth(depth, fg) on the composited depth/fg
    (80_render_window.py:2636): the dirocc / ss-shadow / playermodel depth
    buffer, raster orientation (passes_players reads st["zfc"])."""
    ctx = st["ctx"]
    B, H, W = _dims(st)
    npix = B * H * W
    zfc = ctx.empty((B, H, W), "float32")
    ctx.kernel("frag_depth")(groups=_groups(npix),
                             buffers=[st["depth"], st["fg"], zfc],
                             push=struct.pack("<I", npix))
    st["zfc"] = zfc
    _record(st, zfc=zfc)


# sf_effects_shade.comp b5 `cols`: EXT2 keys in kernel order
_FX_COLS = (["sf_fx_opacity_scale", "sf_fx_fresnel_exp",
             "sf_fx_fresnel_falloff", "sf_fx_fresnel_min",
             "sf_fx_fresnel_max", "sf_fx_feather_dist",
             "sf_fx_feather_falloff", "sf_fx_fade_dist", "sf_fx_fade_falloff",
             "sf_fx_fade_min", "sf_fx_fade_max", "sf_fx_color_boost",
             "sf_fx_has_tintmask", "sf_fx_has_mask1", "sf_fx_has_mask2",
             "sf_fx_has_mask3"]
            + [f"sf_fx_m{i}_{s}" for i in (1, 2, 3)
               for s in ("pu", "pv", "su", "sv")])
_FOG_KEYS = ("m0x", "m0y", "m0z", "m0w", "m1x", "m1y", "m2w", "m3x", "m3y",
             "m3z", "m4x", "m4y", "m4z", "m4w", "m5x", "m5y", "m5z", "m5w",
             "m7x", "m7y", "m7z", "m7w", "m8x")
_FX_FLAGS = ("backfaces", "depth_feather", "tint_mask", "fog", "additive")


def _ext2_cols(st, keys):
    ext2 = _g(st, "EXT2", None)
    if ext2 is None:                       # dump form: EXT2_NAMES/EXT2_COLS
        ext2 = dict(zip([str(s) for s in _np(_g(st, "EXT2_NAMES"))],
                        _np(_g(st, "EXT2_COLS"), np.int64).tolist()))
    return np.array([int(ext2[k]) for k in keys], np.int32)


def _fx_static(st):
    """Per-run tables of sf_effects_shade (cached per context)."""
    ctx = st["ctx"]

    def make():
        mat_fam = _np(_g(st, "MAT_FAM"), np.int32)
        ext2 = _np(_g(st, "MAT_EXT2"), np.float32)
        ttab = _g(st, "T_SF_FX", None)
        if ttab is None:
            ttab = np.stack([_np(_g(st, k), np.int32) for k in
                             ("T_SF_FXM1", "T_SF_FXM2", "T_SF_FXM3",
                              "T_SF_FXTINT")])
        fogcb = _g(st, "sf_fogcb", None)
        if fogcb is None:
            cb = _g(st, "_sf_fog_cb")()
            fogcb = np.array([float(cb[k]) for k in _FOG_KEYS]
                             + [float(c) for c in _g(st, "FOG_COLOR")],
                             np.float32)
        flags = _g(st, "sf_fx_flags", None)
        if flags is None:
            sc = _g(st, "SF_COMBO")["effects"]
            flags = [int(bool(sc[k])) for k in _FX_FLAGS]
        fam = _np(_g(st, "FAMTEX"), np.uint8)
        bits = sum(int(f) << i for i, f in enumerate(_np(flags).tolist()))
        return {"mat_fam": ctx.buffer(mat_fam), "ext2": ctx.buffer(ext2),
                "cols": ctx.buffer(_ext2_cols(st, _FX_COLS)),
                "ttab": ctx.buffer(_np(ttab, np.int32)),
                "famtex": ctx.buffer(fam.view(np.uint32).reshape(fam.shape[:3])),
                "fogcb": ctx.buffer(_np(fogcb, np.float32)),
                "TF": int(fam.shape[1]), "nmat": int(mat_fam.shape[0]),
                "ncol": int(ext2.shape[1]), "flags": bits}
    return _cached(ctx, "fx_static", make)


def _sf_effects(st, rast, tri, mids, f_fam, alb_b, npix, dims):
    """csgo_effects on the blend class (80_render_window.py:1700-1722):
    rewrites alb_b in place on effects pixels, before shade_blend."""
    fe = int(_g(st, "FAM_EFFECTS", -1))
    if not (_flag(st, "sf_effects", False) and fe >= 0 and f_fam is not None
            and (f_fam == fe).any()):
        return
    if int(_flag(st, "sf_tools_vis", 0) or 0) != 0:
        raise SystemExit("REFUSED: vulkan sf_effects: --sf-tools-vis is not "
                         "ported")
    ctx = st["ctx"]
    B, H, W = dims
    fx = _fx_static(st)
    vcb = _interp(ctx, rast, _g(st, "vc_attr"), tri, npix, dims)
    wpe = _interp(ctx, rast, _g(st, "vpos_attr"), tri, npix, dims)
    tsec = st.get("tsec")
    tsec = np.zeros(B, np.float32) if tsec is None else _np(tsec, np.float32)
    n, f = float(_g(st, "PROJ_NEAR", 0.05)), float(_g(st, "PROJ_FAR", 800.0))
    p22, p23 = -(f + n) / (f - n), -2 * f * n / (f - n)
    S = float(_g(st, "S", 0.0254))
    ctx.kernel("sf_effects_shade")(groups=_groups(npix), buffers=[
        rast, _buf(ctx, _g(st, "tri_norm_b"), np.float32),
        ctx.buffer(_np(mids, np.int32)), fx["mat_fam"], fx["ext2"],
        fx["cols"], fx["ttab"], fx["famtex"], st["uv_b"], wpe, vcb,
        st["zl_o"], ctx.buffer(_np(st["eye"], np.float32)[:B]),
        ctx.buffer(_np(st["fwd"], np.float32)[:B]), ctx.buffer(tsec[:B]),
        fx["fogcb"], alb_b],
        push=struct.pack("<IIIIiiIfff", npix, H * W, fx["ncol"], fx["nmat"],
                         fx["TF"], fe, fx["flags"],
                         np.float32(1) / np.float32(S),
                         np.float32(2.0 / p23), np.float32((p22 - 1.0) / p23)))
    _record(st, wp_e=wpe, vcb=vcb, zl_e=st["zl_o"], alb_b_fx=alb_b)


def _warn_census(st, f_fam):
    """water_fancy blend branch is not wired (KERNELS.md): say so once when
    such faces are in the visible blend set."""
    if f_fam is None:
        return
    for flag, fid in (("water_fancy", "FAM_WATER_FANCY"),):
        f = int(_g(st, fid, -1))
        if f >= 0 and _flag(st, flag, False) and (f_fam == f).any() \
                and fid not in _STATE["warned"]:
            _STATE["warned"].add(fid)
            print(f"vk passes_geom: {int((f_fam == f).sum())} visible blend "
                  f"faces of {fid} (--{flag.replace('_', '-')}); that branch "
                  f"of _shade_blend is not ported, those pixels will differ",
                  flush=True)


def pass_sky_pass(st):
    """rgb = composed.flip(1); rgb = where(~fg_f, sky_pass(mvp), rgb)."""
    import torch
    ctx = st["ctx"]
    B, H, W = _dims(st)
    npix = B * H * W
    cube = _g(st, "SKY_CUBE", None)
    if cube is None:
        raise SystemExit("REFUSED: vulkan sky_pass needs SKY_CUBE (the "
                         "gradient sky fallback is not ported)")
    cb = _cached(ctx, ("sky_cube", id(cube)),
                 lambda: ctx.buffer(_np(cube, np.float32)))
    N = int(cube.shape[1])
    composed = _buf(ctx, st["composed"], np.float32)
    rgb = _flip_rows(ctx, composed, B, H, W * 3 * 4)
    fg_f = _flip_rows(ctx, st["fg"], B, H, W)
    # torch reads SKY_MVP (= the whole BATCH's mvp, 80:17), not the inner
    # chunk's; vk_render_window passes it as st["sky_mvp"].
    mvp = st.get("sky_mvp")
    mvp = st["mvp"] if mvp is None else mvp
    mvp = mvp if torch.is_tensor(mvp) else torch.from_numpy(_np(mvp, np.float32))
    if not mvp.is_cuda and torch.cuda.is_available():
        mvp = mvp.cuda()
    # same op as 45_sky.py:33 on the same batch shape. render_window sets
    # SKY_MVP = the whole batch's mvp (80:17) and _post_chain takes
    # SKY_MVP[:B_chunk]; with --lod-per-frame every inner chunk is ONE
    # frame, so torch draws every frame's sky with frame 0's camera and a
    # batch-1 inverse. Reproduced (measured on inferno_p0_*_prod).
    tb = 1 if _flag(st, "lod_per_frame", False) else B   # torch's batch
    inv = torch.linalg.inv(mvp[:tb].float()).expand(B, 4, 4)
    invb = ctx.buffer(inv.detach().cpu().numpy().astype(np.float32))
    th = float(_flag(st, "sky_cube_zrot", 115.0)) * 3.141592653589793 / 180.0
    import math
    push = lambda wa: struct.pack("<IIIifffII", B, H, W, N,
                                  np.float32(math.cos(th)),
                                  np.float32(math.sin(th)),
                                  np.float32(float(_g(st, "SKY_LEVEL"))), wa,
                                  1 if tb == 1 else 0)
    if _checking(st):
        sky = ctx.empty((B, H, W, 3), "float32")
        ctx.kernel("sky_pass")(groups=_groups(npix),
                               buffers=[invb, cb, fg_f, sky], push=push(1))
        _record(st, sky=sky)
    ctx.kernel("sky_pass")(groups=_groups(npix),
                           buffers=[invb, cb, fg_f, rgb], push=push(0))
    st["scene_rgb"], st["fg_f"] = rgb, fg_f
    _record(st, scene_rgb=rgb)


def pass_hdr_store(st):
    """RGBA16F scene store (clamp + fp16 RNE), in place."""
    ctx = st["ctx"]
    rgb = st["scene_rgb"]
    n = rgb.size
    if _flag(st, "hdr_scene_format", "VK_FORMAT_R16G16B16A16_SFLOAT") != \
            "VK_FORMAT_R16G16B16A16_SFLOAT":
        raise SystemExit("REFUSED: vulkan hdr_store ports RGBA16F only")
    ctx.kernel("hdr_store")(groups=_groups(n), buffers=[rgb],
                            push=struct.pack("<I", n))
    st["hdr"] = rgb
    _record(st, hdr=rgb)


def tone_lut():
    """Exact _tone_encode for every float16 in [0, 1]: torch runs this tail in
    float64 (pow with the double 1/2.2, then trunc(x*255) in double)."""
    h = np.arange(HALF_ONE + 1, dtype=np.uint16).view(np.float16) \
        .astype(np.float64)
    e = np.power(h, 1 / 2.2)
    return e.astype(np.float32), (e * 255).astype(np.uint8)


def pass_tone_encode(st):
    ctx = st["ctx"]
    hdr = st["hdr"]
    n = hdr.size
    lf, lu = _cached(ctx, "tone_lut",
                     lambda: tuple(ctx.buffer(a) for a in tone_lut()))
    out = ctx.empty(hdr.shape, "uint8")
    chk = _checking(st)
    outf = ctx.empty(hdr.shape, "float32") if chk else hdr
    ctx.kernel("tone_encode")(groups=_groups(n), buffers=[hdr, out, outf, lf, lu],
                              push=struct.pack("<III", n, 1 if chk else 0, 1))
    st["post_encode_u8"] = out
    _record(st, encoded=outf if chk else None, post_encode_u8=out)


def pass_b3_blur(st):
    """The batch-3 5-tap horizontal Gaussian on the final uint8 frame."""
    ctx = st["ctx"]
    src = st.get("pre_blur_u8")
    src = st["post_encode_u8"] if src is None else _buf(ctx, src, np.uint8)
    B, H, W = src.shape[:3]
    if int(_flag(st, "b3_filters", 1) or 0):
        dst = ctx.empty(src.shape, "uint8")
        ctx.kernel("b3_blur")(groups=_groups(B * H * W), buffers=[src, dst],
                              push=struct.pack("<5I4f", B, H, W, 5, 0,
                                               np.float32(1.0 / W),
                                               np.float32(1.0 / H),
                                               np.float32(1) / np.float32(W),
                                               np.float32(1) / np.float32(H)))
    else:
        dst = src
    st["post_blur_u8"] = dst
    st["frame"] = dst.numpy()
    _record(st, pre_blur_u8=src, post_blur_u8=st["frame"])


PASSES = {"raster": pass_raster, "albedo": pass_albedo,
          "mask_class": pass_mask_class, "blend_class": pass_blend_class,
          "sky_pass": pass_sky_pass, "hdr_store": pass_hdr_store,
          "tone_encode": pass_tone_encode, "b3_blur": pass_b3_blur}


def register(VK_PASSES, ns=None):
    """Fill this module's entries of the VK_PASSES registry. `ns` is the
    renderer's shared namespace (globals() of the stage files), read for
    args, H, W, textures, MAT_FAM, SKY_CUBE, SKY_LEVEL and the FAM_* ids."""
    missing = [k for k in PASSES if k not in VK_PASSES]
    if missing:
        raise KeyError(f"passes_geom.register: registry lacks {missing}")
    if ns is not None:
        _STATE["ns"] = ns
    _STATE["checked"] = False
    for k, fn in PASSES.items():
        VK_PASSES[k] = fn
    return VK_PASSES
