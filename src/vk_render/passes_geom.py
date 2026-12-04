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
mask_class / blend_class; zfc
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
concatenate; sky_pass uses the chunk's own st["mvp"] (FIXES.md #2).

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


def _copy(ctx, src):
    """Device copy of a vkr.Buffer (copy_words.comp)."""
    dst = ctx.empty(src.shape, src.dtype)
    n = src.nbytes // 4
    ctx.kernel("copy_words")(groups=_groups(n),
                             buffers=[src.view((n,), "uint32"),
                                      dst.view((dst.nbytes // 4,), "uint32")],
                             push=struct.pack("<III", n, 0, 0))
    return dst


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
            ("texture_animation", False),
            # --tonemap / --srgb-encode / --post-order / --post-decode /
            # --tm-prescale / --pre-exposure: any per-element chain is exact
            # through tone_encode's table (FIXES.md #8; tone_lut.tone_mode
            # refuses the non-elementwise ones).
            ("bloom", False), ("supersample", 1), ("cmaa", "off"),
            ("fog", False),
            # --engine-exposure on: ported (FIXES.md #15b; tone_lut.engine_mode
            # refuses the parts of the chain that are not)
            # FIXES.md #16: the directional-lightmap page (and its tangent-frame
            # fix) is torch-only; no vulkan kernel reads the direction page
            ("gt_lm_direction", None),
            # FIXES.md #8 colour experiments, torch-only until ported:
            ("vc_tint", "off"), ("tint_space", "srgb"),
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


def _ecc_buffers(st):
    """(table, pages, TM, npages) device buffers for shade_albedo's engine
    colour path (FIXES.md #9), from the renderer's packed ECC_TAB /
    ECC_PAGES (stages/04_part.py; layout in shaders/shade_albedo.comp
    b12/b13), or None when the pack carries no colour_graft tables."""
    if "ecc" in _STATE:
        return _STATE["ecc"]
    tab = _g(st, "ECC_TAB", None)
    if tab is None:
        _STATE["ecc"] = None
        return None
    ctx = st["ctx"]
    pages = _np(_g(st, "ECC_PAGES"), np.uint8)
    _STATE["ecc"] = (_buf(ctx, tab, np.float32), ctx.buffer(pages.view(np.uint32)),
                     int(_g(st, "ECC_TM")), int(_g(st, "ECC_K")))
    return _STATE["ecc"]


def _albedo_ecc_args(st, mids, vc, fallback):
    """Extra shade_albedo bindings + push tail (ecc_on, TM, npages)."""
    e = _ecc_buffers(st)
    ctx = st["ctx"]
    if e is None or vc is None:
        return [fallback, fallback, fallback, fallback], struct.pack("<Iii", 0, 1, 0)
    tab, pg, TM, K = e
    return ([_buf(ctx, mids, np.int32), vc, tab, pg],
            struct.pack("<Iii", 1, TM, K))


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
    ex, ep = _albedo_ecc_args(st, _g(st, "tri_mid_o"), st["vc_o"], rast)
    ctx.kernel("shade_albedo")(groups=_groups(npix), buffers=[
        rast, st["uv_o"], vp,
        _buf(ctx, _g(st, "tri_mat_o"), np.int32),
        _buf(ctx, _g(st, "tri_mat2_o"), np.int32),
        _buf(ctx, _g(st, "tri_has2_o"), np.float32),
        _buf(ctx, _g(st, "tri_params_o"), np.float32), texb, alb, weff] + ex,
        push=struct.pack("<IiI", npix, T, remap) + ep)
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
    # fg_o / depth_o are the OPAQUE class's (torch keeps them as separate
    # tensors); mask_class / blend_class update fg / depth in place, so
    # keep device copies (effects' _zl, passes_surf.blend_families).
    st["fg_o"] = _copy(ctx, outs["fg"])
    st["depth_o"] = _copy(ctx, outs["depth"])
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
    # vcb before shade_albedo: the engine colour path reads the instance
    # tint (torch interpolates vcb before its shade_albedo call too).
    st["blend_vcb"] = _interp(ctx, rast, _g(st, "vc_attr"), tri, npix, dims)
    ex, ep = _albedo_ecc_args(st, mids, st["blend_vcb"], rast)
    ctx.kernel("shade_albedo")(groups=_groups(npix), buffers=[
        rast, st["uv_b"], vp,
        _buf(ctx, _g(st, "tri_mat_b"), np.int32),
        _buf(ctx, _g(st, "tri_mat2_b"), np.int32),
        _buf(ctx, _g(st, "tri_has2_b"), np.float32),
        _buf(ctx, _g(st, "tri_params_b"), np.float32), texb, alb_b, wb] + ex,
        push=struct.pack("<IiI", npix, T, remap) + ep)
    st["alb_b"] = alb_b
    _record(st, vp_b=vp.view(dims), alb_b=alb_b)
    # 80:1629-1770: effects then water on alb_b, between the blend class's
    # shade_albedo and its composite -- passes_surf.blend_families (exactly
    # once; it owns sf_effects_shade and water_fancy_shade).
    bf = st.get("blend_families")
    if bf is None:
        raise SystemExit("REFUSED: vulkan blend_class needs passes_surf's "
                         "blend_families (effects + water); surface_pbr "
                         "must run first")
    st["alb_b"] = alb_b
    st["f_mid_b"] = mids
    st["f_norm_b"] = _buf(ctx, _g(st, "tri_norm_b"), np.float32)
    st["blend_wpos"] = _interp(ctx, rast, _g(st, "vpos_attr"), tri, npix, dims)
    # water's scene = alb / depth / fg after the MASK class, i.e. the
    # current state (shade_blend below is the first to change it again)
    st["alb_mask"], st["depth_mask"], st["fg_mask"] = \
        st["alb"], st["depth"], st["fg"]
    pre = st.get("aov", {}).get("alb_b")
    bf(st)
    alb_b = st["alb_b"]
    if _checking(st):
        # torch's alb_b is shade_albedo's output (pre effects/water);
        # blend_families re-records it post: compare that as rgb_b/a_raw_b
        post = _np(alb_b)
        st["aov"]["alb_b"] = pre
        _record(st, rgb_b=np.ascontiguousarray(post[..., :3]),
                a_raw_b=np.ascontiguousarray(post[..., 3]))
    _record(st, wp_e=st["blend_wpos"], vcb=st["blend_vcb"])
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
    # torch's sky camera is this chunk's own mvp (render_window sets
    # SKY_MVP = mvp[c0:c1] per chunk, FIXES.md #2).
    mvp = st["mvp"]
    mvp = mvp if torch.is_tensor(mvp) else torch.from_numpy(_np(mvp, np.float32))
    if not mvp.is_cuda and torch.cuda.is_available():
        mvp = mvp.cuda()
    # same op as 45_sky.py:33 on the same batch shape (the chunk's B; a
    # batch of one takes torch's cuBLAS path -> push.gemm).
    tb = B
    inv = torch.linalg.inv(mvp.float())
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
    """RGBA16F scene store (clamp + fp16 RNE), in place. Under
    --engine-exposure on, first CS2's auto-exposure for each frame of the
    chunk, in frame order (72_scope.py `_ae_expose`, FIXES.md #15b)."""
    ctx = st["ctx"]
    rgb = st["scene_rgb"]
    n = rgb.size
    if _flag(st, "hdr_scene_format", "VK_FORMAT_R16G16B16A16_SFLOAT") != \
            "VK_FORMAT_R16G16B16A16_SFLOAT":
        raise SystemExit("REFUSED: vulkan hdr_store ports RGBA16F only")
    ns = _STATE["ns"]
    if ns is not None and tone_mode(ns) == 3:
        _ae_expose(st, rgb)
    ctx.kernel("hdr_store")(groups=_groups(n), buffers=[rgb],
                            push=struct.pack("<I", n))
    st["hdr"] = rgb
    _record(st, hdr=rgb)


# --- CS2 auto-exposure (--engine-exposure on; FIXES.md #15, #15b) ----------
# The controller is torch's own post/tonemap.py EngineExposure (made by the
# renderer's `_ae_new`), stepped on the host; the per-frame GPU work is
# ae_frame.comp (sky pre-multiply + RGBA16F store + histogram build) and
# ae_lum.comp (the average pass). The vulkan backend keeps its OWN states and
# row -> exposure map, keyed like 72_scope.py's (one per session agent; the
# warm-up isolated), so a --vk-check run, where torch renders the batch first,
# advances each controller exactly once per frame on each side.
_AE = {"state": {}, "row_e": {}}


def _host(ns, name):
    """A renderer global only the Python-driven path reads (controller
    factory, row -> agent map, warm-up flag, batch origin). vkr_render gets
    the same facts from the bundle (AE_PARAMS, frames/agent, frame index), so
    these are deliberately NOT written as `ns["NAME"]`: the exporter's
    pass-key scan (export_bundle.pass_reads) would demand them in bundles."""
    return ns[name]


def _ae_state(ns, row):
    rows = _host(ns, "ROW_AGENT")
    ag = int(rows[row]) if row < len(rows) else 0
    key = ("warm", ag) if _host(ns, "WARMING_UP")[0] else ag
    if key not in _AE["state"]:
        _AE["state"][key] = _host(ns, "_ae_new")()
    return _AE["state"][key]


def ae_row_exposure(row):
    """The exposure the world of `row` was encoded with (the playermodel layer
    reads it; 1.0 for rows with no world pass, as AE_ROW_E.get(row, 1.0))."""
    return _AE["row_e"].get(row, 1.0)


def _ae_expose(st, rgb):
    ctx = st["ctx"]
    ns = _STATE["ns"]
    B, H, W = _dims(st)
    hw = H * W
    fg_f = st["fg_f"]
    dt = 1.0 / max(_host(ns, "args").fps, 1)
    row0 = int(_host(ns, "VS_FRAME0")[0]) + int(st.get("c0", 0))
    sums = ctx.zeros((B,), "uint32")
    lum = ctx.empty((B,), "float32")
    inv_npx = 1.0 / max(float(hw), 1.0)
    k_frame, k_lum = ctx.kernel("ae_frame"), ctx.kernel("ae_lum")
    es = []
    for b in range(B):
        row = row0 + b
        sa = _ae_state(ns, row)
        e = sa.step(float(getattr(sa, "pending_L", 0.0)), dt)
        k_frame(groups=_groups(hw), buffers=[rgb, fg_f, sums],
                push=struct.pack("<IIf", hw, b, np.float32(e)))
        k_lum(groups=(1,), buffers=[sums, lum],
              push=struct.pack("<IId", b, 1, inv_npx))
        L = float(lum.numpy()[b])                # one readback per frame
        sa.pending_L = L
        es.append(e)
        if not _host(ns, "WARMING_UP")[0]:
            _AE["row_e"][row] = e
            print(f"VK-ENGINE-EXPOSURE f{row:06d}: L {L:.5f} -> exposure "
                  f"{e:.5f}", flush=True)
    st["ae_e"] = ctx.buffer(np.asarray(es, np.float32))
    _record(st, ae_exposure=np.asarray(es, np.float32))


def _engine_post(ctx, src, e_buf, B, H, W, store, write_u8, write_float):
    """engine_post.comp over (B,H,W,3) float32 `src`: (u8, float) buffers."""
    ns = _STATE["ns"]
    from tone_lut import engine_params, cc_lut_array
    cc = _cached(ctx, "engine_cc_lut",
                 lambda: (ctx.buffer(cc_lut_array(ns))
                          if ns.get("CC_LUT") is not None else ctx.zeros((1,))))
    npx = B * H * W
    out = ctx.empty((B, H, W, 3), "uint8") if write_u8 else _cached(
        ctx, "engine_u8_dummy", lambda: ctx.zeros((4,), "uint8"))
    outf = ctx.empty((B, H, W, 3), "float32") if write_float else src
    ctx.kernel("engine_post")(
        groups=_groups(npx), buffers=[src, e_buf, cc, out, outf],
        push=struct.pack("<5I", H * W, npx, int(write_float), int(write_u8),
                         int(store)) + engine_params(ns))
    return out, outf


def engine_layer(ctx, acc_rgb, B, H, W):
    """The playermodel layer through the engine chain with its rows' world
    exposures (75_playermodel.py: _tone_encode(_hdr_store(acc_rgb), ...,
    exposure=AE_ROW_E[b0+i])): float32 (B,H,W,3), raster orientation."""
    ns = _STATE["ns"]
    b0 = int(_host(ns, "VS_FRAME0")[0])
    e = ctx.buffer(np.asarray([ae_row_exposure(b0 + i) for i in range(B)],
                              np.float32))
    _u8, f = _engine_post(ctx, acc_rgb, e, B, H, W, store=1, write_u8=0,
                          write_float=1)
    return f


def tone_lut():
    """_tone_encode for every float16 in [0, 1] as it was when torch ran this
    tail in float64. UNUSED since FIXES.md #1 (RIPPLE float32): the kernel's
    float32 powf_cuda path is torch's arithmetic now (use_lut = 0)."""
    h = np.arange(HALF_ONE + 1, dtype=np.uint16).view(np.float16) \
        .astype(np.float64)
    e = np.power(h, 1 / 2.2)
    return e.astype(np.float32), (e * 255).astype(np.uint8)


from tone_lut import TONE_HALVES, tone_mode, tone_lut_engine  # noqa: E402  FIXES.md #8


def tone_luts(ctx, ns):
    """(mode, lut_f buffer, lut_u8 buffer) for the run, cached per context."""
    m = tone_mode(ns)
    if m == 3:
        raise RuntimeError("tone_luts: mode 3 (--engine-exposure on) has no "
                           "per-channel table; callers use engine_post")
    if m == 0:
        lf, lu = _cached(ctx, "tone_lut", lambda: tuple(ctx.buffer(a) for a in tone_lut()))
    else:
        lf, lu = _cached(ctx, "tone_lut_engine",
                         lambda: tuple(ctx.buffer(a) for a in tone_lut_engine(ns)))
    return m, lf, lu


def pass_tone_encode(st):
    ctx = st["ctx"]
    hdr = st["hdr"]
    n = hdr.size
    if _STATE["ns"] is not None and tone_mode(_STATE["ns"]) == 3:
        B, H, W = _dims(st)
        chk = _checking(st)
        out, outf = _engine_post(ctx, hdr, st["ae_e"], B, H, W, store=0,
                                 write_u8=1, write_float=chk)
        st["post_encode_u8"] = out
        _record(st, encoded=outf if chk else None, post_encode_u8=out)
        return
    mode, lf, lu = tone_luts(ctx, _STATE["ns"])
    out = ctx.empty(hdr.shape, "uint8")
    chk = _checking(st)
    outf = ctx.empty(hdr.shape, "float32") if chk else hdr
    ctx.kernel("tone_encode")(groups=_groups(n), buffers=[hdr, out, outf, lf, lu],
                              push=struct.pack("<III", n, 1 if chk else 0, mode))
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
