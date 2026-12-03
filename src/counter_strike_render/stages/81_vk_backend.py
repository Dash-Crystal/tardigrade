# --- Vulkan backend integration + AOV capture (src/vk_render/CONTRACT.md) ---
#
# Two things live here, both inert at the defaults:
#
#   1. AOV CAPTURE (--aov-dump DIR, --aov-frames A:B). render_window and the
#      lighting functions it calls carry `if AOV_ON: _aov(name, tensor)` at
#      the points listed in src/vk_render/AOVS.md. AOV_ON stays False unless
#      the flag (or --vk-check) is given, so the default path pays one global
#      bool test per site and nothing else -- no copy, no sync.
#   2. THE BACKEND SWITCH. 90_selftestsb calls RENDER_WINDOW at its warm-up
#      and batch sites. Under --backend torch it IS render_window (the same
#      function object); under --backend vulkan it is vk_render_window, or
#      under --vk-check a wrapper that renders with both and runs
#      vk_render.parity on the AOVs.

RENDER_WINDOW = render_window

# ---------------------------------------------------------------- AOVs ----
AOV_ON = bool(args.aov_dump) or (args.backend == "vulkan" and args.vk_check)
AOV_STATE = {"live": False, "scope": None, "cur": {}, "geo": set(),
             "rows": [], "chunk": 0, "last": None, "globals_done": False}


def _aov_parse_frames(spec):
    if not spec:
        return (None, None)
    try:
        a, b = spec.split(":")
        return (int(a) if a.strip() else None, int(b) if b.strip() else None)
    except ValueError:
        raise SystemExit(f"REFUSED: --aov-frames {spec!r} is not A:B "
                         f"(integers, either side may be empty)")


AOV_FRAMES = _aov_parse_frames(args.aov_frames)
if args.aov_dump:
    os.makedirs(args.aov_dump, exist_ok=True)
    print(f"AOV DUMP: {args.aov_dump} frames "
          f"{args.aov_frames or 'all'} (names: src/vk_render/AOVS.md)",
          flush=True)


def _aov_np(t):
    """torch/py value -> numpy, dtype per AOVS.md: float16 stays float16,
    other floats float32, bool uint8, uint8 stays, other ints int32. Always a
    COPY, so later in-place writes to the tensor cannot reach the dump."""
    if torch.is_tensor(t):
        t = t.detach()
        if t.dtype == torch.bool:
            t = t.to(torch.uint8)
        elif t.dtype in (torch.float64, torch.bfloat16):
            t = t.float()
        elif t.dtype in (torch.int64, torch.int16, torch.int8):
            t = t.to(torch.int32)
        return t.to("cpu", copy=True).numpy()
    a = np.array(t)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    elif a.dtype == np.int64:
        a = a.astype(np.int32)
    elif a.dtype == np.bool_:
        a = a.astype(np.uint8)
    return a


def _aov_begin(mvp, eye, fwd, tsec):
    st = AOV_STATE
    st["cur"], st["geo"], st["rows"], st["scope"] = {}, set(), [], None
    if WARMING_UP[0]:
        st["live"] = False
        return
    f0, n = int(VS_FRAME0[0]), int(mvp.shape[0])
    a, b = AOV_FRAMES
    st["live"] = ((a is None or f0 + n > a) and (b is None or f0 < b))
    if st["live"]:
        st["f0"] = f0
        for k, v in (("mvp", mvp), ("eye", eye), ("fwd", fwd),
                     ("tsec", tsec)):
            if v is not None:
                _aov(k, v, scope=None)


def _aov(name, t, geo=False, scope="world"):
    """Record one AOV for the current render_window call. `scope` gates
    where it may fire: 'world' = inside render_window's world chunk loop,
    'pc' = inside _post_chain's GT lighting block (so gt_* called from other
    families never land under these names), None = anywhere. geo=True marks
    per-chunk geometry (not per-pixel): repeated captures are kept as
    name, name@1, ... instead of being concatenated on the batch axis."""
    st = AOV_STATE
    if not st["live"] or t is None:
        return
    if scope is not None and st["scope"] != scope \
            and not (scope == "world" and st["scope"] == "pc"):
        return
    st["cur"].setdefault(name, []).append(_aov_np(t))
    if geo:
        st["geo"].add(name)


def _aov_scope(scope):
    """Set the capture scope ('world', 'pc' or None); see _aov."""
    AOV_STATE["scope"] = scope


def _aov_world(c0, c1):
    """Enter the world scope for inner chunk [c0, c1) of this call."""
    st = AOV_STATE
    if st["live"]:
        st["scope"] = "world"
        st["rows"].append((c0, c1))


def _aov_globals():
    """One-time per-run globals the passes read. Small arrays are stored
    whole; anything over 512 MiB records only its shape (key `shape:NAME`)."""
    g = {}
    names = ("SUN_COLOR", "SUN_AMBIENT", "sun_dir", "SUN_ANGULAR_W",
             "SKY_LEVEL", "AMBIENT_SKY", "AMBIENT_GROUND", "VOL_REF",
             "LM_OK_T", "H", "W", "CHUNK", "S", "PROJ_NEAR", "PROJ_FAR",
             "IRRMAP", "LIGHTMAP", "IRRADIANCE", "lmattr", "GT_LM_DIR",
             "GT_CSM_DEPTH", "SKY_CUBE", "PROBE_ATLAS", "PROBE_T",
             "PROBE_REF", "PROBE_BAND", "MAT_FAM", "MAT_EXT2", "MAT_PBR",
             "MAT_AO", "DIROCC_S", "DIROCC_W", "DIROCC_H", "DIROCC_B",
             "DIROCC_BT", "DIROCC_VW", "RTV_M14", "RTV_M15", "RTV_INVVP",
             "SS_S", "SS_W", "SS_H", "WEATHER_TINT", "FAM_UNATTRIBUTED",
             "FAM_OVERLAY", "FAM_EFFECTS", "FAM_WATER_FANCY",
             "FAM_BLACK_UNLIT", "FAM_VERTEXLIT", "FAM_LIGHTMAPPEDGENERIC",
             "FAM_IMPORTED", "FAM_GENERIC", "level_cut", "lod_dist",
             # surface / family tables (passes_surf.py, tests/test_val_surf.py)
             "MAT_NRM1", "MAT_NRM2", "NRM_PAGES", "AO_PAGES", "NRM_EDGE",
             "AO_EDGE", "FAMTEX", "MAT_UVSCALE", "MAT_L1EM", "MAT_L2EM",
             "T_SIMPAO", "T_L1COL", "T_L2COL", "T_L0MASK", "T_S3TINT",
             "T_L2CUBE", "T_SF_FXM1", "T_SF_FXM2", "T_SF_FXM3",
             "T_SF_FXTINT", "T_SF_VLTINT", "T_SF_VLAO", "T_SF_VLMETAL",
             "T_SF_VLDETMASK", "T_DETAIL", "T_WWAVES", "T_WFOAM",
             "T_WDEBRIS", "T_WDEBRISN", "T_WEFFECT", "WEFFECT",
             "_WATER_NOISE", "FOG_COLOR", "SKY_TOP", "FAM_SIMPLE",
             "FAM_SIMPLE_3LP", "SIMPLE_ON", "S3LP_ON", "proj")
    G = globals()
    for n in names:
        v = G.get(n)
        if v is None:
            continue
        if isinstance(v, (list, tuple)) and v and torch.is_tensor(v[0]):
            continue
        try:
            a = _aov_np(v)
        except (TypeError, ValueError):
            continue
        if a.dtype == object:
            continue
        if a.nbytes > (512 << 20):
            g[f"shape:{n}"] = np.array(a.shape, dtype=np.int64)
        else:
            g[n] = a
    if G.get("GT_CSM"):
        for i, (m, e) in enumerate(GT_CSM):
            g[f"GT_CSM_MVP{i}"] = _aov_np(m)
            g[f"GT_CSM_EXT{i}"] = _aov_np(e)
    if G.get("FAM_NAMES") is not None:
        g["FAM_NAMES"] = np.array(list(FAM_NAMES), dtype=np.str_)
    if G.get("EXT2") is not None and isinstance(EXT2, dict):
        g["EXT2_NAMES"] = np.array(list(EXT2.keys()), dtype=np.str_)
        g["EXT2_COLS"] = np.array([int(v) for v in EXT2.values()],
                                  dtype=np.int32)
    g["args_json"] = np.array(json.dumps(vars(args), default=str))
    if isinstance(G.get("SF_COMBO"), dict):
        g["SF_COMBO_json"] = np.array(json.dumps(SF_COMBO, default=str))
    return g


def _aov_end():
    """Close the call: pack the captures, write chunkNNNN.npz if dumping,
    and keep the dict in AOV_STATE['last'] for --vk-check."""
    st = AOV_STATE
    live, st["live"], st["scope"] = st["live"], False, None
    if not live:
        st["last"] = None
        return None
    out = {}
    for k, parts in st["cur"].items():
        if k in st["geo"] or len(parts) == 1:
            out[k] = parts[0]
            for j, p in enumerate(parts[1:], 1):
                out[f"{k}@{j}"] = p
        else:
            try:
                out[k] = np.concatenate(parts, 0)
            except ValueError:
                for j, p in enumerate(parts):
                    out[k if j == 0 else f"{k}@{j}"] = p
    out["frame0"] = np.int32(st["f0"])
    out["world_rows"] = np.array(st["rows"], dtype=np.int32).reshape(-1, 2)
    out["chunk"] = np.int32(st["chunk"])
    st["cur"], st["geo"], st["rows"] = {}, set(), []
    st["last"] = out
    if args.aov_dump:
        if not st["globals_done"]:
            np.savez(os.path.join(args.aov_dump, "globals.npz"),
                     **_aov_globals())
            st["globals_done"] = True
        np.savez(os.path.join(args.aov_dump, f"chunk{st['chunk']:04d}.npz"),
                 **out)
    st["chunk"] += 1
    return out


# ------------------------------------------------------- Vulkan backend ----
# The registry later agents fill. ORDER IS THE PIPELINE ORDER of the torch
# render_window under the production profile. Each value is None (unported)
# or a callable `pass_fn(st)` taking the per-batch state dict the driver
# below threads through: st["mvp"/"eye"/"fwd"/"tsec"] in, each pass reads
# what earlier passes left in st and writes its outputs under the AOV names
# of src/vk_render/AOVS.md (so --vk-check can compare them by name), and the
# last pass leaves st["frame"].
VK_PASSES = {
    "cluster_visibility": None,   # 45_sky.py cluster_visibility
    "lod_select": None,           # 80_render_window.py:44-102
    "raster": None,               # 57_simple3lp.py _raster / nvdiffrast
    "albedo": None,               # 57_simple3lp.py shade_albedo, 30_samplers
    "surface_pbr": None,          # 80_render_window.py:595-1222 (normals, rough, ao)
    "mask_class": None,           # 80_render_window.py:1349-1540
    "blend_class": None,          # 80_render_window.py:1542-2230 _shade_blend
    "lightmap_uv": None,          # 80_render_window.py:2428-2506
    "dirocc": None,               # 13_part.py dirocc_resolve + aoproxy_splat
    "ss_shadow": None,            # 13_part.py ss_shadow_target/read
    "weather": None,              # 13_part.py weather_wet
    "gt_baked": None,             # 50_lighting_csm.py gt_baked (lightmap)
    "gt_baked_probe": None,       # 72_scope.py gt_baked_probe
    "gt_csm_shadow": None,        # 50_lighting_csm.py gt_csm_shadow
    "gt_compose": None,           # 17_part.py gt_compose (+ gt_direct)
    "lmg_family_shade": None,     # 52_lightmap_shading.py
    "sun_specular": None,         # 40_post_chain.py:765-827
    "sky_pass": None,             # 45_sky.py sky_pass
    "hdr_store": None,            # 40_post_chain.py _hdr_store
    "tone_encode": None,          # 72_scope.py _tone_encode
    "playermodels": None,         # 75_playermodel.py playermodel_pass
    "b3_blur": None,              # sf_batch3_filters.py b3_blur (80:3359)
}
VK_CTX = None

if args.vk_check and args.backend != "vulkan":
    raise SystemExit("REFUSED: --vk-check compares the vulkan backend "
                     "against torch; it needs --backend vulkan.")

if args.backend == "vulkan":
    _vk_src = os.path.join(_SRC, "vk_render") if "_SRC" in globals() \
        else os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "vk_render")
    # APPENDED, not inserted: the source tree holds a `vkr/` package without
    # the compiled `_vkr`, and inserting it first shadowed the built package
    # on PYTHONPATH (build/python), so `import vkr` found the source copy.
    if _vk_src not in sys.path:
        sys.path.append(_vk_src)
    try:
        import vkr                                            # noqa: E402
    except ImportError as _e:
        raise SystemExit(
            f"REFUSED: --backend vulkan needs the `vkr` module, and "
            f"`import vkr` failed ({_e}). Build it as described in "
            f"src/vk_render/BUILD.md and put its build/python first on "
            f"PYTHONPATH (searched {_vk_src} last).")
    __import__("passes_light").register(VK_PASSES, globals())  # lighting passes
    __import__("passes_surf").register(VK_PASSES, globals())   # surface + families
    __import__("passes_players").register(VK_PASSES, globals())  # playermodels
    __import__("passes_geom").register(VK_PASSES, globals())  # raster..blend, sky..b3

    def _vk_missing():
        return [k for k, v in VK_PASSES.items() if v is None]

    def vk_render_window(mvp, eye, fwd, tsec=None):
        """Same signature and return contract as render_window: a CUDA
        torch.uint8 tensor (B, H_out, W_out, 3), row 0 = TOP of the image,
        after playermodels, flash, viewmodel and the b3 blur. 90_selftestsb
        slices it, copies it into pinned host memory and .cpu()s it."""
        global VK_CTX
        missing = _vk_missing()
        if missing:
            raise SystemExit(
                f"REFUSED: vulkan backend incomplete: missing passes "
                f"{missing}")
        if VK_CTX is None:
            VK_CTX = vkr.Context(device_index=int(
                os.environ.get("VKR_DEVICE", "0")))
        st = {"ctx": VK_CTX, "mvp": mvp, "eye": eye, "fwd": fwd,
              "tsec": tsec, "aov": {}}
        for _name, _fn in VK_PASSES.items():
            _fn(st)
        frame = st["frame"]
        if not torch.is_tensor(frame):
            frame = torch.from_numpy(np.ascontiguousarray(frame))
        VK_STATE["last_aov"] = st["aov"]
        return frame.to(device=device, dtype=torch.uint8)

    VK_STATE = {"last_aov": None, "fail": 0, "batches": 0}

    def _vk_check_window(mvp, eye, fwd, tsec=None):
        """--vk-check: torch first (capturing its AOVs), then vulkan; compare
        every AOV both produced plus the final frame; return the VULKAN
        frame, since that is the backend under test."""
        from vk_render import parity as _vkp
        ref = render_window(mvp, eye, fwd, tsec)
        ref_aov = AOV_STATE["last"] or {}
        got = vk_render_window(mvp, eye, fwd, tsec)
        if WARMING_UP[0]:
            return got
        got_aov = VK_STATE["last_aov"] or {}
        rows = [_vkp.compare(k, ref_aov[k], got_aov[k])
                for k in ref_aov if k in got_aov]
        r8, g8 = ref.cpu().numpy(), got.cpu().numpy()
        rows.append(_vkp.compare("frame", r8, g8))
        print(f"VKCHECK batch {VK_STATE['batches']} (rows "
              f"{int(VS_FRAME0[0])}..):", flush=True)
        _vkp.report(rows)
        gate = _vkp.frame_gate(r8, g8)
        print(f"VKCHECK gate: {'PASS' if gate['pass'] else 'FAIL'} {gate}",
              flush=True)
        VK_STATE["batches"] += 1
        VK_STATE["fail"] += 0 if gate["pass"] else 1
        return got

    RENDER_WINDOW = _vk_check_window if args.vk_check else vk_render_window
    print(f"BACKEND vulkan: {len(VK_PASSES) - len(_vk_missing())}/"
          f"{len(VK_PASSES)} passes ported"
          f"{' (--vk-check: torch runs alongside)' if args.vk_check else ''}",
          flush=True)
