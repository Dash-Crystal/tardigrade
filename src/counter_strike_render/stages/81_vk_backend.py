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
             "FAM_SIMPLE_3LP", "SIMPLE_ON", "S3LP_ON", "proj",
             # engine material colour (FIXES.md #9; stages/04_part.py)
             "ECC_TAB", "ECC_PAGES", "ECC_TM", "ECC_K")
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
# The registry the pass modules fill. ORDER IS THE PIPELINE ORDER of the torch
# render_window under the production profile. Each value is None (unported)
# or a callable `pass_fn(st)` taking a state dict the driver below threads
# through; each pass reads what earlier passes left in st and writes its
# outputs under the AOV names of src/vk_render/AOVS.md (so --vk-check can
# compare them by name).
#
# THREE PHASES, mirroring render_window's control flow (80_render_window.py):
#   VK_BATCH_PRE   once per call, on the batch state  (80:20 cluster_visibility)
#   (the rest)     once per INNER CHUNK [c0, c1), on a fresh chunk state;
#                  _ck = 1 under --lod-per-frame, else CHUNK (80:29-31)
#   VK_BATCH_POST  once per call, after the chunk outputs are concatenated
#                  on the device (80:3268 cat(outs), :3300 cat(zouts))
# A module that registers a NEW key must also add it here, at its torch
# position; register() of every pass module refuses keys not in this dict.
VK_PASSES = {
    "cluster_visibility": None,   # 45_sky.py:317 (BATCH_PRE)       passes_frame
    "lod_select": None,           # 80_render_window.py:30-181      passes_frame
    "raster": None,               # 57_simple3lp.py _raster          passes_geom
    "albedo": None,               # shade_albedo + opaque_init       passes_geom
    "surface_pbr": None,          # 80:595-1222 normals/rough/ao/view/wpos/emis
                                  #   (gt_ref_normal_rough, apply_normal_map,
                                  #    simple_dispatch)               passes_surf
    "mask_class": None,           # 80_render_window.py:1349-1540   passes_geom
    "blend_class": None,          # 80:1542-2230 _shade_blend (+effects; water
                                  #   is passes_surf's)               passes_geom
    "lightmap_uv": None,          # 80_render_window.py:2428-2506   passes_light
    "dirocc": None,               # 13_part.py dirocc_resolve + aoproxy_splat
    "ss_shadow": None,            # 13_part.py ss_shadow_target/read
    "weather": None,              # 13_part.py weather_wet
    "sfam": None,                 # 80:2950-3200 SFAM block: black_unlit +
                                  #   vertexlit (alb, unlit)          passes_surf
    "gt_baked": None,             # 50_lighting_csm.py gt_baked (lightmap)
    "gt_baked_probe": None,       # 72_scope.py gt_baked_probe
    "gt_csm_shadow": None,        # 50_lighting_csm.py gt_csm_shadow
    "gt_compose": None,           # 17_part.py gt_compose (+ gt_direct)
    "lmg_family_shade": None,     # 52_lightmap_shading.py
    "sun_specular": None,         # 40_post_chain.py:765-827
    "sky_pass": None,             # 45_sky.py sky_pass
    "hdr_store": None,            # 40_post_chain.py _hdr_store
    "tone_encode": None,          # 72_scope.py _tone_encode
    "playermodels": None,         # 75_playermodel.py (BATCH_POST)  passes_players
    "b3_blur": None,              # sf_batch3_filters.py (80:3359) (BATCH_POST)
}
VK_BATCH_PRE = ("cluster_visibility",)
VK_BATCH_POST = ("playermodels", "b3_blur")
# The surface the torch post_chain receives (80:3250-3262 AOV block); the
# driver snapshots these just before the first _post_chain pass so
# --vk-check compares them under the same names.
VK_POSTCHAIN_IN = ("alb", "nrm", "fg", "depth", "n_geo", "tan4", "view",
                   "rough", "metal", "ao", "emis", "own_o", "unlit",
                   "fam_pix")
VK_FIRST_POSTCHAIN = "gt_baked"
# What --vk-torch-fallback PASS fills from the torch AOVs of the same batch
# (st key <- AOV name; the first AOV name present wins). DEBUG ONLY.
VK_TORCH_FALLBACK = {
    "surface_pbr": (("alb", ("alb_opaque",)), ("nrm", ("nrm_opaque",)),
                    ("rough", ("wet_in_rough", "rough")),
                    ("ao", ("wet_in_ao", "ao")), ("metal", ("metal",)),
                    ("view", ("view",)), ("n_geo", ("n_geo",)),
                    ("emis", ("emis",)), ("wpos", ("wpos",)),
                    ("tan4", ("tan4",))),
    "sfam": (("alb", ("alb",)), ("unlit", ("unlit",))),
}
VK_CTX = None

if args.vk_check and args.backend != "vulkan":
    raise SystemExit("REFUSED: --vk-check compares the vulkan backend "
                     "against torch; it needs --backend vulkan.")
if args.vk_torch_fallback and not args.vk_check:
    raise SystemExit("REFUSED: --vk-torch-fallback (debug) fills passes "
                     "from the torch AOVs of the same batch, so it needs "
                     "--backend vulkan --vk-check.")

if args.backend == "vulkan":
    import struct as _vk_struct                               # noqa: E402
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
    __import__("passes_frame").register(VK_PASSES, globals())  # culling + LOD
    import passes_frame as _vk_frame                          # noqa: E402

    _VK_FALLBACK = [p.strip() for p in (args.vk_torch_fallback or "").split(",")
                    if p.strip()]
    for _p in _VK_FALLBACK:
        if _p not in VK_TORCH_FALLBACK:
            raise SystemExit(f"REFUSED: --vk-torch-fallback {_p!r}: only "
                             f"{sorted(VK_TORCH_FALLBACK)} have a torch AOV "
                             f"mapping")
        if VK_PASSES.get(_p) is not None:
            print(f"VK FALLBACK: {_p} is ported; --vk-torch-fallback "
                  f"REPLACES it with torch's AOVs (debug)", flush=True)

    # DEBUG/SPEED ONLY (env VKR_DEBUG_STUB=surface_pbr,sfam): stand-ins for
    # unported passes so the rest of the pipeline can be TIMED without
    # --vk-check. The frames are WRONG (flat normals, constant PBR terms).
    _VK_STUB = [p.strip() for p in os.environ.get("VKR_DEBUG_STUB", "")
                .split(",") if p.strip()]

    def _vk_stub_surface(st):
        ctx = st["ctx"]
        B, Hh, Ww = (int(x) for x in st["fg"].shape[:3])
        npix = B * Hh * Ww
        if st.get("tri_o") is not None and st.get("vnrm_attr") is not None:
            n = ctx.empty((B, Hh, Ww, 3), "float32")
            ctx.kernel("interpolate")(groups=((npix + 255) // 256, 1, 1),
                                      buffers=[st["rast_o"], st["vnrm_attr"],
                                               st["tri_o"], n],
                                      push=_vk_struct.pack("<II", npix, 3))
            st["n_geo"] = n
        st["view"] = ctx.zeros((B, Hh, Ww, 3), "float32")
        st["rough"] = ctx.buffer(np.full((B, Hh, Ww), 0.5, np.float32))
        st["metal"] = ctx.zeros((B, Hh, Ww), "float32")
        st["ao"] = ctx.buffer(np.ones((B, Hh, Ww), np.float32))

    for _p in _VK_STUB:
        if VK_PASSES.get(_p) is None:
            VK_PASSES[_p] = _vk_stub_surface if _p == "surface_pbr" \
                else (lambda st: None)
            print(f"VK DEBUG STUB: {_p} is a stand-in (VKR_DEBUG_STUB); "
                  f"frames are NOT valid, timing only", flush=True)

    def _vk_missing():
        return [k for k, v in VK_PASSES.items()
                if v is None and k not in _VK_FALLBACK]

    VK_STATE = {"last_aov": None, "fail": 0, "batches": 0, "ref_aov": None,
                "gates": [], "wall": {}, "gpu": {}, "frames": 0,
                "host": {}, "t_total": 0.0, "first_div": None}

    def _vk_device_check(ctx):
        """The Vulkan device must be the GPU torch renders on: compare the
        uuids (CUDA_VISIBLE_DEVICES remaps CUDA, not Vulkan)."""
        try:
            tu = torch.cuda.get_device_properties(
                torch.cuda.current_device()).uuid
            tu = str(tu).replace("GPU-", "").replace("-", "").lower()
            vu = ctx.device_uuid
            vu = (vu.hex() if isinstance(vu, (bytes, bytearray))
                  else str(vu)).replace("-", "").lower()
            same = tu == vu
        except Exception as _e:                       # noqa: BLE001
            tu, vu, same = "?", f"? ({_e})", None
        print(f"VK DEVICE: {ctx.device_name} uuid {vu}; torch cuda uuid "
              f"{tu}: {'SAME GPU' if same else 'DIFFERENT GPU' if same is False else 'unknown'}",
              flush=True)
        if same is False and not os.environ.get("VKR_ALLOW_OTHER_GPU"):
            raise SystemExit("REFUSED: the Vulkan device is not the CUDA "
                             "device; set VKR_DEVICE to the matching index "
                             "(or VKR_ALLOW_OTHER_GPU=1)")

    def _vk_ctx():
        global VK_CTX
        if VK_CTX is None:
            VK_CTX = vkr.Context(device_index=int(
                os.environ.get("VKR_DEVICE", "0")))
            _vk_device_check(VK_CTX)
        return VK_CTX

    def _vk_copy(ctx, src, dst, dst_off_bytes):
        """torch.cat on the device (copy_words.comp)."""
        n = src.nbytes // 4
        ctx.kernel("copy_words")(groups=((n + 255) // 256, 1, 1),
                                 buffers=[src.view((n,), "uint32"),
                                          dst.view((dst.nbytes // 4,),
                                                   "uint32")],
                                 push=_vk_struct.pack("<III", n, 0,
                                                      dst_off_bytes // 4))

    def _vk_np(v):
        if v is None or isinstance(v, np.ndarray):
            return v
        if torch.is_tensor(v):
            return v.detach().cpu().numpy()
        if hasattr(v, "numpy"):
            return v.numpy()
        return np.asarray(v)

    def _vk_fallback(name, st):
        """DEBUG (--vk-torch-fallback): fill pass `name`'s outputs from the
        torch AOVs of this batch, rows of this inner chunk."""
        ref = VK_STATE["ref_aov"] or {}
        rows = ref.get("world_rows")
        if rows is None:
            raise SystemExit(f"REFUSED: --vk-torch-fallback {name}: no torch "
                             f"AOVs for this batch")
        off = 0
        for r0, r1 in np.asarray(rows).reshape(-1, 2).tolist():
            if (r0, r1) == (st["c0"], st["c1"]):
                break
            off += r1 - r0
        n = st["c1"] - st["c0"]
        ctx = st["ctx"]
        for key, srcs in VK_TORCH_FALLBACK[name]:
            for s_ in srcs:
                if s_ in ref:
                    a = np.ascontiguousarray(ref[s_][off:off + n])
                    if a.dtype == np.float64:
                        a = a.astype(np.float32)
                    st[key] = ctx.buffer(a)
                    break

    def _vk_ensure_wpos(st):
        """80:2652-2655: wpos = wpos_o (surface pass) or, if that pass left
        none, _interp(VS_VPOS[used], rast_o, local[m_op])."""
        if st.get("wpos") is None and st.get("wpos_o") is not None:
            st["wpos"] = st["wpos_o"]           # 80:2652 wpos = wpos_o
        if st.get("wpos") is not None or st.get("tri_o") is None:
            return
        ctx = st["ctx"]
        B, Hh, Ww = (int(x) for x in st["fg"].shape[:3])
        npix = B * Hh * Ww
        out = ctx.empty((B, Hh, Ww, 3), "float32")
        ctx.kernel("interpolate")(groups=((npix + 255) // 256, 1, 1),
                                  buffers=[st["rast_o"], st["vpos_attr"],
                                           st["tri_o"], out],
                                  push=_vk_struct.pack("<II", npix, 3))
        st["wpos"] = out

    def _vk_aoproxy(st):
        """_aoproxy_set_for (85_class_matrix.py:605) synthesises the proxy
        set from the FIRST rendered chunk's wpos; hand it that wpos as a
        torch tensor once (pure vulkan run: the warm-up's first chunk)."""
        if not args.dirocc or globals().get("AOPROXY_SET") is not None:
            return
        w = st.get("wpos")
        if w is not None:
            st["wpos_torch"] = torch.from_numpy(_vk_np(w)).to(device)

    def _vk_snapshot(st, names):
        if not st.get("check"):
            return
        aov = st.setdefault("aov", {})
        for k in names:
            v = st.get(k)
            if v is not None:
                aov[k] = _vk_np(v)

    # VKR_PASS_SYNC=1 (profiling): flush after every pass so its wall time
    # includes its own GPU work and nothing recorded by earlier passes.
    _VK_PASS_SYNC = bool(os.environ.get("VKR_PASS_SYNC"))

    def _vk_run(name, fn, st):
        if _VK_PASS_SYNC:
            st["ctx"].sync()
        t0 = time.perf_counter()
        if name in _VK_FALLBACK:
            _vk_fallback(name, st)
        else:
            fn(st)
        if _VK_PASS_SYNC:
            st["ctx"].sync()
        w = VK_STATE["wall"]
        w[name] = w.get(name, 0.0) + time.perf_counter() - t0

    def _vk_merge_aov(dst, parts):
        """Chunk AOV dicts -> one batch dict with torch's packing: geometry
        (passes_frame.GEO_NAMES) as name, name@1, ...; per-pixel arrays
        concatenated on the batch axis in chunk order."""
        geo = set(_vk_frame.GEO_NAMES)
        cat = {}
        for j, p in enumerate(parts):
            for k, v in p.items():
                if k in geo:
                    dst[k if j == 0 else f"{k}@{j}"] = v
                else:
                    cat.setdefault(k, []).append(v)
        for k, vs in cat.items():
            try:
                dst[k] = np.concatenate([np.asarray(v) for v in vs], 0) \
                    if len(vs) > 1 else np.asarray(vs[0])
            except ValueError:
                for j, v in enumerate(vs):
                    dst[k if j == 0 else f"{k}@{j}"] = np.asarray(v)

    def vk_render_window(mvp, eye, fwd, tsec=None):
        """Same signature and return contract as render_window: a CUDA
        torch.uint8 tensor (B, H_out, W_out, 3), row 0 = TOP of the image,
        after playermodels, flash, viewmodel and the b3 blur. 90_selftestsb
        slices it, copies it into pinned host memory and .cpu()s it.

        Control flow = render_window's: cluster_visibility on the batch, then
        one pass list per inner chunk (one frame under --lod-per-frame), the
        chunk outputs (post_encode_u8, zfc) concatenated ON THE DEVICE, then
        playermodels + b3 on the batch; one download (b3's frame) at the end.
        """
        missing = _vk_missing()
        if missing:
            fb = [m for m in missing if m in VK_TORCH_FALLBACK]
            raise SystemExit(
                f"REFUSED: vulkan backend incomplete: missing passes "
                f"{missing}"
                + (f" (debug only: --vk-check --vk-torch-fallback "
                   f"{','.join(fb)})" if fb else ""))
        t_call = time.perf_counter()
        ctx = _vk_ctx()
        check = bool(args.vk_check) and not WARMING_UP[0]
        B = int(mvp.shape[0])
        bst = {"ctx": ctx, "mvp": mvp, "eye": eye, "fwd": fwd, "tsec": tsec,
               "aov": {}, "check": check, "aov_on": check}
        for _name in VK_BATCH_PRE:
            _vk_run(_name, VK_PASSES[_name], bst)
        chunk_passes = [k for k in VK_PASSES
                        if k not in VK_BATCH_PRE and k not in VK_BATCH_POST]
        _ck = 1 if args.lod_per_frame else CHUNK
        Hh, Ww = int(H), int(W)
        enc_all = ctx.empty((B, args.height, args.width, 3), "uint8")
        zfc_all = ctx.empty((B, Hh, Ww), "float32")
        chunk_aov, rows_done = [], []
        # ONE command-buffer recording per call: kernels/rasters are
        # recorded back to back (vkr inserts a full barrier between
        # them); an upload/download inside flushes it, so semantics are
        # those of the unbatched calls, minus a submit+wait per kernel.
        with ctx.batch():
            for c0 in range(0, B, _ck):
                c1 = min(c0 + _ck, B)
                st = {"ctx": ctx, "mvp": mvp[c0:c1], "eye": eye[c0:c1],
                      "fwd": fwd[c0:c1],
                      "tsec": tsec[c0:c1] if tsec is not None else None,
                      "batch_mvp": mvp, "batch_eye": eye,
                      "per_frame_visible": bst.get("per_frame_visible"),
                      "cull": bst.get("cull"),   # passes_frame GPU decision
                      "c0": c0, "c1": c1, "aov": {}, "check": check,
                      "aov_on": check}
                empty = False
                for _name in chunk_passes:
                    if _name == "lightmap_uv":
                        _vk_ensure_wpos(st)
                    if _name == "dirocc":
                        _vk_aoproxy(st)
                    if _name == VK_FIRST_POSTCHAIN:
                        _vk_snapshot(st, VK_POSTCHAIN_IN)
                    _vk_run(_name, VK_PASSES[_name], st)
                    if _name == "lod_select" and st.get("empty_view"):
                        empty = True
                        break
                nb = c1 - c0
                if empty:
                    # 80:95-140: zero background, +inf depth for this chunk
                    print("occupancy: frames %d..%d see ZERO world faces "
                          "(valid empty view, background only)" % (c0, c1 - 1),
                          flush=True)
                    z = ctx.buffer(np.full((nb, Hh, Ww), np.inf, np.float32))
                    e = ctx.zeros((nb, args.height, args.width, 3), "uint8")
                else:
                    z, e = st["zfc"], st["post_encode_u8"]
                    chunk_aov.append(st["aov"])
                    rows_done.append((c0, c1))
                _vk_copy(ctx, e, enc_all, c0 * (e.nbytes // nb))
                _vk_copy(ctx, z, zfc_all, c0 * (z.nbytes // nb))
                del st
            bst["post_encode_u8"], bst["zfc"] = enc_all, zfc_all
            for _name in VK_BATCH_POST:
                _vk_run(_name, VK_PASSES[_name], bst)
        frame = bst["frame"]
        if not torch.is_tensor(frame):
            frame = torch.from_numpy(np.ascontiguousarray(frame))
        if check:
            aov = {}
            _vk_merge_aov(aov, chunk_aov)
            aov.update(bst["aov"])
            VK_STATE["last_aov"] = aov
        if not WARMING_UP[0]:
            VK_STATE["t_total"] += time.perf_counter() - t_call
            VK_STATE["frames"] += B
            for k, v in ctx.timings(reset=True).items():
                g = VK_STATE["gpu"].setdefault(k, [0.0, 0])
                g[0] += sum(v)
                g[1] += len(v)
            for k, v in _vk_frame.timing().items():
                VK_STATE["host"][k] = VK_STATE["host"].get(k, 0.0) + v
        else:
            ctx.timings(reset=True)
            VK_STATE["wall"].clear()
            _vk_frame.timing()
        return frame.to(device=device, dtype=torch.uint8)

    def _vk_exact(name):
        b = name.split("@")[0]
        return b in ("lod_idx", "lod_lvl", "clip") or b.startswith("tri_") \
            or b.endswith("_attr") or b == "lm_attr_used"

    def _vk_check_window(mvp, eye, fwd, tsec=None):
        """--vk-check: torch first (capturing its AOVs), then vulkan; compare
        every AOV both produced plus the final frame; return the VULKAN
        frame, since that is the backend under test."""
        from vk_render import parity as _vkp
        ref = render_window(mvp, eye, fwd, tsec)
        ref_aov = AOV_STATE["last"] or {}
        VK_STATE["ref_aov"] = ref_aov
        if WARMING_UP[0] and _VK_FALLBACK:
            return ref          # no torch AOVs are captured while warming up
        got = vk_render_window(mvp, eye, fwd, tsec)
        VK_STATE["ref_aov"] = None
        if WARMING_UP[0]:
            return got
        got_aov = VK_STATE["last_aov"] or {}
        rows, first = [], None
        for k in got_aov:
            if k not in ref_aov:
                continue
            r = _vkp.compare(k, ref_aov[k], got_aov[k],
                             tol=0 if _vk_exact(k) else None)
            rows.append(r)
            bad = bool(r.get("error")) or bool(r["n"] and r["max_abs"] > 0)
            if bad and first is None:
                first = k
        skipped = sorted(k for k in ref_aov if k not in got_aov
                         and not k.startswith("pm_"))
        r8, g8 = ref.cpu().numpy(), got.cpu().numpy()
        rows.append(_vkp.compare("frame", r8, g8))
        f0 = int(VS_FRAME0[0])
        print(f"VKCHECK batch {VK_STATE['batches']} (rows {f0}.."
              f"{f0 + len(r8) - 1}): {len(rows) - 1} shared AOVs in pipeline "
              f"order; first non-identical: {first}", flush=True)
        _vkp.report(rows)
        if skipped:
            print(f"VKCHECK torch-only AOVs (no vulkan counterpart): "
                  f"{', '.join(skipped)}", flush=True)
        geo = [r for r in rows if r["name"].split("@")[0] in
               ("lod_idx", "lod_lvl", "clip")
               or r["name"].split("@")[0].startswith("tri_")]
        geo_ok = bool(geo) and all(not r.get("error") and r["max_abs"] == 0
                                   for r in geo if r["n"])
        print(f"VKCHECK lod/culling: {'EQUAL' if geo_ok else 'DIFFERENT'} "
              f"({len(geo)} tables: visible clusters, LOD levels, clip, "
              f"tri_*)", flush=True)
        VK_STATE.setdefault("geo", []).append(geo_ok)
        for i in range(len(r8)):
            g = _vkp.frame_gate(r8[i], g8[i])
            VK_STATE["gates"].append((f0 + i, g))
            print(f"VKCHECK gate f{f0 + i:06d}: "
                  f"{'PASS' if g['pass'] else 'FAIL'} psnr {g['psnr']:.2f} "
                  f"frac>4 {100 * g['frac_over_4']:.4f}% max_region>16 "
                  f"{g['max_region_over_16']} max|d| {g['max_abs']}",
                  flush=True)
        gate = _vkp.frame_gate(r8, g8)
        print(f"VKCHECK gate: {'PASS' if gate['pass'] else 'FAIL'} {gate}",
              flush=True)
        # VKR_CHECK_SAVE=DIR keeps both sides of the batch for offline diffing,
        # but ONLY when this batch failed (frame gate or lod/culling equality):
        # a full save is ~3 GB per batch and saving every batch filled a disk.
        # Tools that compare passing runs (native_vs_pyvk.py, test_native.py)
        # set VKR_CHECK_SAVE_ALWAYS=1. The save is written after the
        # comparison, so a run that dies mid-batch leaves nothing behind.
        _sd = os.environ.get("VKR_CHECK_SAVE")
        _always = os.environ.get("VKR_CHECK_SAVE_ALWAYS") == "1"
        if _sd and (_always or not gate["pass"] or not geo_ok):
            os.makedirs(_sd, exist_ok=True)
            _keep = [k for k in got_aov if k in ref_aov]
            _f = os.path.join(_sd, f"vkcheck{VK_STATE['batches']:04d}.npz")
            np.savez(_f + ".tmp.npz",
                     **{f"ref:{k}": ref_aov[k] for k in _keep},
                     **{f"got:{k}": got_aov[k] for k in _keep},
                     **{"ref:frame": r8, "got:frame": g8})
            os.replace(_f + ".tmp.npz", _f)
            print(f"VKCHECK saved {_f} "
                  f"({'always' if _always else 'gate failed'})", flush=True)
        if VK_STATE["first_div"] is None and first is not None:
            VK_STATE["first_div"] = (VK_STATE["batches"], first)
        VK_STATE["batches"] += 1
        VK_STATE["fail"] += 0 if gate["pass"] else 1
        return got

    def vk_summary():
        """Printed at exit: vulkan wall/GPU time per pass, --vk-check gates."""
        n = VK_STATE["frames"]
        if not n:
            return
        tt = VK_STATE["t_total"]
        print(f"VK SUMMARY: {n} frames, vk_render_window wall {tt:.2f}s = "
              f"{1000 * tt / n:.2f} ms/frame ({n / tt:.1f} fps)", flush=True)
        print("VK SUMMARY wall per pass (host, incl. GPU waits), ms/frame:",
              flush=True)
        for k, v in sorted(VK_STATE["wall"].items(), key=lambda t: -t[1]):
            print(f"  {k:22s} {1000 * v / n:8.3f}", flush=True)
        print("VK SUMMARY lod_select host sub-steps, ms/frame:", flush=True)
        for k, v in sorted(VK_STATE["host"].items(), key=lambda t: -t[1]):
            print(f"  {k:22s} {1000 * v / n:8.3f}", flush=True)
        gsum = sum(v[0] for v in VK_STATE["gpu"].values())
        print(f"VK SUMMARY GPU time (ctx.timings) {gsum / n:.3f} ms/frame; "
              f"per kernel ms/frame (calls/frame):", flush=True)
        for k, v in sorted(VK_STATE["gpu"].items(), key=lambda t: -t[1][0]):
            print(f"  {k:22s} {v[0] / n:8.3f} ({v[1] / n:.1f})", flush=True)
        if VK_STATE["gates"]:
            nf = sum(1 for _, g in VK_STATE["gates"] if not g["pass"])
            geo = VK_STATE.get("geo", [])
            print(f"VKCHECK SUMMARY: {len(VK_STATE['gates']) - nf}/"
                  f"{len(VK_STATE['gates'])} frames pass the gate; lod/culling "
                  f"EQUAL in {sum(geo)}/{len(geo)} batches; first "
                  f"non-identical AOV {VK_STATE['first_div']}", flush=True)

    import atexit as _vk_atexit                              # noqa: E402
    _vk_atexit.register(vk_summary)

    RENDER_WINDOW = _vk_check_window if args.vk_check else vk_render_window
    print(f"BACKEND vulkan: "
          f"{len([k for k, v in VK_PASSES.items() if v is not None])}/"
          f"{len(VK_PASSES)} passes ported"
          f"{' (--vk-check: torch runs alongside)' if args.vk_check else ''}"
          f"{(' DEBUG torch fallback for ' + ','.join(_VK_FALLBACK)) if _VK_FALLBACK else ''}",
          flush=True)
