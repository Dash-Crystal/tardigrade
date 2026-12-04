"""Per-frame geometry of the Vulkan backend: cluster culling + LOD selection.

`register(VK_PASSES, ns)` fills two entries of the registry in
stages/81_vk_backend.py:

    cluster_visibility  BATCH pass (once per render_window call):
                        45_sky.py:317 `cluster_visibility(mvp)` on the
                        whole batch's mvp, exactly as 80_render_window.py:20
    lod_select          INNER-CHUNK pass (one per `_ck` frames; one frame
                        under --lod-per-frame): 80_render_window.py:30-181
                        -- vertex stage (VS_ON), occlusion_refine
                        (--occlusion), `visible.any(0)`, LOD bucketize on
                        the chunk's mean eye (lod_dist, 06_part.py:1536),
                        the per-level `segment_gather` over the LOD tables
                        built at setup (06_part.py:910-1044), the ten
                        per-face cats, `torch.unique(sub_faces)` ->
                        (used, local), the vertex-stage UV select
                        (UVSTAGE_ON), and clip = einsum(mvp, VS_VPOS_H[used]).

Exactness by construction: every DECISION (visibility, LOD level, which
faces) is made by the renderer's own torch code on the same tensors in the
same op order as render_window, from the shared namespace `ns`. Two ways
to move the result to the device:
  * RESIDENT (production: no vertex/UV stage, chunk clip <= 1 GiB): every
    LOD level's per-face tables are uploaded ONCE (concatenated), as are
    the whole-world per-vertex arrays (uvs, uvs2, vcolor, VPAINT, VS_VPOS,
    VS_VNRM, VS_VTAN, lmattr, VS_VPOS_H). Per chunk torch computes the
    selected face rows G (cat of segment_gather + level offset), splits
    them by alpha class (stable, so torch's order), and ONE packed int32
    D2H brings [G_o|G_k|G_b|mid_o|mid_k|mid_b] to the host; the per-class
    tables are gathered on the device (gather_rows.comp). Triangles keep
    GLOBAL vertex ids (no unique/remap): the raster sees the same triangles
    in the same order, and interpolate reads the same attribute values, as
    with torch's `local` + `attr[used]`. clip is world_clip.comp over the
    world array (bit-identical to torch's einsum, checked per run).
  * COMPAT (VS_ON / UVSTAGE_ON / huge chunks): torch builds the tables as
    render_window does (cats, unique -> used/local, einsum clip), they are
    uploaded, and attributes are gathered by `used` on the device.
--vk-check compares both against torch in torch's numbering (local ids,
attr[used], clip[used]).

State written (AOV names of AOVS.md "Geometry"; vkr.Buffer unless noted):
  clip, uv_attr, uv2_attr, vc_attr, vpaint_attr, vpos_attr, vnrm_attr,
  vtan_attr, lm_attr_used, tri_o / tri_k / tri_b (int32, None when the
  class is empty), tri_mat_o tri_mat2_o tri_has2_o tri_params_o tri_norm_o
  tri_mid_o, tri_mat_k tri_cut_k tri_norm_k tri_mid_k, tri_mat_b
  tri_mat2_b tri_has2_b tri_params_b tri_norm_b tri_mid_b (tri_mid_* are
  host numpy int32: passes_geom indexes MAT_FAM with them on the host),
  `used_n` (int), `empty_view` (bool: the chunk sees no world face; the
  driver then emits torch's zero background + +inf depth for it).
Check mode (st["check"]): also records the numpy copies under the same
names in st["aov"], plus `lod_idx` (visible cluster ids) and `lod_lvl`
(their LOD level) -- 80_render_window.py captures the same two under
AOV_ON, so --vk-check compares the visible set and the LOD choice.
"""
from __future__ import annotations

import struct
import time

import numpy as np

import vkr

FRAME_PASSES = ("cluster_visibility", "lod_select")
GEO_NAMES = ("clip", "uv_attr", "uv2_attr", "vc_attr", "vpaint_attr",
             "vpos_attr", "tri_o", "tri_k", "tri_b", "tri_mat_o",
             "tri_mid_o", "tri_cut_k", "tri_mat2_o", "tri_has2_o",
             "tri_params_o", "tri_norm_o", "tri_mat_k", "tri_norm_k",
             "tri_mid_k", "tri_mat_b", "tri_mat2_b", "tri_has2_b",
             "tri_params_b", "tri_norm_b", "tri_mid_b", "lod_idx", "lod_lvl")

_STATE = {"ns": None, "res": {}, "timing": {}}


def _ns():
    ns = _STATE["ns"]
    if ns is None:
        raise RuntimeError("passes_frame: register(VK_PASSES, ns) was not "
                           "called")
    return ns


def _host(t, dtype=None):
    """torch -> contiguous numpy (int64 -> int32, float64 -> float32,
    bool -> uint8) -- the AOVS.md dtype rules, also what the kernels bind."""
    a = t.detach()
    if a.is_floating_point() and str(a.dtype) != "torch.float32":
        a = a.float()
    a = a.cpu().numpy()
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    elif a.dtype == np.int64:
        a = a.astype(np.int32)
    elif a.dtype == np.bool_:
        a = a.astype(np.uint8)
    elif a.dtype == np.float64:
        a = a.astype(np.float32)
    return np.ascontiguousarray(a)


def _checking(st):
    return bool(st.get("check"))


def _rec(st, name, a):
    if _checking(st) and a is not None:
        st.setdefault("aov", {})[name] = a


def _tick(key, t0):
    d = _STATE["timing"]
    d[key] = d.get(key, 0.0) + time.perf_counter() - t0


def timing(reset=True):
    """Host seconds spent per sub-step of lod_select (for the speed report)."""
    d = dict(_STATE["timing"])
    if reset:
        _STATE["timing"].clear()
    return d


# ------------------------------------------------- resident attributes ----
def _resident(ctx, key, t):
    """Whole-world per-vertex attribute (N, C) float32 on the device,
    uploaded once per torch tensor object (re-uploaded when the renderer
    rebinds the global, e.g. the vertex stage under VS_ON)."""
    if t is None:
        return None
    res = _STATE["res"].setdefault(id(ctx), {})
    ent = res.get(key)
    if ent is not None and ent[0] is t:
        return ent[1]
    a = _host(t, np.float32)
    if a.ndim == 1:
        a = a[:, None]
    b = ctx.buffer(np.ascontiguousarray(a))
    res[key] = (t, b)
    return b


def _gather(ctx, src, idx_b, n):
    """out = src[idx] on the device (rows of src's dtype, any width)."""
    if src is None:
        return None
    C = 1 if len(src.shape) == 1 else int(src.shape[1])
    out = ctx.empty((n, C) if len(src.shape) > 1 else (n,), src.dtype)
    if n:
        ctx.kernel("gather_rows")(groups=(((n * C) + 255) // 256, 1, 1),
                                  buffers=[src.view(dtype="uint32"), idx_b,
                                           out.view(dtype="uint32")],
                                  push=struct.pack("<II", n, C))
    return out


# per-face tables: level_* name -> (dtype on the device, classes using it)
_FACE_TABS = (("faces", np.int32, "okb"), ("mat", np.int32, "okb"),
              ("mat2", np.int32, "ob"), ("has2", np.float32, "ob"),
              ("params", np.float32, "ob"), ("norm", np.float32, "okb"),
              ("cut", np.float32, "k"))
_CLS = {"o": 0, "k": 1, "b": 2}


def _level_tables(ctx):
    """Every LOD level's per-face tables (06_part.py:1032-1044) concatenated
    into one resident array per table, uploaded once. Row of face g of
    level lv = level_off[lv] + g."""
    res = _STATE["res"].setdefault(id(ctx), {})
    if "levels" in res:
        return res["levels"]
    ns = _ns()
    torch = ns["torch"]
    n_levels = int(ns["n_levels"])
    sizes = [int(ns["level_faces"][lv].shape[0]) for lv in range(n_levels)]
    off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    dev = {}
    for k, dt, _ in _FACE_TABS:
        a = _host(torch.cat([ns["level_" + k][lv] for lv in range(n_levels)]),
                  dt)
        dev[k] = ctx.buffer(a)
    tor = {k: torch.cat([ns["level_" + k][lv] for lv in range(n_levels)])
           for k in ("mode", "matid")}
    dev["matid"] = ctx.buffer(_host(tor["matid"], np.int32))
    if ns.get("MAT_FAM") is not None:
        dev["fam"] = ctx.buffer(_host(ns["MAT_FAM"][tor["matid"]], np.int32))
    lt = {"dev": dev, "torch": tor, "off": [int(o) for o in off],
          "n": int(sum(sizes))}
    res["levels"] = lt
    print(f"vk passes_frame: {n_levels} LOD levels, {lt['n']:,} faces "
          f"resident ({sum(b.nbytes for b in dev.values()) / 2**20:.0f} MiB)",
          flush=True)
    return lt


def _alias_surf(st):
    """passes_surf reads the per-vertex attributes as *_used."""
    for a, b in (("vnrm_used", "vnrm_attr"), ("vtan_used", "vtan_attr"),
                 ("vpos_used", "vpos_attr")):
        st[a] = st.get(b)


def _decide(st):
    """80_render_window.py:30-100: vertex stage, visibility, LOD level and
    the per-level segment_gather -- the renderer's own torch calls. Returns
    (idx, lvl, [(lv, g), ...])."""
    ns = _ns()
    torch = ns["torch"]
    args = ns["args"]
    device = ns["device"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    bmvp, beye = st["batch_mvp"], st["batch_eye"]
    if ns.get("VS_ON"):
        # 80:33-45 -- one vertex-stage evaluation per chunk, at the chunk's
        # first frame; the renderer's globals are rebound like torch does.
        _t = (ns["VS_FRAME0"][0] + c0) * ns["VS_DT"]
        _p, _n, _tg = ns["vertex_stage"](_t)
        ns["VS_VPOS"] = _p
        ns["VS_VPOS_H"] = torch.cat([_p, torch.ones_like(_p[:, :1])], dim=1)
        ns["VS_VNRM"] = _n
        ns["VS_VTAN"] = _tg
    vis = st["per_frame_visible"][c0:c1]
    if args.occlusion:
        vis = ns["occlusion_refine"](bmvp[c0:c1], vis)
    visible = vis.any(dim=0)
    idx = visible.nonzero().squeeze(1)
    if args.no_lod:
        lvl = torch.zeros(len(idx), dtype=torch.long, device=device)
    else:
        dist = (ns["centers"][idx] - beye[c0:c1].mean(dim=0)).norm(dim=1)
        lvl = torch.bucketize(dist, ns["lod_dist"][1:], right=True)
    level_begin, level_counts = ns["level_begin"], ns["level_counts"]
    gs = []
    for lv in range(int(ns["n_levels"])):
        sel = idx[lvl == lv]
        if not len(sel):
            continue
        gs.append((lv, ns["segment_gather"](level_begin[lv][sel],
                                            level_counts[lv][sel])))
    return idx, lvl, gs


def pass_lod_select(st):
    """80_render_window.py:30-181 for inner chunk [c0, c1) of the batch."""
    ns = _ns()
    if st.get("cull") is not None:
        _gpu_select(st)
        return
    t0 = time.perf_counter()
    idx, lvl, gs = _decide(st)
    _tick("lod_decide", t0)
    if not gs:
        st["empty_view"] = True
        return
    st["empty_view"] = False
    _rec(st, "lod_idx", _host(idx))         # torch captures these only for
    _rec(st, "lod_lvl", _host(lvl))         # non-empty chunks too
    nverts = int(ns["VS_VPOS_H"].shape[0])
    B = int(st["c1"]) - int(st["c0"])
    if ns.get("UVSTAGE_ON") or ns.get("VS_ON") or B * nverts * 16 > (1 << 30):
        _select_compat(st, gs)
    else:
        _select_resident(st, gs)


def _select_resident(st, gs):
    """Production path: tables and attributes stay on the device; per chunk
    only the selected face rows (int32) and their material ids go through
    the host. The raster and every interpolate index the world vertex
    arrays with GLOBAL vertex ids (tri_* = level_faces rows), which gives
    the same triangles in the same order as torch's `local` remap, so the
    raster ids, barycentrics and interpolated values are the same."""
    ns = _ns()
    torch = ns["torch"]
    ctx = st["ctx"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    t0 = time.perf_counter()
    lt = _level_tables(ctx)
    G = torch.cat([g + lt["off"][lv] for lv, g in gs])
    mode = lt["torch"]["mode"][G]
    mid = lt["torch"]["matid"][G]
    # one packed D2H: [G_o | G_k | G_b | mid_o | mid_k | mid_b]
    order = torch.argsort(mode, stable=True)
    cnt = torch.bincount(mode, minlength=3)
    pk_d = torch.cat([G[order], mid[order]]).int()
    pin = _STATE.get("pinned")
    if pin is None or pin.numel() < pk_d.numel():
        pin = torch.empty(max(pk_d.numel(), 1 << 22), dtype=torch.int32,
                          pin_memory=True)
        _STATE["pinned"] = pin
    pin[:pk_d.numel()].copy_(pk_d)          # DMA into pinned host memory
    pk = pin[:pk_d.numel()].numpy()
    cnt = [int(x) for x in cnt.tolist()]
    _tick("d2h_select", t0)
    t0 = time.perf_counter()
    T = int(G.shape[0])
    a = 0
    for c in "okb":
        n = cnt[_CLS[c]]
        g_c = pk[a:a + n]
        st[f"tri_mid_{c}"] = pk[T + a:T + a + n].copy()   # pk is reused
        a += n
        if n == 0:
            st["tri_" + c] = None
            continue
        gb = ctx.buffer(np.ascontiguousarray(g_c))
        for k, _, cls in _FACE_TABS:
            if c not in cls:
                continue
            name = "tri_" + c if k == "faces" else f"tri_{k}_{c}"
            st[name] = _gather(ctx, lt["dev"][k], gb, n)
        # sub_mid / MAT_FAM[sub_mid] per face, for passes_geom's opaque_init
        # and mask_class bindings (no host gather + upload)
        st[f"tri_mid_{c}_dev"] = _gather(ctx, lt["dev"]["matid"], gb, n)
        if "fam" in lt["dev"]:
            st[f"tri_fam_{c}_dev"] = _gather(ctx, lt["dev"]["fam"], gb, n)
    # clip for the whole world vertex array (world_clip.comp)
    vh = _resident(ctx, "VS_VPOS_H", ns["VS_VPOS_H"])
    N = int(vh.shape[0])
    B = c1 - c0
    mvp = _host(st["batch_mvp"][c0:c1], np.float32)
    clip = ctx.empty((B, N, 4), "float32")
    ctx.kernel("world_clip")(groups=((B * N + 255) // 256, 1, 1),
                             buffers=[vh, ctx.buffer(mvp), clip],
                             push=struct.pack("<II", N, B))
    st["clip"] = clip
    for name, g in (("uv_attr", "uvs"), ("uv2_attr", "uvs2"),
                    ("vc_attr", "vcolor"), ("vpaint_attr", "VPAINT"),
                    ("vpos_attr", "VS_VPOS"), ("vnrm_attr", "VS_VNRM"),
                    ("vtan_attr", "VS_VTAN"), ("lm_attr_used", "lmattr")):
        st[name] = _resident(ctx, g, ns.get(g))
    if st.get("vpaint_attr") is not None:
        st["vpaint_attr"] = st["vpaint_attr"].view((N,))
    st["global_vertex_ids"] = True
    _alias_surf(st)
    _tick("upload_select", t0)
    if _checking(st):
        _record_resident(st, gs, lt)


def _record_resident(st, gs, lt):
    """--vk-check: express the device tables in torch's numbering (local
    vertex ids, attr[used], clip[used]) for the AOV comparison. The vertex
    remap is torch's own unique(); the face rows and every table are what
    the device holds."""
    ns = _ns()
    torch = ns["torch"]
    ctx = st["ctx"]
    sub_faces = torch.cat([ns["level_faces"][lv][g] for lv, g in gs])
    used = _host(torch.unique(sub_faces.reshape(-1)), np.int32)
    n = int(used.shape[0])
    ub = ctx.buffer(used)
    for c in "okb":
        t = st.get("tri_" + c)
        if t is not None:
            tg = t.numpy()
            loc = np.searchsorted(used, tg).astype(np.int32)
            assert np.array_equal(used[loc], tg)
            _rec(st, "tri_" + c, loc)
        for k, _, cls in _FACE_TABS[1:]:
            if c in cls and st.get(f"tri_{k}_{c}") is not None:
                _rec(st, f"tri_{k}_{c}", st[f"tri_{k}_{c}"].numpy())
        if st.get("tri_" + c) is not None:
            _rec(st, f"tri_mid_{c}", st[f"tri_mid_{c}"])
    clip = st["clip"]
    B, N = int(clip.shape[0]), int(clip.shape[1])
    flat = clip.view((B * N, 4))
    cu = np.stack([_gather(ctx, flat, ctx.buffer(used + np.int32(b * N)),
                           n).numpy() for b in range(B)])
    _rec(st, "clip", cu)
    for name in ("uv_attr", "uv2_attr", "vc_attr", "vpaint_attr",
                 "vpos_attr"):
        if st.get(name) is not None:
            _rec(st, name, _gather(ctx, st[name], ub, n).numpy())


def _select_compat(st, gs):
    """General path (vertex stage / UV stage on, or chunks too large for a
    whole-world clip buffer): torch builds the tables exactly as
    render_window (cats, unique -> used/local, einsum clip over used) and
    they are uploaded; attributes are gathered from resident world arrays
    by `used` on the device."""
    ns = _ns()
    torch = ns["torch"]
    args = ns["args"]
    device = ns["device"]
    ctx = st["ctx"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    t0 = time.perf_counter()
    sub = {k: torch.cat([ns["level_" + k][lv][g] for lv, g in gs])
           for k in ("faces", "mat", "norm", "mode", "cut", "mat2", "has2",
                     "params", "matid")}
    sub_faces = sub["faces"]
    used, remapped = torch.unique(sub_faces.reshape(-1), return_inverse=True)
    local = remapped.reshape(-1, 3).int()
    # 80:135-162 -- the vertex-stage texcoord select (off in production)
    uv_attr_t = None
    if ns.get("UVSTAGE_ON"):
        uvs, uvs2 = ns["uvs"], ns["uvs2"]
        uv_attr_t = uvs[used]
        _selv = torch.ones(len(used), dtype=torch.long, device=device)
        if args.secondary_uv == "material":
            _sv = torch.zeros(len(ns["vertices"]), device=device)
            for _c in range(3):
                _sv[ns["faces0"][:, _c]] = ns["face_sec_0"]
            _selv = (_sv[used] + 1).long()
        elif args.secondary_uv != "off":
            _selv = torch.full((len(used),), int(args.secondary_uv),
                               dtype=torch.long, device=device)
        uv_attr_t = ns["vsx"].secondary_uv(uv_attr_t, uvs2[used], _selv, None)
        if args.foliage_uv_animation:
            _fm = ns["_fam_mask"](ns["_FAM_FOLIAGE"])[used].unsqueeze(-1)
            _t_uv = (ns["VS_FRAME0"][0] + c0) * ns["VS_DT"]
            _sc = torch.tensor(args.foliage_uv_scroll, device=device)
            uv_attr_t = torch.where(
                _fm, ns["vsx"].foliage_uv_animation(uv_attr_t, _sc, _t_uv),
                uv_attr_t)
    clip = torch.einsum("bij,nj->bni", st["batch_mvp"][c0:c1],
                        ns["VS_VPOS_H"][used]).contiguous()
    _tick("compat_unique_clip", t0)
    t0 = time.perf_counter()
    clip_np = _host(clip, np.float32)
    st["clip"] = ctx.buffer(clip_np)
    used_np = _host(used, np.int32)
    n = int(used_np.shape[0])
    used_b = ctx.buffer(used_np)
    local_np = _host(local, np.int32)
    mode_np = _host(sub["mode"], np.int32)
    host = {k: _host(sub[k]) for k in
            ("mat", "norm", "cut", "mat2", "has2", "params", "matid")}
    for c in "okb":
        mk = mode_np == _CLS[c]
        if not mk.any():
            st["tri_" + c] = None
        else:
            st["tri_" + c] = ctx.buffer(np.ascontiguousarray(local_np[mk]))
            _rec(st, "tri_" + c, local_np[mk])
        sel = {"o": ("mat", "mat2", "has2", "params", "norm", "matid"),
               "k": ("mat", "cut", "norm", "matid"),
               "b": ("mat", "mat2", "has2", "params", "norm", "matid")}[c]
        for k in sel:
            name = f"tri_{'mid' if k == 'matid' else k}_{c}"
            a = np.ascontiguousarray(host[k][mk])
            if k == "has2" or k == "cut":
                a = a.astype(np.float32, copy=False)
            st[name] = a if k == "matid" else (ctx.buffer(a) if len(a) else None)
            _rec(st, name, a)
    if uv_attr_t is not None:
        st["uv_attr"] = ctx.buffer(_host(uv_attr_t, np.float32))
    else:
        st["uv_attr"] = _gather(ctx, _resident(ctx, "uvs", ns["uvs"]), used_b, n)
    for name, g in (("uv2_attr", "uvs2"), ("vc_attr", "vcolor"),
                    ("vpaint_attr", "VPAINT"), ("vpos_attr", "VS_VPOS"),
                    ("vnrm_attr", "VS_VNRM"), ("vtan_attr", "VS_VTAN"),
                    ("lm_attr_used", "lmattr")):
        st[name] = _gather(ctx, _resident(ctx, g, ns.get(g)), used_b, n)
    if st.get("vpaint_attr") is not None:
        st["vpaint_attr"] = st["vpaint_attr"].view((n,))
    st["used"] = used_b
    st["global_vertex_ids"] = False
    _alias_surf(st)
    _tick("compat_upload", t0)
    if _checking(st):
        _rec(st, "clip", clip_np)
        for name in ("uv_attr", "uv2_attr", "vc_attr", "vpaint_attr",
                     "vpos_attr"):
            if st.get(name) is not None:
                _rec(st, name, st[name].numpy())


# ------------------------------------------------ GPU decisions (cull) ----
# VKR_CULL=gpu (default) makes the visibility / LOD / face-order DECISION on
# the device (cull_lod.comp + cull_expand.comp, exact vs torch -- see
# tests/test_gpu_cull.py); VKR_CULL=torch keeps the renderer's own torch
# calls (_decide). --occlusion (off in production) always takes the torch
# path: occlusion_refine is not ported.
def cull_mode():
    import os
    m = os.environ.get("VKR_CULL", "gpu").lower()
    if m not in ("gpu", "torch"):
        raise SystemExit(f"REFUSED: VKR_CULL={m!r}; use gpu or torch")
    if m == "gpu" and getattr(_ns()["args"], "occlusion", False):
        return "torch"
    return m


def build_cull_tables(level_begin, level_counts, lod_mode, face0):
    """Static tables of the GPU face ordering (numpy, exact by construction).

    level_begin / level_counts (L, C) int, lod_mode (F,) int (alpha class of
    every row of the level-concatenated LOD_* tables), face0 (L+1,) the
    first row of each level. Slot s = lv*C + c; per class m:
      slot_cnt[m, s]  rows of class m in cluster c's level-lv segment
      slot_off[m, s]  exclusive prefix of slot_cnt[m] (into cls_rows[m])
      cls_rows[m]     those rows, slots ascending, table order inside a slot
    Returns (slot_cnt (3, S) int32, slot_off (3, S) int32,
             cls_rows int32 (sum), rows_base [3] ints)."""
    lb = np.asarray(level_begin, np.int64)
    lc = np.asarray(level_counts, np.int64)
    mode = np.asarray(lod_mode)
    L, C = lb.shape
    S = L * C
    starts = (lb + np.asarray(face0[:L], np.int64)[:, None]).reshape(-1)
    cnt = lc.reshape(-1)
    tot = int(cnt.sum())
    slot = np.repeat(np.arange(S, dtype=np.int64), cnt)
    rows = (np.repeat(starts - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
            + np.arange(tot, dtype=np.int64))
    md = mode[rows]
    slot_cnt = np.zeros((3, S), np.int64)
    parts, base = [], [0, 0, 0]
    acc = 0
    for m in range(3):
        k = md == m
        slot_cnt[m] = np.bincount(slot[k], minlength=S)
        parts.append(rows[k])
        base[m] = acc
        acc += int(k.sum())
    slot_off = np.zeros((3, S), np.int64)
    slot_off[:, 1:] = np.cumsum(slot_cnt, axis=1)[:, :-1]
    if acc and int(np.concatenate(parts).max()) >= 2 ** 31:
        raise SystemExit("REFUSED: LOD tables exceed int32 rows")
    return (slot_cnt.astype(np.int32), slot_off.astype(np.int32),
            np.ascontiguousarray(np.concatenate(parts).astype(np.int32))
            if acc else np.zeros(1, np.int32), base)


def cull_static(ctx, centers_h, radii, lod_dist, level_begin, level_counts,
                lod_mode, face0):
    """Device tables of the GPU decision from plain arrays (also the test
    entry point). face0: first row of each level + total, (L+1,)."""
    L = int(np.asarray(level_begin).shape[0])
    sc, so, rows, base = build_cull_tables(level_begin, level_counts,
                                           lod_mode, face0)
    lod_dist = np.asarray(lod_dist, np.float32).reshape(-1)
    if len(lod_dist) != L:
        raise SystemExit(f"REFUSED: lod_dist has {len(lod_dist)} entries for "
                         f"{L} LOD levels")
    bounds = lod_dist[1:] if L > 1 else np.zeros(1, np.float32)
    C = int(np.asarray(centers_h).shape[0])
    return {"C": C, "L": L, "S": L * C, "base": base,
            "centers_h": ctx.buffer(np.ascontiguousarray(centers_h, np.float32)),
            "radii": ctx.buffer(np.ascontiguousarray(radii, np.float32).reshape(-1)),
            "bounds": ctx.buffer(np.ascontiguousarray(bounds, np.float32)),
            "slot_cnt": ctx.buffer(sc), "slot_off": ctx.buffer(so),
            "rows": ctx.buffer(rows), "n_rows": int(len(rows))}


def _cull_static(ctx):
    res = _STATE["res"].setdefault(id(ctx), {})
    if "cull" in res:
        return res["cull"]
    ns = _ns()
    lt = _level_tables(ctx)
    face0 = lt["off"] + [lt["n"]]
    t0 = time.perf_counter()
    cs = cull_static(ctx, _host(ns["centers_h"], np.float32),
                     _host(ns["radii"], np.float32),
                     _host(ns["lod_dist"], np.float32),
                     _host(ns["level_begin"], np.int64),
                     _host(ns["level_counts"], np.int64),
                     _host(lt["torch"]["mode"], np.int32), face0)
    res["cull"] = cs
    print(f"vk passes_frame: GPU cull tables {cs['C']} clusters x {cs['L']} "
          f"levels, {cs['n_rows']:,} class rows "
          f"({(time.perf_counter() - t0) * 1e3:.0f} ms)", flush=True)
    return cs


def cull_decide(ctx, cs, mvp, chunks, eye_mean, no_lod, want_vl=False):
    """Run cull_lod.comp for every inner chunk of one render_window call.
    mvp (B, 4, 4) float32 = the CALL's rows (fixes the einsum order: B <= 2
    plain, else fma chain); chunks [(c0, c1)] call-relative; eye_mean (nch, 3)
    = torch's eye[c0:c1].mean(0). Returns (pfx Buffer, tot (nch, 4) numpy,
    vl numpy or None)."""
    B = int(mvp.shape[0])
    nch = len(chunks)
    S = cs["S"]
    pfx = ctx.empty((nch, 3, S), "int32")
    tot = ctx.empty((nch, 4), "int32")
    vl = ctx.empty((nch, cs["C"]), "int32")
    fma = 1 if B >= 3 else 0                # the CALL's batch size
    ct = np.array([[c0, c1, fma, 0] for c0, c1 in chunks], np.int32)
    ctx.kernel("cull_lod")(groups=(nch, 1, 1), buffers=[
        ctx.buffer(np.ascontiguousarray(mvp, np.float32)), cs["centers_h"],
        cs["radii"], ctx.buffer(ct),
        ctx.buffer(np.ascontiguousarray(eye_mean, np.float32).reshape(nch, 3)),
        cs["bounds"], cs["slot_cnt"], pfx, tot, vl],
        push=struct.pack("<6I", cs["C"], cs["L"], nch, 1 if no_lod else 0,
                         1 if want_vl else 0, 0))
    return pfx, tot.numpy(), (vl.numpy() if want_vl else None)


def cull_expand(ctx, cs, pfx, k, m, n):
    """Face rows (global into the LOD_* tables) of class m of chunk k."""
    ids = ctx.empty((n,), "int32")
    S = cs["S"]
    ctx.kernel("cull_expand")(groups=((n + 255) // 256, 1, 1), buffers=[
        pfx, cs["slot_off"], cs["rows"], ids],
        push=struct.pack("<5I", n, S, (k * 3 + m) * S, m * S, cs["base"][m]))
    return ids


def _gpu_visibility(st):
    ns = _ns()
    args = ns["args"]
    ctx = st["ctx"]
    t0 = time.perf_counter()
    cs = _cull_static(ctx)
    mvp, eye = st["mvp"], st["eye"]
    B = int(mvp.shape[0])
    ck = 1 if args.lod_per_frame else int(ns["CHUNK"])
    chunks = [(c0, min(c0 + ck, B)) for c0 in range(0, B, ck)]
    # torch's own chunk eye mean (80_render_window.py:54), one value per chunk
    em = np.stack([_host(eye[c0:c1].mean(dim=0), np.float32)
                   for c0, c1 in chunks])
    pfx, tot, vl = cull_decide(ctx, cs, _host(mvp, np.float32), chunks, em,
                               bool(args.no_lod), want_vl=_checking(st))
    # The blend class's material ids are needed on the HOST (passes_geom's
    # MAT_FAM census). Expand every chunk's blend list now and download them
    # together: one sync per call instead of one per inner chunk.
    lt = _level_tables(ctx)
    ids_b, mid_b, pend = {}, {}, []
    for k in range(len(chunks)):
        n = int(tot[k][2])
        if int(tot[k][3]) == 0 or n == 0:
            continue
        gb = cull_expand(ctx, cs, pfx, k, 2, n)
        ids_b[k] = gb
        pend.append((k, _gather(ctx, lt["dev"]["matid"], gb, n)))
    for k, md in pend:
        mid_b[k] = (md, md.numpy())
    st["cull"] = {"pfx": pfx, "tot": tot, "vl": vl, "ck": ck,
                  "chunks": chunks, "ids_b": ids_b, "mid_b": mid_b}
    _tick("gpu_cull", t0)


def _gpu_select(st):
    """lod_select for one inner chunk from the GPU decision."""
    ns = _ns()
    ctx = st["ctx"]
    cu = st["cull"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    k = c0 // cu["ck"]
    if cu["chunks"][k] != (c0, c1):
        raise RuntimeError(f"passes_frame: chunk ({c0},{c1}) is not the "
                           f"decided chunk {cu['chunks'][k]}")
    tot = cu["tot"][k]
    if int(tot[3]) == 0:                    # torch: no visible cluster
        st["empty_view"] = True
        return
    st["empty_view"] = False
    if cu["vl"] is not None:
        v = cu["vl"][k]
        idx = np.nonzero(v >= 0)[0].astype(np.int32)
        _rec(st, "lod_idx", idx)
        _rec(st, "lod_lvl", v[idx].astype(np.int32))
    t0 = time.perf_counter()
    cs = _cull_static(ctx)
    lt = _level_tables(ctx)
    for m, c in enumerate("okb"):
        n = int(tot[m])
        if n == 0:
            st["tri_" + c] = None
            st[f"tri_mid_{c}"] = np.zeros(0, np.int32)
            continue
        if c == "b":                        # expanded + downloaded per call
            gb = cu["ids_b"][k]
            md, md_host = cu["mid_b"][k]
        else:
            gb = cull_expand(ctx, cs, cu["pfx"], k, m, n)
            md = _gather(ctx, lt["dev"]["matid"], gb, n)
            md_host = None
        for kk, _, cls in _FACE_TABS:
            if c not in cls:
                continue
            name = "tri_" + c if kk == "faces" else f"tri_{kk}_{c}"
            st[name] = _gather(ctx, lt["dev"][kk], gb, n)
        st[f"tri_mid_{c}_dev"] = md
        if "fam" in lt["dev"]:
            st[f"tri_fam_{c}_dev"] = _gather(ctx, lt["dev"]["fam"], gb, n)
        # blend needs host material ids (passes_geom: MAT_FAM census);
        # opaque / mask use the device copies (_face_fam_dev)
        if md_host is None and _checking(st):
            md_host = md.numpy()
        st[f"tri_mid_{c}"] = md_host if md_host is not None else md
        st[f"cull_ids_{c}"] = gb
    _tick("gpu_expand", t0)
    _world_arrays(st)
    if _checking(st):
        _record_gpu(st)


def _world_arrays(st):
    """clip over the whole world + resident per-vertex arrays (global ids)."""
    ns = _ns()
    ctx = st["ctx"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    vh = _resident(ctx, "VS_VPOS_H", ns["VS_VPOS_H"])
    N = int(vh.shape[0])
    B = c1 - c0
    mvp = _host(st["batch_mvp"][c0:c1], np.float32)
    clip = ctx.empty((B, N, 4), "float32")
    ctx.kernel("world_clip")(groups=((B * N + 255) // 256, 1, 1),
                             buffers=[vh, ctx.buffer(mvp), clip],
                             push=struct.pack("<II", N, B))
    st["clip"] = clip
    for name, g in (("uv_attr", "uvs"), ("uv2_attr", "uvs2"),
                    ("vc_attr", "vcolor"), ("vpaint_attr", "VPAINT"),
                    ("vpos_attr", "VS_VPOS"), ("vnrm_attr", "VS_VNRM"),
                    ("vtan_attr", "VS_VTAN"), ("lm_attr_used", "lmattr")):
        st[name] = _resident(ctx, g, ns.get(g))
    if st.get("vpaint_attr") is not None:
        st["vpaint_attr"] = st["vpaint_attr"].view((N,))
    st["global_vertex_ids"] = True
    _alias_surf(st)


def _record_gpu(st):
    """--vk-check: the GPU face lists in torch's numbering (as
    _record_resident), so the per-class tri_* / tables compare to torch."""
    ns = _ns()
    torch = ns["torch"]
    ctx = st["ctx"]
    lt = _level_tables(ctx)
    ids = [st[f"cull_ids_{c}"].numpy() for c in "okb"
           if st.get(f"cull_ids_{c}") is not None]
    G = np.concatenate(ids) if ids else np.zeros(0, np.int32)
    allf = lt["dev"]["faces"]
    sub_faces = _gather(ctx, allf, ctx.buffer(np.ascontiguousarray(G)),
                        len(G)).numpy() if len(G) else np.zeros((0, 3), np.int32)
    used = np.unique(sub_faces.reshape(-1)).astype(np.int32)
    n = int(used.shape[0])
    ub = ctx.buffer(used)
    for c in "okb":
        t = st.get("tri_" + c)
        if t is not None:
            tg = t.numpy()
            loc = np.searchsorted(used, tg).astype(np.int32)
            assert np.array_equal(used[loc], tg)
            _rec(st, "tri_" + c, loc)
            _rec(st, f"tri_mid_{c}", np.asarray(st[f"tri_mid_{c}"]))
        for kk, _, cls in _FACE_TABS[1:]:
            if c in cls and st.get(f"tri_{kk}_{c}") is not None:
                _rec(st, f"tri_{kk}_{c}", st[f"tri_{kk}_{c}"].numpy())
    clip = st["clip"]
    B, N = int(clip.shape[0]), int(clip.shape[1])
    flat = clip.view((B * N, 4))
    cu = np.stack([_gather(ctx, flat, ctx.buffer(used + np.int32(b * N)),
                           n).numpy() for b in range(B)])
    _rec(st, "clip", cu)
    for name in ("uv_attr", "uv2_attr", "vc_attr", "vpaint_attr",
                 "vpos_attr"):
        if st.get(name) is not None:
            _rec(st, name, _gather(ctx, st[name], ub, n).numpy())


# -------------------------------------------------------------- passes ----
def pass_cluster_visibility(st):
    """45_sky.py:317 on the WHOLE batch's mvp (80_render_window.py:20): the
    einsum's batch shape is part of its bits, so it must not be per chunk.
    GPU mode: the decision of every inner chunk of this call (cull_lod.comp,
    one sync for the per-chunk class counts)."""
    ns = _ns()
    t0 = time.perf_counter()
    if cull_mode() == "gpu" and not ns.get("VS_ON") \
            and not ns.get("UVSTAGE_ON"):
        _gpu_visibility(st)
        return
    st.pop("cull", None)
    st["per_frame_visible"] = ns["cluster_visibility"](st["mvp"])
    _tick("cluster_visibility", t0)


PASSES = {"cluster_visibility": pass_cluster_visibility,
          "lod_select": pass_lod_select}


def register(VK_PASSES, ns):
    missing = [k for k in PASSES if k not in VK_PASSES]
    if missing:
        raise KeyError(f"passes_frame.register: registry lacks {missing}")
    _STATE["ns"] = ns
    for k, fn in PASSES.items():
        VK_PASSES[k] = fn
    return VK_PASSES
