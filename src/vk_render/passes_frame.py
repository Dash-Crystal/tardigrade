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
faces, vertex remap) is made by the renderer's own torch code on the same
tensors in the same op order as render_window, from the shared namespace
`ns`. The results are then moved to the Vulkan device:
  * per-face tables (tri_*): one device->host copy each, uploaded;
  * clip (B,V,4): torch's einsum result, uploaded (bit-identical to the
    raster input torch uses);
  * per-vertex attributes (uv_attr, uv2_attr, vc_attr, vpaint_attr,
    vpos_attr, vnrm_attr, vtan_attr, lm_attr_used): the WHOLE-WORLD arrays
    are uploaded once and stay resident; per chunk only `used` (int32) is
    uploaded and `gather_rows.comp` builds `attr[used]` on the device.
    Arrays the vertex stage rewrites per chunk (VS_VPOS/VNRM/VTAN under
    VS_ON) are re-uploaded whenever the torch tensor object changes.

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


def _gather(ctx, src, used_b, n):
    if src is None:
        return None
    C = int(src.shape[1])
    out = ctx.empty((n, C), "float32")
    ctx.kernel("gather_rows")(groups=(((n * C) + 255) // 256, 1, 1),
                              buffers=[src.view(dtype="uint32"), used_b,
                                       out.view(dtype="uint32")],
                              push=struct.pack("<II", n, C))
    return out


# -------------------------------------------------------------- passes ----
def pass_cluster_visibility(st):
    """45_sky.py:317 on the WHOLE batch's mvp (80_render_window.py:20): the
    einsum's batch shape is part of its bits, so it must not be per chunk."""
    ns = _ns()
    t0 = time.perf_counter()
    st["per_frame_visible"] = ns["cluster_visibility"](st["mvp"])
    _tick("cluster_visibility", t0)


def pass_lod_select(st):
    """80_render_window.py:30-181 for inner chunk [c0, c1) of the batch."""
    ns = _ns()
    torch = ns["torch"]
    args = ns["args"]
    device = ns["device"]
    ctx = st["ctx"]
    c0, c1 = int(st["c0"]), int(st["c1"])
    bmvp, beye = st["batch_mvp"], st["batch_eye"]
    t0 = time.perf_counter()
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
    segment_gather = ns["segment_gather"]
    tabs = {k: ns["level_" + k] for k in
            ("faces", "mat", "norm", "mode", "cut", "mat2", "has2", "sec",
             "params", "matid")}
    parts = {k: [] for k in tabs}
    for lv in range(int(ns["n_levels"])):
        sel = idx[lvl == lv]
        if not len(sel):
            continue
        g = segment_gather(level_begin[lv][sel], level_counts[lv][sel])
        for k, tab in tabs.items():
            parts[k].append(tab[lv][g])
    sub = {k: (torch.cat(p) if p else tabs[k][0][:0]) for k, p in parts.items()}
    _tick("lod_rebuild", t0)
    if not parts["faces"]:
        st["empty_view"] = True
        return
    st["empty_view"] = False
    _rec(st, "lod_idx", _host(idx))         # torch captures these only for
    _rec(st, "lod_lvl", _host(lvl))         # non-empty chunks too
    t0 = time.perf_counter()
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
    clip = torch.einsum("bij,nj->bni", bmvp[c0:c1],
                        ns["VS_VPOS_H"][used]).contiguous()
    mode = sub["mode"]
    m = {"o": mode == 0, "k": mode == 1, "b": mode == 2}
    _tick("unique_clip", t0)

    # ---- to the device ------------------------------------------------
    t0 = time.perf_counter()
    clip_np = _host(clip, np.float32)
    st["clip"] = ctx.buffer(clip_np)
    used_np = _host(used, np.int32)
    n = int(used_np.shape[0])
    st["used_n"] = n
    used_b = ctx.buffer(used_np)
    local_np = _host(local, np.int32)
    mode_np = _host(mode, np.int32)
    host = {}
    for k in ("mat", "norm", "cut", "mat2", "has2", "params", "matid"):
        host[k] = _host(sub[k])
    for c in "okb":
        mk = mode_np == {"o": 0, "k": 1, "b": 2}[c]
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
    _tick("upload_tables", t0)

    t0 = time.perf_counter()
    if uv_attr_t is not None:
        st["uv_attr"] = ctx.buffer(_host(uv_attr_t, np.float32))
    else:
        st["uv_attr"] = _gather(ctx, _resident(ctx, "uvs", ns["uvs"]), used_b, n)
    for name, g in (("uv2_attr", "uvs2"), ("vc_attr", "vcolor"),
                    ("vpaint_attr", "VPAINT"), ("vpos_attr", "VS_VPOS"),
                    ("vnrm_attr", "VS_VNRM"), ("vtan_attr", "VS_VTAN"),
                    ("lm_attr_used", "lmattr")):
        src = _resident(ctx, g, ns.get(g))
        st[name] = _gather(ctx, src, used_b, n)
    if st.get("vpaint_attr") is not None:
        st["vpaint_attr"] = st["vpaint_attr"].view((n,))
    _tick("gather_attrs", t0)
    st["used"] = used_b
    if _checking(st):
        _rec(st, "clip", clip_np)
        for name in ("uv_attr", "uv2_attr", "vc_attr", "vpaint_attr",
                     "vpos_attr"):
            if st.get(name) is not None:
                _rec(st, name, st[name].numpy())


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
