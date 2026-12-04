"""Vulkan port of the third-person playermodel pass (VK_PASSES["playermodels"]).

Torch reference: `playermodel_pass` stages/75_playermodel.py:3-390, called at
stages/80_render_window.py:3271, followed there by the flashbang whiteout
(:3280-3299) and the viewmodel switch (:3300-3313). This pass covers all
three, so its output is render_window's frame at the `pre_blur_u8` AOV.

Split:
  * CPU, UNCHANGED, called from the renderer's shared namespace: entity
    selection (`pm_entities_for_frame`), clip choice (`pm_script`), skinning
    + pose cache (`pm_slot_geom` -> `pm_pose_arrays` -> `skin_anim.lbs`),
    placement (`pm_place_batch`, `pm_rotate_dirs_batch`), weapon socket
    geometry (`pm_weapon_geom`, `pm_place`), page sets (`pm_pages`,
    `pm_weapon_pages`), flash alpha (`row_flash_alpha`).
  * GPU (vkr), per mesh (team bundle / weapon bundle):
      pm_clip.comp       mvp @ [posw, 1]                       75:150-151
      ctx.rasterize      dr.rasterize (nvdiffrast semantics)   75:152
      pm_resolve.comp    _frag_depth, depth test vs zbuf, interpolate,
                         view, material + slot, px counts      75:153-175,184-197
      vm_gt_shade.comp   vm_gt_shade per material + acc where  65_weapon.py:337, 75:176-183
    then once per batch:
      pm_composite.comp  flip, composite, truncate, whiteout   75:304-328, 80:3280-3290

State-dict contract (`fn(st)`, stages/81_vk_backend.py):
  in : st["ctx"], st["mvp"] (B,4,4), st["eye"] (B,3)
       st["post_encode_u8"] (B,Ho,Wo,3) uint8, the world frame, top row first
         (fallback st["frame"]); vkr.Buffer, torch tensor or numpy
       st["zfc"] (B,H,W) float32, world depth in gl_FragCoord.z convention,
         raster orientation (= torch `zbuf_all`, the concatenated `zfc_o`);
         missing / short -> +inf rows (torch's empty-chunk convention)
  out: st["pre_blur_u8"] vkr.Buffer (B,Ho,Wo,3) uint8 (input of b3_blur);
       st["aov"]["pre_blur_u8"] (numpy) when AOV capture is on.

Weapons: drawn through the same mesh path (a rigid mesh on the `wpn` socket,
75_playermodel.py:202-291). Validated against torch on the *_prodw dumps
(tests/test_val_weapons.py; REFERENCE_DUMPS.md): weapon pixels within 1 code.
Viewmodel: not ported; `--viewmodel` is refused (production does not pass it).
"""
from __future__ import annotations

import math
import os
import struct
import sys

import numpy as np

_NS: dict | None = None
_GPU: dict = {}            # per-mesh device cache + scratch buffers
_SCRIPT_MEMO: dict = {}    # tick -> [entity snapshot]  (vk-check only)
SLOTS = ("colour", "mask", "normal", "ao")
SLOT_CH = {"colour": 3, "mask": 2, "normal": 2, "ao": 1}


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------

def _tone_lut(ctx, acc_rgb=None, B=0, H=0, W=0):
    """(use_lut, lut_f) for pm_composite: the world's own post-chain table
    (passes_geom.tone_luts, FIXES.md #8) so players encode exactly like the
    world; mode 0 keeps the legacy encode_pow22 and binds the table unused.
    Mode 3 (--engine-exposure on, FIXES.md #15b): the layer itself, run
    through engine_post.comp with each row's world exposure."""
    import passes_geom
    if _NS is not None and passes_geom.tone_mode(_NS) == 3:
        return 3, passes_geom.engine_layer(ctx, acc_rgb, B, H, W)
    mode, lf, _lu = passes_geom.tone_luts(ctx, _NS)
    return mode, lf

def register(VK_PASSES, ns=None, share_script=None):
    """Fill VK_PASSES["playermodels"]. `ns` = the renderer's shared namespace
    (defaults to the caller's globals, i.e. 81_vk_backend.py's scope).
    `share_script` (default: args.vk_check) = the torch pass runs on the same
    batches first; reuse its pm_script choices (see _install_script_memo)."""
    global _NS
    _NS = ns if ns is not None else sys._getframe(1).f_globals
    VK_PASSES["playermodels"] = playermodels
    if share_script is None:
        a = _NS.get("args")
        share_script = bool(a is not None and getattr(a, "vk_check", False))
    if share_script:
        _install_script_memo(_NS)


def _install_script_memo(ns):
    """--vk-check runs torch's render_window and then this pass on the SAME
    batch. pm_script is stateful (per-entity distance accumulator, previous
    row), so calling it twice per tick would advance the walk cycle twice.
    The wrapper records what the torch call chose; this pass then REUSES
    those choices instead of scripting again. With no torch call (pure
    --backend vulkan) nothing is recorded and this pass scripts itself,
    exactly once per frame, like the torch pass."""
    orig = ns.get("pm_script")
    if orig is None or getattr(orig, "_vk_memo", False):
        return

    def pm_script(ents, tick):
        orig(ents, tick)
        _SCRIPT_MEMO.setdefault(tick, []).append(
            [(e.get("steamid"), dict(e)) for e in ents])

    pm_script._vk_memo = True
    pm_script._vk_orig = orig
    ns["pm_script"] = pm_script


def _script(ns, ents, tick):
    q = _SCRIPT_MEMO.get(tick)
    if q:
        snap = q.pop(0)
        if not q:
            _SCRIPT_MEMO.pop(tick, None)
        if len(snap) == len(ents) and all(
                s[0] == e.get("steamid") for s, e in zip(snap, ents)):
            for (_sid, d), e in zip(snap, ents):
                e.update(d)
            return
    fn = ns["pm_script"]
    fn = getattr(fn, "_vk_orig", fn)
    fn(ents, tick)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _np(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.ascontiguousarray(np.asarray(x))
    return a.astype(dtype, copy=False) if dtype is not None else a


def _buf(ctx, x, dtype):
    import vkr
    if isinstance(x, vkr.Buffer):
        return x
    return ctx.buffer(_np(x, dtype))


def _scratch(ctx, name, shape, dtype):
    key = ("scratch", name)
    b = _GPU.get(key)
    if b is None or b.shape != tuple(shape) or b.dtype != np.dtype(dtype):
        b = _GPU[key] = ctx.empty(shape, dtype)
    return b


class Mesh:
    """Static per-bundle device data (cached by key across batches)."""

    def __init__(self, ctx, key, tri1, uv, mat_of_tri, pages):
        self.key = key
        self.tri1 = _np(tri1, np.int32)
        self.ntri1 = int(self.tri1.shape[0])
        self.uv = _np(uv, np.float32)
        self.nv = int(self.uv.shape[0])
        self.uvc = int(self.uv.shape[1])
        self.b_uv = ctx.buffer(self.uv)
        self.b_mot = ctx.buffer(_np(mat_of_tri, np.int32))
        flat, tab, off = [], [], 0
        for pg in pages:                       # one dict per material
            for s in SLOTS:
                a = _np(pg[s], np.float32)[..., :SLOT_CH[s]]
                a = np.ascontiguousarray(a)
                tab += [off, a.shape[0], a.shape[1], a.shape[2]]
                flat.append(a.reshape(-1))
                off += a.size
        self.nmat = len(pages)
        self.b_pages = ctx.buffer(np.concatenate(flat) if flat
                                  else np.zeros(1, np.float32))
        self.b_ptab = ctx.buffer(np.array(tab or [0, 1, 1, 1], np.int32))
        self._tri = {}

    def tri(self, ctx, nslots):
        b = self._tri.get(nslots)
        if b is None:
            t = (self.tri1[None] + (np.arange(nslots, dtype=np.int32)
                                    * self.nv)[:, None, None])
            b = self._tri[nslots] = ctx.buffer(t.reshape(-1, 3))
        return b


def mesh_for(ctx, key, build):
    m = _GPU.get(("mesh", key))
    if m is None:
        m = _GPU[("mesh", key)] = Mesh(ctx, key, *build())
    return m


def vol_buffer(ctx, vol):
    """VOL (1,3,D,H,W) -> device, cached on identity."""
    if vol is None:
        b = _GPU.get(("vol", None))
        if b is None:
            b = _GPU[("vol", None)] = ctx.zeros((1,), "float32")
        return b, (0, 0, 0)
    k = ("vol", id(vol))
    b = _GPU.get(k)
    if b is None:
        for kk in [kk for kk in _GPU if kk[0] == "vol"]:
            del _GPU[kk]
        b = _GPU[k] = ctx.buffer(_np(vol, np.float32))
    sh = tuple(int(s) for s in vol.shape[2:5])
    return b, sh


# --------------------------------------------------------------------------
# the GPU part (also driven directly by the tests from AOV dumps)
# --------------------------------------------------------------------------
def gpu_players(ctx, *, mvp, eye, world, zfc, draws, H, W, sun, quality,
                vol=None, vol_lo=None, vol_inv=None, flash=None,
                capture=None, csm=None):
    """Run the GPU side of the pass.

    mvp (B,4,4), eye (B,3); world (B,Ho,Wo,3) uint8 frame; zfc (B,H,W) world
    depth; draws = [(Mesh, nslots, posw (B,V,3), nrmw, tanw)] in torch's draw
    order (teams sorted, then weapons sorted); sun = (sun_dir, SUN_COLOR,
    SUN_AMBIENT); flash = (B,) whiteout alphas or None.
    Returns (out_buf uint8 (B,Ho,Wo,3), [counts (B,nslots) per draw]).
    `capture`, if a dict, receives per-draw intermediates (numpy) by AOV name.
    `csm`, if given, is `csm(wposp_buf, eye_buf, B, H, W) -> (B,H,W) Buffer`:
    the world's gt_csm_shadow at each player pixel, used as vm_gt_shade's sun
    attenuation exactly as 75_playermodel.py does (FIXES.md #6); None = 1.
    """
    mvp = _np(mvp, np.float32).reshape(-1, 4, 4)
    B = mvp.shape[0]
    N = B * H * W
    b_world = _buf(ctx, world, np.uint8)
    Ho, Wo = int(b_world.shape[1]), int(b_world.shape[2])
    b_mvp = ctx.buffer(mvp)
    b_eye = ctx.buffer(_np(eye, np.float32).reshape(B, 3))
    b_zin = _buf(ctx, zfc, np.float32)
    zbuf = _scratch(ctx, "zbuf", (B, H, W), "float32")
    matpix = _scratch(ctx, "matpix", (B, H, W), "int32")
    uvp = _scratch(ctx, "uvp", (B, H, W, 2), "float32")
    wposp = _scratch(ctx, "wposp", (B, H, W, 3), "float32")
    nrmp = _scratch(ctx, "nrmp", (B, H, W, 3), "float32")
    tanp = _scratch(ctx, "tanp", (B, H, W, 3), "float32")
    viewp = _scratch(ctx, "viewp", (B, H, W, 3), "float32")
    acc_rgb = ctx.zeros((B, H, W, 3), "float32")
    acc_a = ctx.zeros((B, H, W), "float32")
    b_vol, (vd, vh, vw) = vol_buffer(ctx, vol)
    has_vol = vol is not None
    lo = _np(vol_lo, np.float32).reshape(3) if has_vol else np.zeros(3, np.float32)
    vinv = np.float32(vol_inv) if has_vol else np.float32(0)
    sd, sc, sa = (_np(v, np.float32).reshape(3) for v in sun)
    flash_np = (np.zeros(B, np.float32) if flash is None
                else _np(flash, np.float32).reshape(B))
    b_flash = ctx.buffer(flash_np)

    # uploads first (an upload inside ctx.batch() would flush it)
    up = []
    for mesh, nslots, posw, nrmw, tanw in draws:
        V = nslots * mesh.nv
        up.append((mesh, nslots, V,
                   ctx.buffer(_np(posw, np.float32).reshape(B, V, 3)),
                   ctx.buffer(_np(nrmw, np.float32).reshape(B, V, 3)),
                   ctx.buffer(_np(tanw, np.float32).reshape(B, V, 3)),
                   mesh.tri(ctx, nslots),
                   ctx.zeros((B, nslots), "uint32")))
    k_clip = ctx.kernel("pm_clip")
    k_res = ctx.kernel("pm_resolve")
    k_shade = ctx.kernel("vm_gt_shade")
    k_comp = ctx.kernel("pm_composite")
    g = (N + 255) // 256
    shade_push = (struct.pack("<4f", *sd, 0.0) + struct.pack("<4f", *sc, 0.0)
                  + struct.pack("<4f", *sa, 0.0)
                  + struct.pack("<4f", *lo, vinv)
                  + struct.pack("<IiIiiiI", N, int(quality), int(has_vol),
                                vd, vh, vw, int(csm is not None)))
    no_atten = _scratch(ctx, "pm_no_atten", (1,), "float32")
    if capture is not None:
        # isolated-check mode: draw by draw, downloading in between
        return _gpu_players_capture(ctx, locals())
    with ctx.batch():
        zcur = b_zin
        for mesh, nslots, V, b_pos, b_nrm, b_tan, b_tri, b_cnt in up:
            clip = ctx.empty((B, V, 4), "float32")
            k_clip(groups=((B * V + 255) // 256,), buffers=[b_pos, b_mvp, clip],
                   push=struct.pack("<II", V, B))
            rast = ctx.rasterize(clip, b_tri, H, W)
            k_res(groups=(g,), buffers=[rast, b_pos, b_nrm, b_tan, mesh.b_uv,
                                        b_tri, mesh.b_mot, b_eye, zcur, zbuf,
                                        matpix, uvp, wposp, nrmp, tanp, viewp,
                                        b_cnt],
                  push=struct.pack("<7I", N, H * W, V, mesh.nv, mesh.ntri1,
                                   nslots, mesh.uvc))
            zcur = zbuf
            atten = (csm(wposp, b_eye, B, H, W) if csm is not None
                     else no_atten)
            k_shade(groups=(g,), buffers=[matpix, uvp, nrmp, tanp, viewp,
                                          wposp, mesh.b_pages, mesh.b_ptab,
                                          b_vol, acc_rgb, acc_a, atten],
                    push=shade_push)
    counts = [u[-1].numpy().astype(np.int64) for u in up]
    any_pm = int(sum(int(c.sum()) for c in counts) > 0)
    any_flash = int(bool((flash_np > 0).any()))
    out = ctx.empty((B, Ho, Wo, 3), "uint8")
    resize = int((H, W) != (Ho, Wo))
    tmode, tlut = _tone_lut(ctx, acc_rgb, B, H, W)
    k_comp(groups=((B * Ho * Wo + 255) // 256,),
           buffers=[b_world, acc_rgb, acc_a, b_flash, out, tlut],
           push=struct.pack("<8I2fI", B, Ho, Wo, H, W, any_pm, any_flash,
                            resize, np.float32(H) / np.float32(Ho),
                            np.float32(W) / np.float32(Wo), tmode))
    return out, counts


_CSM_ENV = {}


def _csm_fn(ns, ctx):
    """The world's gt_csm_shadow (passes_light.k_gt_csm_shadow, the kernel
    the world pass validates) bound to this ctx; None when the lighting path
    has no cascades, which reads as atten = 1 like torch's gt_csm_shadow."""
    import passes_light as _pl
    env = _CSM_ENV.get(id(ctx))
    if env is None or env.ctx is not ctx:
        env = _pl.LightEnv(ctx, ns)
        _CSM_ENV.clear()
        _CSM_ENV[id(ctx)] = env
    mats, _ext = _pl.csm_mats(env)
    if mats is None:
        return None
    # resident before any batch: an upload inside ctx.batch() is a recorded
    # copy, but keep the one-time pages out of the per-call path
    env.buf("csm_mats", lambda: mats)
    env.buf("GT_CSM_DEPTH", lambda: env.gnp("GT_CSM_DEPTH").astype(np.float32))

    def csm(wpos, eye, B, H, W):
        return _pl.k_gt_csm_shadow(env, wpos, eye, B, H, W)
    return csm


def _gpu_players_capture(ctx, L):
    """Same dispatch sequence as gpu_players, one draw at a time, with every
    intermediate downloaded under its torch AOV name (pm_<name>_<key>)."""
    cap = L["capture"]
    B, H, W, N = L["B"], L["H"], L["W"], L["N"]
    zcur = L["b_zin"]
    counts = []
    for (mesh, nslots, V, b_pos, b_nrm, b_tan, b_tri, b_cnt) in L["up"]:
        tag = mesh.key[-1]
        clip = ctx.empty((B, V, 4), "float32")
        L["k_clip"](groups=((B * V + 255) // 256,),
                    buffers=[b_pos, L["b_mvp"], clip],
                    push=struct.pack("<II", V, B))
        rast = ctx.rasterize(clip, b_tri, H, W)
        cap[f"pm_clip_{tag}"] = clip.numpy()
        cap[f"pm_rast_{tag}"] = rast.numpy()
        cap[f"pm_zin_{tag}"] = zcur.numpy()
        L["k_res"](groups=(L["g"],),
                   buffers=[rast, b_pos, b_nrm, b_tan, mesh.b_uv, b_tri,
                            mesh.b_mot, L["b_eye"], zcur, L["zbuf"],
                            L["matpix"], L["uvp"], L["wposp"], L["nrmp"],
                            L["tanp"], L["viewp"], b_cnt],
                   push=struct.pack("<7I", N, H * W, V, mesh.nv, mesh.ntri1,
                                    nslots, mesh.uvc))
        zcur = L["zbuf"]
        mp = L["matpix"].numpy()
        cap[f"pm_keep_{tag}"] = (mp >= 0).astype(np.uint8)
        cap[f"pm_matpix_{tag}"] = mp
        for nm in ("uvp", "wposp", "nrmp", "tanp"):
            cap[f"pm_{nm}_{tag}"] = L[nm].numpy()
        cap[f"pm_view_{tag}"] = L["viewp"].numpy()
        if L["csm"] is not None:
            atten = L["csm"](L["wposp"], L["b_eye"], B, H, W)
            cap[f"pm_csm_{tag}"] = atten.numpy()
        else:
            atten = L["no_atten"]
        L["k_shade"](groups=(L["g"],),
                     buffers=[L["matpix"], L["uvp"], L["nrmp"], L["tanp"],
                              L["viewp"], L["wposp"], mesh.b_pages,
                              mesh.b_ptab, L["b_vol"], L["acc_rgb"],
                              L["acc_a"], atten],
                     push=L["shade_push"])
        cap[f"pm_acc_rgb_{tag}"] = L["acc_rgb"].numpy()
        cap[f"pm_acc_a_{tag}"] = L["acc_a"].numpy()
        c = b_cnt.numpy().astype(np.int64)
        cap[f"pm_cnt_{tag}"] = c
        counts.append(c)
    cap["pm_zbuf"] = zcur.numpy()
    any_pm = int(sum(int(c.sum()) for c in counts) > 0)
    flash_np = L["flash_np"]
    Ho, Wo = L["Ho"], L["Wo"]
    out = ctx.empty((B, Ho, Wo, 3), "uint8")
    resize = int((H, W) != (Ho, Wo))
    tmode, tlut = _tone_lut(ctx, L["acc_rgb"], B, H, W)
    L["k_comp"](groups=((B * Ho * Wo + 255) // 256,),
                buffers=[L["b_world"], L["acc_rgb"], L["acc_a"], L["b_flash"],
                         out, tlut],
                push=struct.pack("<8I2fI", B, Ho, Wo, H, W, any_pm,
                                 int(bool((flash_np > 0).any())), resize,
                                 np.float32(H) / np.float32(Ho),
                                 np.float32(W) / np.float32(Wo), tmode))
    return out, counts


# --------------------------------------------------------------------------
# the pass (CPU side = the torch pass's own calls, unchanged)
# --------------------------------------------------------------------------
def playermodels(st):
    ns = _NS
    if ns is None:
        raise RuntimeError("passes_players: register(VK_PASSES) was not called")
    ctx = st["ctx"]
    args, torch = ns["args"], ns["torch"]
    device = ns["device"]
    frame_print = ns["frame_print"]
    mvp, eye = st["mvp"], st["eye"]
    B = int(mvp.shape[0])
    H, W = int(ns["H"]), int(ns["W"])
    b0 = int(ns["VS_FRAME0"][0])
    world = st.get("post_encode_u8")
    if world is None:
        world = st["frame"]
    zfc = st.get("zfc")
    if zfc is None or int(zfc.shape[0]) < B:
        # empty-view chunks: far plane (+inf), 80_render_window.py:3257-3266
        z = np.full((B, H, W), np.inf, np.float32)
        if zfc is not None:
            z[:int(zfc.shape[0])] = _np(zfc, np.float32)
        zfc = z
    if args.viewmodel:
        raise SystemExit("REFUSED: --backend vulkan: the viewmodel pass "
                         "(70_viewmodel.py) is not ported; production does "
                         "not pass --viewmodel.")
    if args.supersample > 1:
        raise SystemExit("REFUSED: --backend vulkan playermodels: "
                         "--supersample > 1 (avg_pool of the layer, "
                         "75_playermodel.py:306) is not ported.")

    draws, per_frame, ticks, sels, wsels = _cpu_side(ns, ctx, B, b0)

    rows = ns.get("rows") or []
    fa = [ns["row_flash_alpha"](rows[b0 + i]) if 0 <= b0 + i < len(rows)
          else 0.0 for i in range(B)]
    if draws is None:
        draws_g = []
    else:
        draws_g = draws
    sun = (ns["sun_dir"], ns["SUN_COLOR"], ns["SUN_AMBIENT"])
    VOL = ns.get("VOL")
    out, counts = gpu_players(
        ctx, mvp=mvp, eye=eye, world=world, zfc=zfc,
        draws=[d[1:] for d in draws_g], H=H, W=W, sun=sun,
        quality=args.shader_quality, vol=VOL,
        vol_lo=ns.get("VOL_LO"), vol_inv=ns.get("VOL_INV"),
        flash=fa if any(a > 0.0 for a in fa) else None,
        csm=_csm_fn(ns, ctx))
    if draws is not None:
        _report(ns, draws_g, counts, per_frame, ticks, sels, wsels, B, b0, H,
                W, out)
    for i, a in enumerate(fa):
        if a > 0.0:
            r = rows[b0 + i]
            frame_print(
                f"FLASHBANG f{b0 + i:06d} alpha {a:.4f} "
                f"curve={args.flash_curve} STATED "
                f"(elapsed {r['flash_elapsed_s']:.4f}s of "
                f"{r['flash_duration']:.4f}s, onset tick "
                f"{r['flash_start_tick']})")
    ns["_vm_frame_report"](B, absent="--viewmodel not given, so no "
                                     "first-person weapon is drawn at all "
                                     "(GAP, not an empty hand)")
    st["pre_blur_u8"] = out
    if ns.get("AOV_ON"):
        st["aov"]["pre_blur_u8"] = out.numpy()


def _cpu_side(ns, ctx, B, b0):
    """75_playermodel.py:17-150 and :211-246, minus the raster: the same
    calls in the same order. Returns (draws, per_frame, ticks, sels, wsels);
    draws = [(kind, Mesh, nslots, posw, nrmw, tanw)] or None if the pass
    draws nothing (ABSENT lines already printed, as torch prints them)."""
    args, torch, device = ns["args"], ns["torch"], ns["device"]
    frame_print = ns["frame_print"]
    if not args.playermodels:
        for i in range(B):
            frame_print(f"PLAYERMODELS f{b0 + i:06d} ABSENT: --playermodels not "
                        f"given, so no other players are drawn at all (GAP, not an "
                        f"empty map)", flush=True)
        return None, None, None, None, None
    ns["_pm_load"]()
    per_frame, ticks, reasons = [], [], []
    for i in range(B):
        ents, tick, why = ns["pm_entities_for_frame"](b0 + i)
        per_frame.append(ents)
        ticks.append(tick)
        reasons.append(why)
    if not any(per_frame):
        for i in range(B):
            why = reasons[i] or (
                f"tick {ticks[i]}: every row was excluded -- ego "
                f"{sorted(ns['PM_EGO'])}, dead players, or a team with no bundle "
                f"({ns['PM_BUNDLE_NOTE']})")
            frame_print(f"PLAYERMODELS f{b0 + i:06d} ABSENT: {why}", flush=True)
        return None, None, None, None, None
    for i in range(B):
        _script(ns, per_frame[i], ticks[i])
    for i in range(B):
        for e in per_frame[i]:
            if e.get("_ev") is None:
                continue
            if e.get("_hv_bones") is not None:
                frame_print(
                    f"PLAYERMODEL ANIM f{b0 + i:06d} "
                    f"{e.get('team')}#{e.get('steamid')} "
                    f"HV_GROUND_TRUTH {len(e['_hv_bones'])} bones"
                    f" | {e['_why'][0]}", flush=True)
                continue
            _bl = e["_clip"].get("blocks") or [] if e.get("_clip") else []
            _cn = os.path.basename(e["_clip"]["clip"]) if e.get("_clip") else "none"
            _dur = e["_clip"]["duration"] if e.get("_clip") else 0
            _fr = e["_clip"]["frames"] if e.get("_clip") else 0
            frame_print(
                f"PLAYERMODEL ANIM f{b0 + i:06d} "
                f"{e.get('team')}#{e.get('steamid')} event={e['_ev']} "
                f"clip={_cn} "
                f"t={e['_t']:.3f}s of {_dur:.3f}s "
                f"({_fr} frames, {len(_bl)} block(s)"
                + (", STATIC" if e.get("_static") else ", animated")
                + f") | {e['_why'][0]}"
                + (f" | {e['_why'][-1]}" if len(e["_why"]) > 1 else ""),
                flush=True)

    draws, sels, wsels = [], {}, {}
    used = sorted({e.get("_bundle") for f in per_frame for e in f
                   if e.get("_bundle")})
    for team in used:
        sel = [[(j, e) for j, e in enumerate(f) if e.get("_bundle") == team]
               for f in per_frame]
        nslots = max(len(s) for s in sel)
        if nslots == 0:
            continue
        b = ns["PM_BUNDLES"][team]
        p_src = b["pos"].to(device)
        n_src = b["nrm"].to(device)
        t_src = b["tan"].to(device)
        ents_of = [[e for _j, e in s] for s in sel]
        geo = [ns["pm_slot_geom"](team, b, ents_of[i], nslots)
               for i in range(B)]
        posw = ns["pm_place_batch"](p_src, ents_of, B, nslots,
                                    per_slot_all=[g[0] for g in geo])
        nrmw = ns["pm_rotate_dirs_batch"](n_src, ents_of, B, nslots,
                                          per_slot_all=[g[1] for g in geo])
        tanw = ns["pm_rotate_dirs_batch"](t_src, ents_of, B, nslots,
                                          per_slot_all=[g[2] for g in geo])
        ntri = int(b["tri"].shape[0]) * nslots
        if ntri == 0 or posw.shape[1] == 0:
            frame_print(f"playermodel_pass: team {team!r} skipped -- "
                        f"{int(posw.shape[1])} vertices / "
                        f"{ntri} triangles after slot "
                        f"selection, so there is nothing to rasterise. An "
                        f"empty team is a valid frame state.")
            continue
        mesh = mesh_for(ctx, ("team", team), lambda b=b, team=team: (
            b["tri"], b["uv"], b["mat_of_tri"],
            [ns["pm_pages"](team, mi) for mi in range(len(b["materials"]))]))
        draws.append(("team", mesh, nslots, posw, nrmw, tanw))
        sels[team] = sel
    # ---- weapons (validated: tests/test_val_weapons.py) --------------------
    for wname in sorted({e.get("_weapon") for f in per_frame for e in f
                         if e.get("_weapon")}):
        wsel = [[(j, e) for j, e in enumerate(f) if e.get("_weapon") == wname]
                for f in per_frame]
        wslots = max(len(s) for s in wsel)
        if not wslots:
            continue
        wb = ns["PM_WBUNDLES"][wname]
        wnv = wb["loc"].shape[0]
        if int(wb["tri"].shape[0]) * wslots == 0:
            continue
        wents = [[e for _j, e in s] for s in wsel]
        wgeo = [ns["pm_weapon_geom"](wname, wb, wents[i], wslots)
                for i in range(B)]
        if not any(g[0] for g in wgeo):
            continue
        wzero = torch.zeros((wnv, 3), device=device, dtype=torch.float32)
        wposw = torch.stack([ns["pm_place"](wzero, wents[i], wslots,
                                            per_slot=wgeo[i][0])
                             for i in range(B)])
        wnrmw = torch.stack([ns["pm_rotate_dirs"](wzero, wents[i], wslots,
                                                  per_slot=wgeo[i][1])
                             for i in range(B)])
        wtanw = torch.stack([ns["pm_rotate_dirs"](wzero, wents[i], wslots,
                                                  per_slot=wgeo[i][2])
                             for i in range(B)])
        mesh = mesh_for(ctx, ("weapon", wname), lambda wb=wb, wname=wname: (
            wb["tri"], wb["uv"], wb["mat_of_tri"],
            [ns["pm_weapon_pages"](wname, mi)
             for mi in range(len(wb["materials"]))]))
        draws.append(("weapon", mesh, wslots, wposw, wnrmw, wtanw))
        wsels[wname] = wsel
    return draws, per_frame, ticks, sels, wsels



def _report(ns, draws, counts, per_frame, ticks, sels, wsels, B, b0, H, W,
            out):
    """75_playermodel.py:185-200, :275-291, :292-303, :311-320, :340-389."""
    frame_print, args = ns["frame_print"], ns["args"]
    ent_px = [{} for _ in range(B)]
    for (kind, mesh, nslots, *_r), cnt in zip(draws, counts):
        if kind == "team":
            sel = sels[mesh.key[1]]
            for i in range(B):
                for k, (j, _e) in enumerate(sel[i]):
                    ent_px[i][j] = int(cnt[i][k])
        else:
            wsel = wsels[mesh.key[1]]
            ns["PM_WEAPON_PX"][0] += int(cnt.sum())
            for i in range(B):
                for k, (j, _e) in enumerate(wsel[i]):
                    per_frame[i][j]["_weapon_px"] = int(cnt[i][k])
            if not ns["PM_WEAPON_NOTE"]:
                ns["PM_WEAPON_NOTE"].append(1)
                print(f"PLAYERMODEL WEAPON TIER: {mesh.key[1]!r} is attached "
                      f"RIGIDLY to the rig's posed `wpn` socket (vulkan "
                      f"backend).", flush=True)
    PEC, AD = ns["PM_EVENT_COUNT"], ns["ANIM_DRIVEN"]
    if PEC:
        AD["playermodel"] = ",".join(
            f"{k}:{v}" for k, v in sorted(PEC.items(), key=lambda kv: -kv[1]))
    if sum(int(c.sum()) for c in counts) == 0:
        for i in range(B):
            frame_print(f"PLAYERMODELS f{b0 + i:06d} tick {ticks[i]} ABSENT: "
                        f"{len(per_frame[i])} entities placed and NONE reached a "
                        f"pixel -- all outside the frustum or behind world "
                        f"geometry, which is a visibility result and not a "
                        f"missing asset", flush=True)
        return
    Ho, Wo = out.shape[1], out.shape[2]
    if (H, W) != (Ho, Wo):
        frame_print(
            f"PLAYERMODELS layer {W}x{H} -> frame {Wo}x{Ho}: raster at "
            f"FSR-internal res, layer upscaled BILINEAR to composite (scene "
            f"used FSR).", flush=True)
    PM_ANIM_MOVED, PM_CLIPS_NOTE = ns["PM_ANIM_MOVED"], ns["PM_CLIPS_NOTE"]
    for i in range(B):
        vis = sum(1 for v in ent_px[i].values() if v > 0)
        where = "; ".join(
            f"{e.get('team')}#{e.get('steamid')} "
            f"({e['x']:.1f},{e['y']:.1f},{e['z']:.1f}) yaw {e['yaw']:.1f} "
            f"agent={e.get('agent') or 'NONE'} drew={e.get('_bundle')}.pt "
            f"[{e.get('_bundle_how')}] "
            + (f"HV_BONES({len(e['_hv_bones'])}b) "
               if e.get("_hv_bones")
               else f"{e['_ev']}@{e['_t']:.2f}s "
               f"{os.path.basename(e['_clip']['clip'])} "
               if e.get("_ev") and e.get("_clip") else "pose BIND ")
            + f"{ent_px[i].get(j, 0)}px "
            + (f"wpn={e['_weapon']} {e.get('_weapon_px', 0)}px"
               if e.get("_weapon")
               else f"wpn=NONE ({e.get('_weapon_how', 'not resolved')})")
            for j, e in enumerate(per_frame[i]))
        _drv = sum(1 for e in per_frame[i] if e.get("_ev"))
        _pose = (f"pose DRIVEN for {_drv} of {len(per_frame[i])} "
                 f"({'/'.join(sorted({e['_ev'] for e in per_frame[i] if e.get('_ev')}))}) "
                 f"-- clip INFERRED from demo state columns, no pose read "
                 f"off the wire by this lane (whether one is present is "
                 f"contested, #102); max displacement vs bind "
                 f"{PM_ANIM_MOVED[0] * 1000:.0f} mm"
                 if _drv else
                 f"pose BIND for all {len(per_frame[i])} "
                 + ("(--pm-anim off: the CONTROL arm)"
                    if args.pm_anim == "off"
                    else f"({PM_CLIPS_NOTE[0] or 'no clip chosen'})"))
        frame_print(f"PLAYERMODELS f{b0 + i:06d} tick {ticks[i]} DREW {vis} of "
                    f"{len(per_frame[i])} entities, {_pose} :: {where}",
                    flush=True)
