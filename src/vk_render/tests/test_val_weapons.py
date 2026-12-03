"""Weapon draws of the playermodel pass (passes_players.py) against torch.

Fixtures (ws-2): the production dumps WITH weapons,
`~/tardigrade-render/aov/inferno_p0_<view>_prodw3/chunk*.npz` (8 frames per
view, 2 per chunk; REFERENCE_DUMPS.md), whose `pm_*_w_<weapon>` arrays are
the gated weapon capture sites in 75_playermodel.py (AOVS.md), and the weapon
bundles in `content/weapons/`. Override with VKR_PMW_AOV (directory holding
inferno_p0_<view>_prodw/) and VKR_PMW_WEAPONS. Skips when vkr, a Vulkan
device or the dumps are absent.

Like test_val_players.py, each step is checked in isolation on the torch
inputs of that step (clip, raster, resolve, shade), then the whole GPU side
(teams AND weapons, in torch's draw order) runs from the dumped
skinned+placed vertices and is compared with torch's `pre_blur_u8`, with the
statistics restricted to weapon pixels as well.

    PYTHONPATH=build/python VKR_DEVICE=1 CUDA_VISIBLE_DEVICES=1 \
        python -m pytest -q -s src/vk_render/tests/test_val_weapons.py
"""
import glob
import os
import struct
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(_HERE))   # after build/python: built vkr wins
sys.path.append(_HERE)

DEVICE = int(os.environ.get("VKR_DEVICE", "0"))
AOV = os.path.expanduser(os.environ.get("VKR_PMW_AOV", "~/tardigrade-render/aov"))
WEAPONS = os.path.expanduser(os.environ.get(
    "VKR_PMW_WEAPONS", "~/tardigrade-render/content/weapons"))
VIEWS = ("ego", "gow", "sm64", "ac")


def _dir(v):
    return os.path.join(AOV, f"inferno_p0_{v}_prodw3")


def _have(v):
    return bool(glob.glob(os.path.join(_dir(v), "chunk*.npz")))


def chunks(v):
    """[(chunk name, dict of pm_* / frame arrays)] with any weapon drawn."""
    out = []
    g = np.load(os.path.join(_dir(v), "globals.npz"))
    gl = {k: g[k] for k in g.files if k in (
        "SUN_COLOR", "sun_dir", "SUN_AMBIENT", "args_json", "S")
        or k.startswith("GT_CSM")}
    for c in sorted(glob.glob(os.path.join(_dir(v), "chunk*.npz"))):
        z = np.load(c, mmap_mode="r")
        if not any("_w_" in k for k in z.files):
            continue
        dz = {k: np.asarray(z[k]) for k in z.files if k.startswith("pm_") or k in (
            "mvp", "eye", "pre_blur_u8", "post_encode_u8")}
        out.append((os.path.basename(c), dz, gl))
    return out


def weapons_of(dz):
    """Weapon names in torch draw order (sorted), with rasterised geometry."""
    return sorted(k[len("pm_rast_w_"):] for k in dz if k.startswith("pm_rast_w_"))


_WB = {}


def wbundle(name):
    if name not in _WB:
        import torch
        _WB[name] = torch.load(os.path.join(WEAPONS, f"{name}.pt"),
                               map_location="cpu", weights_only=False)
    return _WB[name]


def wmesh(ctx, dz, name):
    """Mesh from the weapon bundle + the pages torch sampled (dumped for every
    material that drew; others get the STATED page, which they never sample)."""
    import passes_players as pp
    from test_val_players import STATED
    b = wbundle(name)
    pages = []
    for mi in range(len(b["materials"])):
        pg = {}
        for s in pp.SLOTS:
            k = f"pm_page_w_{name}_{mi}_{s}"
            pg[s] = (dz[k] if k in dz else
                     np.broadcast_to(np.array(STATED[s], np.float32),
                                     (2, 2, len(STATED[s]))))
        pages.append(pg)
    pp._GPU.pop(("mesh", ("valw", name)), None)
    return pp.mesh_for(ctx, ("valw", name), lambda: (
        b["tri"].numpy(), b["uv"].numpy(), b["mat_of_tri"].numpy(), pages))


def team_mesh(ctx, dz, team):
    """Team mesh exactly as test_val_players builds it, from this dump."""
    import passes_players as pp
    from test_val_players import STATED, bundle
    b = bundle(team)
    pages = []
    for mi in range(len(b["materials"])):
        pg = {}
        for s in pp.SLOTS:
            k = f"pm_page_{team}_{mi}_{s}"
            pg[s] = (dz[k] if k in dz else
                     np.broadcast_to(np.array(STATED[s], np.float32),
                                     (2, 2, len(STATED[s]))))
        pages.append(pg)
    pp._GPU.pop(("mesh", ("valt", team)), None)
    return pp.mesh_for(ctx, ("valt", team), lambda: (
        b["tri"].numpy(), b["uv"].numpy(), b["mat_of_tri"].numpy(), pages))


def run_e2e(ctx, dz, gl):
    """Whole GPU side, teams then weapons (torch order), from dumped vertices.
    Returns (frame, frame with the weapon draws removed, counts)."""
    import passes_players as pp
    from test_val_players import sun_q
    sun, q = sun_q(gl)
    teams = sorted(k[len("pm_rast_"):] for k in dz
                   if k.startswith("pm_rast_") and "_w_" not in k)
    tdraws = [(team_mesh(ctx, dz, t), int(dz[f"pm_nslots_{t}"]),
               dz[f"pm_posw_{t}"], dz[f"pm_nrmw_{t}"], dz[f"pm_tanw_{t}"])
              for t in teams]
    wdraws = [(wmesh(ctx, dz, w), int(dz[f"pm_nslots_w_{w}"]),
               dz[f"pm_posw_w_{w}"], dz[f"pm_nrmw_w_{w}"], dz[f"pm_tanw_w_{w}"])
              for w in weapons_of(dz)]
    B, H, W = dz["pm_world_zfc"].shape
    kw = dict(mvp=dz["mvp"], eye=dz["eye"], world=dz["pm_world_u8"],
              zfc=dz["pm_world_zfc"], H=H, W=W, sun=sun, quality=q,
              vol=dz.get("pm_vol"), vol_lo=dz.get("pm_vol_lo"),
              vol_inv=dz.get("pm_vol_inv"),
              csm=pp._csm_fn(gl, ctx))     # FIXES.md #6: the world's sun shadow
    out, counts = pp.gpu_players(ctx, draws=tdraws + wdraws, **kw)
    out_nw, _ = pp.gpu_players(ctx, draws=tdraws, **kw)
    return out.numpy(), out_nw.numpy(), counts[len(tdraws):]


# --------------------------------------------------------------- tests --
vkr = pytest.importorskip("vkr") if __name__ != "__main__" else None


@pytest.fixture(scope="module")
def ctx():
    import vkr as _v
    try:
        c = _v.Context(DEVICE)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no Vulkan device: {e}")
    return c


def _need(v):
    if not _have(v):
        pytest.skip(f"no dump {_dir(v)}")
    if not os.path.isdir(WEAPONS):
        pytest.skip(f"no weapon bundles at {WEAPONS}")


@pytest.mark.parametrize("v", VIEWS)
def test_weapon_clip_raster(ctx, v):
    _need(v)
    for cn, dz, _gl in chunks(v):
        H, W = dz["pm_world_zfc"].shape[1:]
        for w in weapons_of(dz):
            posw, clip_t = dz[f"pm_posw_w_{w}"], dz[f"pm_clip_w_{w}"]
            B, V, _ = posw.shape
            out = ctx.empty((B, V, 4), "float32")
            ctx.kernel("pm_clip")(groups=((B * V + 255) // 256,),
                                  buffers=[ctx.buffer(posw), ctx.buffer(dz["mvp"]), out],
                                  push=struct.pack("<II", V, B))
            clip_bits = np.array_equal(out.numpy().view(np.uint32),
                                       clip_t.view(np.uint32))
            r_ref = dz[f"pm_rast_w_{w}"]
            r = ctx.rasterize(clip_t, dz[f"pm_tri_w_{w}"], H, W).numpy()
            cov_r, cov_g = r_ref[..., 3] > 0, r[..., 3] > 0
            both = cov_r & cov_g
            n_id = int((r_ref[..., 3][both] != r[..., 3][both]).sum())
            cov_diff = int((cov_r != cov_g).sum())
            same = both & (r_ref[..., 3] == r[..., 3])
            duv = float(np.abs(r[..., :2][same] - r_ref[..., :2][same]).max()) \
                if same.any() else 0.0
            print(f"\n[{v}/{cn}/{w}] clip bit-exact {clip_bits}; raster covered "
                  f"{int(cov_r.sum())} px, {n_id} px id differ, coverage diff "
                  f"{cov_diff} px, max|duv| (same id) {duv:.2e}")
            assert clip_bits
            # vkr raster is cudaraster-exact (da076aa): ids must match.
            lim = 0
            assert n_id <= lim and cov_diff <= lim and duv == 0.0


@pytest.mark.parametrize("v", VIEWS)
def test_weapon_resolve_isolated(ctx, v):
    """pm_resolve.comp on torch's own weapon rast + zin (zbuf after teams)."""
    _need(v)
    for cn, dz, _gl in chunks(v):
        for w in weapons_of(dz):
            if f"pm_keep_w_{w}" not in dz:
                continue        # torch: nothing covered / kept
            m = wmesh(ctx, dz, w)
            rast = dz[f"pm_rast_w_{w}"]
            B, H, W, _ = rast.shape
            N = B * H * W
            ns = int(dz[f"pm_nslots_w_{w}"])
            V = ns * m.nv
            outs = {k: ctx.empty(s, d) for k, s, d in (
                ("zout", (B, H, W), "float32"), ("matpix", (B, H, W), "int32"),
                ("uvp", (B, H, W, 2), "float32"), ("wposp", (B, H, W, 3), "float32"),
                ("nrmp", (B, H, W, 3), "float32"), ("tanp", (B, H, W, 3), "float32"),
                ("view", (B, H, W, 3), "float32"))}
            cnt = ctx.zeros((B, ns), "uint32")
            ctx.kernel("pm_resolve")(
                groups=((N + 255) // 256,),
                buffers=[ctx.buffer(rast), ctx.buffer(dz[f"pm_posw_w_{w}"]),
                         ctx.buffer(dz[f"pm_nrmw_w_{w}"]),
                         ctx.buffer(dz[f"pm_tanw_w_{w}"]),
                         m.b_uv, m.tri(ctx, ns), m.b_mot, ctx.buffer(dz["eye"]),
                         ctx.buffer(dz[f"pm_zin_w_{w}"]), outs["zout"],
                         outs["matpix"], outs["uvp"], outs["wposp"], outs["nrmp"],
                         outs["tanp"], outs["view"], cnt],
                push=struct.pack("<7I", N, H * W, V, m.nv, m.ntri1, ns, m.uvc))
            mp = outs["matpix"].numpy()
            keep_g, keep_r = mp >= 0, dz[f"pm_keep_w_{w}"].astype(bool)
            nk = int((keep_g != keep_r).sum())
            assert nk == 0, (w, nk)
            assert (mp[keep_r] == dz[f"pm_matpix_w_{w}"][keep_r]).all()
            msg = []
            for k, ref in (("uvp", dz[f"pm_uvp_w_{w}"][..., :2]),
                           ("wposp", dz[f"pm_wposp_w_{w}"]),
                           ("nrmp", dz[f"pm_nrmp_w_{w}"]),
                           ("tanp", dz[f"pm_tanp_w_{w}"]),
                           ("view", dz[f"pm_view_w_{w}"])):
                d = np.abs(outs[k].numpy()[keep_r] - ref[keep_r])
                msg.append(f"{k} max {d.max():.2e} exact {float((d == 0).mean()):.4f}")
                assert d.max() < 1e-4, (w, k, d.max())
            print(f"\n[{v}/{cn}/{w}] resolve: keep {int(keep_r.sum())} px identical; "
                  + "; ".join(msg))


@pytest.mark.parametrize("v", VIEWS)
def test_weapon_shade_isolated(ctx, v):
    """vm_gt_shade.comp on torch's weapon per-pixel inputs vs torch acc_rgb."""
    _need(v)
    import passes_players as pp
    from test_val_players import sun_q
    for cn, dz, gl in chunks(v):
        sun, q = sun_q(gl)
        for w in weapons_of(dz):
            if f"pm_keep_w_{w}" not in dz:
                continue
            m = wmesh(ctx, dz, w)
            keep = dz[f"pm_keep_w_{w}"].astype(bool)
            mp = np.where(keep, dz[f"pm_matpix_w_{w}"], -1).astype(np.int32)
            N = mp.size
            bufs = [ctx.buffer(mp),
                    ctx.buffer(np.ascontiguousarray(dz[f"pm_uvp_w_{w}"][..., :2])),
                    ctx.buffer(dz[f"pm_nrmp_w_{w}"]), ctx.buffer(dz[f"pm_tanp_w_{w}"]),
                    ctx.buffer(dz[f"pm_view_w_{w}"]), ctx.buffer(dz[f"pm_wposp_w_{w}"]),
                    m.b_pages, m.b_ptab]
            vol = dz.get("pm_vol")
            bv, (vd, vh, vw) = pp.vol_buffer(ctx, vol)
            rgb = ctx.zeros(dz[f"pm_nrmp_w_{w}"].shape, "float32")
            a = ctx.zeros(mp.shape, "float32")
            lo = dz["pm_vol_lo"] if vol is not None else np.zeros(3, np.float32)
            vinv = float(dz["pm_vol_inv"]) if vol is not None else 0.0
            push = (struct.pack("<4f", *sun[0], 0) + struct.pack("<4f", *sun[1], 0)
                    + struct.pack("<4f", *sun[2], 0) + struct.pack("<4f", *lo, vinv)
                    + struct.pack("<IiIiiiI", N, q, int(vol is not None), vd, vh, vw, 1))
            atten = ctx.buffer(np.ascontiguousarray(
                dz.get(f"pm_csm_w_{w}", np.ones(mp.shape, np.float32)), np.float32))
            ctx.kernel("vm_gt_shade")(groups=((N + 255) // 256,),
                                      buffers=bufs + [bv, rgb, a, atten], push=push)
            got, ref = rgb.numpy()[keep], dz[f"pm_acc_rgb_w_{w}"][keep]
            ga, ra = a.numpy()[keep], dz[f"pm_acc_a_w_{w}"][keep]
            d = np.abs(got - ref)
            print(f"\n[{v}/{cn}/{w}] vm_gt_shade: {int(keep.sum())} px, max |d| "
                  f"{d.max():.3e}, exact {float((d == 0).mean()):.4f}; alpha max "
                  f"|d| {np.abs(ga - ra).max():.3e}")
            assert d.max() < 1e-4 and np.abs(ga - ra).max() < 1e-6


@pytest.mark.parametrize("v", VIEWS)
def test_weapon_e2e_gpu_side(ctx, v):
    """Dumped team+weapon vertices -> Vulkan GPU side -> frame vs torch."""
    _need(v)
    from test_val_players import player_metrics
    tot = {"wpx": 0, "exact": 0, "gt4": 0}
    for cn, dz, gl in chunks(v):
        got, got_nw, wcounts = run_e2e(ctx, dz, gl)
        ref = dz["pre_blur_u8"]
        m = player_metrics(ref, got, dz["pm_world_u8"])
        wm = (got != got_nw).any(-1)
        d = np.abs(ref.astype(np.int16) - got.astype(np.int16)).max(-1)
        n = int(wm.sum())
        tot["wpx"] += n
        tot["exact"] += int((d[wm] == 0).sum())
        tot["gt4"] += int((d[wm] > 4).sum())
        print(f"\n[{v}/{cn}] e2e: gate {m['gate']} psnr_player "
              f"{m['psnr_player']:.1f} iou {m['coverage_iou']:.6f}; weapon px {n}, "
              f"exact {float((d[wm] == 0).mean()) if n else 1.0:.5f}, >4/255 "
              f"{int((d[wm] > 4).sum())}, max|d| {int(d[wm].max()) if n else 0}; "
              f"weapon px per slot {[c.tolist() for c in wcounts]}")
        assert m["gate"] and m["coverage_iou"] > 0.998
        assert n == 0 or int(d[wm].max()) <= 1     # <= 1 code on weapons
    if tot["wpx"]:
        print(f"[{v}] weapon px total {tot['wpx']}, exact "
              f"{tot['exact'] / tot['wpx']:.5f}, >4/255 {tot['gt4']}")
        assert tot["gt4"] == 0
