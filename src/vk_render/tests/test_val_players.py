"""Playermodel pass (passes_players.py) against the torch AOV dumps.

Fixtures (ws-2): `~/tardigrade-render/aov/players5_<view>/chunk0000.npz`
(links to chunk0003 of the post-FIXES.md `inferno_p0_<view>_prodw5` dumps)
(frames 6-7 of the production window, with the `pm_*` capture sites of
AOVS.md "Playermodel pass") and the bundles in `content/pm_bundles/`.
Override with VKR_PM_AOV (directory holding players_<view>/) and
VKR_PM_BUNDLES. Skips when vkr, a Vulkan device or the dumps are absent.

Each kernel is checked in isolation on the torch inputs of that step
(clip, raster, resolve, shade, composite), then the whole GPU side is run
from the dumped skinned+placed vertices (posw/nrmw/tanw: the CPU side's
output) and compared with the torch frame at `pre_blur_u8`.

    PYTHONPATH=build/python:src/vk_render VKR_DEVICE=1 CUDA_VISIBLE_DEVICES=1 \
        python -m pytest -q -s src/vk_render/tests/test_val_players.py
    python src/vk_render/tests/test_val_players.py     # parity report only
"""
import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(_HERE))   # passes_players, parity (after build/python, so the built vkr wins)

DEVICE = int(os.environ.get("VKR_DEVICE", "0"))
AOV = os.path.expanduser(os.environ.get("VKR_PM_AOV", "~/tardigrade-render/aov"))
BUNDLES = os.path.expanduser(os.environ.get(
    "VKR_PM_BUNDLES", "~/tardigrade-render/content/pm_bundles"))
VIEWS = ("ego", "gow", "sm64", "ac")


# ------------------------------------------------------------- fixtures --
def _have_dump(v):
    return os.path.exists(os.path.join(AOV, f"players5_{v}", "chunk0000.npz"))


_CACHE = {}


def load_view(v):
    if v not in _CACHE:
        d = os.path.join(AOV, f"players5_{v}")
        z = np.load(os.path.join(d, "chunk0000.npz"))
        g = np.load(os.path.join(d, "globals.npz"))
        dz = {k: z[k] for k in z.files if k.startswith("pm_") or k in (
            "mvp", "eye", "pre_blur_u8", "post_encode_u8", "zfc")}
        gl = {k: g[k] for k in g.files if k in (
            "SUN_COLOR", "sun_dir", "SUN_AMBIENT", "args_json", "S")
            or k.startswith("GT_CSM")}
        _CACHE.clear()
        _CACHE[v] = (dz, gl)
    return _CACHE[v]


def teams_of(dz):
    """Team keys in torch draw order (sorted), with rasterised geometry.
    Weapon draws (`pm_rast_w_<name>`, present once weapons content exists)
    are test_val_weapons.py's; this file checks the character draws."""
    return sorted(k[len("pm_rast_"):] for k in dz
                  if k.startswith("pm_rast_") and not k.startswith("pm_rast_w_"))


_BUNDLE = {}


def bundle(team):
    if team not in _BUNDLE:
        import torch
        _BUNDLE[team] = torch.load(os.path.join(BUNDLES, f"{team}.pt"),
                                   map_location="cpu", weights_only=False)
    return _BUNDLE[team]


STATED = {"colour": [0.5, 0.5, 0.5], "mask": [0.5, 0.0, 0.0, 1.0],
          "normal": [0.501960813999176025390625] * 2 + [0.0, 1.0],
          "ao": [1.0, 1.0, 1.0, 1.0]}


def mesh(ctx, dz, team):
    """Mesh from the bundle (uv, mat_of_tri) + the pages torch sampled
    (dumped for every material that drew; others get the STATED page,
    which they never sample)."""
    import passes_players as pp
    b = bundle(team)
    nm = len(b["materials"])
    pages = []
    for mi in range(nm):
        pg = {}
        for s in pp.SLOTS:
            k = f"pm_page_{team}_{mi}_{s}"
            pg[s] = (dz[k] if k in dz else
                     np.broadcast_to(np.array(STATED[s], np.float32),
                                     (2, 2, len(STATED[s]))))
        pages.append(pg)
    pp._GPU.pop(("mesh", ("val", team)), None)
    return pp.mesh_for(ctx, ("val", team), lambda: (
        b["tri"].numpy(), b["uv"].numpy(), b["mat_of_tri"].numpy(), pages))


def sun_q(gl):
    a = json.loads(str(gl["args_json"]))
    return (gl["sun_dir"], gl["SUN_COLOR"], gl["SUN_AMBIENT"]), int(
        a.get("shader_quality", 1))


# --------------------------------------------------------------- metrics --
def player_metrics(ref, got, world):
    """Player-pixel parity of two uint8 frames over the same world frame."""
    ref, got, world = (np.asarray(a).astype(np.int16) for a in (ref, got, world))
    pr = (ref != world).any(-1)
    pg = (got != world).any(-1)
    union = pr | pg
    d = np.abs(ref - got)
    du = d[union]
    mse = float((du.astype(np.float64) ** 2).mean()) if du.size else 0.0
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    from parity import frame_gate
    gate = frame_gate(ref.astype(np.uint8), got.astype(np.uint8))
    return {
        "player_px_ref": int(pr.sum()), "player_px_vk": int(pg.sum()),
        "coverage_iou": float((pr & pg).sum() / max(union.sum(), 1)),
        "psnr_player": psnr,
        "frac_gt4_player": float((d.max(-1)[union] > 4).mean()) if union.any() else 0.0,
        "frac_gt4_frame": float((d.max(-1) > 4).mean()),
        "max_abs": int(d.max()), "exact_px": float((d.max(-1)[union] == 0).mean())
        if union.any() else 1.0, "gate": gate["pass"],
    }


# ------------------------------------------------------- GPU-side runs --
def run_e2e(ctx, v, capture=None):
    """Whole GPU side from the dumped posw/nrmw/tanw (CPU side's output)."""
    import passes_players as pp
    dz, gl = load_view(v)
    sun, q = sun_q(gl)
    draws = []
    for t in teams_of(dz):
        draws.append((mesh(ctx, dz, t), int(dz[f"pm_nslots_{t}"]),
                      dz[f"pm_posw_{t}"], dz[f"pm_nrmw_{t}"], dz[f"pm_tanw_{t}"]))
    B, H, W = dz["pm_world_zfc"].shape
    out, counts = pp.gpu_players(
        ctx, mvp=dz["mvp"], eye=dz["eye"], world=dz["pm_world_u8"],
        zfc=dz["pm_world_zfc"], draws=draws, H=H, W=W, sun=sun, quality=q,
        vol=dz.get("pm_vol"), vol_lo=dz.get("pm_vol_lo"),
        vol_inv=dz.get("pm_vol_inv"), capture=capture,
        csm=pp._csm_fn(gl, ctx))       # FIXES.md #6: the world's sun shadow
    return out.numpy(), counts


def shade_isolated(ctx, v, team):
    """vm_gt_shade.comp on torch's per-pixel inputs for one team."""
    import struct
    dz, gl = load_view(v)
    sun, q = sun_q(gl)
    m = mesh(ctx, dz, team)
    keep = dz[f"pm_keep_{team}"].astype(bool)
    mp = np.where(keep, dz[f"pm_matpix_{team}"], -1).astype(np.int32)
    N = mp.size
    bufs = [ctx.buffer(mp),
            ctx.buffer(np.ascontiguousarray(dz[f"pm_uvp_{team}"][..., :2])),
            ctx.buffer(dz[f"pm_nrmp_{team}"]), ctx.buffer(dz[f"pm_tanp_{team}"]),
            ctx.buffer(dz[f"pm_view_{team}"]), ctx.buffer(dz[f"pm_wposp_{team}"]),
            m.b_pages, m.b_ptab]
    vol = dz.get("pm_vol")
    import passes_players as pp
    bv, (vd, vh, vw) = pp.vol_buffer(ctx, vol)
    rgb = ctx.zeros(dz[f"pm_nrmp_{team}"].shape, "float32")
    a = ctx.zeros(mp.shape, "float32")
    lo = dz["pm_vol_lo"] if vol is not None else np.zeros(3, np.float32)
    vinv = float(dz["pm_vol_inv"]) if vol is not None else 0.0
    push = (struct.pack("<4f", *sun[0], 0) + struct.pack("<4f", *sun[1], 0)
            + struct.pack("<4f", *sun[2], 0) + struct.pack("<4f", *lo, vinv)
            + struct.pack("<IiIiiiI", N, q, int(vol is not None), vd, vh, vw, 1))
    # torch's own per-pixel sun attenuation (FIXES.md #6), isolated
    atten = ctx.buffer(np.ascontiguousarray(
        dz.get(f"pm_csm_{team}", np.ones(mp.shape, np.float32)), np.float32))
    ctx.kernel("vm_gt_shade")(groups=((N + 255) // 256,),
                              buffers=bufs + [bv, rgb, a, atten], push=push)
    return rgb.numpy(), keep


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
    if not _have_dump(v):
        pytest.skip(f"no dump {AOV}/players_{v}")
    if not os.path.isdir(BUNDLES):
        pytest.skip(f"no bundles at {BUNDLES}")


@pytest.mark.parametrize("v", VIEWS)
def test_clip_and_raster(ctx, v):
    _need(v)
    import struct
    dz, _ = load_view(v)
    for t in teams_of(dz):
        posw, clip_t = dz[f"pm_posw_{t}"], dz[f"pm_clip_{t}"]
        B, V, _ = posw.shape
        out = ctx.empty((B, V, 4), "float32")
        ctx.kernel("pm_clip")(groups=((B * V + 255) // 256,),
                              buffers=[ctx.buffer(posw), ctx.buffer(dz["mvp"]), out],
                              push=struct.pack("<II", V, B))
        c = out.numpy()
        live = np.abs(clip_t).max(-1) > 0
        rel = np.abs(c - clip_t).max() / max(np.abs(clip_t).max(), 1e-30)
        assert rel < 1e-6, (t, rel)
        H, W = dz["pm_world_zfc"].shape[1:]
        r_ref = dz[f"pm_rast_{t}"]
        r = ctx.rasterize(clip_t, dz[f"pm_tri_{t}"], H, W).numpy()
        cov_r, cov_g = r_ref[..., 3] > 0, r[..., 3] > 0
        both = cov_r & cov_g
        n_id = int((r_ref[..., 3][both] != r[..., 3][both]).sum())
        id_match = 1.0 - n_id / max(int(both.sum()), 1)
        cov_diff = int((cov_r != cov_g).sum())
        print(f"\n[{v}/{t}] clip rel {rel:.2e} live verts {live.mean():.3f}; raster "
              f"covered {int(cov_r.sum())} px, id match {id_match:.5f} ({n_id} px "
              f"differ), coverage diff {cov_diff} px")
        # BUILD.md: 99.95 % id parity on the world; tiny far-away meshes are
        # all sub-pixel slivers, so allow a few px absolute
        lim = max(8, 0.002 * cov_r.sum())
        assert n_id <= lim and cov_diff <= lim


@pytest.mark.parametrize("v", VIEWS)
def test_resolve_isolated(ctx, v):
    """pm_resolve.comp on torch's own rast + zin."""
    _need(v)
    import struct
    import passes_players as pp
    dz, _ = load_view(v)
    for t in teams_of(dz):
        if f"pm_keep_{t}" not in dz:
            continue        # torch skipped the team (nothing covered/kept)
        m = mesh(ctx, dz, t)
        rast = dz[f"pm_rast_{t}"]
        B, H, W, _ = rast.shape
        N = B * H * W
        ns = int(dz[f"pm_nslots_{t}"])
        V = ns * m.nv
        outs = {k: ctx.empty(s, d) for k, s, d in (
            ("zout", (B, H, W), "float32"), ("matpix", (B, H, W), "int32"),
            ("uvp", (B, H, W, 2), "float32"), ("wposp", (B, H, W, 3), "float32"),
            ("nrmp", (B, H, W, 3), "float32"), ("tanp", (B, H, W, 3), "float32"),
            ("view", (B, H, W, 3), "float32"))}
        cnt = ctx.zeros((B, ns), "uint32")
        ctx.kernel("pm_resolve")(
            groups=((N + 255) // 256,),
            buffers=[ctx.buffer(rast), ctx.buffer(dz[f"pm_posw_{t}"]),
                     ctx.buffer(dz[f"pm_nrmw_{t}"]), ctx.buffer(dz[f"pm_tanw_{t}"]),
                     m.b_uv, m.tri(ctx, ns), m.b_mot, ctx.buffer(dz["eye"]),
                     ctx.buffer(dz[f"pm_zin_{t}"]), outs["zout"], outs["matpix"],
                     outs["uvp"], outs["wposp"], outs["nrmp"], outs["tanp"],
                     outs["view"], cnt],
            push=struct.pack("<7I", N, H * W, V, m.nv, m.ntri1, ns, m.uvc))
        mp = outs["matpix"].numpy()
        keep_g, keep_r = mp >= 0, dz[f"pm_keep_{t}"].astype(bool)
        assert (keep_g == keep_r).all(), int((keep_g != keep_r).sum())
        assert (mp[keep_r] == dz[f"pm_matpix_{t}"][keep_r]).all()
        assert (cnt.numpy() == dz[f"pm_cnt_{t}"]).all()
        msg = []
        for k, ref in (("uvp", dz[f"pm_uvp_{t}"][..., :2]), ("wposp", dz[f"pm_wposp_{t}"]),
                       ("nrmp", dz[f"pm_nrmp_{t}"]), ("tanp", dz[f"pm_tanp_{t}"]),
                       ("view", dz[f"pm_view_{t}"])):
            d = np.abs(outs[k].numpy()[keep_r] - ref[keep_r])
            msg.append(f"{k} max {d.max():.2e} exact {float((d == 0).mean()):.4f}")
            assert d.max() < 1e-4, (k, d.max())
        print(f"\n[{v}/{t}] resolve: keep {int(keep_r.sum())} px identical; " + "; ".join(msg))


@pytest.mark.parametrize("v", VIEWS)
def test_shade_isolated(ctx, v):
    """vm_gt_shade.comp on torch's per-pixel inputs vs torch's acc_rgb."""
    _need(v)
    dz, _ = load_view(v)
    for t in teams_of(dz):
        if f"pm_keep_{t}" not in dz:
            continue
        rgb, keep = shade_isolated(ctx, v, t)
        ref = dz[f"pm_acc_rgb_{t}"]
        d = np.abs(rgb[keep] - ref[keep])
        rel = d / np.maximum(np.abs(ref[keep]), 1e-3)
        print(f"\n[{v}/{t}] vm_gt_shade: {int(keep.sum())} px, max |d| {d.max():.3e}, "
              f"p999 {np.quantile(d, 0.999):.3e}, max rel {rel.max():.3e}, exact "
              f"{float((d == 0).mean()):.4f}")
        assert d.max() < 1e-4


@pytest.mark.parametrize("v", VIEWS)
def test_composite_isolated(ctx, v):
    """pm_composite.comp on torch's acc layer: must be bit-exact."""
    _need(v)
    import struct
    dz, _ = load_view(v)
    world = dz["pm_world_u8"]
    B, Ho, Wo, _ = world.shape
    H, W = dz["pm_acc_a"].shape[1:]
    out = ctx.empty(world.shape, "uint8")
    ctx.kernel("pm_composite")(
        groups=((B * Ho * Wo + 255) // 256,),
        buffers=[ctx.buffer(world), ctx.buffer(dz["pm_acc_rgb"]),
                 ctx.buffer(dz["pm_acc_a"]), ctx.zeros((B,), "float32"), out],
        push=struct.pack("<8I2f", B, Ho, Wo, H, W, 1, 0, 0, 1.0, 1.0))
    got = out.numpy()
    nd = int((got != dz["pre_blur_u8"]).any(-1).sum())
    print(f"\n[{v}] composite: {nd} px differ from torch pre_blur_u8")
    assert nd == 0


@pytest.mark.parametrize("v", VIEWS)
def test_e2e_gpu_side(ctx, v):
    """posw/nrmw/tanw (CPU side, dumped) -> Vulkan GPU side -> frame."""
    _need(v)
    dz, _ = load_view(v)
    got, counts = run_e2e(ctx, v)
    ref = np.asarray(dz["pre_blur_u8"])
    # Weapon pixels are drawn over the hands in the reference; this test runs
    # the CHARACTER draws only (weapons are gated by test_val_weapons.py), so
    # those pixels are excluded here (raster rows are bottom-up: flip).
    wk = [k for k in dz if k.startswith("pm_keep_w_")]
    if wk:
        wm = np.any([np.asarray(dz[k]).astype(bool) for k in wk], axis=0)[:, ::-1]
        got = np.array(got, copy=True)
        got[wm] = ref[wm]
        print(f"\n[{v}] excluded {int(wm.sum())} weapon px")
    m = player_metrics(ref, got, dz["pm_world_u8"])
    print(f"\n[{v}] e2e: {m}")
    for t, c in zip(teams_of(dz), counts):
        if f"pm_cnt_{t}" in dz:
            ref = dz[f"pm_cnt_{t}"]
            print(f"   {t}: px per slot vk {c.tolist()} torch {ref.tolist()}")
    assert m["gate"] and m["coverage_iou"] > 0.998 and m["frac_gt4_player"] < 0.005


def test_gpu_timing(ctx):
    v = next((v for v in VIEWS if _have_dump(v)), None)
    if v is None:
        pytest.skip("no dump")
    run_e2e(ctx, v)          # warm (pipelines, mesh cache)
    ctx.timings(reset=True)
    run_e2e(ctx, v)
    t = ctx.timings(reset=True)
    B = load_view(v)[0]["pm_world_u8"].shape[0]
    tot = sum(sum(x) for x in t.values())
    print(f"\n[{v}] GPU ms per batch of {B}: "
          + ", ".join(f"{k} {sum(x):.3f}" for k, x in t.items())
          + f" -> {tot / B:.3f} ms/frame")


if __name__ == "__main__":
    import vkr as _v
    c = _v.Context(DEVICE)
    for v in VIEWS:
        if _have_dump(v):
            dz, _ = load_view(v)
            got, _ = run_e2e(c, v)
            print(v, player_metrics(dz["pre_blur_u8"], got, dz["pm_world_u8"]))
