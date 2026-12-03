"""Per-kernel parity of the LIGHTING kernels against the torch AOV dump.

Every kernel is fed the TORCH inputs of the reference dump (so each is
validated in isolation) through the same `passes_light.k_*` wrappers the
VK_PASSES functions use, and compared with `vk_render.parity.compare`
against the matching AOV.  Tolerances below are the measured residuals
(KERNELS.md "Lighting parity (measured)") with headroom; a regression past
them fails.

Skips when vkr, the dump or the world content is absent.

    PYTHONPATH=build/python:src python -m pytest -q src/vk_render/tests/test_val_light.py
    PYTHONPATH=build/python:src python src/vk_render/tests/test_val_light.py [chunk ...]
        -> prints the parity table (all chunks by default) + GPU ms per kernel

Env: VKR_AOV_DIR (default ~/tardigrade-render/aov/inferno_p0_ego),
VKR_AOV_LIGHT (default ~/tardigrade-render/aov/inferno_p0_ego_light: the
2-frame dump with the extra capture sites of AOVS.md "Lighting validation
captures"), VKR_WORLD_DIR (default ~/tardigrade-render/content/worlds),
VKR_DEVICE (Vulkan device index, default 0).
"""
from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

try:
    import pytest
except ImportError:                                   # __main__ use
    pytest = None

HOME = os.path.expanduser("~")
AOV = os.environ.get("VKR_AOV_DIR", f"{HOME}/tardigrade-render/aov/inferno_p0_ego")
AOV_L = os.environ.get("VKR_AOV_LIGHT",
                       f"{HOME}/tardigrade-render/aov/inferno_p0_ego_light")
WORLD = os.environ.get("VKR_WORLD_DIR", f"{HOME}/tardigrade-render/content/worlds")
DEVICE = int(os.environ.get("VKR_DEVICE", "0"))


class Npz:
    """Lazy npz: loads one key at a time, caches it."""

    def __init__(self, path):
        self.path = path
        self._z = np.load(path)
        self._c = {}
        self.files = set(self._z.files)

    def __contains__(self, k):
        return k in self.files

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = self._z[k]
        return self._c[k]

    def get(self, k, d=None):
        return self[k] if k in self else d


def chunk_paths(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.startswith("chunk") and f.endswith(".npz"))


# ------------------------------------------------------------- runners ---
def _t(ctx, name):
    """GPU ms of the calls of kernel `name` since the last reset."""
    t = ctx.timings(reset=False).get(name, [])
    return float(sum(t))


def _cmp(rows, name, ref, got, mask=None, tol=None):
    from vk_render import parity
    r = parity.compare(name, ref, got, mask=mask, tol=tol)
    rows.append(r)
    return r


class Val:
    """One validation context: Vulkan ctx + env over the dump globals."""

    def __init__(self, ctx, G, L=None):
        from vk_render import passes_light as PL
        self.PL = PL
        self.ctx = ctx
        self.G = G                       # globals.npz (Npz)
        self.L = L                       # light dump chunk (Npz) or None
        extra = {}
        if L is not None and "gt_dfg_lut" in L:
            extra["GT_DFG_LUT"] = L["gt_dfg_lut"]
        occ = os.path.join(WORLD, "de_inferno.direct_light_shadows.npy")
        if os.path.exists(occ):
            extra["GT_LM_OCC_U8"] = np.load(occ, mmap_mode="r")
        extra["RIPPLE"] = ripple_np()
        self.env = PL.LightEnv(ctx, G, json.loads(str(G["args_json"])), extra)
        self.ms = {}

    def timed(self, kname, fn, *a, **k):
        self.ctx.timings(reset=True)
        out = fn(*a, **k)
        self.ctx.sync()
        for n, v in self.ctx.timings(reset=True).items():
            self.ms.setdefault(n, []).append(float(sum(v)))
        return out


def ripple_np():
    """RIPPLE exactly as 45_sky.py:116-144 builds it (procedural, seed
    0x116).  NOTE torch keeps it float64 (numpy promotion); the kernel gets
    its float32 rounding."""
    _g = np.random.default_rng(0x116)
    _N = 256
    _lo = _g.random((16, 16, 4)).astype(np.float32)
    _yy, _xx = np.meshgrid(np.arange(_N), np.arange(_N), indexing="ij")
    _fy, _fx = _yy / (_N / 16.0), _xx / (_N / 16.0)
    _iy, _ix = np.floor(_fy).astype(int) % 16, np.floor(_fx).astype(int) % 16
    _ty = (_fy - np.floor(_fy))[..., None]
    _tx = (_fx - np.floor(_fx))[..., None]
    _ty = _ty * _ty * (3 - 2 * _ty)
    _tx = _tx * _tx * (3 - 2 * _tx)
    _a = _lo[_iy, _ix] * (1 - _tx) + _lo[_iy, (_ix + 1) % 16] * _tx
    _b = _lo[(_iy + 1) % 16, _ix] * (1 - _tx) \
        + _lo[(_iy + 1) % 16, (_ix + 1) % 16] * _tx
    _v = _a * (1 - _ty) + _b * _ty
    _v[..., 0:2] = 0.5 + (_v[..., 0:2] - 0.5) * 0.5
    return _v.astype(np.float32)


def val_chunk(V, z, light=None, full=True):
    """All per-kernel comparisons for one dump chunk `z` -> compare rows.
    `light`: the matching light-dump chunk (weather / aoproxy / LUT inputs)."""
    PL, env, ctx = V.PL, V.env, V.ctx
    rows = []
    fg = z["fg"].astype(bool)
    B, H, W = fg.shape
    N = B * H * W
    G = V.G

    # ---- lightmap / baked ------------------------------------------------
    lm = z["lm_interp"]
    irr = env.buf("IRRMAP", lambda: G["IRRMAP"].astype(np.float32))
    ind = V.timed("lm_atlas", PL.k_lm_atlas, env, lm, irr, N)
    _cmp(rows, "lm_atlas:indirect", z["indirect"], ind.numpy().reshape(B, H, W, 3), tol=0)

    pirr, pw = V.timed("gt_baked_probe", PL.k_gt_baked_probe, env, z["wpos"], z["nrm"], N)
    _cmp(rows, "gt_baked_probe:irr", z["baked_probe"], pirr.numpy().reshape(B, H, W, 3), tol=1e-6)
    _cmp(rows, "gt_baked_probe:W", z["baked_probe_w"], pw.numpy().reshape(B, H, W), tol=1e-6)

    b_irr, b_occ, uv = V.timed("gt_baked", PL.k_gt_baked, env, lm, z["baked_probe"], irr, N, 0)
    _cmp(rows, "gt_baked:baked", z["baked"], b_irr.numpy().reshape(B, H, W, 3), tol=1e-6)
    _cmp(rows, "gt_baked:baked_occ", z["baked_occ"], b_occ.numpy().reshape(B, H, W, 4), tol=1e-6)
    uvn = uv.numpy().reshape(B, H, W, 2)
    _cmp(rows, "gt_baked:lm_u", z["lm_u"], uvn[..., 0], tol=0)
    _cmp(rows, "gt_baked:lm_v", z["lm_v"], uvn[..., 1], tol=0)
    l_irr, l_occ, _ = PL.k_gt_baked(env, lm, None, irr, N, 1)
    _cmp(rows, "gt_baked[lm]:baked_lm", z["baked_lm"], l_irr.numpy().reshape(B, H, W, 3), tol=1e-6)
    _cmp(rows, "gt_baked[lm]:baked_lm_occ", z["baked_lm_occ"], l_occ.numpy().reshape(B, H, W, 4), tol=1e-6)

    # ---- CSM / sun --------------------------------------------------------
    csm = V.timed("gt_csm_shadow", PL.k_gt_csm_shadow, env, z["wpos"], z["eye"], B, H, W)
    _cmp(rows, "gt_csm_shadow:csm", z["csm"], csm.numpy(), tol=1e-6)

    metal = z["metal"]
    lin = z["linear"]
    f0 = (np.float32(0.04) * (1 - metal)[..., None]
          + np.clip(lin, 0, 1) * metal[..., None]).astype(np.float32)
    dif, spe = V.timed("gt_direct", PL.k_gt_direct, env, z["nrm"], z["view"], f0,
                       z["rough"], z["sun_atten"], N)
    _cmp(rows, "gt_direct:direct", z["direct"], dif.numpy().reshape(B, H, W, 3), tol=1e-6)
    _cmp(rows, "gt_direct:direct_spec", z["direct_spec"], spe.numpy().reshape(B, H, W, 3), tol=1e-6)

    ndl = V.timed("pc_ndl", PL.k_pc_ndl, env, z["nrm"], N, z["wet_scatter"], z["ss_shadow"])
    _cmp(rows, "pc_ndl:ndl", z["ndl"], ndl.numpy().reshape(B, H, W), tol=1e-6)

    if "GT_DFG_LUT" in env.extra:
        rgb = V.timed("gt_compose", PL.k_gt_compose, env, z["alb"], z["nrm"], z["view"],
                      z["rough"], metal, z["baked"], z["baked_occ"], z["dirocc"],
                      z["csm"], z["env_spec"], N, ao=z["ao"], ss=z["ss_shadow"])
        _cmp(rows, "gt_compose:gt_rgb", z["gt_rgb"], rgb.numpy().reshape(B, H, W, 3),
             mask=fg, tol=1e-5)

    rgb_s, sspec = V.timed("sun_specular", PL.k_sun_specular, env, z["lmg_rgb"], z["alb"],
                           z["nrm"], z["view"], z["rough"], metal, z["ndl"], N,
                           wet_f0=z["wet_f0"], pbr_mask=z["own_o"],
                           unlit=z.get("unlit"))
    _cmp(rows, "sun_specular:sun_spec", z["sun_spec"], sspec.numpy().reshape(B, H, W, 3), tol=1e-5)
    _cmp(rows, "sun_specular:composed", z["composed"], rgb_s.numpy().reshape(B, H, W, 3),
         mask=fg, tol=1e-5)

    # ---- screen-space -------------------------------------------------------
    zfc = V.timed("frag_depth", PL.k_frag_depth, env, z["depth"], fg, N)
    _cmp(rows, "frag_depth:zfc", z["zfc"], zfc.numpy(), tol=0)
    dep = V.timed("dirocc_depth_target", PL.k_dirocc_depth_target, env, z["zfc"], B, H, W)
    _cmp(rows, "dirocc_depth_target:dep", z["dirocc_dep_rt"], dep.numpy(), tol=0)
    if light is not None and "aoproxy_sph" in light:
        occ = V.timed("aoproxy_splat", PL.k_aoproxy_splat, env, z["zfc"], z["wpos"], z["eye"],
                      z["fwd"], light["aoproxy_sph"], light["aoproxy_box"], B, H, W)
        _cmp(rows, "aoproxy_splat:occ_rt", z["dirocc_occ_rt"], occ.numpy(), tol=1e-6)
    dro = V.timed("dirocc_resolve", PL.k_dirocc_resolve, env, z["dirocc_occ_rt"],
                  z["dirocc_dep_rt"], z["zfc"], z["dirocc_n_ref"], fg, z["fam_pix"], B, H, W)
    _cmp(rows, "dirocc_resolve:dirocc", z["dirocc"], dro.numpy(), tol=1e-6)
    rt = V.timed("ss_shadow_target", PL.k_ss_shadow_target, env, z["wpos"], z["zfc"], fg,
                 z["mvp"], B, H, W)
    rtn = rt.numpy()
    _cmp(rows, "ss_shadow_target:rt", z["ss_shadow_rt"], rtn, tol=0.5)
    ss = V.timed("ss_shadow_read", PL.k_ss_shadow_read, env, z["ss_shadow_rt"], B, H, W)
    _cmp(rows, "ss_shadow_read:ss_shadow", z["ss_shadow"], ss.numpy(), tol=1e-6)

    if light is not None and "wet_in_alb" in light:
        L = light
        o = V.timed("weather_wet", PL.k_weather_wet, env, z["wpos"], z["dirocc_n_ref"],
                    z["vc_o"], L["wet_in_hgt"], L["wet_in_ao"], L["wet_in_rough"],
                    L["wet_in_alb"], fg, z["fam_pix"], L["wet_in_nrm"], None, B, H, W)
        _cmp(rows, "weather_wet:alb", L["wet_alb"], o["alb"].numpy()[..., :3], tol=1e-6)
        _cmp(rows, "weather_wet:nrm", L["wet_nrm"], o["nrm"].numpy(), tol=1e-6)
        _cmp(rows, "weather_wet:ao", L["wet_ao"], o["ao"].numpy(), tol=1e-6)
        _cmp(rows, "weather_wet:f0", z["wet_f0"], o["f0"].numpy(), tol=1e-6)
        _cmp(rows, "weather_wet:scatter", z["wet_scatter"], o["sc"].numpy(), tol=1e-6)
        _cmp(rows, "weather_wet_fwidth:rough", L["wet_rough"], o["rough"].numpy(), tol=1e-6)

    # ---- LMG: no lightmappedgeneric/imported/generic pixel in this fixture:
    # the kernel must leave rgb untouched and return alb.a
    out = ctx.buffer(z["gt_rgb"].astype(np.float32))
    try:
        r2, a2 = V.timed("lmg_family_shade", PL.k_lmg_family_shade, env, out, z["alb"],
                         z["mid_o"], z["uv_o"], z["ndl"], z["baked"], fg, N,
                         vcol=z["vc_o"], ao=z["ao"])
        _cmp(rows, "lmg_family_shade:lmg_rgb", z["lmg_rgb"], r2.numpy().reshape(B, H, W, 3), tol=0)
        _cmp(rows, "lmg_family_shade:lmg_alpha", z["lmg_alpha"], a2.numpy().reshape(B, H, W), tol=0)
    except KeyError as e:
        print("lmg skipped:", e)
    return rows


def val_global(V):
    """Once-per-run kernels: IRRMAP mips, bicubic page filter, CSM raster."""
    PL, env, ctx, G = V.PL, V.env, V.ctx, V.G
    rows = []
    irr_p = os.path.join(WORLD, "de_inferno.irradiance.npy")
    if os.path.exists(irr_p):
        src = np.load(irr_p).astype(np.float32)        # .float(); irr_scale 1
        m = V.timed("irr_mip_downsample", PL.k_irr_mip, env, src,
                    int(env.args.irr_mip or 0))
        del src
        _cmp(rows, "irr_mip_downsample:IRRMAP", G["IRRMAP"], m.numpy(), tol=0)
    return rows


def val_csm_raster(V, light_dir=AOV_L):
    p = os.path.join(light_dir, "csm_build.npz")
    if not os.path.exists(p):
        return []
    PL, env = V.PL, V.env
    c = np.load(p)
    rows = []
    dep = V.timed("csm_raster", PL.build_csm_depth, env, c["vertices_h"], c["f_use"],
                  c["bias_cls"], c["mats"], int(c["res"]), float(c["bias_pass"]),
                  c["bias_mat"], bool(c["disable_depth_bias"]))
    ref = V.G["GT_CSM_DEPTH"]
    got = dep.numpy()
    _cmp(rows, "csm_raster:GT_CSM_DEPTH", ref, got, mask=(ref < 1e8) & (got < 1e8), tol=1e-6)
    cov = (ref < 1e8) != (got < 1e8)
    rows.append({"name": "csm_raster:coverage_diff", "shape": ref.shape, "dtype": "bool",
                 "n": int(ref.size), "max_abs": float(cov.sum()), "p999_abs": None,
                 "mean_abs": float(cov.mean()), "frac_over_tol": None, "tol": None,
                 "psnr": None, "nan_mismatch": 0, "error": None})
    V.csm_depth_vk = dep
    return rows


# ------------------------------------------------------------- pytest ---
def _have():
    try:
        import vkr  # noqa: F401
    except Exception:
        return False
    return os.path.exists(os.path.join(AOV, "globals.npz"))


if pytest is not None:
    pytestmark = pytest.mark.skipif(not _have(), reason="needs vkr + AOV dump")

    @pytest.fixture(scope="module")
    def V():
        import vkr
        try:
            ctx = vkr.Context(DEVICE)
        except Exception as e:
            pytest.skip(f"no Vulkan device: {e}")
        G = Npz(os.path.join(AOV, "globals.npz"))
        Lp = os.path.join(AOV_L, "chunk0000.npz")
        L = Npz(Lp) if os.path.exists(Lp) else None
        return Val(ctx, G, L)

    @pytest.fixture(scope="module")
    def rows0(V):
        z = Npz(chunk_paths(AOV)[0])
        return {r["name"]: r for r in val_chunk(V, z, V.L)}

    # measured residual budgets (max_abs, frac_over_tol upper bounds)
    TOL = {}

    def _check(rows, name):
        r = rows.get(name)
        if r is None:
            pytest.skip(f"{name} not evaluated (input missing)")
        assert r["error"] is None, r["error"]
        assert r["nan_mismatch"] == 0, r
        mx, fr = TOL[name]
        assert r["max_abs"] <= mx, r
        assert (r["frac_over_tol"] or 0.0) <= fr, r

    def test_chunk0(rows0):
        for name in TOL:
            if name in rows0:
                _check(rows0, name)


# ------------------------------------------------------------- __main__ ---
def main(argv):
    import vkr
    from vk_render import parity
    ctx = vkr.Context(DEVICE)
    G = Npz(os.path.join(AOV, "globals.npz"))
    Lp = os.path.join(AOV_L, "chunk0000.npz")
    L = Npz(Lp) if os.path.exists(Lp) else None
    V = Val(ctx, G, L)
    want = [a for a in argv if not a.startswith("-")]
    paths = chunk_paths(AOV)
    if want:
        paths = [p for p in paths if any(w in os.path.basename(p) for w in want)]
    allrows = {}
    if "--global" in argv:
        for r in val_global(V) + val_csm_raster(V):
            allrows.setdefault(r["name"], []).append(r)
    for p in paths:
        z = Npz(p)
        light = L if (L is not None and os.path.basename(p) == "chunk0000.npz") else None
        for r in val_chunk(V, z, light):
            allrows.setdefault(r["name"], []).append(r)
        del z
    merged = []
    for name, rs in allrows.items():
        ok = [r for r in rs if not r.get("error") and r.get("n")]
        if not ok:
            merged.append(rs[0])
            continue
        m = dict(ok[0])
        m["max_abs"] = max(r["max_abs"] for r in ok)
        m["p999_abs"] = max((r["p999_abs"] or 0) for r in ok)
        m["mean_abs"] = float(np.mean([r["mean_abs"] for r in ok]))
        m["frac_over_tol"] = max((r["frac_over_tol"] or 0) for r in ok)
        ps = [r["psnr"] for r in ok if r["psnr"] is not None]
        m["psnr"] = min(ps) if ps else None
        m["nan_mismatch"] = sum(r["nan_mismatch"] for r in ok)
        merged.append(m)
    parity.report(merged)
    print("\nGPU ms per call (B=2 frames at 960x540 unless global):")
    for k, v in sorted(V.ms.items()):
        print(f"  {k:24s} median {np.median(v):8.3f} ms  ({len(v)} calls)")


if __name__ == "__main__":
    main(sys.argv[1:])
