"""Per-kernel parity of the SURFACE / FAMILY kernels against torch AOV dumps.

Each kernel gets the TORCH inputs of its step (capture sites of AOVS.md
"Surface / family validation captures") through the `passes_surf.k_*`
wrappers the VK passes use, and is compared with `parity.compare` against
the torch output of that step.  Tolerances are the measured residuals
(KERNELS.md "Surface / family parity (measured)") with headroom.

Dumps (ws-2, written by tests/data/surfdump.sh):
  ~/tardigrade-render/aov/surf_ego/  production ego window, 2 frames
                                     (effects, csgo_simple, s3lp)
  ~/tardigrade-render/aov/surf_fam/  tests/data/surf_fam.camera.json,
                                     4 frames (water, vertexlit, black_unlit,
                                     lightmappedgeneric + simple)
Skips when vkr, a Vulkan device or the dumps are absent.

    PYTHONPATH=build/python:src/vk_render VKR_DEVICE=1 CUDA_VISIBLE_DEVICES=1 \
        python -m pytest -q -s src/vk_render/tests/test_val_surf.py
    python src/vk_render/tests/test_val_surf.py      # table + GPU ms
Env: VKR_SURF_AOV (directory holding surf_*/), VKR_DEVICE.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VKDIR = os.path.dirname(HERE)
if VKDIR not in sys.path:
    sys.path.append(VKDIR)          # after build/python, so the built vkr wins

try:
    import pytest
except ImportError:
    pytest = None

AOV = os.path.expanduser(os.environ.get("VKR_SURF_AOV", "~/tardigrade-render/aov"))
DEVICE = int(os.environ.get("VKR_DEVICE", "0"))
DUMPS = ("surf_ego", "surf_fam")


class Npz:
    def __init__(self, path):
        self._z = np.load(path)
        self.files = set(self._z.files)
        self._c = {}

    def __contains__(self, k):
        return k in self.files

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = self._z[k]
        return self._c[k]

    def get(self, k, d=None):
        return self[k] if k in self.files else d


def chunks(dump):
    d = os.path.join(AOV, dump)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.startswith("chunk") and f.endswith(".npz"))


_CTX = {}


def ctx_env(dump):
    import vkr
    import passes_surf as ps
    if "ctx" not in _CTX:
        _CTX["ctx"] = vkr.Context(device_index=DEVICE)
    if _CTX.get("dump") != dump:
        g = Npz(os.path.join(AOV, dump, "globals.npz"))
        G = {k: g[k] for k in g.files}
        _CTX["env"] = ps.LightEnv(_CTX["ctx"], G)
        _CTX["dump"] = dump
    return _CTX["ctx"], _CTX["env"]


def _bp(z, base, b):
    """per-inner-chunk geometry entry of frame-chunk b (`name`, `name@1`...)."""
    return z[base if b == 0 else f"{base}@{b}"]


def frames(z):
    rows = z["world_rows"]
    return [(int(r[0]), int(r[1])) for r in rows]


def synth_faces(rast, mid_pix, nrm_pix=None):
    """Per-PIXEL face tables: rast.w := pixel index + 1, f_mid := mid per
    pixel, f_norm := the captured nrm_b per pixel.  Equivalent to the real
    tables for every kernel that indexes faces only through rast.w."""
    r = rast.copy()
    B, H, W = r.shape[:3]
    n = H * W
    r[..., 3] = (np.arange(n, dtype=np.float32) + 1).reshape(1, H, W)
    fm = np.asarray(mid_pix, np.int32).reshape(B, n)
    fn = None if nrm_pix is None else np.asarray(nrm_pix, np.float32).reshape(B, n, 3)
    return r, fm, fn


def C(name, ref, got, mask=None, tol=None):
    from parity import compare
    return compare(name, ref, got, mask=mask, tol=tol)


# ---------------------------------------------------------------- runs ----
def run_surface(z, env, ctx):
    """gt_ref_normal_rough, apply_normal_map, simple_dispatch, per inner chunk."""
    import passes_surf as ps
    out = {k: [] for k in ("nmap", "ref_rough", "ao_page", "mid_o", "n_geo_o",
                           "nrm_nm", "view_o", "sd_alb", "sd_rough", "sd_metal",
                           "sd_ao", "sd_emis")}
    for b, (c0, c1) in enumerate(frames(z)):
        sl = slice(c0, c1)
        rast = z["rast_o"][sl]
        B, H, W = rast.shape[:3]
        N = B * H * W
        fm = _bp(z, "tri_mid_o", b)
        nmap, rr, ao, mid = ps.k_gt_ref_normal_rough(env, rast, z["uv_o"][sl],
                                                     z["w_eff"][sl], fm, N)
        out["nmap"].append(nmap.numpy()); out["ref_rough"].append(rr.numpy())
        out["ao_page"].append(ao.numpy()); out["mid_o"].append(mid.numpy())
        ngo, nrm, view = ps.k_apply_normal_map(env, z["n_geo_raw"][sl], z["tan4_o"][sl],
                                               z["nmap"][sl], z["wpos_o"][sl],
                                               z["eye"][sl], N, H * W)
        out["n_geo_o"].append(ngo.numpy()); out["nrm_nm"].append(nrm.numpy())
        out["view_o"].append(view.numpy())
        if "sd_alb_in" in z:
            alb = ctx.buffer(z["sd_alb_in"][sl].copy())
            rough = ctx.buffer(z["sd_rough_in"][sl].copy())
            metal = ctx.buffer(z["sd_metal_in"][sl].copy())
            aob = ctx.buffer(z["sd_ao_in"][sl].copy())
            emis = ps.k_simple_dispatch(env, rast, fm, z["sd_fam_pix"][sl], z["uv_o"][sl],
                                        z["uv2_o"][sl], z["vc_o"][sl], z["nmap"][sl],
                                        z["n_geo_raw"][sl], z["tan4_o"][sl],
                                        z["wpos_o"][sl], z["eye"][sl], alb, rough,
                                        metal, aob, B, H, W)
            out["sd_alb"].append(alb.numpy()); out["sd_rough"].append(rough.numpy())
            out["sd_metal"].append(metal.numpy()); out["sd_ao"].append(aob.numpy())
            if emis is not None:            # torch's emis is None otherwise
                out["sd_emis"].append(emis.numpy())
    return {k: np.concatenate(v, 0) for k, v in out.items() if v}


def run_blend(z, env, ctx):
    """sf_effects_shade then water_fancy_shade on the captured blend inputs."""
    import passes_surf as ps
    if "fx_alb_b" not in z and "wf_rgb" not in z:
        return {}
    res = {}
    rast_b = z["rast_b"]
    B, H, W = rast_b.shape[:3]
    nb = z["blend_nrm_b"] if "blend_nrm_b" in z else None
    r, fm, fn = synth_faces(rast_b, z["mid_b"], nb)
    fx, wf, wfull = [], [], []
    for b in range(B):
        sl = slice(b, b + 1)
        if "fx_alb_b" in z:
            alb_b = ctx.buffer(z["fx_alb_b"][sl].copy())
            ps.k_sf_effects(env, r[sl], fn[b], fm[b], z["uv_b"][sl], z["fx_wpos"][sl],
                            z["blend_vcb"][sl], z["fx_zl"][sl], z["eye"][sl],
                            z["fwd"][sl], z["tsec"][sl], alb_b, 1, H, W)
            fx.append(alb_b.numpy())
        if "wf_rgb" in z:
            src = (np.concatenate([z["fx_rgb_b"][sl], z["fx_a_raw"][sl][..., None]], -1)
                   if "fx_rgb_b" in z else z["fx_alb_b"][sl])
            alb_b = ctx.buffer(np.ascontiguousarray(src, np.float32))
            ps.k_water_fancy(env, r[sl], fm[b], fn[b], z["wf_wpos"][sl],
                             z["blend_vcb"][sl], z["wf_scene"][sl],
                             z["wf_scene_z"][sl], z["eye"][sl], z["fwd"][sl],
                             z["tsec"][sl], alb_b, 1, H, W)
            wf.append(alb_b.numpy())
            # FULL-FRAME check: on de_inferno the water material is drawn by
            # the OPAQUE class, so the blend-class composite above is a
            # no-op.  torch still evaluates water_fancy_shade on every
            # blend pixel (wf_rgb / wf_a); with every material flagged as
            # water the kernel's composite returns exactly (w_rgb, w_a).
            wenv = all_water_env(env)
            ab = ctx.buffer(np.ascontiguousarray(src, np.float32))
            ps.k_water_fancy(wenv, r[sl], fm[b], fn[b], z["wf_wpos"][sl],
                             z["blend_vcb"][sl], z["wf_scene"][sl],
                             z["wf_scene_z"][sl], z["eye"][sl], z["fwd"][sl],
                             z["tsec"][sl], ab, 1, H, W)
            wfull.append(ab.numpy())
    if fx:
        res["fx"] = np.concatenate(fx, 0)
    if wf:
        res["wf"] = np.concatenate(wf, 0)
        res["wfull"] = np.concatenate(wfull, 0)
    return res


def all_water_env(env):
    import passes_surf as ps
    if "_wenv" not in _CTX or _CTX["_wenv"][0] is not env:
        mf = np.full_like(np.asarray(env.g("MAT_FAM")).astype(np.int32),
                          env.gi("FAM_WATER_FANCY"))
        w = ps.LightEnv(env.ctx, env.G, extra={"MAT_FAM": mf})
        _CTX["_wenv"] = (env, w)
    return _CTX["_wenv"][1]


def run_sfam(z, env, ctx):
    import passes_surf as ps
    if "sfam_alb_in" not in z:
        return {}
    a = env.args
    B, H, W = z["sfam_alb_in"].shape[:3]
    alb_src = z["sfam_alb_in"]
    alb = ctx.buffer(alb_src.copy())
    u = z.get("sfam_unlit_in")
    unlit = ctx.buffer(u.copy() if u is not None else np.zeros((B, H, W), np.float32))
    mid = z["mid_o"]
    bu = vl = None
    if a.sf_black_unlit:
        ps.k_sf_black_unlit(env, z["sfam_wpos"], z["eye"], mid, alb, unlit, B, H, W)
        bu = alb.numpy()
    if a.sf_vertexlit:
        ps.k_sf_vertexlit(env, z["uv_o"], z["sfam_uv2"], mid, alb_src, z["sfam_nmap"],
                          z["sfam_wpos"], z["eye"], z["sfam_ngeo"], z["sfam_tan4"],
                          z["sfam_vc"], z.get("sfam_indirect"), z.get("sfam_dirocc"),
                          z.get("sfam_ss88"), z["sfam_nrm"], z["sfam_view"],
                          alb, unlit, B, H, W)
    return {"alb": alb.numpy(), "unlit": unlit.numpy(), "bu": bu}


def fam_mask(env, mid, name):
    mf = np.asarray(env.g("MAT_FAM")).astype(np.int64)
    return mf[np.asarray(mid, np.int64)] == env.fam_index(name)


_TREF = {}


def run_water_real(z, env, ctx, dump):
    """water_fancy_shade on REAL water (material 85).  On de_inferno the
    water faces are OPAQUE-class, so the blend-class call never shades one
    (see KERNELS.md).  To still check the port on the water material, both
    torch's own water_fancy_shade (run outside the renderer via
    tests/data/torch_ref.py, on the dumped inputs) and the kernel are fed
    the opaque-class surface of the frames that see water: wpos_o, the
    normalised geometric normal, vc_o, mid_o, and the mask-class scene."""
    import passes_surf as ps
    import torch
    sys.path.insert(0, os.path.join(HERE, "data"))
    import torch_ref
    wid = env.gi("FAM_WATER_FANCY")
    mf = np.asarray(env.g("MAT_FAM")).astype(np.int64)
    on = (mf[z["mid_o"]] == wid) & z["fg_o"].astype(bool)
    frames_w = [b for b in range(on.shape[0]) if on[b].sum() > 0]
    if not frames_w or "wf_scene" not in z:
        return None
    if _TREF.get("dump") != dump:
        G = dict(env.G)
        _TREF["ns"] = torch_ref.build_ns(["water_fancy_shade"], G,
                                         override={"TF": int(G["FAMTEX"].shape[1])})
        _TREF["dump"] = dump
    ns = _TREF["ns"]
    wenv = all_water_env(env)
    out_t, out_v, msk = [], [], []
    for b in frames_w:
        sl = slice(b, b + 1)
        cu = lambda a: torch.from_numpy(np.ascontiguousarray(a[sl])).cuda()
        mid = torch.from_numpy(z["mid_o"][sl].astype(np.int64)).cuda()
        args = (cu(z["wpos_o"]), cu(z["sfam_ngeo"]), cu(z["vc_o"]), mid,
                ns["MAT_EXT2"][mid], cu(z["wf_scene"]), cu(z["wf_scene_z"]),
                cu(z["eye"]), cu(z["fwd"]), cu(z["tsec"]))
        with torch.no_grad():
            rgb, a = ns["water_fancy_shade"](*args)
        out_t.append(np.concatenate([rgb.cpu().numpy(), a.cpu().numpy()[..., None]], -1))
        H, W = z["mid_o"].shape[1:]
        r, fm, fn = synth_faces(z["rast_o"][sl], z["mid_o"][sl], z["sfam_ngeo"][sl])
        ab = ctx.buffer(np.zeros((1, H, W, 4), np.float32))
        ps.k_water_fancy(wenv, r, fm[0], fn[0], z["wpos_o"][sl], z["vc_o"][sl],
                         z["wf_scene"][sl], z["wf_scene_z"][sl], z["eye"][sl],
                         z["fwd"][sl], z["tsec"][sl], ab, 1, H, W)
        out_v.append(ab.numpy())
        msk.append(on[sl])
    return np.concatenate(out_t), np.concatenate(out_v), np.concatenate(msk)


def report_chunk(path, dump):
    ctx, env = ctx_env(dump)
    z = Npz(path)
    rows = []
    s = run_surface(z, env, ctx)
    fg = z["fg_o"].astype(bool)
    rows += [C("nmap", z["nmap"], s["nmap"]), C("ref_rough", z["ref_rough"], s["ref_rough"]),
             C("ao_page", z["ao_page"], s["ao_page"]), C("mid_o", z["mid_o"], s["mid_o"]),
             C("n_geo_o", z["sfam_ngeo"] if "sfam_ngeo" in z else z["n_geo"], s["n_geo_o"]),
             C("nrm_nm", z["nrm_nm"], s["nrm_nm"]), C("view_o", z["view_o"], s["view_o"])]
    if "sd_alb" in s:
        fp = z["sd_fam_pix"]
        on = (fp == env.gi("FAM_SIMPLE")) | (fp == env.gi("FAM_SIMPLE_3LP"))
        for k in ("sd_alb", "sd_rough", "sd_metal", "sd_ao"):
            rows.append(C(k, z[k], s[k]))
            rows.append(C(k + "[fam]", z[k], s[k], mask=on))
        if z.get("sd_emis") is not None and "sd_emis" in s:
            rows.append(C("sd_emis", z["sd_emis"], s["sd_emis"]))
    bl = run_blend(z, env, ctx)
    if "fx" in bl:
        ref = np.concatenate([z["fx_rgb_b"], z["fx_a_raw"][..., None]], -1)
        on = fam_mask(env, z["mid_b"], "csgo_effects.vfx")
        rows += [C("fx_alb_b", ref, bl["fx"]), C("fx_alb_b[fx]", ref, bl["fx"], mask=on)]
    if "wf" in bl:
        ref = np.concatenate([z["wf_rgb_b"], z["wf_a_raw"][..., None]], -1)
        on = fam_mask(env, z["mid_b"], "csgo_water_fancy.vfx")
        rows += [C("wf_alb_b", ref, bl["wf"]), C("wf_alb_b[water]", ref, bl["wf"], mask=on)]
        cov = z["rast_b"][..., 3] > 0
        wr = np.concatenate([z["wf_rgb"], z["wf_a"][..., None]], -1)
        rows += [C("wf_full", wr, bl["wfull"]), C("wf_full[cov]", wr, bl["wfull"], mask=cov)]
    wr = run_water_real(z, env, ctx, dump)
    if wr is not None:
        rows += [C("water85[water px]", wr[0], wr[1], mask=wr[2]),
                 C("water85[frame]", wr[0], wr[1])]
    sf = run_sfam(z, env, ctx)
    if sf:
        bu = fam_mask(env, z["mid_o"], "csgo_black_unlit.vfx")
        vl = fam_mask(env, z["mid_o"], "csgo_vertexlitgeneric.vfx")
        rows += [C("sfam_alb", z["sfam_alb"], sf["alb"]),
                 C("sfam_alb[bunlit]", z["sfam_alb"], sf["alb"], mask=bu),
                 C("sfam_alb[vlit]", z["sfam_alb"], sf["alb"], mask=vl),
                 C("sfam_unlit", z["sfam_unlit"], sf["unlit"])]
    npx = {"simple": int(((z.get("sd_fam_pix", np.zeros(1)) == env.gi("FAM_SIMPLE")) & True).sum()),
           "s3lp": int((z.get("sd_fam_pix", np.zeros(1)) == env.gi("FAM_SIMPLE_3LP")).sum()),
           "effects": int((fam_mask(env, z["mid_b"], "csgo_effects.vfx") & (z["rast_b"][..., 3] > 0)).sum()),
           "water": int((fam_mask(env, z["mid_b"], "csgo_water_fancy.vfx") & (z["rast_b"][..., 3] > 0)).sum()),
           "black_unlit": int((fam_mask(env, z["mid_o"], "csgo_black_unlit.vfx") & fg).sum()),
           "vertexlit": int((fam_mask(env, z["mid_o"], "csgo_vertexlitgeneric.vfx") & fg).sum())}
    return rows, npx


# Measured residual gates (max |d|) per row name; None = must be exact.
# Measured residual gates (max |d|) per row name (KERNELS.md "Surface /
# family parity").  0 = bit-exact.  sfam_alb: torch evaluates vertexlit in
# float64 (alb is float64 after weather_wet: RIPPLE); water85: 1 ulp on 3
# of 256k values.
GATES = {
    "nmap": 0.0, "ref_rough": 0.0, "ao_page": 0.0, "mid_o": 0.0,
    "n_geo_o": 0.0, "nrm_nm": 0.0, "view_o": 0.0,
    "sd_alb": 0.0, "sd_rough": 0.0, "sd_metal": 0.0, "sd_ao": 0.0,
    "sd_emis": 0.0, "fx_alb_b": 0.0, "wf_alb_b": 0.0, "wf_full": 0.0,
    "water85[water px]": 1e-7, "water85[frame]": 2e-7,
    "sfam_alb": 2e-7, "sfam_unlit": 0.0,
    "pass:nrm": 0.0, "pass:view": 0.0, "pass:alb": 0.0, "pass:rough": 0.0,
    "pass:metal": 0.0, "pass:ao": 0.0, "pass:emis": 0.0, "pass:fam_pix": 0.0,
    "pass:n_geo": 0.0, "pass:sfam_alb": 2e-7, "pass:sfam_unlit": 0.0,
    "pass:alb_b": 0.0,
}


def run_passes(path, dump):
    """The VK_PASSES functions themselves (passes_surf._Passes) on a state
    dict built from the dump: surface_pbr per inner chunk (one frame, its
    own geometry), sfam on the batch, blend_families per frame (per-pixel
    face tables, see synth_faces)."""
    import passes_surf as ps
    ctx, env = ctx_env(dump)
    z = Npz(path)
    P = ps._Passes(env.G)
    P.env = env
    rows = []
    acc = {}
    for b, (c0, c1) in enumerate(frames(z)):
        sl = slice(c0, c1)
        st = {"ctx": ctx, "aov_on": False, "eye": z["eye"][sl], "fwd": z["fwd"][sl],
              "tsec": z["tsec"][sl], "rast_o": z["rast_o"][sl],
              "tri_mid_o": _bp(z, "tri_mid_o", b), "fg_o": z["fg_o"][sl],
              "uv_o": z["uv_o"][sl], "uv2_o": z["uv2_o"][sl], "vc_o": z["vc_o"][sl],
              "w_eff": z["w_eff"][sl], "alb": z["sd_alb_in"][sl],
              "n_geo_raw": z["n_geo_raw"][sl], "tan4": z["tan4_o"][sl],
              "wpos_o": z["wpos_o"][sl]}
        P.surface_pbr(st)
        for k in ("nrm", "view", "alb", "rough", "metal", "ao", "fam_pix", "n_geo"):
            acc.setdefault(k, []).append(st[k].numpy())
        if "emis" in st:
            acc.setdefault("emis", []).append(st["emis"].numpy())
    ref = {"nrm": z["nrm_nm"], "view": z["view_o"], "alb": z["sd_alb"],
           "rough": z["sd_rough"], "metal": z["sd_metal"], "ao": z["sd_ao"],
           "fam_pix": z["sd_fam_pix"], "n_geo": z["sfam_ngeo"], "emis": z.get("sd_emis")}
    for k, v in acc.items():
        g = np.concatenate(v, 0)
        if ref.get(k) is not None and ref[k].shape == g.shape:
            rows.append(C("pass:" + k, ref[k], g))
    # sfam
    st = {"ctx": ctx, "aov_on": False, "eye": z["eye"], "wpos": z["sfam_wpos"],
          "alb": z["sfam_alb_in"], "mid_o": z["mid_o"], "uv_o": z["uv_o"],
          "uv2_o": z["sfam_uv2"], "nmap": z["sfam_nmap"], "tan4": z["sfam_tan4"],
          "n_geo": z["sfam_ngeo"], "vc_o": z["sfam_vc"], "indirect": z.get("sfam_indirect"),
          "dirocc": z.get("sfam_dirocc"), "ss_shadow": z.get("sfam_ss88"),
          "nrm": z["sfam_nrm"], "view": z["sfam_view"], "unlit": z.get("sfam_unlit_in")}
    P.sfam(st)
    rows.append(C("pass:sfam_alb", z["sfam_alb"], st["alb"].numpy()))
    rows.append(C("pass:sfam_unlit", z["sfam_unlit"], st["unlit"].numpy()))
    # blend families (effects + water), per frame
    if "fx_alb_b" in z:
        B = z["rast_b"].shape[0]
        r, fm, fn = synth_faces(z["rast_b"], z["mid_b"], z["blend_nrm_b"])
        outs = []
        for b in range(B):
            sl = slice(b, b + 1)
            st = {"ctx": ctx, "aov_on": False, "eye": z["eye"][sl], "fwd": z["fwd"][sl],
                  "tsec": z["tsec"][sl], "rast_b": r[sl], "f_mid_b": fm[b],
                  "f_norm_b": fn[b], "uv_b": z["uv_b"][sl], "blend_wpos": z["fx_wpos"][sl],
                  "blend_vcb": z["blend_vcb"][sl], "alb_b": z["fx_alb_b"][sl],
                  "depth_o": z["depth_o"][sl], "fg_o": z["fg_o"][sl],
                  "depth_mask": z["depth_mask"][sl], "fg_mask": z["fg_mask"][sl],
                  "alb_mask": z["alb_mask"][sl]}
            P.blend_families(st)
            outs.append(st["alb_b"].numpy())
        ref_b = np.concatenate([z["wf_rgb_b"], z["wf_a_raw"][..., None]], -1) \
            if "wf_rgb_b" in z else np.concatenate([z["fx_rgb_b"], z["fx_a_raw"][..., None]], -1)
        rows.append(C("pass:alb_b", ref_b, np.concatenate(outs, 0)))
    return rows


def _need():
    if pytest is None:
        return
    try:
        import vkr  # noqa: F401
    except ImportError:
        pytest.skip("vkr not built")
    if not any(chunks(d) for d in DUMPS):
        pytest.skip("surf_* dumps absent")


def _params():
    return [(d, p) for d in DUMPS for p in chunks(d)]


if pytest is not None:
    @pytest.mark.parametrize("dump,path", _params() or [("none", "none")])
    def test_surface_parity(dump, path):
        _need()
        if path == "none":
            pytest.skip("no dumps")
        from parity import report
        rows, npx = report_chunk(path, dump)
        print(f"\n{dump}/{os.path.basename(path)} px {npx}")
        report(rows)
        bad = _gate(rows)
        assert not bad, bad


def _gate(rows):
    bad = []
    for r in rows:
        g = GATES.get(r["name"])
        if g is None or r.get("max_abs") is None:
            continue
        if r["nan_mismatch"] or r["max_abs"] > g:
            bad.append((r["name"], r["max_abs"], r["nan_mismatch"]))
    return bad


if pytest is not None:
    @pytest.mark.parametrize("dump,path", _params() or [("none", "none")])
    def test_passes(dump, path):
        _need()
        if path == "none":
            pytest.skip("no dumps")
        from parity import report
        rows = run_passes(path, dump)
        report(rows)
        bad = _gate(rows)
        assert not bad, bad


def main():
    from parity import report
    tim = {}
    for d in DUMPS:
        for p in chunks(d):
            rows, npx = report_chunk(p, d)
            print(f"\n== {d}/{os.path.basename(p)} family px {npx}")
            report(rows)
            _CTX["ctx"].timings(reset=True)
            report(run_passes(p, d))
            for k, v in _CTX["ctx"].timings(reset=True).items():
                tim.setdefault(k, []).extend(v)
    print("\nGPU ms per dispatch during the pass run (960x540, 1 frame per dispatch; water = 2 dispatches/frame):")
    for k, v in sorted(tim.items()):
        print(f"  {k:24s} n={len(v):3d} median {np.median(v):.4f} ms  max {max(v):.4f}")


if __name__ == "__main__":
    main()
