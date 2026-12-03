"""Diagnostic: sf_vertexlit_shade differing pixels (surf_fam chunk0000) and
torch's own intermediates there (via torch_ref, on the dumped inputs)."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import test_val_surf as T  # noqa: E402
import torch_ref  # noqa: E402

dump = "surf_fam"
ctx, env = T.ctx_env(dump)
z = T.Npz(os.path.join(T.AOV, dump, "chunk0000.npz"))
sf = T.run_sfam(z, env, ctx)
m = T.fam_mask(env, z["mid_o"], "csgo_vertexlitgeneric.vfx")
ref, got = z["sfam_alb"], sf["alb"]
d = (ref != got).any(-1) & m
idx = np.argwhere(d)
print("differing vl px", len(idx), "of", int(m.sum()))
G = dict(env.G)
ns = torch_ref.build_ns(["sf_vertexlit_shade"], G, override={"TF": int(G["FAMTEX"].shape[1])})
defs, _ = torch_ref._index()
src = defs["sf_vertexlit_shade"]
src = src.replace("    cb = _sf_fog_cb()", "    _DBG.update(rgb_prefog=rgb, n_sh=n_sh, diff=diff, alb=alb)\n    cb = _sf_fog_cb()")
src = src.replace("    return rgb, a_out.clamp(0, 1)", "    _DBG.update(rgb_out=rgb)\n    return rgb, a_out.clamp(0, 1)")
ns["_DBG"] = {}
ns["SF_COMBO"] = T.ps.sf_combo(env) if hasattr(T, "ps") else __import__("passes_surf").sf_combo(env)
exec(src, ns)
cu = lambda k: torch.from_numpy(np.ascontiguousarray(z[k])).cuda()
mid = torch.from_numpy(z["mid_o"].astype(np.int64)).cuda()
x = ns["MAT_EXT2"][mid]
B = z["mid_o"].shape[0]
a_in = cu("sfam_alb_in")
eye = cu("eye").view(B, 1, 1, 3)
sun_dir = ns["sun_dir"].float()
amb = torch.zeros_like(a_in[..., :3])
with torch.no_grad():
    v_rgb, v_a = ns["sf_vertexlit_shade"](
        cu("uv_o"), cu("sfam_uv2"), mid, x, a_in[..., :3], a_in[..., 3], cu("sfam_nmap"),
        cu("sfam_wpos"), eye, cu("sfam_ngeo"), cu("sfam_tan4"), cu("sfam_vc"),
        cu("sfam_indirect"), None, cu("sfam_dirocc"), cu("sfam_ss88"), None, sun_dir,
        ns["SUN_COLOR"].view(1, 1, 1, 3), amb, None, cu("sfam_view"), 0.0,
        ns["SF_COMBO"]["vertexlit"])
vr = v_rgb.cpu().numpy()
with torch.no_grad():
    v64, _ = ns["sf_vertexlit_shade"](
        cu("uv_o"), cu("sfam_uv2"), mid, x, a_in[..., :3].double(), a_in[..., 3].double(), cu("sfam_nmap"),
        cu("sfam_wpos"), eye, cu("sfam_ngeo"), cu("sfam_tan4"), cu("sfam_vc"),
        cu("sfam_indirect"), None, cu("sfam_dirocc"), cu("sfam_ss88"), None, sun_dir,
        ns["SUN_COLOR"].view(1, 1, 1, 3), amb, None, cu("sfam_view"), 0.0,
        ns["SF_COMBO"]["vertexlit"])
v64 = v64.float().cpu().numpy()
print("dtype of rerun with float64 albedo:", _.dtype if hasattr(_, "dtype") else None)
print("float64-albedo rerun vs dump on vl px: exact", float((v64[m] == ref[..., :3][m]).mean()),
      "max", float(np.abs(v64[m] - ref[..., :3][m]).max()))
print("torch rerun vs dump on vl px: max", float(np.abs(vr[m] - ref[..., :3][m]).max()),
      "exact", float((vr[m] == ref[..., :3][m]).mean()))
D = {k: v.cpu().numpy() for k, v in ns["_DBG"].items()}
for b, y, xx in idx[:5]:
    print((b, y, xx), "ref", ref[b, y, xx], "vk", got[b, y, xx])
    for k, v in D.items():
        print("   ", k, v[b, y, xx])
print("vk vs float32 torch rerun on vl px: exact",
      float((got[..., :3][m] == vr[m]).mean()), "max", float(np.abs(got[..., :3][m] - vr[m]).max()))
