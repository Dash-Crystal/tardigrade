"""Diagnostic: torch's own water_fancy_shade on the dumped inputs of one
frame (via torch_ref), with the SSR state captured, at one pixel.
Usage: diag_water3.py DUMP CHUNK b y x"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import test_val_surf as T  # noqa: E402
import torch_ref  # noqa: E402

dump, ch, b, y, x = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
g = T.Npz(os.path.join(T.AOV, dump, "globals.npz"))
G = {k: g[k] for k in g.files}
ns = torch_ref.build_ns(["water_fancy_shade"], G, override={"TF": int(G["FAMTEX"].shape[1])})
defs, _ = torch_ref._index()
src = defs["water_fancy_shade"]
src = src.replace("    ssr_u = torch.lerp(hit_u, prev_u, frac).clamp(0, 1)",
                  "    _DBG.update(used_n=used_n, frac=frac, done=done, ndv=ndv, Rr=Rr, lodk=lodk, n_x=n_x, n_shade=n_shade)\n"
                  "    ssr_u = torch.lerp(hit_u, prev_u, frac).clamp(0, 1)")
ns["_DBG"] = {}
src = src.replace("    refl = torch.lerp(refl, torch.lerp(refl, ssr, k_ssr.unsqueeze(-1)),",
                  "    _DBG.update(ssr_u=ssr_u, ssr_v=ssr_v, k_ssr=k_ssr, ratio=ratio, hit_v=hit_v, prev_v=prev_v, ssr=ssr, refl0=refl)\n"
                  "    refl = torch.lerp(refl, torch.lerp(refl, ssr, k_ssr.unsqueeze(-1)),")
src = src.replace("    rgb = torch.lerp(lit_floor * dark.unsqueeze(-1), rgb,",
                  "    _DBG.update(rgb_pre=rgb, k_water=k_water, lit_floor=lit_floor, dark=dark, oily=oily, k_refl=k_refl, spec=spec, hue=hue, refl_f=refl, fres=fres, f0=f0, deb_a=deb_a, foam_cov=foam_cov, deb_edge=deb_edge, disturb_z=disturb_z, debris_k=debris_k, deb=deb, thr=thr, duv=duv)\n"
                  "    rgb = torch.lerp(lit_floor * dark.unsqueeze(-1), rgb,")
exec(src, ns)
z = T.Npz(os.path.join(T.AOV, dump, ch))
c = lambda k: torch.from_numpy(np.ascontiguousarray(z[k][b:b + 1])).cuda()
mid = torch.from_numpy(z["mid_b"][b:b + 1].astype(np.int64)).cuda()
x_b = ns["MAT_EXT2"][mid]
rgb, a = ns["water_fancy_shade"](c("wf_wpos"), c("blend_nrm_b"), c("blend_vcb"), mid, x_b,
                                 c("wf_scene"), c("wf_scene_z"), c("eye"), c("fwd"), c("tsec"))
r = rgb.cpu().numpy()[0]
print("torch-rerun vs dump wf_rgb max|d|", float(np.abs(r - z["wf_rgb"][b]).max()))
D = ns["_DBG"]
for k, v in D.items():
    v = v.cpu().numpy()[0]
    print(k, v[y, x])
