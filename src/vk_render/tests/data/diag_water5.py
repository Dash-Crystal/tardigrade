"""Diagnostic: the 1-ulp water_fancy_shade full-frame residual -- where it
is and torch's intermediates there.  Usage: diag_water5.py DUMP CHUNK [names]"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import test_val_surf as T  # noqa: E402
import torch_ref  # noqa: E402

dump, ch = sys.argv[1], sys.argv[2]
names = sys.argv[3].split(",") if len(sys.argv) > 3 else []
ctx, env = T.ctx_env(dump)
z = T.Npz(os.path.join(T.AOV, dump, ch))
bl = T.run_blend(z, env, ctx)
wr = np.concatenate([z["wf_rgb"], z["wf_a"][..., None]], -1)
d = wr != bl["wfull"]
pix = np.argwhere(d.any(-1))
print("px differing", len(pix), "channels", d.reshape(-1, 4).sum(0).tolist())
mid = z["mid_b"]
mf = np.asarray(env.g("MAT_FAM"))
print("materials of differing px", np.unique(mid[d.any(-1)], return_counts=True))
if names:
    G = dict(env.G)
    ns = torch_ref.build_ns(["water_fancy_shade"], G, override={"TF": int(G["FAMTEX"].shape[1])})
    defs, _ = torch_ref._index()
    src = defs["water_fancy_shade"]
    src = src.replace("    return rgb.clamp(min=0.0), alpha.clamp(0, 1)",
                      "    _DBG.update({k: v for k, v in locals().items() if torch.is_tensor(v)})\n"
                      "    return rgb.clamp(min=0.0), alpha.clamp(0, 1)")
    src = src.replace("    rgb = rgb + (direct * spec.unsqueeze(-1)) * k_refl.unsqueeze(-1)",
                      "    _DBG['rgb2'] = rgb.clone()\n    rgb = rgb + (direct * spec.unsqueeze(-1)) * k_refl.unsqueeze(-1)")
    src = src.replace("    hue = ((fres * 20.0", "    _DBG['rgb3'] = rgb.clone()\n    hue = ((fres * 20.0")
    src = src.replace("    fade_r = _e2(x, \"wf_skybox_fade\")", "    _DBG['rgb4'] = rgb.clone(); _DBG['Xmix'] = torch.lerp(refl, refl * ramp, oily.unsqueeze(-1)); _DBG['kcl'] = k_refl.clamp(0, 1)\n    fade_r = _e2(x, \"wf_skybox_fade\")")
    ns["_DBG"] = {}
    exec(src, ns)
    b0 = int(pix[0][0])
    c = lambda k: torch.from_numpy(np.ascontiguousarray(z[k][b0:b0 + 1])).cuda()
    m = torch.from_numpy(z["mid_b"][b0:b0 + 1].astype(np.int64)).cuda()
    with torch.no_grad():
        ns["water_fancy_shade"](c("wf_wpos"), c("blend_nrm_b"), c("blend_vcb"), m,
                                ns["MAT_EXT2"][m], c("wf_scene"), c("wf_scene_z"),
                                c("eye"), c("fwd"), c("tsec"))
    D = ns["_DBG"]
    for b, y, x in pix[:4]:
        if b != b0:
            continue
        print((b, y, x), "torch", wr[b, y, x], "vk", bl["wfull"][b, y, x])
        for k in names:
            v = D[k]
            v = v[0, y, x] if v.dim() >= 3 and v.shape[1] == wr.shape[1] else v
            print("   ", k, v.cpu().numpy().tolist())
