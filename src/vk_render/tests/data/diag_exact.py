"""Diagnostic: bit-exact fraction + ulp histogram for each kernel's output on
the family pixels of the surf_* dumps."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import test_val_surf as T  # noqa: E402


def ulps(r, g, m=None):
    r, g = np.asarray(r, np.float32), np.asarray(g, np.float32)
    if m is not None:
        m = np.broadcast_to(m.reshape(m.shape + (1,) * (r.ndim - m.ndim)), r.shape)
        r, g = r[m], g[m]
    u = np.abs(r.view(np.int32).astype(np.int64) - g.view(np.int32).astype(np.int64))
    return (f"n={u.size} exact={100 * (u == 0).mean():.4f}% max_ulp={u.max() if u.size else 0} "
            f"where={np.argwhere(u.reshape(-1) > 0)[:3].ravel().tolist()}")


for dump in T.DUMPS:
    for p in T.chunks(dump):
        ctx, env = T.ctx_env(dump)
        z = T.Npz(p)
        print("==", dump, os.path.basename(p))
        s = T.run_surface(z, env, ctx)
        for k in ("nmap", "nrm_nm", "view_o", "sd_alb", "sd_rough", "sd_emis"):
            if k in s and k in z and z[k].shape == s[k].shape:
                print(f"  {k:10s}", ulps(z[k], s[k]))
        bl = T.run_blend(z, env, ctx)
        if "fx" in bl:
            ref = np.concatenate([z["fx_rgb_b"], z["fx_a_raw"][..., None]], -1)
            print("  fx[fx px]  ", ulps(ref, bl["fx"], T.fam_mask(env, z["mid_b"], "csgo_effects.vfx")))
        if "wfull" in bl:
            wr = np.concatenate([z["wf_rgb"], z["wf_a"][..., None]], -1)
            print("  wf_full    ", ulps(wr, bl["wfull"]))
        sf = T.run_sfam(z, env, ctx)
        if sf:
            for fam in ("csgo_vertexlitgeneric.vfx", "csgo_black_unlit.vfx"):
                m = T.fam_mask(env, z["mid_o"], fam)
                if m.any():
                    print(f"  sfam[{fam[:12]}]", ulps(z["sfam_alb"], sf["alb"], m))
