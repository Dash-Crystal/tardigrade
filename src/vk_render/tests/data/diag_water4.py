"""Diagnostic: real-water (material 85) parity stats, optionally with another
compiled kernel name (e.g. the pre-fix shader).  Usage: diag_water4.py [KERNEL]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import test_val_surf as T  # noqa: E402

kname = sys.argv[1] if len(sys.argv) > 1 else None
dump = "surf_fam"
ctx, env = T.ctx_env(dump)
if kname:
    w = T.all_water_env(env)
    orig = w.K
    w.K = lambda n: orig(kname if n == "water_fancy_shade" else n)
z = T.Npz(os.path.join(T.AOV, dump, "chunk0000.npz"))
t, v, m = T.run_water_real(z, env, ctx, dump)
d = np.abs(t - v)[m]
print("water px", int(m.sum()), "values", d.size, "exact %.4f%%" % (100 * (d == 0).mean()),
      "max", d.max(), "n>1e-6", int((d > 1e-6).sum()), "n>1e-3", int((d > 1e-3).sum()))
ulp = np.abs(t.view(np.int32).astype(np.int64) - v.view(np.int32).astype(np.int64))[m]
print("ulp: max", ulp.max(), "<=1: %.4f%%" % (100 * (ulp <= 1).mean()),
      "<=4: %.4f%%" % (100 * (ulp <= 4).mean()))
