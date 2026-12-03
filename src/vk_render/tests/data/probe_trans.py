"""Diagnostic: GLSL sin/cos/exp/exp2/atan2/acos on NVIDIA vs torch on CUDA.
Needs probe_trans.comp compiled to $VKR_SPV_DIR/probe_trans.comp.spv."""
import os
import struct

import numpy as np
import torch
import vkr

ctx = vkr.Context(device_index=int(os.environ.get("VKR_DEVICE", "0")))
k = ctx.kernel("probe_trans")
rng = np.random.default_rng(0)
N = 1 << 20
cases = [("sin", 0, (-4, 4)), ("sin", 0, (-300, 300)), ("sin", 0, (-30000, 30000)),
         ("cos", 1, (-4, 4)), ("cos", 1, (-300, 300)), ("exp", 2, (-20, 2)),
         ("exp2", 3, (-30, 2)), ("atan2", 4, (-1, 1)), ("acos", 5, (-1, 1)),
         ("sin", 10, (-4, 4)), ("sin", 10, (-300, 300)), ("sin", 10, (-30000, 30000)),
         ("sin", 10, (-3e6, 3e6)), ("sin", 10, (-1e30, 1e30)),
         ("cos", 11, (-4, 4)), ("cos", 11, (-300, 300)), ("cos", 11, (-3e6, 3e6)),
         ("exp", 12, (-20, 2)), ("exp", 12, (-87, 88)),
         ("atan2", 13, (-1, 1)), ("atan2", 13, (-1e3, 1e3)), ("acos", 14, (-1, 1))]
for name, op, (lo, hi) in cases:
    x = rng.uniform(lo, hi, N).astype(np.float32)
    y = rng.uniform(-1, 1, N).astype(np.float32)
    o = ctx.empty((N,), "float32")
    k((N // 256, 1, 1), [ctx.buffer(x), ctx.buffer(y), o], struct.pack("<2I", N, op))
    g = o.numpy()
    tx, ty = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
    ref = {"sin": torch.sin, "cos": torch.cos, "exp": torch.exp, "exp2": torch.exp2,
           "acos": torch.acos}.get(name)
    r = (torch.atan2(tx, ty) if name == "atan2" else ref(tx)).cpu().numpy()
    u = np.abs(r.view(np.int32).astype(np.int64) - g.view(np.int32).astype(np.int64))
    tag = "cuda-port" if op >= 10 else "glsl"
    print(f"{tag:9s} {name:6s} [{lo},{hi}] exact {100 * (u == 0).mean():6.2f}%  max ulp {u.max()}  "
          f"max abs {np.abs(r - g).max():.3e}")
