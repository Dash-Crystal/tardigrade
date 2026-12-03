"""Diagnostic: which contraction torch.cross(dim=-1) uses on CUDA."""
import os
import struct

import numpy as np
import torch
import vkr

ctx = vkr.Context(device_index=int(os.environ.get("VKR_DEVICE", "0")))
k = ctx.kernel("probe_cross")
rng = np.random.default_rng(1)
N = 1 << 20
a = rng.standard_normal((N, 3)).astype(np.float32)
b = rng.standard_normal((N, 3)).astype(np.float32)
ref = torch.cross(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda(), dim=-1).cpu().numpy()
for op, name in ((0, "uncontracted a1*b2 - a2*b1"), (1, "fma(a1,b2,-(a2*b1))"),
                 (2, "-fma(a2,b1,-(a1*b2))")):
    o = ctx.empty((N, 3), "float32")
    k((N // 256, 1, 1), [ctx.buffer(a), ctx.buffer(b), o], struct.pack("<2I", N, op))
    g = o.numpy()
    print(f"{name:28s} exact {100 * (g == ref).mean():7.3f}%")
