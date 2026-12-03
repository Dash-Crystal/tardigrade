"""Diagnostic: is `precise` honoured on NVIDIA (a*b + c not contracted)?"""
import os
import struct

import numpy as np
import vkr

ctx = vkr.Context(device_index=int(os.environ.get("VKR_DEVICE", "0")))
k = ctx.kernel("probe_precise")
rng = np.random.default_rng(3)
N = 1 << 20
a, b, c = (rng.uniform(-2, 2, N).astype(np.float32) for _ in range(3))
kk = np.float32(0.7)
unf = (c + a * b).astype(np.float32)                        # numpy: two roundings
fus = (c.astype(np.float64) + a.astype(np.float64) * b.astype(np.float64)).astype(np.float32)
unf1 = (c + ((a * b) * kk) * np.float32(1.0)).astype(np.float32)
for op, name, ref in ((0, "scalar precise", unf), (1, "vec3 precise (rgb3 shape)", unf1),
                      (2, "plain", unf), (3, "fma", fus)):
    o = ctx.empty((N,), "float32")
    k((N // 256, 1, 1), [ctx.buffer(a), ctx.buffer(b), ctx.buffer(c), o],
      struct.pack("<2If", N, op, float(kk)))
    g = o.numpy()
    print(f"{name:28s} == unfused {100 * (g == ref).mean():7.3f}%   == fused {100 * (g == fus).mean():7.3f}%")
