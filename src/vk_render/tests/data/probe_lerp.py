"""Diagnostic: which contraction torch.lerp (tensor and scalar weight) uses."""
import os
import struct

import numpy as np
import torch
import vkr

ctx = vkr.Context(device_index=int(os.environ.get("VKR_DEVICE", "0")))
k = ctx.kernel("probe_lerp")
rng = np.random.default_rng(2)
N = 1 << 20
a = rng.uniform(-3, 3, N).astype(np.float32)
b = rng.uniform(-3, 3, N).astype(np.float32)
w = rng.uniform(0, 1, N).astype(np.float32)
ta, tb, tw = (torch.from_numpy(x).cuda() for x in (a, b, w))
refs = {"tensor w": torch.lerp(ta, tb, tw).cpu().numpy()}
ws = np.float32(0.3)
refs_s = torch.lerp(ta, tb, float(ws)).cpu().numpy()
ws_hi = np.float32(0.7)
refs_s_hi = torch.lerp(ta, tb, float(ws_hi)).cpu().numpy()
names = ("lerp_t (fma both arms)", "uncontracted", "fma lo / plain hi", "plain lo / fma hi")
for op, name in enumerate(names):
    for lab, wv, ref in (("tensor w", w, refs["tensor w"]),
                         ("scalar 0.3", np.full(N, ws, np.float32), refs_s),
                         ("scalar 0.7", np.full(N, ws_hi, np.float32), refs_s_hi)):
        o = ctx.empty((N,), "float32")
        k((N // 256, 1, 1), [ctx.buffer(a), ctx.buffer(b), ctx.buffer(wv), o],
          struct.pack("<2I", N, op))
        print(f"{name:24s} {lab:11s} exact {100 * (o.numpy() == ref).mean():7.3f}%")
