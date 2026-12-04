"""Which einsum order does torch use for (B, C)?  F = fma chain, P = plain."""
import sys
import numpy as np
import torch

dev = "cuda"
bd = sys.argv[1]
M = np.load(f"{bd}/frames/mvp.npy").astype(np.float32)
base = np.load(f"{bd}/static/centers_h.npy")
f32, f64 = np.float32, np.float64


def fma(a, b, c):
    return (a.astype(f64) * b.astype(f64) + c.astype(f64)).astype(f32)


def mul(a, b):
    return (a * b).astype(f32)


def add(a, b):
    return (a + b).astype(f32)


def kind(B, Ch):
    rng = np.random.default_rng(B)
    mv = np.stack([M[i % len(M)] * (1 + (rng.normal(0, 1e-3, (4, 4)) if i >= len(M) else 0))
                   for i in range(B)]).astype(f32)
    mb = torch.tensor(mv, device=dev)
    planes = torch.stack([mb[:, 3] + mb[:, 0], mb[:, 3] - mb[:, 0],
                          mb[:, 3] + mb[:, 1], mb[:, 3] - mb[:, 1],
                          mb[:, 3] + mb[:, 2], mb[:, 3] - mb[:, 2]], dim=1)
    e = torch.einsum("bpk,ck->bpc", planes, torch.tensor(Ch, device=dev)).cpu().numpy()
    P = planes.cpu().numpy()[:, :, None, :]
    c = Ch[None, None]
    a = mul(P[..., 0], c[..., 0])
    a = fma(P[..., 1], c[..., 1], a)
    a = fma(P[..., 2], c[..., 2], a)
    fch = fma(P[..., 3], c[..., 3], a)
    pl = add(add(add(mul(P[..., 0], c[..., 0]), mul(P[..., 1], c[..., 1])),
                 mul(P[..., 2], c[..., 2])), mul(P[..., 3], c[..., 3]))
    if (fch == e).all():
        return "F"
    if (pl == e).all():
        return "P"
    return f"?{(fch == e).mean():.3f}/{(pl == e).mean():.3f}"


for Cn in [int(x) for x in sys.argv[2].split(",")]:
    g = np.random.default_rng(Cn)
    Ch = base[g.integers(0, len(base), Cn)].copy()
    Ch[:, :3] *= (1 + g.normal(0, 1e-2, (Cn, 1))).astype(f32)
    Ch = Ch.astype(f32)
    Ch[:, 3] = 1
    row = [f"B{B}:{kind(B, Ch)}" for B in (1, 2, 3, 4, 8, 24, 32)]
    print("C", Cn, " ".join(row), flush=True)
