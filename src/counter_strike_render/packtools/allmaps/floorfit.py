"""Geometric map identification: fraction of each replay's player positions
that stand over world geometry (a floor within reach below) in each map pack.

Pack vertices are renderer metres in (y, z, x) * 0.0254 order (eye =
(y, eye_z, x) * S in stages/06_part.py); verified here against overview
bounds before use."""
import glob, json, os, sys
import numpy as np, torch, zstandard
sys.path.insert(0, "src")
from tardigrade_v21 import TardigradeV21Recording as R

S = 0.0254
CELL = 32.0
packs = sorted(glob.glob("out/worlds/*.pt") + glob.glob("ref/*.pt"))
packs = [p for p in packs if not p.endswith((".fam_side.pt", ".cubeprobes.pt"))]

grids = {}
for p in packs:
    m = os.path.basename(p)[:-3]
    w = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(w, dict) or "vertices" not in w:
        continue
    v = w["vertices"].numpy().astype(np.float64) / S        # (y, z, x) source units
    f = w["faces"].numpy()
    sx, sy, sz = v[:, 2], v[:, 0], v[:, 1]
    tri = f.reshape(-1)
    # sample each triangle at its 3 vertices + centroid + 3 edge midpoints
    X = sx[f]; Y = sy[f]; Z = sz[f]
    pts_x = np.concatenate([X, X.mean(1, keepdims=True), (X + np.roll(X, 1, 1)) / 2], 1).ravel()
    pts_y = np.concatenate([Y, Y.mean(1, keepdims=True), (Y + np.roll(Y, 1, 1)) / 2], 1).ravel()
    pts_z = np.concatenate([Z, Z.mean(1, keepdims=True), (Z + np.roll(Z, 1, 1)) / 2], 1).ravel()
    cx = np.floor(pts_x / CELL).astype(np.int64); cy = np.floor(pts_y / CELL).astype(np.int64)
    key = cx * 1_000_003 + cy
    order = np.argsort(key, kind="stable")
    key_s, z_s = key[order], pts_z[order]
    grids[m] = (key_s, z_s)
    print(m, "verts", len(v), "x", round(sx.min()), round(sx.max()), "y", round(sy.min()), round(sy.max()),
          "z", round(sz.min()), round(sz.max()), flush=True)
    del w, v, f, X, Y, Z


def on_floor(m, px, py, pz):
    key_s, z_s = grids[m]
    k = np.floor(px / CELL).astype(np.int64) * 1_000_003 + np.floor(py / CELL).astype(np.int64)
    lo = np.searchsorted(key_s, k, "left"); hi = np.searchsorted(key_s, k, "right")
    ok = np.zeros(len(px), bool)
    for i in range(len(px)):
        if hi[i] > lo[i]:
            zz = z_s[lo[i]:hi[i]]
            ok[i] = np.any((zz <= pz[i] + 24) & (zz >= pz[i] - 96))
    return ok.mean()


res = {}
for f in sorted(glob.glob("data/*.tard.zst"), key=lambda p: int(os.path.basename(p).split(".")[0])):
    rid = int(os.path.basename(f).split(".")[0])
    rec = R(zstandard.ZstdDecompressor().decompress(open(f, "rb").read(), max_output_size=1 << 30))
    xs, ys, zs = [], [], []
    for pi in range(len(rec.players)):
        pl = rec.player(pi); n = rec.player_sample_count(pi)
        for t in range(0, n, max(1, n // 60)):
            s = pl.sample(t)
            if s is not None and s.position.present and s.position.z is not None:
                xs.append(s.position.x); ys.append(s.position.y); zs.append(s.position.z)
    px, py, pz = map(np.asarray, (xs, ys, zs))
    sc = sorted(((on_floor(m, px, py, pz), m) for m in grids), reverse=True)
    res[rid] = [(round(a, 3), m) for a, m in sc[:3]]
    print(rid, len(px), res[rid], flush=True)
json.dump(res, open("floorfit.json", "w"), indent=0)
