"""regions_derived.py LUT GTDIR AOVDIR POSE EXPOSURE: per-region ours/GT radiance ratio under the
DERIVED post chain (FIXES #10, #14, #15), nothing fitted.

GT display -> scene radiance by inverting, in order: the vpost colour-correction LUT (grey axis,
32^3 [b][g][r] RGBA8, applied last), sRGB, Hable/F(W) (vpost .15/.5/.1/.2/.02/.3, W 4), the fixed
x2.8 and the engine exposure s of that frame (ENGINE-EXPOSURE log line); sky pixels are divided by
s once more because sky_vulkan_50_ps writes them pre-exposed (#14). Ours = the stored pre-post
scene radiance AOV `scene_rgb` of the same pose. Regions from our own AOVs: sky = no world raster,
sun-lit = direct luminance > 1e-3, baked-only = world pixels with no direct light.
Ratios are medians of per-pixel luminance ratios ours/GT (1.0 = engine-equal)."""
import sys

import numpy as np
from PIL import Image

A, B, C, D, E, F, W = 0.15, 0.5, 0.1, 0.2, 0.02, 0.3, 4.0
LW = np.array([0.2126, 0.7152, 0.0722])


def hable(x):
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


def srgb_dec(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main():
    lut_path, gt_dir, aov_dir, pose, s = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
    lut = np.load(lut_path).astype(np.float64)
    if lut.max() > 1.5:
        lut = lut / 255.0
    n = lut.shape[0]
    grey_in = np.arange(n) / (n - 1)
    grey_out = np.array([lut[i, i, i, :3].mean() for i in range(n)])
    xs = np.linspace(0, 64, 400001)
    curve = hable(xs) / hable(W)

    def inv(c):
        c = np.interp(c, grey_out, grey_in)          # undo the LUT (grey axis)
        return np.interp(srgb_dec(c), curve, xs) / (2.8 * s)

    d = np.load(f"{aov_dir}/chunk0000.npz", mmap_mode="r")
    ours = np.asarray(d["scene_rgb"][0]).astype(np.float64)[..., :3]
    h, w = ours.shape[:2]

    def top(a):
        return np.asarray(a[0])[::-1]
    fg = top(d["rast_o"])[..., 3] > 0
    dr = top(d["direct"]).astype(np.float64)
    dr = (dr[..., :3] * LW).sum(-1) if dr.ndim == 3 else dr
    gt = np.asarray(Image.open(f"{gt_dir}/pose{pose:05d}.png").convert("RGB").resize((w, h), Image.BILINEAR)) / 255.0
    g = (inv(gt) * LW).sum(-1)
    o = (ours * LW).sum(-1)
    sky = ~fg
    g_sky = np.where(sky, g / s, g)                  # sky reached post already x s (pre-exposed)
    regions = {"sky": sky, "sun-lit": fg & (dr > 1e-3), "baked-only": fg & (dr <= 1e-3)}
    print(f"pose {pose} s {s:.4f}")
    for k, m in regions.items():
        ok = m & (g_sky > 1e-4) & (o > 1e-4) & (gt.max(-1) < 0.98)
        if ok.sum() < 50:
            print(f"  {k:11s} n={int(ok.sum()):7d}  (too few)")
            continue
        r = o[ok] / g_sky[ok]
        q = np.percentile(r, [25, 50, 75])
        print(f"  {k:11s} n={int(ok.sum()):7d}  ours/GT median {q[1]:.3f}  IQR {q[0]:.3f}-{q[2]:.3f}")


if __name__ == "__main__":
    main()
