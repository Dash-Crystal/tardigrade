"""perpose.py: per-pose ours/GT radiance ratio (e=1, decompiled chain, sRGB display) by region from the small
out/s<pose>.npz files, plus GT mean display luminance per pose (does the factor track scene brightness, as an
auto-exposure would, or is it constant?)."""
import glob
import re
import numpy as np
from PIL import Image

A, B, C, D, E, F, W = 0.15, 0.5, 0.1, 0.2, 0.02, 0.3, 4.0


def hable(x):
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


xs = np.linspace(0, 64, 200001)
curve = hable(xs) / hable(W)
LW = np.array([0.2126, 0.7152, 0.0722])


def srgb_dec(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


rows = []
for f in sorted(glob.glob("out/s*.npz"), key=lambda s: int(re.findall(r"\d+", s)[-1])):
    p = int(re.findall(r"\d+", f)[-1])
    d = np.load(f)
    g = np.asarray(Image.open(f"/home/user/tardigrade-render/gt/gtq/caps/preset3/pose{p:05d}.png")
                   .convert("RGB").resize((960, 540), Image.BILINEAR)).astype(np.float64) / 255
    xg = (np.interp(srgb_dec(g), curve, xs) / 2.8 * LW).sum(-1)
    lo = (d["scene"].astype(np.float64) * LW).sum(-1)
    fg = d["fg"]
    ok = (g.max(-1) < 0.97) & (g.min(-1) > 0.03)
    r = lo / np.maximum(xg, 1e-6)
    dl = d["direct"]
    out = {"pose": p, "gt_mean_lum": float((g * LW).sum(-1).mean()),
           "sky_frac": float((~fg).mean())}
    for name, m in (("all", ok), ("sky", ok & ~fg), ("sunlit", ok & fg & (dl > np.percentile(dl[fg], 70))),
                    ("baked", ok & fg & (dl <= 1e-4))):
        out[name] = float(np.median(r[m])) if m.sum() > 300 else float("nan")
        out[name + "_n"] = int(m.sum())
    rows.append(out)
print(f"{'pose':>4} {'GTlum':>6} {'sky%':>5} {'all':>6} {'sky':>6} {'sunlit':>7} {'baked':>6}")
for o in rows:
    print(f"{o['pose']:4d} {o['gt_mean_lum']:6.3f} {100*o['sky_frac']:5.1f} {o['all']:6.3f} {o['sky']:6.3f} "
          f"{o['sunlit']:7.3f} {o['baked']:6.3f}")
a = np.array([o["all"] for o in rows])
print(f"ALL poses: median {np.nanmedian(a):.3f}, min {np.nanmin(a):.3f}, max {np.nanmax(a):.3f}")
gl = np.array([o["gt_mean_lum"] for o in rows])
print(f"corr(GT mean lum, ratio) = {np.corrcoef(gl, a)[0, 1]:.3f}")
