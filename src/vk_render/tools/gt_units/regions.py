"""regions.py DUMPDIR POSE [CAPTAG]: invert CS2's post chain (decompiled post_process_vulkan_50_ps r0_m0:
out = pow(sRGB(Hable(min(2.8*e*x, m7)) * m8), r_fullscreen_gamma*0.4545), gamma default 2.2 -> exponent 1)
on GT pixels and compare with our linear scene radiance per REGION: sky / baked-only / sun-lit."""
import sys
import numpy as np
from PIL import Image

A, B, C, D, E, F, W = 0.15, 0.5, 0.1, 0.2, 0.02, 0.3, 4.0


def hable(x):
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


FW = hable(W)
xs = np.linspace(0, 64, 400001)
curve = hable(xs) / FW


def srgb_dec(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def inv(c8, e=1.0):
    """display value in [0,1] -> scene radiance at exposure e."""
    return np.interp(srgb_dec(c8), curve, xs) / (2.8 * e)


LW = np.array([0.2126, 0.7152, 0.0722])


def lum(a):
    return (a * LW).sum(-1)


def top(a):
    """torch AOVs from the rasteriser are bottom-up."""
    return np.asarray(a[0])[::-1]


def main():
    dump, pose = sys.argv[1], int(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else "preset3"
    d = np.load(f"{dump}/chunk0000.npz", mmap_mode="r")
    g = np.asarray(Image.open(f"/home/user/tardigrade-render/gt/gtq/caps/{tag}/pose{pose:05d}.png")
                   .convert("RGB").resize((960, 540), Image.BILINEAR)).astype(np.float64) / 255
    xg = inv(g)
    fg = top(d["rast_o"])[..., 3] > 0
    scene = np.asarray(d["scene_rgb"][0]).astype(np.float64)[..., :3]
    alb = top(d["alb"]).astype(np.float64)[..., :3]
    alb_lin = np.clip(alb, 0, 1) ** 2.2
    direct = top(d["direct"]).astype(np.float64)
    direct = direct[..., :3] if direct.ndim == 3 else np.repeat(direct[..., None], 3, -1)
    baked = top(d["baked"]).astype(np.float64)[..., :3]
    ok = (g.max(-1) < 0.97) & (g.min(-1) > 0.03)

    def rep(name, m, num, den):
        if m.sum() < 200:
            print(f"  {name:12s} px {m.sum():7d}  (too few)")
            return
        r = lum(num)[m] / np.maximum(lum(den)[m], 1e-6)
        print(f"  {name:12s} px {m.sum():7d}  median ours/GT(e=1) {np.median(r):.3f}  "
              f"IQR {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}")

    dl = lum(direct)
    print(f"pose {pose} [{tag}]  fg {fg.mean():.3f}  keys: scene_rgb={scene.shape}")
    rep("sky", ok & ~fg, scene, xg)
    sun_on = fg & (dl > np.percentile(dl[fg], 70))
    sun_off = fg & (dl <= 1e-4)
    rep("sun-lit", ok & sun_on, scene, xg)
    rep("baked-only", ok & sun_off, scene, xg)
    rep("light:baked", ok & sun_off & (alb_lin.min(-1) > 0.02), (direct + baked) * alb_lin, xg)


if __name__ == "__main__":
    main()
