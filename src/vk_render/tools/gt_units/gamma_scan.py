"""gamma_scan.py DUMP:POSE ...: DIAGNOSTIC (not a fit that ships). For display models
display = LUT(sRGB(Hable(2.8 e x)/F(W)))^k, with the real Inferno colour-correction LUT (inferno_cc_lut.npy,
[b][g][r] layout, neutral axis used) and k = r_fullscreen_gamma*0.4545, report per display-level bin the
median ours/GT ratio for geometry and sky. The k for which the ratio is FLAT tells whether the residual is a
transfer-curve difference; the level of the flat ratio is what remains as a pure scale."""
import sys
import numpy as np
from PIL import Image

A, B, C, D, E, F, W = 0.15, 0.5, 0.1, 0.2, 0.02, 0.3, 4.0


def hable(x):
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


xs = np.linspace(0, 64, 200001)
tm = hable(xs) / hable(W)
LW = np.array([0.2126, 0.7152, 0.0722])
lut = np.load("inferno_cc_lut.npy")
n = lut.shape[0]
diag = np.array([lut[i, i, i, 1] for i in range(n)])      # neutral axis, green channel
grid = np.arange(n) / (n - 1)


def srgb_enc(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def forward_curve(k, use_lut):
    d = srgb_enc(tm)
    if use_lut:
        d = np.interp(d, grid, diag)
    return d ** k                                            # display value for scene radiance xs (e=1)


def main():
    pix = []
    for arg in sys.argv[1:]:
        dump, pose = arg.split(":")
        d = np.load(f"{dump}/chunk0000.npz", mmap_mode="r")
        g = np.asarray(Image.open(f"/home/user/tardigrade-render/gt/gtq/caps/preset3/pose{int(pose):05d}.png")
                       .convert("RGB").resize((960, 540), Image.BILINEAR)).astype(np.float64) / 255
        fg = np.asarray(d["rast_o"][0])[::-1][..., 3] > 0
        scene = np.asarray(d["scene_rgb"][0]).astype(np.float64)[..., :3]
        pix.append(((scene * LW).sum(-1).ravel(), (g * LW).sum(-1).ravel(), fg.ravel()))
    lo = np.concatenate([p[0] for p in pix])
    gd = np.concatenate([p[1] for p in pix])
    fg = np.concatenate([p[2] for p in pix])
    bins = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
    for use_lut in (False, True):
        for k in (0.8, 1.0, 1.2, 1.4, 1.6):
            curve = forward_curve(k, use_lut)
            order = np.argsort(curve)
            xg = np.interp(gd, curve[order], xs[order]) / 2.8
            r = lo / np.maximum(xg, 1e-6)
            cells = []
            for reg, m in (("geo", fg), ("sky", ~fg)):
                meds = []
                for i in range(len(bins) - 1):
                    sel = m & (gd >= bins[i]) & (gd < bins[i + 1])
                    meds.append(np.median(r[sel]) if sel.sum() > 300 else np.nan)
                meds = np.array(meds)
                spread = np.nanmax(meds) / np.nanmin(meds)
                cells.append(f"{reg} " + " ".join(f"{v:5.2f}" for v in meds) + f"  max/min {spread:4.2f}")
            print(f"lut={int(use_lut)} k={k:3.1f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
