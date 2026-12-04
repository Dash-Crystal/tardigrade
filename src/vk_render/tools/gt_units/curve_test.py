"""curve_test.py DUMP:POSE ...: is ours/GT a pure scale (constant over display level) or a transfer-curve
mismatch (varies with level)? Inverts GT under two display readings of the post chain:
  srgb : display = sRGB_encode(Hable(2.8*e*x)/F(W))      (post_process r0_m0 writing to a UNORM target)
  lin  : display = Hable(2.8*e*x)/F(W)                   (shader output decoded again by an _SRGB -> UNORM blit)
and reports the median ratio per display-level bin, separately for sky and geometry."""
import sys
import numpy as np
from PIL import Image

A, B, C, D, E, F, W = 0.15, 0.5, 0.1, 0.2, 0.02, 0.3, 4.0


def hable(x):
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


xs = np.linspace(0, 64, 400001)
curve = hable(xs) / hable(W)
LW = np.array([0.2126, 0.7152, 0.0722])


def srgb_dec(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def inv(c, mode):
    lin = srgb_dec(c) if mode == "srgb" else c
    return np.interp(lin, curve, xs) / 2.8


def main():
    bins = [0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
    acc = {(m, r): [[] for _ in bins[:-1]] for m in ("srgb", "lin") for r in ("sky", "geo")}
    for arg in sys.argv[1:]:
        dump, pose = arg.split(":")
        d = np.load(f"{dump}/chunk0000.npz", mmap_mode="r")
        g = np.asarray(Image.open(f"/home/user/tardigrade-render/gt/gtq/caps/preset3/pose{int(pose):05d}.png")
                       .convert("RGB").resize((960, 540), Image.BILINEAR)).astype(np.float64) / 255
        fg = np.asarray(d["rast_o"][0])[::-1][..., 3] > 0
        scene = np.asarray(d["scene_rgb"][0]).astype(np.float64)[..., :3]
        lo = (scene * LW).sum(-1)
        glum = (g * LW).sum(-1)
        for m in ("srgb", "lin"):
            lg = (inv(g, m) * LW).sum(-1)
            r = lo / np.maximum(lg, 1e-6)
            for reg, mask in (("sky", ~fg), ("geo", fg)):
                for i in range(len(bins) - 1):
                    sel = mask & (glum >= bins[i]) & (glum < bins[i + 1])
                    acc[(m, reg)][i].append(r[sel])
    for m in ("srgb", "lin"):
        print(f"== display reading: {m}")
        for reg in ("sky", "geo"):
            cells = []
            for i in range(len(bins) - 1):
                v = np.concatenate(acc[(m, reg)][i]) if acc[(m, reg)][i] else np.array([])
                cells.append(f"[{bins[i]:.2f},{bins[i+1]:.2f}) n={v.size:6d} {np.median(v) if v.size > 200 else float('nan'):.3f}")
            print(f"  {reg}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
