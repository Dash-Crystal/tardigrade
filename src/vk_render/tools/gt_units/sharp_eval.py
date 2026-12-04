"""sharp_eval.py GT_DIR RUN_PNG_DIR [RUN_PNG_DIR...]: texture-detail metrics of renders of the
48-pose GT corpus vs the real CS2 frames, odd / held-out even poses, pose 0 excluded (as
ae_eval.py). Absolute (no gain/bias fit), luminance:

  grad_ratio  mean |Sobel gradient| of the render / of GT   (1 = same edge energy; < 1 blurrier)
  hf_psnr     PSNR of the high-pass images (image - gaussian(sigma=2)) -- detail agreement
  hf_ncc      NCC of the high-pass images -- detail in the same place, scale-free
  ncc         NCC of the luminance images
  psnr        PSNR of the luminance images
GT is resized to the render size with a box filter (area-correct downscale)."""
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

LW = np.array([0.2126, 0.7152, 0.0722])


def lum(img):
    return (np.asarray(img.convert("RGB")).astype(np.float64) / 255 * LW).sum(-1)


def hp(img):
    blur = img.filter(ImageFilter.GaussianBlur(2))
    return lum(img) - lum(blur)


def grad(y):
    gx = y[1:-1, 2:] - y[1:-1, :-2]
    gy = y[2:, 1:-1] - y[:-2, 1:-1]
    return np.hypot(gx, gy).mean()


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def psnr(a, b):
    return 10 * np.log10(1 / max(((a - b) ** 2).mean(), 1e-12))


def score(gt_dir, run):
    rows = []
    for f in sorted(glob.glob(os.path.join(run, "f*.png"))):
        p = int(os.path.basename(f)[1:6])
        g = os.path.join(gt_dir, f"pose{p:05d}.png")
        if p == 0 or not os.path.exists(g):
            continue
        ri = Image.open(f).convert("RGB")
        gi = Image.open(g).convert("RGB").resize(ri.size, Image.BOX)
        yr, yt = lum(ri), lum(gi)
        hr, ht = hp(ri), hp(gi)
        rows.append(dict(pose=p, grad_ratio=grad(yr) / max(grad(yt), 1e-12),
                         hf_psnr=psnr(hr, ht), hf_ncc=ncc(hr, ht), ncc=ncc(yr, yt),
                         psnr=psnr(yr, yt)))
    return rows


def main():
    gt = sys.argv[1]
    keys = ("grad_ratio", "hf_psnr", "hf_ncc", "ncc", "psnr")
    print(f"{'run':34s} {'half':4s} {'n':>3s} " + " ".join(f"{k:>10s}" for k in keys))
    for run in sys.argv[2:]:
        rows = score(gt, run)
        for half, sel in (("odd", 1), ("even", 0)):
            R = [x for x in rows if x["pose"] % 2 == sel]
            if R:
                print(f"{os.path.basename(run.rstrip('/')):34s} {half:4s} {len(R):3d} " +
                      " ".join(f"{np.mean([x[k] for x in R]):10.4f}" for k in keys))


if __name__ == "__main__":
    main()
