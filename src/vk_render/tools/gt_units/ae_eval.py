"""ae_eval.py GT_DIR RUN_PNG_DIR [RUN_PNG_DIR...]: absolute (no gain/bias fit) display-space
metrics of renders of the 48-pose GT corpus against the real CS2 frames, odd (fit) / even (held
out) poses, pose 0 excluded (it was captured before the controller settled; FIXES #7/#8).
PNGs are f%05d.png (row = pose); GT is pose%05d.png, resized to the render size."""
import glob
import os
import sys

import numpy as np
from PIL import Image

LW = np.array([0.2126, 0.7152, 0.0722])


def srgb_dec(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(c):
    lin = srgb_dec(c)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def score(gt_dir, run):
    rows = []
    for f in sorted(glob.glob(os.path.join(run, "f*.png"))):
        p = int(os.path.basename(f)[1:6])
        g = os.path.join(gt_dir, f"pose{p:05d}.png")
        if p == 0 or not os.path.exists(g):
            continue
        r = np.asarray(Image.open(f).convert("RGB")).astype(np.float64) / 255
        t = np.asarray(Image.open(g).convert("RGB").resize(r.shape[1::-1], Image.BILINEAR)
                       ).astype(np.float64) / 255
        yr, yt = (r * LW).sum(-1), (t * LW).sum(-1)
        mse = ((yr - yt) ** 2).mean()
        la, lb = lab(r), lab(t)
        rows.append(dict(pose=p, psnr=10 * np.log10(1 / max(mse, 1e-12)),
                         bias=255 * (yr.mean() - yt.mean()),
                         dE=np.linalg.norm(la - lb, axis=-1).mean(),
                         dEab=np.linalg.norm(la[..., 1:] - lb[..., 1:], axis=-1).mean(),
                         chroma=np.linalg.norm(la[..., 1:], axis=-1).mean(),
                         chroma_gt=np.linalg.norm(lb[..., 1:], axis=-1).mean()))
    return rows


def main():
    gt = sys.argv[1]
    print(f"{'run':34s} {'half':4s} {'n':>3s} {'PSNR':>6s} {'bias':>6s} {'dE76':>6s} "
          f"{'dEab':>5s} {'chroma':>6s} (GT)")
    for run in sys.argv[2:]:
        rows = score(gt, run)
        for half, sel in (("odd", 1), ("even", 0)):
            R = [x for x in rows if x["pose"] % 2 == sel]
            if not R:
                continue
            m = {k: np.mean([x[k] for x in R]) for k in R[0] if k != "pose"}
            print(f"{os.path.basename(run.rstrip('/')):34s} {half:4s} {len(R):3d} {m['psnr']:6.2f} "
                  f"{m['bias']:+6.1f} {m['dE']:6.2f} {m['dEab']:5.2f} {m['chroma']:6.2f} "
                  f"({m['chroma_gt']:.2f})")


if __name__ == "__main__":
    main()
