"""vkr_render vs the torch production dumps WITH weapons (REFERENCE_DUMPS.md
`inferno_p0_<view>_prodw`), per frame: the final-frame gate on post_blur_u8
and exactness on weapon pixels.

    python src/vk_render/tools/native_prodw_check.py NATIVE_AOV_DIR PRODW_DIR [NOWPN_DIR]

NATIVE_AOV_DIR: `vkr_render BUNDLE --aov-dump DIR` of a bundle exported with the
same argv as the prodw dump (minus --png-dir/--out/--aov-*). PRODW_DIR: the torch
dump with weapons. Weapon pixels: with NOWPN_DIR (torch dump of the same window
WITHOUT weapons), pixels whose `pre_blur_u8` differs between the two dumps;
without it, the union of the dump's `pm_keep_w_<weapon>` masks (raster
orientation; the flip is chosen by overlap with the dump's player pixels,
pre_blur_u8 != post_encode_u8, and printed). Exit 1 if any frame fails the gate or any weapon
pixel differs by more than 1 code.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import parity  # noqa: E402


def _frames(d, key):
    out = []
    for f in sorted(x for x in os.listdir(d) if x.startswith("chunk") and x.endswith(".npz")):
        z = np.load(os.path.join(d, f), mmap_mode="r")
        if key in z.files:
            out.append(np.asarray(z[key]))
    return np.concatenate(out, 0) if out else None


def _keep_mask(d):
    """Union of pm_keep_w_* per frame (B,H,W) over the dump's chunks."""
    out = []
    for f in sorted(x for x in os.listdir(d) if x.startswith("chunk") and x.endswith(".npz")):
        z = np.load(os.path.join(d, f), mmap_mode="r")
        ks = [k for k in z.files if k.startswith("pm_keep_w_")]
        b = np.asarray(z["pre_blur_u8"]).shape[:3] if "pre_blur_u8" in z.files else None
        m = np.zeros(b, bool) if b else None
        for k in ks:
            m |= np.asarray(z[k]).astype(bool)
        if m is not None:
            out.append(m)
    return np.concatenate(out, 0) if out else None


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    nat = _frames(argv[1], "post_blur_u8")
    ref = _frames(argv[2], "post_blur_u8")
    ref_pre = _frames(argv[2], "pre_blur_u8")
    now_pre = _frames(argv[3], "pre_blur_u8") if len(argv) > 3 else None
    keep = None
    if now_pre is None:
        keep = _keep_mask(argv[2])
        ref_enc = _frames(argv[2], "post_encode_u8")
        player = np.any(ref_pre != ref_enc, axis=-1)
        ov = {fl: float((k & player).sum()) / max(float(k.sum()), 1.0)
              for fl, k in (("flipped", keep[:, ::-1]), ("as-is", keep))}
        orient = max(ov, key=ov.get)
        keep = keep[:, ::-1] if orient == "flipped" else keep
        print(f"weapon mask from pm_keep_w_*: {orient} (overlap with player "
              f"pixels {ov[orient]:.1%}, other {min(ov.values()):.1%})")
    nat_pre = _frames(argv[1], "pre_blur_u8")
    n = min(len(nat), len(ref))
    bad = 0
    wtot = wexact = 0
    wmax = 0
    for i in range(n):
        g = parity.frame_gate(ref[i][None], nat[i][None])
        wm = (np.any(ref_pre[i] != now_pre[i], axis=-1) if now_pre is not None
              else keep[i] if keep is not None else None)
        line = (f"frame {i}: gate {'PASS' if g['pass'] else 'FAIL'}  "
                f"psnr {g['psnr']:.1f}  frac>4 {g['frac_over_4']:.4%}  "
                f"region {g['max_region_over_16']}")
        if wm is not None and nat_pre is not None:
            d = np.abs(nat_pre[i].astype(np.int16) - ref_pre[i].astype(np.int16)).max(-1)[wm]
            wtot += int(wm.sum())
            wexact += int((d == 0).sum())
            wmax = max(wmax, int(d.max()) if d.size else 0)
            line += f"  weapon px {int(wm.sum())} exact {int((d == 0).sum())} max|d| {int(d.max()) if d.size else 0}"
        print(line)
        bad += not g["pass"]
    print(f"{n - bad}/{n} frames pass; weapon px {wtot}, exact "
          f"{wexact / max(wtot, 1):.4%}, max|d| {wmax}")
    return 1 if bad or wmax > 1 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
