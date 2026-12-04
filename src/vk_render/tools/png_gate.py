#!/usr/bin/env python3
"""Final-frame gate (parity.frame_gate) between two PNG directories.

    python png_gate.py REF_PNG_DIR GOT_PNG_DIR

Pairs f%05d.png by name (the frames vkr_render --png-dir and torch --png-dir
write); prints per-frame PSNR / fraction over tolerance / largest region and
the gate result. Exit 1 if any frame fails or a frame is missing.
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import parity  # noqa: E402


def main():
    ref_d, got_d = sys.argv[1:3]
    names = sorted(f for f in os.listdir(ref_d) if f.endswith(".png"))
    fails = 0
    worst = None
    maxd = 0
    for n in names:
        p = os.path.join(got_d, n)
        if not os.path.exists(p):
            print(f"{n}: MISSING in {got_d}")
            fails += 1
            continue
        a = np.asarray(Image.open(os.path.join(ref_d, n)).convert("RGB"))
        b = np.asarray(Image.open(p).convert("RGB"))
        g = parity.frame_gate(a, b)
        maxd = max(maxd, int(np.abs(a.astype(int) - b.astype(int)).max()))
        ok = bool(g.get("pass", g.get("ok", False))) if isinstance(g, dict) else bool(g)
        fails += 0 if ok else 1
        ps = g.get("psnr") if isinstance(g, dict) else None
        if ps is not None and (worst is None or ps < worst):
            worst = ps
        print(f"{n}: {'PASS' if ok else 'FAIL'} {g}")
    print(f"{len(names) - fails}/{len(names)} PASS, worst PSNR {worst}, max|d| {maxd}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
