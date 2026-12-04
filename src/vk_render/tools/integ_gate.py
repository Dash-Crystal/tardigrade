"""Frame gate of native PNG runs against a torch reference PNG set.

    python src/vk_render/tools/integ_gate.py REF_PNG_DIR RUN_DIR [RUN_DIR ...]

Frames are paired in sorted order (f%05d.png on both sides for a single-camera
bundle). Prints parity.frame_gate per frame plus max |d|; exits 1 if any fails.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import parity  # noqa: E402


def main(argv):
    ref = sorted(glob.glob(os.path.join(argv[0], "f*.png")))
    bad = 0
    for run in argv[1:]:
        got = sorted(glob.glob(os.path.join(run, "**", "*.png"), recursive=True))
        print(f"{run}: {len(ref)} ref, {len(got)} got")
        if len(got) != len(ref):
            bad += 1
        for r, g in zip(ref, got):
            a = np.asarray(Image.open(r))
            b = np.asarray(Image.open(g))
            res = parity.frame_gate(a, b)
            d = int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())
            ok = res.get("pass", False) if isinstance(res, dict) else bool(res)
            bad += 0 if ok else 1
            info = {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in (res.items() if isinstance(res, dict) else [])}
            print(f"  {os.path.basename(r)} vs {os.path.basename(g)} max={d} {info}")
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
