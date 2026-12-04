"""vkr_render (C++) AOVs vs the Python-driven Vulkan passes on the same run.

    python src/vk_render/tools/native_vs_pyvk.py NATIVE_AOV_DIR VKCHECK_DIR [--torch]

NATIVE_AOV_DIR: `vkr_render BUNDLE --aov-dump DIR` (chunkNNNN.npz per call).
VKCHECK_DIR: `VKR_CHECK_SAVE=DIR VKR_CHECK_SAVE_ALWAYS=1` of a `--backend vulkan --vk-check` run of the
same window (vkcheckNNNN.npz holding `got:NAME` = Python-vkr AOVs and
`ref:NAME` = torch AOVs). Per AOV name present on both sides: number of
elements that differ and max |d|. `--torch` compares against `ref:` instead.
Exit 1 when any compared AOV differs (bit-exactness gate), unless --torch.
"""
import os
import sys

import numpy as np


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    nat, chk = argv[1], argv[2]
    side = "ref:" if "--torch" in argv else "got:"
    files = sorted(f for f in os.listdir(chk) if f.startswith("vkcheck"))
    agg = {}
    for f in files:
        k = int(f[len("vkcheck"):-4])
        p = os.path.join(nat, f"chunk{k:04d}.npz")
        if not os.path.exists(p):
            continue
        c = np.load(os.path.join(chk, f), mmap_mode="r")
        n = np.load(p, mmap_mode="r")
        for key in c.files:
            if not key.startswith(side):
                continue
            name = key[len(side):]
            if name not in n.files or name == "frame":
                continue
            a, b = np.asarray(c[key]), np.asarray(n[name])
            if a.shape != b.shape:
                if a.size == b.size:
                    b = b.reshape(a.shape)
                else:
                    agg.setdefault(name, [0, 0, 0.0, f"shape {a.shape} vs {b.shape}"])
                    continue
            if a.dtype.kind == "f":
                bad = (a != b) & ~(np.isnan(a) & np.isnan(b))
                d = float(np.abs(a.astype(np.float64) - b.astype(np.float64))[bad].max()) if bad.any() else 0.0
            else:
                bad = a != b
                d = float(np.abs(a.astype(np.int64) - b.astype(np.int64)).max()) if bad.any() else 0.0
            r = agg.setdefault(name, [0, 0, 0.0, ""])
            r[0] += int(bad.sum())
            r[1] += a.size
            r[2] = max(r[2], d)
    nbad = 0
    for name, (nd, n, mx, err) in agg.items():
        if err:
            print(f"{name:20s} {err}")
            nbad += 1
            continue
        print(f"{name:20s} ndiff {nd:10d} / {n:10d}  max|d| {mx:.4g}")
        nbad += nd > 0
    print(f"{len(agg) - nbad}/{len(agg)} AOVs identical ({'torch' if side == 'ref:' else 'python vkr'} "
          f"vs vkr_render, {len(files)} batches)")
    return 1 if (nbad and side == "got:") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
