"""Compare two AOV npz files (e.g. torch dump vs vkr_render --aov-dump) name by
name, in the order of the first file. Prints elements differing, max |d|.

    python src/vk_render/tools/aov_diff.py REF.npz GOT.npz [--names a,b,...] [--tol T]
"""
import sys

import numpy as np


def diff_rows(ref, got, names=None):
    rows = []
    r = np.load(ref, mmap_mode="r")
    g = np.load(got, mmap_mode="r")
    keys = names or [k for k in g.files if k in r.files]
    for k in keys:
        if k not in r.files or k not in g.files:
            continue
        a, b = np.asarray(r[k]), np.asarray(g[k])
        if a.shape != b.shape:
            rows.append((k, str(a.dtype), None, a.size, f"shape {a.shape} vs {b.shape}"))
            continue
        if a.dtype.kind == "f":
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            same_nan = np.isnan(a) & np.isnan(b)
            d[same_nan] = 0
            nd = int(((a != b) & ~same_nan).sum())
            mx = float(np.nanmax(d)) if d.size else 0.0
        else:
            nd = int((a != b).sum())
            mx = float(np.abs(a.astype(np.int64) - b.astype(np.int64)).max()) if a.size else 0.0
        rows.append((k, str(a.dtype), nd, a.size, mx))
    return rows


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    names = None
    for i, a in enumerate(argv):
        if a == "--names":
            names = argv[i + 1].split(",")
    rows = diff_rows(argv[1], argv[2], names)
    bad = 0
    for k, dt, nd, n, mx in rows:
        if nd is None:
            print(f"{k:22s} {dt:8s} {mx}")
            bad += 1
            continue
        print(f"{k:22s} {dt:8s} ndiff {nd:10d} / {n:10d}  max|d| {mx:.4g}")
        bad += nd > 0
    print(f"{len(rows) - bad}/{len(rows)} identical")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
