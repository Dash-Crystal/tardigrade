#!/usr/bin/env python3
"""GPU skinning (pm_skin.comp) vs torch's CPU poses, vertex by vertex.

    python skin_check.py BUNDLE_GPU BUNDLE_STACKS AOV_DIR

BUNDLE_GPU    exported normally (players.mode gpu-skin)
BUNDLE_STACKS the same run exported with --export-pose-stacks (CPU pose
              stacks: pm_pose_arrays' own float32 output)
AOV_DIR       vkr_render BUNDLE_GPU --aov-dump AOV_DIR with VKR_SKIN_DUMP=1
              (records pm_skin_{aids,P,N,T}_c<chunk>_d<draw>)

The two bundles' instance tables are row-aligned (same walk), so each anim
id maps to the CPU pose id of the same instance. Reports, per field, the
float32 values that differ and the max ulp. Exit 1 on any difference.
"""
import glob
import json
import os
import sys

import numpy as np


def load(root, rel):
    return np.load(os.path.join(root, rel), mmap_mode="r")


def main():
    bg, bs, aov = sys.argv[1:4]
    mg = json.load(open(os.path.join(bg, "manifest.json")))
    ms = json.load(open(os.path.join(bs, "manifest.json")))
    assert mg["players"].get("mode") == "gpu-skin", "first bundle must be gpu-skin"
    ii_g = load(bg, "sched/pm_inst_i.npy")
    ii_s = load(bs, "sched/pm_inst_i.npy")
    if ii_g.shape != ii_s.shape or not np.array_equal(ii_g[:, [0, 1, 2, 4, 5]], ii_s[:, [0, 1, 2, 4, 5]]):
        sys.exit("instance tables are not row-aligned -- not the same walk")
    draws = load(bg, "sched/pm_draws.npy")
    a2p = {}
    for rg, rs in zip(ii_g, ii_s):
        bi = int(draws[rg[1]][2])
        k = (bi, int(rg[3]))
        if a2p.setdefault(k, int(rs[3])) != int(rs[3]):
            sys.exit(f"anim {k} maps to two CPU poses -- simulation diverged")
    stacks = {}
    for bi, B in enumerate(ms["players"]["bundles"]):
        stacks[bi] = [load(bs, B["poses"][w]) for w in ("pos", "nrm", "tan")]
    nv = {bi: B["nv"] for bi, B in enumerate(mg["players"]["bundles"])}
    bad = {"P": 0, "N": 0, "T": 0}
    tot = {"P": 0, "N": 0, "T": 0}
    mx = {"P": 0, "N": 0, "T": 0}
    nposes = 0
    for f in sorted(glob.glob(os.path.join(aov, "chunk*.npz"))):
        z = np.load(f)
        for key in z.files:
            if not key.startswith("pm_skin_aids_"):
                continue
            tag = key[len("pm_skin_aids_"):]
            d = int(tag.split("_d")[1])
            bi = int(draws[d][2])
            aids = z[key]
            for w, fld in enumerate("PNT"):
                st = z[f"pm_skin_{fld}_{tag}"].reshape(-1, nv[bi], 3)
                for sl, aid in enumerate(aids):
                    pid = a2p.get((bi, int(aid) + 1)) if sl else 0
                    if pid is None:
                        continue
                    ref = np.asarray(stacks[bi][w][pid], np.float32)
                    got = st[sl].astype(np.float32)
                    u = np.abs(ref.view(np.int32).astype(np.int64) - got.view(np.int32).astype(np.int64))
                    neq = ref.view(np.uint32) != got.view(np.uint32)
                    bad[fld] += int(neq.sum())
                    tot[fld] += ref.size
                    mx[fld] = max(mx[fld], int(u[neq].max()) if neq.any() else 0)
                    if w == 0 and sl:
                        nposes += 1
    for fld in "PNT":
        print(f"{fld}: {bad[fld]} of {tot[fld]} float32 values differ, max ulp {mx[fld]}")
    print(f"skinned poses compared: {nposes}")
    print("RESULT", "EXACT" if not any(bad.values()) else "MISMATCH")
    sys.exit(1 if any(bad.values()) else 0)


if __name__ == "__main__":
    main()
