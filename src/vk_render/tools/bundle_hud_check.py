"""Check a session bundle's HUD records against the renderer's own hud_apply.

    python src/vk_render/tools/bundle_hud_check.py BUNDLE SESSION_JSON

Executes stages/89_hud.py in a minimal namespace (it needs only SESSION,
torch, json, os, math), then for every agent applies hud_apply to random
uint8 frames in the batches the session sink uses (the call schedule:
sched/calls, agent-contiguous) and compares with the same frames painted
from sched/hud_px + frames/hud_color. Exit 1 on any differing byte.
"""
import json
import math
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import export_bundle as xb  # noqa: E402

STAGE = os.path.join(os.path.dirname(os.path.dirname(_HERE)),
                     "counter_strike_render", "stages", "89_hud.py")


def main(bdir, sess):
    bd = xb.load_bundle(bdir)
    ns = {"SESSION": json.load(open(sess)), "torch": torch, "json": json,
          "os": os, "math": math}
    exec(compile(open(STAGE).read(), STAGE, "exec"), ns)
    w, h = bd.manifest["outputs"]["size"]
    rng = np.random.default_rng(0)
    agent, fidx = bd.frames("agent"), bd.frames("fidx")
    hb, hc, col = (bd.frames("hud_px_begin"), bd.frames("hud_px_count"),
                   bd.frames("hud_color"))
    px = bd.sched("hud_px")
    bad = n = 0
    for b0, nb, *_ in bd.sched("calls").tolist():
        fr = list(range(b0, b0 + nb))           # rows == frames here
        base = rng.integers(0, 256, (nb, h, w, 3), dtype=np.uint8)
        ref = ns["hud_apply"](torch.from_numpy(base.copy()),
                              int(agent[fr[0]]), int(fidx[fr[0]])).numpy()
        got = base.copy()
        for i, f in enumerate(fr):
            p = px[hb[f]:hb[f] + hc[f]]
            got[i, p[:, 0], p[:, 1]] = col[f]
        n += nb
        if not np.array_equal(ref, got):
            bad += nb
            print(f"MISMATCH frames {fr}: {int((ref != got).any(-1).sum())} px")
    print(f"HUD: {n - bad}/{n} frames byte-identical to hud_apply "
          f"({int(hc.sum())} painted px total)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
