#!/usr/bin/env python3
"""Bit-exactness of the C++ animation chain (native/anim_core.hpp) against the
torch renderer's own functions.

    python anim_ref_check.py CONTENT_ROOT anim_ref.so [--n-t 6]

Compares, per stage, on every clip of pm_bundles/agents.clips.pt that has a
block for the clip set's skeleton:
(keyframes are sampled by anim_script.sample_block itself -- the exporter
ships those samples -- so the chain starts at compose)
  compose         vs skin_anim.compose_model_space
  palette         vs skin_anim.bone_transforms, both team bundles
  socket          vs pm_weapon_geom's transform (wpn socket, weapon_offset root)
Prints mismatch counts and max ulp per stage; exit 1 on any mismatch.
"""
import argparse
import ctypes
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "counter_strike_render"))
import anim_script as _anim   # noqa: E402
import skin_anim as _skin     # noqa: E402

F32P = np.ctypeslib.ndpointer(np.float32, flags="C")
F64P = np.ctypeslib.ndpointer(np.float64, flags="C")
I32P = np.ctypeslib.ndpointer(np.int32, flags="C")


def ulp32(a, b):
    a = np.ascontiguousarray(a, np.float32).view(np.int32).astype(np.int64)
    b = np.ascontiguousarray(b, np.float32).view(np.int32).astype(np.int64)
    return np.abs(a - b)


def ulp64(a, b):
    a = np.ascontiguousarray(a, np.float64).view(np.int64)
    b = np.ascontiguousarray(b, np.float64).view(np.int64)
    return np.abs(a.astype(object) - b.astype(object)).astype(np.float64) if a.size else np.zeros(0)


def report(name, d):
    bad = int((d != 0).sum())
    print(f"{name:14s} {bad:9d} mismatched of {d.size:10d}  max ulp {float(d.max()) if d.size else 0:g}")
    return bad


def palette_map(skin, ids):
    pal = list(skin["palette"])
    pidx = {nm: i for i, nm in enumerate(pal)}
    anc = skin.get("palette_ancestors") or [[]] * len(pal)
    m = []
    for i, name in enumerate(pal):
        if name in ids:
            m.append(ids.index(name))
            continue
        chain = [c for c in (anc[i] or []) if c in ids and c in pidx]
        m.append(-(pidx[chain[0]]) - 2 if chain else -1)
    return np.asarray(m, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("content")
    ap.add_argument("lib")
    ap.add_argument("--n-t", type=int, default=6)
    a = ap.parse_args()
    L = ctypes.CDLL(os.path.abspath(a.lib))
    L.ar_compose.argtypes = [I32P, ctypes.c_int, F32P, F32P, F64P, F64P]
    L.ar_palette.argtypes = [I32P, ctypes.c_int, F32P, F32P, F64P, F64P, ctypes.c_int, F64P, F64P]
    L.ar_socket.argtypes = [F64P, F64P, F32P, F32P, F64P, F64P]
    torch.set_num_threads(1)
    bad = 0
    rng = np.random.default_rng(0)

    cs = torch.load(os.path.join(a.content, "pm_bundles", "agents.clips.pt"),
                    map_location="cpu", weights_only=False)
    skel = cs["skeleton"]
    teams = {k: torch.load(os.path.join(a.content, "pm_bundles", f"{k}.pt"),
                           map_location="cpu", weights_only=False) for k in ("ct", "t")}
    wpn = None
    wdir = os.path.join(a.content, "weapons")
    if os.path.isdir(wdir):
        for nm in ("glock", "ak47", "usp_silencer", "c4"):
            p = os.path.join(wdir, f"{nm}.pt")
            if os.path.exists(p):
                wpn = torch.load(p, map_location="cpu", weights_only=False)
                break
    dcomp, dpal, dsock = [], [], []
    nclip = 0
    seen = set()
    for ev, clips in cs["events"].items():
        for clip in clips:
            if clip["clip"] in seen:
                continue
            seen.add(clip["clip"])
            blk = _skin.block_for(clip, skel)
            if blk is None:
                continue
            nclip += 1
            dur = float(clip["duration"])
            nt = int(blk["t"].shape[1])
            par = np.asarray([int(p) for p in blk["parents"]], np.int32)
            ts = [0.0, dur, dur * 2.37] + list(rng.uniform(0, max(dur, 1e-3) * 1.2, a.n_t))
            for tsec in ts:
                rt, rq, _ = _anim.sample_block(blk, float(tsec), clip["duration"], clip["frames"])
                rt = np.asarray(rt, np.float32)
                rq = np.asarray(rq, np.float32)
                mt, mq = _skin.compose_model_space(blk["parents"], rt.astype(np.float64),
                                                   rq.astype(np.float64))
                cmt = np.empty((nt, 3), np.float64)
                cmq = np.empty((nt, 4), np.float64)
                L.ar_compose(par, nt, rt, rq, cmt, cmq)
                dcomp.append(np.concatenate([ulp64(mt, cmt).ravel(), ulp64(mq, cmq).ravel()]))
                for tb in teams.values():
                    skin = tb["skin"]
                    bt = skin["bind_t"].numpy().astype(np.float32)
                    bq = skin["bind_q"].numpy().astype(np.float32)
                    xq, xt, _rep = _skin.bone_transforms(
                        skin["palette"], bt.astype(np.float64), bq.astype(np.float64),
                        blk["bone_ids"], mt, mq, palette_ancestors=skin.get("palette_ancestors"))
                    m = palette_map(skin, list(blk["bone_ids"]))
                    n = len(m)
                    cxq = np.empty((n, 4), np.float64)
                    cxt = np.empty((n, 3), np.float64)
                    L.ar_palette(m, n, np.ascontiguousarray(bt), np.ascontiguousarray(bq),
                                 np.ascontiguousarray(mt), np.ascontiguousarray(mq), nt, cxq, cxt)
                    dpal.append(np.concatenate([ulp64(xq, cxq).ravel(), ulp64(xt, cxt).ravel()]))
                wi = _anim.bone_track(blk, "wpn")
                if wpn is not None and wi is not None:
                    pal = list(wpn["skin"]["palette"])
                    ai = pal.index("weapon_offset")
                    bt = wpn["skin"]["bind_t"][ai].numpy().astype(np.float32)
                    bq = wpn["skin"]["bind_q"][ai].numpy().astype(np.float32)
                    iq = _skin.qinv(bq.astype(np.float64))
                    rxq = _skin.qmul(mq[wi], iq)
                    rxt = mt[wi] + _skin.qrot(mq[wi], -_skin.qrot(iq, bt.astype(np.float64)))
                    cxq = np.empty(4, np.float64)
                    cxt = np.empty(3, np.float64)
                    L.ar_socket(np.ascontiguousarray(mq[wi]), np.ascontiguousarray(mt[wi]),
                                np.ascontiguousarray(bt), np.ascontiguousarray(bq), cxq, cxt)
                    dsock.append(np.concatenate([ulp64(rxq, cxq), ulp64(rxt, cxt)]))
    print(f"clips with a {skel} block: {nclip}")
    bad += report("compose", np.concatenate(dcomp))
    bad += report("palette", np.concatenate(dpal))
    if dsock:
        bad += report("socket", np.concatenate(dsock))
    print("RESULT", "EXACT" if bad == 0 else "MISMATCH")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
