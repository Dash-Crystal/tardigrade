#!/usr/bin/env python3
"""Extract a map's post-processing colour-correction volume to `<map>.cc_lut.npy`.

    vpost_extract.py --game GAME_DIR --vpost lighting/postprocessing/<x>/<x>.vpost --out OUT.npy

The vpost is the one the map's MASTER post_processing_volume names (its
`postprocessing` key; de_inferno: lighting/postprocessing/de_inferno_prefab/
de_inferno_prefab.vpost). `m_colorCorrectionVolumeData` is `m_nColorCorrectionVolumeDim`^3
RGBA8 texels; they are written UNCHANGED as uint8 with shape (n, n, n, 4), the layout the
renderer's `--post-cc` loader (stages/30_samplers.py) and `_apply_cc` (stages/72_scope.py,
[B][G][R] indexing, half-texel inset of cs2_post_process_ps.glsl:124) consume.
"""
import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv3v5  # noqa: E402
import vpk as V  # noqa: E402


def read_vpost(game, rel):
    pak = V.VPK(os.path.join(game, "csgo", "pak01_dir.vpk"))
    want = rel.lower()
    want = want if want.endswith("_c") else want + "_c"
    keys = [k for k in pak.entries if k.lower() == want]
    if not keys:
        raise SystemExit(f"REFUSED: {want} not in {game}/csgo/pak01_dir.vpk")
    return pak.read(keys[0])


def cc_volume(raw):
    p = 8 + struct.unpack_from("<I", raw, 8)[0]
    blocks = {}
    for _ in range(struct.unpack_from("<I", raw, 12)[0]):
        nm = raw[p:p + 4].decode(errors="replace")
        o, s = struct.unpack_from("<II", raw, p + 4)
        blocks[nm] = (p + 4 + o, s)
        p += 12
    o, s = blocks["DATA"]
    doc = kv3v5.parse(raw[o:o + s])
    n = int(doc["m_nColorCorrectionVolumeDim"])
    vol = np.frombuffer(bytes(doc["m_colorCorrectionVolumeData"]), np.uint8)
    if vol.size != n * n * n * 4:
        raise SystemExit(f"REFUSED: colour-correction volume has {vol.size} bytes, "
                         f"expected {n}^3 x 4")
    return vol.reshape(n, n, n, 4).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, help="depot game/ root")
    ap.add_argument("--vpost", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vol = cc_volume(read_vpost(a.game, a.vpost))
    np.save(a.out, vol)
    print(f"{a.out}: {vol.shape[0]}^3 RGBA8 colour-correction volume")


if __name__ == "__main__":
    main()
