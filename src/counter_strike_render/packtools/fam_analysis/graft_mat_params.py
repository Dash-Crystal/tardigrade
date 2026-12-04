#!/usr/bin/env python3
"""Graft each material's real per-layer colour correction and vertex-colour
modes into an existing world pack.

WHY. `ash_to_world.py` ships `face_params` as all-ones ("a constant
gpu_render.py builds itself", ash_to_world.py ~:1313) and never fills the
`vcmode1/vcmode2` ext columns, so every material renders with
color_correct() at identity and COLOR_0 ignored. The .vmat_c files say
otherwise: e.g. materials/de_inferno/tile/inferno_tile_floor_04_blend.vmat
declares g_vTextureColorTint1 = (0.627, 0.169, 0.118) and
g_vTextureColorTint2 = (0.596, 0.180, 0.078) -- the red tile floor that
rendered grey (src/vk_render/FIXES.md #8). The older fast_pack2.py read
exactly these keys (its cc_params()); this restores them for packs built by
the ash_to_world lineage without rebuilding geometry.

WHAT IT WRITES (in place of nothing that existed before):
  mat_params  (M, 15) float32 -- the renderer's face_params layout:
              [0:3] factor (1,1,1), [3:6] tint1, [6] brightness1,
              [7] contrast1, [8] saturation1, [9:12] tint2, [12] brightness2,
              [13] contrast2, [14] saturation2. stages/04_part.py expands it
              per face by face_matid when the pack has no face_params.
  mat_ext vcmode1 / vcmode2 -- g_nVertexColorMode1/2, -1 where absent
              (fast_pack2.py's convention: absent is NOT the same as 0).
  mat_params_src -- provenance string (game dir + build + count).

Defaults per key are the shader-neutral values (tint 1, brightness 1,
contrast 1, saturation 1), exactly fast_pack2.cc_params()'s defaults.

    python3 graft_mat_params.py --game ~/cs2/game --map de_inferno \
        --pack de_inferno.pt --out de_inferno.pt
"""
import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))          # packtools/
from vpk import VPK  # noqa: E402
import kv3v5  # noqa: E402


def _params(d):
    vp = {it.get("m_name"): it.get("m_value") for it in d.get("m_vectorParams") or []}
    fp = {it.get("m_name"): it.get("m_flValue", it.get("m_value"))
          for it in d.get("m_floatParams") or []}
    ip = {it.get("m_name"): it.get("m_nValue", it.get("m_value"))
          for it in d.get("m_intParams") or []}
    return vp, fp, ip


def cc_params(vp, fp, suffix):
    """fast_pack2.cc_params(), reading the compiled .vmat_c instead of VRF json."""
    tint = list((vp.get(f"g_vTextureColorTint{suffix}") or [1, 1, 1, 1])[:3])
    return tint + [float(fp.get(f"g_fTextureColorBrightness{suffix}", 1.0)),
                   float(fp.get(f"g_fTextureColorContrast{suffix}", 1.0)),
                   float(fp.get(f"g_fTextureColorSaturation{suffix}", 1.0))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, help="depot game/ root")
    ap.add_argument("--map", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    vpks = [VPK(os.path.join(a.game, "csgo", "maps", a.map + ".vpk")),
            VPK(os.path.join(a.game, "csgo", "pak01_dir.vpk"))]
    pk = torch.load(a.pack, map_location="cpu", weights_only=False)
    paths = pk["mat_paths"]
    keys = list(pk["ext_keys"])
    ext = pk["mat_ext"].clone()
    mp = torch.ones(len(paths), 15, dtype=torch.float32)
    # model tint: (g_bModelTint1, g_bModelTint2, g_flModelTintAmount); the
    # shader multiplies layer N by mix(1, COLOR_0.rgb, amount * gateN)
    # (csgo_glass: `g_tColor.rgb * mix(1, vColor.rgb, g_flModelTintAmount)`,
    # stages/56_alpha_test.py:44). Absent gate = on (the _notint variants
    # are exactly the materials that write 0 on both).
    mt = torch.ones(len(paths), 3, dtype=torch.float32)
    found = changed = 0
    missing = []
    for j, p in enumerate(paths):
        raw = None
        for v in vpks:
            if p + "_c" in v.entries:
                raw = v.read(p + "_c")
                break
        if raw is None:
            missing.append(p)
            continue
        d = kv3v5.parse(kv3v5.block_bytes(raw)["DATA"], strict=False)
        vp, fp, ip = _params(d)
        found += 1
        # Single-layer families declare the un-suffixed name; blend
        # families declare 1/2. Layer 1 takes "1" and falls back to "".
        l1 = cc_params(vp, fp, "1")
        if l1 == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
            l1 = cc_params(vp, fp, "")
        row = [1.0, 1.0, 1.0] + l1 + cc_params(vp, fp, "2")
        mp[j] = torch.tensor(row, dtype=torch.float32)
        changed += int(any(abs(x - 1.0) > 1e-6 for x in row))
        for lay in (1, 2):
            ext[j, keys.index(f"vcmode{lay}")] = float(
                ip.get(f"g_nVertexColorMode{lay}", -1))
        mt[j] = torch.tensor([float(ip.get("g_bModelTint1", 1) != 0),
                              float(ip.get("g_bModelTint2", 1) != 0),
                              float(fp.get("g_flModelTintAmount", 1.0))])
    pk["mat_params"] = mp
    pk["mat_mtint"] = mt
    pk["mat_ext"] = ext
    pk["mat_params_src"] = (f"graft_mat_params.py from {a.game} ({found}/{len(paths)} "
                            f"vmat_c read, {changed} non-neutral)")
    torch.save(pk, a.out)
    vm = ext[:, keys.index("vcmode1")]
    print(f"{found}/{len(paths)} materials read, {changed} with non-neutral colour "
          f"correction; vcmode1 counts "
          f"{ {int(k): int((vm == k).sum()) for k in vm.unique()} }; "
          f"model tint off: layer1 {int((mt[:, 0] == 0).sum())} layer2 "
          f"{int((mt[:, 1] == 0).sum())}; "
          f"missing {len(missing)}: {missing[:5]}")


if __name__ == "__main__":
    main()
