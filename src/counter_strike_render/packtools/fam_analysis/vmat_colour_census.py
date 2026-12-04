#!/usr/bin/env python3
"""Census of the colour-correction inputs every material of a world pack
declares, read from the compiled .vmat_c files (no defaults invented).

For each material: shader, per-layer g_vTextureColorTint / Contrast /
Saturation / Brightness, g_nColorCorrectionMode, g_bModelTint,
g_flModelTintAmount, g_nVertexColorMode, and every texture parameter whose
name mentions Tint/Height/Mask (the tint mask is compiled into the green
channel of the height texture -- csgo_environment features.vcs texture
channel processor `TextureTintMask1 -> channel 1`, consumed as
`texture(g_tHeight..).y` at csgo_environment_ps_shaderquality1.glsl:567).

    python3 vmat_colour_census.py --game GAME --map de_inferno --pack de_inferno.pt
"""
import argparse
import collections
import json
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from vpk import VPK  # noqa: E402
import kv3v5  # noqa: E402


def params(d):
    vp = {it.get("m_name"): it.get("m_value") for it in d.get("m_vectorParams") or []}
    fp = {it.get("m_name"): it.get("m_flValue", it.get("m_value")) for it in d.get("m_floatParams") or []}
    ip = {it.get("m_name"): it.get("m_nValue", it.get("m_value")) for it in d.get("m_intParams") or []}
    tp = {it.get("m_name"): it.get("m_pValue", it.get("m_value")) for it in d.get("m_textureParams") or []}
    return vp, fp, ip, tp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", default=None, help="write the per-material table as JSON")
    a = ap.parse_args(argv)
    vpks = [VPK(os.path.join(a.game, "csgo", "maps", a.map + ".vpk")),
            VPK(os.path.join(a.game, "csgo", "pak01_dir.vpk"))]
    pk = torch.load(a.pack, map_location="cpu", weights_only=False)
    rows, missing = [], []
    for p in pk["mat_paths"]:
        raw = None
        for v in vpks:
            if p + "_c" in v.entries:
                try:
                    raw = v.read(p + "_c")
                except OSError as e:
                    missing.append(f"{p}: {e}")
                break
        if raw is None:
            if not any(m.startswith(p) for m in missing):
                missing.append(p)
            rows.append(None)
            continue
        d = kv3v5.parse(kv3v5.block_bytes(raw)["DATA"], strict=False)
        vp, fp, ip, tp = params(d)
        keep = lambda k: any(s in k for s in (  # noqa: E731
            "TextureColor", "ColorCorrection", "ModelTint", "VertexColor",
            "TintMask", "ColorTint"))
        rows.append({
            "path": p, "shader": d.get("m_shaderName"),
            "vec": {k: v for k, v in vp.items() if keep(k)},
            "flt": {k: v for k, v in fp.items() if keep(k)},
            "int": {k: v for k, v in ip.items() if keep(k)},
            "tex": {k: v for k, v in tp.items() if any(s in k for s in ("Tint", "Height", "Mask", "Color"))},
        })
    sh = collections.Counter(r["shader"] for r in rows if r)
    print(f"{sum(r is not None for r in rows)}/{len(rows)} materials read; shaders: {dict(sh)}")
    modes = collections.Counter((r["int"].get("g_nColorCorrectionMode1"), r["int"].get("g_nColorCorrectionMode2"))
                                for r in rows if r)
    print("g_nColorCorrectionMode (1,2):", dict(modes))
    texkeys = collections.Counter(k for r in rows if r for k in r["tex"])
    print("texture params seen:", dict(texkeys))
    nonneutral = [r for r in rows if r and any(
        (k.startswith("g_vTextureColorTint") and list(v)[:3] != [1.0, 1.0, 1.0]) for k, v in r["vec"].items())]
    print(f"materials with non-white g_vTextureColorTint*: {len(nonneutral)}")
    for r in nonneutral[:8]:
        print("  ", r["path"], r["shader"], r["vec"], r["flt"], r["int"])
    print("missing:", len(missing), missing[:5])
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
