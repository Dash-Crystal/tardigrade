#!/usr/bin/env python3
"""Map entity lump + sky material -> <map>.sky_params.json: the sky radiance scale the engine applies.

DERIVED (FIXES #16), from files only:
  * libclient C_EnvSky (schema: m_vTintColor +0xf49, m_flBrightnessScale +0xf54): the code at
    0xdfdd35-0xdfdf9b converts the 0-255 tint to linear (sRGB EOTF, 0x230d380) and, when
    brightnessscale > 0, multiplies it in; 0xdfe1e3-0xdfe1fa stores the vec3 on the sky scene object
    (+0xd8), and libscenesystem CSceneSkyBoxObject's draw (0x335ae0-0x335b76) writes it into the
    draw's render attributes (token 0x99e6002a, w = 0).
  * the sky material (sky.vfx) carries g_flBrightnessExposureBias / g_flRenderOnlyExposureBias; the
    engine applies them as 2^x each (V_powf(2.0, .), libclient 0xda2efe-0xda2f2e).
  scale = 2^BrightnessExposureBias * 2^RenderOnlyExposureBias * linear(tint) * brightnessscale
On de_inferno: 2^1 * 2^0 * (1,1,1) * 0.5 = 1.0 (achromatic). The active env_sky is the one with
StartDisabled false (the visible MAT sky; the LIGHT sky is a disabled bake source).

  sky_params_extract.py --ents default_ents.vents_c --vmat <skyname>.vmat_c --map de_inferno --out X.json
(both files are the compiled resources, read from the map VPK / pak01 by the caller).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv3v5 as kv3                                   # noqa: E402
from light_environment_extract import _blocks, _walk  # noqa: E402


def srgb_eotf(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _data(path):
    b = open(path, "rb").read()
    off, size = _blocks(b)["DATA"]
    return kv3.parse(bytes(b[off:off + size]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ents", required=True)
    ap.add_argument("--vmat", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ents = [n for n in _walk(_data(a.ents)) if isinstance(n, dict) and n.get("classname") == "env_sky"]
    live = [e for e in ents if not e.get("StartDisabled", False)]
    if len(live) != 1:
        raise SystemExit(f"REFUSED: expected exactly one enabled env_sky, found {len(live)}")
    sky = live[0]
    mat = _data(a.vmat)
    fp = {p["m_name"]: p["m_flValue"] for p in mat.get("m_floatParams", [])}
    b1 = float(fp.get("g_flBrightnessExposureBias", 0.0))
    b2 = float(fp.get("g_flRenderOnlyExposureBias", 0.0))
    bs = float(sky.get("brightnessscale", 1.0))
    tint = [srgb_eotf(float(c) / 255.0) for c in sky.get("tint_color", [255, 255, 255])[:3]]
    k = (2.0 ** b1) * (2.0 ** b2) * (bs if bs > 0 else 1.0)
    out = {"schema": "iji/sky-params/v1", "map": a.map, "skyname": sky.get("skyname"),
           "brightnessscale": bs, "tint_color": sky.get("tint_color"),
           "g_flBrightnessExposureBias": b1, "g_flRenderOnlyExposureBias": b2,
           "scale_rgb": [k * t for t in tint],
           "derivation": "2^BrightnessExposureBias * 2^RenderOnlyExposureBias * sRGB_EOTF(tint/255) * brightnessscale (FIXES #16)"}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
