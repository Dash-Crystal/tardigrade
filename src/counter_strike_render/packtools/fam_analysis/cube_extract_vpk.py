"""Extract a map's baked environment cubemap probe table straight from its VPK.

Same output as cube_extract_fam.py (`<map>.cubeprobes.pt`, consumed by the
renderer's --cube-probes), but read from the compiled resources instead of
Source2Viewer-CLI text dumps, which this host does not have:

  * SH radiance: VTEX extra data type 5 (CUBEMAP_RADIANCE_SH) of
    `maps/<map>/cubemaps/env_cubemap_array.vtex_c`, read by bc6.VTex
    (P probes x 3 channels x 9 L2 coefficients, [probe][channel][coeff]).
  * placement: every entity in `maps/<map>/entities/default_ents.vents_c`
    (read_entities from light_environment_extract) whose keyvalues name
    env_cubemap_array.vtex and carry `array_index`, `origin`, and the
    entity-LOCAL `box_mins`/`box_maxs` (cube_extract_fam.py adds the origin;
    so does this).

    cube_extract_vpk.py --map <game>/csgo/maps/de_dust2.vpk --out de_dust2.cubeprobes.pt
"""
import argparse
import os
import sys

import numpy as np
import torch

_PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PT)

from vpk import VPK                                          # noqa: E402
from light_environment_extract import read_entities, _walk   # noqa: E402
import bc6.bc6 as bc6                                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--map", required=True, help="path to <name>.vpk")
ap.add_argument("--out", required=True)
args = ap.parse_args()

name = os.path.splitext(os.path.basename(args.map))[0]
pak = VPK(args.map)
entry = f"maps/{name}/cubemaps/env_cubemap_array.vtex_c"
if entry not in pak.entries:
    raise SystemExit(f"{name}: no {entry} in {args.map}")

import tempfile                                              # noqa: E402
with tempfile.NamedTemporaryFile(suffix=".vtex_c") as fh:
    fh.write(pak.read(entry))
    fh.flush()
    vt = bc6.VTex(fh.name)
sh = np.array(vt.sh, np.float32)
P = sh.shape[0]
print(f"SH radiance: {P} probes x 3 channels x 9 L2 coefficients; "
      f"cube array {vt.width}x{vt.height}, depth {vt.depth}, {vt.nmip} mips")
mips = list(vt.mip_sizes)


def _vec(v):
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    if isinstance(v, str):
        return [float(x) for x in v.replace(",", " ").split()]
    return None


_, doc = read_entities(args.map, name)
probes = {}
for ent in _walk(doc.get("m_entityKeyValues", doc)):
    if not isinstance(ent, dict) or "array_index" not in ent:
        continue
    if not any(isinstance(v, str) and "env_cubemap_array.vtex" in v
               for v in ent.values()):
        continue
    ai, org = int(ent["array_index"]), _vec(ent.get("origin"))
    if org is None:
        continue
    probes[ai] = dict(origin=org, box_min=_vec(ent.get("box_mins")),
                      box_max=_vec(ent.get("box_maxs")))
if not probes:
    raise SystemExit(f"{name}: no entity names env_cubemap_array.vtex with "
                     f"an array_index")
print(f"placed probes: {len(probes)} distinct array_index "
      f"(range {min(probes)}..{max(probes)})")

idx = sorted(probes)
org = np.array([probes[i]["origin"] for i in idx], np.float32)
bmn = np.array([probes[i]["box_min"] or [0, 0, 0] for i in idx], np.float32)
bmx = np.array([probes[i]["box_max"] or [0, 0, 0] for i in idx], np.float32)
wmn, wmx = org + bmn, org + bmx

torch.save({
    "sh": torch.from_numpy(sh),
    "array_index": torch.tensor(idx, dtype=torch.int32),
    "origin_src": torch.from_numpy(org),
    "box_min_src": torch.from_numpy(wmn),
    "box_max_src": torch.from_numpy(wmx),
    "cube_wh": int(vt.width), "cube_depth": int(vt.depth),
    "cube_mips": int(vt.nmip), "mip_bytes": mips,
}, args.out)
print(f"wrote {args.out}")
