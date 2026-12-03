"""Extract de_inferno's baked environment cubemap probes.

`maps/de_inferno/cubemaps/env_cubemap_array.vtex_c` is a 256^2 BC6H
**cube array of 116 probes with 7 mip levels** -- that mip chain IS the
output of `convolve_environment_map_vulkan_50_ps`, i.e. the prefiltered
specular radiance Source 2 shades reflections with. The same vtex also
carries VTEX_EXTRA_DATA_CUBEMAP_RADIANCE_SH: 3132 floats = 116 probes x
3 channels x 9 SH-L2 coefficients, which is the DIFFUSE irradiance
already convolved, needing no BC6H decode at all.

`maps/de_inferno/entities/default_ents.vents` holds 117
`env_combined_light_probe_volume` entities that place them: `origin`,
`box_mins`/`box_maxs` and the `array_index` into the cube array.

This script reads the Source2Viewer-CLI text dumps of both and emits one
`cubeprobes.pt`. It does NOT decode BC6H (see cube_decode_fam.py); the
SH half is usable on its own.

Layout of the SH block, established by reading it rather than assuming:
the first three groups of 9 share a sign pattern with DC terms 0.2526 /
0.1612 / 0.1282, i.e. one R,G,B triple of L2 bands per probe, and
3132 / 27 = 116 exactly. So the order is [probe][channel][coeff].

  python3 cube_extract_fam.py --data cube_data.txt --ents default_ents.vents \
      --out cubeprobes.pt
"""

import argparse
import re

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="CLI -b DATA dump of the vtex_c")
p.add_argument("--ents", required=True, help="decompiled default_ents.vents")
p.add_argument("--out", required=True)
args = p.parse_args()

# --- SH radiance ------------------------------------------------------
txt = open(args.data, encoding="utf-8", errors="replace").read()
m = re.search(r"(\d+) coefficients:\s*([-0-9.,eE\s]+?)\]", txt)
if not m:
    raise SystemExit("no VTEX_EXTRA_DATA_CUBEMAP_RADIANCE_SH block found")
n = int(m.group(1))
vals = np.array([float(x) for x in m.group(2).split(",") if x.strip()],
                np.float32)
assert len(vals) == n, (len(vals), n)
assert n % 27 == 0, n
P = n // 27
sh = vals.reshape(P, 3, 9)
print(f"SH radiance: {P} probes x 3 channels x 9 L2 coefficients")
print(f"  DC (L0) term per channel: mean R {sh[:,0,0].mean():.3f} "
      f"G {sh[:,1,0].mean():.3f} B {sh[:,2,0].mean():.3f}; "
      f"range {sh[:,:,0].min():.3f}..{sh[:,:,0].max():.3f}")

# --- header: dimensions, mip sizes ------------------------------------
def grab(key, cast=str):
    mm = re.search(rf"{key}\s*=\s*(\S+)", txt)
    return cast(mm.group(1)) if mm else None


W = grab("Width", int); H = grab("Height", int); D = grab("Depth", int)
NM = grab("NumMipLevels", int); FMT = grab("Format", str)
mm = re.search(r"(\d+) mips, sized: ([0-9,\s]+)\]", txt)
mips = [int(x) for x in mm.group(2).split(",")] if mm else []
print(f"cube array: {W}x{H}, depth {D}, {NM} mips, format {FMT}")
print(f"  mip byte sizes: {mips}")
# BC6H is exactly 1 byte per texel (16 bytes / 4x4 block); mip 0 must be
# faces * probes * W * H. If that identity fails the array is not laid
# out the way the rest of this script assumes.
if mips:
    expect = 6 * D * W * H
    print(f"  mip0 {mips[0]} vs 6*depth*W*H = {expect} "
          f"-> {'MATCH (depth is the probe count)' if mips[0] == expect else 'MISMATCH'}")

# --- probe placement ---------------------------------------------------
ent = open(args.ents, encoding="utf-8", errors="replace").read()
blocks = ent.split("====")
probes = {}
for b in blocks:
    if "env_cubemap_array.vtex" not in b:
        continue
    def f3(key):
        mm = re.search(rf"^{key}\s*\[([^\]]+)\]", b, re.M)
        return ([float(x) for x in mm.group(1).split(",")] if mm else None)
    def one(key, cast=float):
        mm = re.search(rf'^{key}\s+"?([-0-9.]+)"?\s*$', b, re.M)
        return cast(mm.group(1)) if mm else None
    ai = one("array_index", int)
    org = f3("origin")
    if ai is None or org is None:
        continue
    probes[ai] = dict(origin=org, box_min=f3("box_mins"),
                      box_max=f3("box_maxs"))
print(f"placed probes: {len(probes)} distinct array_index "
      f"(range {min(probes)}..{max(probes)})")

idx = sorted(probes)
org = np.array([probes[i]["origin"] for i in idx], np.float32)
bmn = np.array([probes[i]["box_min"] or [0, 0, 0] for i in idx], np.float32)
bmx = np.array([probes[i]["box_max"] or [0, 0, 0] for i in idx], np.float32)
# box_mins/box_maxs are LOCAL to the entity origin in the .vents dump.
wmn, wmx = org + bmn, org + bmx
print(f"  world extent (SOURCE units) x {wmn[:,0].min():.0f}..{wmx[:,0].max():.0f} "
      f"y {wmn[:,1].min():.0f}..{wmx[:,1].max():.0f} "
      f"z {wmn[:,2].min():.0f}..{wmx[:,2].max():.0f}")

torch.save({
    "sh": torch.from_numpy(sh),                      # (P, 3, 9)
    "array_index": torch.tensor(idx, dtype=torch.int32),
    "origin_src": torch.from_numpy(org),             # SOURCE units, Z-up
    "box_min_src": torch.from_numpy(wmn),
    "box_max_src": torch.from_numpy(wmx),
    "cube_wh": int(W), "cube_depth": int(D), "cube_mips": int(NM),
    "mip_bytes": mips,
}, args.out)
print(f"wrote {args.out}")
