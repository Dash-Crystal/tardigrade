"""lut.py PACKTOOLS PAK01_DIR: decode de_inferno_prefab.vpost's 32^3 colour-correction volume and report
what it does to neutral greys and a few colours (input/output in the LUT's own domain = display values)."""
import struct
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import vpk as V  # noqa: E402
import kv3v5  # noqa: E402

pak = V.VPK(sys.argv[2])
key = [k for k in pak.entries if "de_inferno_prefab.vpost" in k.lower()][0]
raw = pak.read(key)
p = 8 + struct.unpack_from("<I", raw, 8)[0]
blocks = {}
for _ in range(struct.unpack_from("<I", raw, 12)[0]):
    nm = raw[p:p + 4].decode(errors="replace")
    o, s = struct.unpack_from("<II", raw, p + 4)
    blocks[nm] = (p + 4 + o, s)
    p += 12
o, s = blocks["DATA"]
doc = kv3v5.parse(raw[o:o + s])
n = doc["m_nColorCorrectionVolumeDim"]
b = np.frombuffer(bytes(doc["m_colorCorrectionVolumeData"]), np.uint8).reshape(n, n, n, 4).astype(np.float64) / 255
np.save("inferno_cc_lut.npy", b)
print("dim", n, "alpha range", b[..., 3].min(), b[..., 3].max())
# which axis is red? test the identity hypothesis per axis ordering
idx = np.arange(n) / (n - 1)
for name, perm in (("[r][g][b]", (0, 1, 2)), ("[b][g][r]", (2, 1, 0))):
    ident = np.stack(np.meshgrid(idx, idx, idx, indexing="ij"), -1)[..., list(perm)]
    print(f"layout {name}: mean |LUT - identity| = {np.abs(b[..., :3] - ident).mean():.4f}")
diag = np.array([b[i, i, i, :3] for i in range(n)])
print("neutral diagonal (input -> output RGB):")
for i in range(0, n, 3):
    print(f"  {idx[i]:.3f} -> {diag[i].round(4)}")
