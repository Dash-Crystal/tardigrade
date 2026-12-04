"""sh_check.py PACKTOOLS MAP_VPK MAP: is our BC6H decode on the right absolute scale?
For each probe of maps/<map>/cubemaps/env_cubemap_array.vtex_c compare the solid-angle-weighted mean of the
decoded BC6H faces (a coarse mip) with the float radiance SH stored in the same file
(VTEX_EXTRA_DATA CUBEMAP_RADIANCE_SH): mean radiance over the sphere = Y00 * c00 = 0.282095 * c00 for
real SH of radiance. No fitted quantity: a decode-scale error shows up as a constant ratio."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "bc6"))
import vpk as V  # noqa: E402
import bc6 as B  # noqa: E402


def texel_solid_angle(n):
    u = (np.arange(n) + 0.5) / n * 2 - 1
    uu, vv = np.meshgrid(u, u)
    return (2.0 / n) ** 2 / (1 + uu ** 2 + vv ** 2) ** 1.5


def main():
    pak = V.VPK(sys.argv[2])
    name = f"maps/{sys.argv[3]}/cubemaps/env_cubemap_array.vtex_c"
    key = [k for k in pak.entries if k.lower() == name][0]
    with tempfile.NamedTemporaryFile(suffix=".vtex_c", delete=False) as f:
        f.write(pak.read(key))
        path = f.name
    t = B.VTex(path)
    nprobe = t.depth
    mip = min(3, t.nmip - 1)
    n = max(t.width >> mip, 4)
    dw = texel_solid_angle(n)
    print(f"{key}: {t.width}x{t.height} depth {t.depth} mips {t.nmip} fmt {t.fmt}; sh {t.sh.shape}; using mip {mip} ({n}^2)")
    rat = []
    for p in range(nprobe):
        faces = t.probe(mip, p)                       # (6, n, n, 3)
        mean = (faces * dw[None, :, :, None]).sum((0, 1, 2)) / (dw.sum() * 6)
        sh_mean = 0.282095 * t.sh[p, :, 0]
        rat.append(mean / np.maximum(sh_mean, 1e-9))
    rat = np.array(rat)
    lw = np.array([0.2126, 0.7152, 0.0722])
    rl = (rat * lw).sum(-1)
    print(f"decoded-mean / SH-mean, {nprobe} probes: median {np.median(rl):.4f}  "
          f"IQR {np.percentile(rl, 25):.4f}-{np.percentile(rl, 75):.4f}  per-channel median {np.median(rat, 0).round(4)}")
    os.unlink(path)


if __name__ == "__main__":
    main()
