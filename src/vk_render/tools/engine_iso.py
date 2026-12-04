"""engine_post.comp in isolation on torch's own saved inputs (FIXES.md #15b).

    python src/vk_render/tools/engine_iso.py VKCHECK_DIR CC_LUT.npy [--tm-prescale 2.8]

VKCHECK_DIR: `VKR_CHECK_SAVE=DIR VKR_CHECK_SAVE_ALWAYS=1` of a `--backend vulkan
--vk-check --engine-exposure on --post-cc CC_LUT.npy ...` run. For each saved
batch and side (ref: = torch, got: = Python Vulkan) the kernel is run on that
side's `hdr` and `ae_exposure` and compared bit for bit with that side's
`encoded` and `post_encode_u8`, so the comparison has no upstream differences
in it. Defaults match the flags tools/e2e_run.sh-based checks use
(--tm-prescale 2.8, cc_amount 1, no --post-decode). Exit 1 on any difference.
"""
import glob
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(HERE, ".."))

TM = dict(TM_A=0.15, TM_B=0.50, TM_C=0.10, TM_D=0.20, TM_E=0.02, TM_F=0.30)


def _hable(x):
    # stages/30_samplers.py _hable, on a CPU float32 tensor like _TM_WHITE
    return ((x * (TM["TM_A"] * x + TM["TM_C"] * TM["TM_B"]) + TM["TM_D"] * TM["TM_E"])
            / (x * (TM["TM_A"] * x + TM["TM_B"]) + TM["TM_D"] * TM["TM_F"])) \
        - TM["TM_E"] / TM["TM_F"]


def main(argv):
    import torch
    import vkr
    from tone_lut import engine_params
    chk, lut = argv[1], argv[2]
    pre = float(argv[argv.index("--tm-prescale") + 1]) if "--tm-prescale" in argv else 2.8
    cc = (np.load(lut).astype(np.float32) / 255.0)[..., :3]
    a = types.SimpleNamespace(tm_prescale=pre, tm_clamp=1e9, cc_amount=1.0,
                              post_decode=False, final_gamma=1.0)
    ns = dict(TM, args=a, _TM_WHITE=float(_hable(torch.tensor(4.0))),
              CC_LUT=torch.tensor(cc))
    ctx = vkr.Context(int(os.environ.get("VKR_DEVICE", "0")))
    k = ctx.kernel("engine_post")
    ccb = ctx.buffer(np.ascontiguousarray(cc))
    tot = bad_f = bad_u = 0
    for f in sorted(glob.glob(os.path.join(chk, "vkcheck*.npz"))):
        z = np.load(f)
        for side in ("ref", "got"):
            hdr = z[f"{side}:hdr"].astype(np.float32)
            e = z[f"{side}:ae_exposure"].astype(np.float32).reshape(-1)
            B, H, W, _ = hdr.shape
            npx = B * H * W
            out = ctx.empty((B, H, W, 3), "uint8")
            outf = ctx.empty((B, H, W, 3), "float32")
            k(groups=((npx + 255) // 256,),
              buffers=[ctx.buffer(hdr), ctx.buffer(e), ccb, out, outf],
              push=np.array([H * W, npx, 1, 1, 0], np.uint32).tobytes()
              + engine_params(ns))
            gf, gu = outf.numpy(), out.numpy()
            rf = z[f"{side}:encoded"].astype(np.float32)
            ru = z[f"{side}:post_encode_u8"]
            df = int((gf.view(np.uint32) != rf.view(np.uint32)).sum())
            du = int((gu != ru).sum())
            print(f"{os.path.basename(f)} {side}: encoded ndiff {df}/{gf.size}  "
                  f"u8 ndiff {du}/{gu.size}")
            tot += gf.size
            bad_f += df
            bad_u += du
    print(f"TOTAL {tot} values: encoded ndiff {bad_f}, u8 ndiff {bad_u}")
    return 1 if (bad_f or bad_u) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
