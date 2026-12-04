"""Full-match torch vs native comparison for one session view.

    python src/vk_render/tools/fullmatch_compare.py BUNDLE TORCH_OUT NATIVE_OUT \
        TORCH_PNG NATIVE_PNG [--json OUT.json]

TORCH_OUT / NATIVE_OUT: session-out dirs holding <agent id>.mp4 (same names).
TORCH_PNG: torch `--png-dir` (session layout a<NN>/f<fidx>.png, any --png-every).
NATIVE_PNG: vkr_render `--png-dir` (f<row>.png, rows of the bundle; HUD painted).

1. Exact frames: every torch PNG is paired with the native PNG of the same
   (agent, fidx) via the bundle's frames/agent, frames/fidx, frames/pad; the
   HUD pixels the bundle records for that row (painted by both sinks AFTER torch
   writes its PNG) are masked out; parity.frame_gate + max |d| are reported.
2. Decoded videos: each agent's two mp4s are decoded (imageio_ffmpeg) and
   compared frame by frame (PSNR, frac>4, max |d|) -- this includes libx264
   noise on top of the frame differences.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import export_bundle as xb  # noqa: E402
import parity  # noqa: E402


def _png(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def _decode(path, w, h):
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24")
    meta = next(gen)
    assert tuple(meta["size"]) == (w, h), meta["size"]
    for buf in gen:
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)


def main(argv):
    if len(argv) < 6:
        print(__doc__)
        return 2
    bdir, tout, nout, tpng, npng = argv[1:6]
    js = argv[argv.index("--json") + 1] if "--json" in argv else None
    b = xb.load_bundle(bdir)
    m = b.manifest
    agent, fidx, pad = b.frames("agent"), b.frames("fidx"), b.frames("pad")
    hb, hc = b.frames("hud_px_begin"), b.frames("hud_px_count")
    hpx = b.sched("hud_px")
    H, W = int(m["dims"]["out_height"]), int(m["dims"]["out_width"])
    row_of = {(int(agent[r]), int(fidx[r])): r for r in range(len(agent)) if not pad[r]}
    agents = [s["id"] for s in m["outputs"]["agents"]]

    exact = {"frames": 0, "pass": 0, "psnr_min": 1e9, "max_abs": 0,
             "px_over_1": 0, "px_total": 0, "missing": 0}
    in_bundle = {int(s["index"]) for s in m["outputs"]["agents"]}
    for a in sorted(d for d in os.listdir(tpng) if d.startswith("a")):
        ai = int(a[1:])
        if ai not in in_bundle:          # torch run covered more agents
            continue
        for f in sorted(os.listdir(os.path.join(tpng, a))):
            fi = int(f[1:6])
            r = row_of.get((ai, fi))
            npath = os.path.join(npng, f"f{r:05d}.png") if r is not None else None
            if npath is None or not os.path.exists(npath):
                exact["missing"] += 1
                continue
            ref, got = _png(os.path.join(tpng, a, f)), _png(npath)
            m = np.ones((H, W), bool)
            for y, x in hpx[int(hb[r]):int(hb[r]) + int(hc[r])]:
                if 0 <= y < H and 0 <= x < W:
                    m[y, x] = False
            got = np.where(m[..., None], got, ref)            # HUD masked
            g = parity.frame_gate(ref[None], got[None])
            d = np.abs(ref.astype(np.int16) - got.astype(np.int16)).max(-1)
            exact["frames"] += 1
            exact["pass"] += bool(g["pass"])
            exact["psnr_min"] = min(exact["psnr_min"], g["psnr"])
            exact["max_abs"] = max(exact["max_abs"], int(d.max()))
            exact["px_over_1"] += int((d > 1).sum())
            exact["px_total"] += int(m.sum())

    video = {}
    for aid in agents:
        tp, np_ = os.path.join(tout, f"{aid}.mp4"), os.path.join(nout, f"{aid}.mp4")
        if not (os.path.exists(tp) and os.path.exists(np_)):
            video[aid] = {"error": "missing mp4"}
            continue
        n = fails = 0
        pmin, fmax, dmax = 1e9, 0.0, 0
        for ref, got in zip(_decode(tp, W, H), _decode(np_, W, H)):
            g = parity.frame_gate(ref[None], got[None])
            n += 1
            fails += not g["pass"]
            pmin = min(pmin, g["psnr"])
            fmax = max(fmax, g["frac_over_4"])
            dmax = max(dmax, g["max_abs"])
        nt = sum(1 for _ in _decode(tp, W, H)) if n == 0 else None
        video[aid] = {"frames": n, "gate_fail": fails, "psnr_min": pmin,
                      "frac_over_4_max": fmax, "max_abs": dmax,
                      **({"torch_frames": nt} if nt is not None else {})}
    res = {"exact_png": exact, "video": video}
    print(json.dumps(res, indent=1))
    if js:
        json.dump(res, open(js, "w"), indent=1)
    ok = (exact["frames"] > 0 and exact["pass"] == exact["frames"]
          and exact["missing"] == 0 and all(v.get("gate_fail", 1) == 0 for v in video.values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
