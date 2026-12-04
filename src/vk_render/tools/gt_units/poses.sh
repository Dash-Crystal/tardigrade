#!/bin/bash
# poses.sh GPU POSE...: render each GT pose (production flags, as FIXES #8 did) with --aov-dump into ONE
# scratch dir that is overwritten per pose, and keep only a small per-pose npz (scene radiance, fg,
# direct/baked luminance) for the ratio analysis. Nothing outside out/ is written.
set -u
cd ~/tardigrade-render/wt-lunits
GPU=$1; shift
W=/home/user/tardigrade-render/content/worlds
mkdir -p out
for p in "$@"; do
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ../.venv/bin/python src/counter_strike_render/gpu_render.py \
    --world $W/de_inferno.pt --irr-npy $W/de_inferno.irradiance.npy \
    --fam-side $W/de_inferno.fam_side.pt --probe-npz $W/de_inferno.probe_field.npz \
    --lod-weld derived --preset 3 --preset-accept-gaps \
    --camera-json /home/user/tardigrade-render/gt/gtq48.camera.json \
    --tick-begin $p --tick-end $((p+1)) --fps 128 --width 960 --height 540 --batch 1 \
    --out out/tmp.mp4 --aov-dump out/tmpaov > out/p$p.log 2>&1
  echo "pose $p rc=$?"
  ../.venv/bin/python - "$p" <<'PY'
import sys, numpy as np
p = sys.argv[1]
d = np.load("out/tmpaov/chunk0000.npz", mmap_mode="r")
LW = np.array([0.2126, 0.7152, 0.0722], np.float32)
def top(a): return np.asarray(a[0])[::-1]
dr = top(d["direct"]).astype(np.float32); dr = dr[..., :3] if dr.ndim == 3 else np.repeat(dr[..., None], 3, -1)
np.savez_compressed(f"out/s{p}.npz",
    scene=np.asarray(d["scene_rgb"][0]).astype(np.float32)[..., :3],
    fg=top(d["rast_o"])[..., 3] > 0,
    direct=(dr * LW).sum(-1), baked=(top(d["baked"]).astype(np.float32)[..., :3] * LW).sum(-1))
print("saved", p)
PY
done
