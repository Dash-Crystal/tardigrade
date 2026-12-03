#!/bin/bash
# Small AOV dumps for the surface/family validation (tests/test_val_surf.py).
# usage (from ~/tardigrade-render): bash wt-vsurf/src/vk_render/tests/data/surfdump.sh fam|ego
#   fam: tests/data/surf_fam.camera.json, 4 frames (water / vertexlit /
#        black_unlit / lightmappedgeneric+simple), 2 chunks
#   ego: production ego window, ticks 542-544 (2 frames: effects, simple, s3lp)
# Production flags of REFERENCE_DUMPS.md minus playermodels.
cd ~/tardigrade-render
v=$1
D=aov/surf_$v; rm -rf $D; mkdir -p $D
if [ "$v" = fam ]; then
  CAM="--camera-json wt-vsurf/src/vk_render/tests/data/surf_fam.camera.json --tick-begin 0 --tick-end 8"; FR=0:4
else
  CAM="--camera-json inputs/p0_ego.camera.json --tick-begin 542 --tick-end 546"; FR=0:2
fi
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python wt-vsurf/src/counter_strike_render/gpu_render.py \
  --world content/worlds/de_inferno.pt --irr-npy content/worlds/de_inferno.irradiance.npy \
  --fam-side content/worlds/de_inferno.fam_side.pt --probe-npz content/worlds/de_inferno.probe_field.npz \
  --lod-weld derived --lod-per-frame \
  --batch 2 --preset 3 --preset-accept-gaps \
  $CAM --fps 32 --width 960 --height 540 \
  --png-dir $D/png --out $D/out.mp4 \
  --aov-dump $D --aov-frames $FR > $D/run.log 2>&1
echo "RC=$? $v" | tee -a $D/run.log
