#!/bin/bash
# Production reference dump WITH weapons (full --content-root), torch backend.
#   usage: src/vk_render/tools/prodw_dump.sh <view> [suffix]   (ticks 530..546, frames 0:8)
#   suffix defaults to prodw; prodw2 = after the FIXES.md renderer fixes
v=$1
sfx=${2:-prodw}
R=~/tardigrade-render
od=$R/aov/inferno_p0_${v}_${sfx}
mkdir -p "$od/png"
ARGV=(src/counter_strike_render/gpu_render.py
  --content-root $R/content --map de_inferno
  --lod-weld derived --lod-per-frame
  --playermodels $R/inputs/playermodels.json
  --playermodel-weapon-map $R/inputs/weapon_map.json
  --batch 2 --preset 3 --preset-accept-gaps
  --camera-json $R/inputs/p0_${v}.camera.json --tick-begin 530 --tick-end 546
  --fps 32 --width 960 --height 540
  --png-dir $od/png --out $od/out.mp4 --aov-dump $od --aov-frames 0:8)
echo "${ARGV[*]}" > "$od/argv.txt"
CUDA_VISIBLE_DEVICES=${GPU:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python "${ARGV[@]}" > "$od/run.log" 2>&1
rc=$?; echo "RC=$rc" >> "$od/run.log"; echo "RC=$rc $v $od"
