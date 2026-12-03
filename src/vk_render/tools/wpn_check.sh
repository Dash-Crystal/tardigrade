#!/bin/bash
# Weapon validation of the Vulkan playermodel pass on a production window,
# full content root (weapons/ + vm/ resolved). Run from the synced worktree.
#   usage: src/vk_render/tools/wpn_check.sh <view> <tick_begin> <tick_end> <outdir> [extra argv]
v=$1; tb=$2; te=$3; od=$4; shift 4
R=~/tardigrade-render
mkdir -p "$od"
VKR_DEVICE=${VKR_DEVICE:-${GPU:-1}} CUDA_VISIBLE_DEVICES=${GPU:-1} \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=build/python \
  .venv/bin/python src/vk_render/tools/pm_check.py --pm-check-weapons \
  --pm-check-out "$od/pm.npz" ${PMREF:+--pm-check-ref $PMREF} -- \
  --content-root $R/content --map de_inferno \
  --lod-weld derived --lod-per-frame \
  --playermodels $R/inputs/playermodels.json \
  --playermodel-weapon-map $R/inputs/weapon_map.json \
  --batch 2 --preset 3 --preset-accept-gaps \
  --camera-json $R/inputs/p0_${v}.camera.json --tick-begin $tb --tick-end $te \
  --fps 32 --width 960 --height 540 \
  --png-dir "$od/png" --out "$od/out.mp4" "$@" > "$od/run.log" 2>&1
rc=$?; echo "RC=$rc" >> "$od/run.log"; echo "RC=$rc $v $od"
