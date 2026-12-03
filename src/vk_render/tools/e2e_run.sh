#!/bin/bash
# End-to-end Vulkan backend run with the production flags of
# REFERENCE_DUMPS.md (inferno p0, one view), on ws-2.
#   usage: src/vk_render/tools/e2e_run.sh <view> <tick_begin> <tick_end> <outdir> [extra argv...]
# e.g.  e2e_run.sh ego 530 546 out/ego_check --vk-check --vk-torch-fallback surface_pbr,sfam
#       e2e_run.sh ego 0 887 out/ego_speed            (video only, vulkan alone)
#       CAMJSON=src/vk_render/tests/data/surf_fam.camera.json e2e_run.sh fam 0 8 out/fam --vk-check
# Run from the repo root (the rsync of the worktree); GPU = $GPU (default 0).
v=$1; tb=$2; te=$3; od=$4; shift 4
R=~/tardigrade-render
W=$R/content/worlds
ROOT=$(pwd)
mkdir -p "$od"
ARGV=(src/counter_strike_render/gpu_render.py
  --world $W/de_inferno.pt --irr-npy $W/de_inferno.irradiance.npy
  --fam-side $W/de_inferno.fam_side.pt --probe-npz $W/de_inferno.probe_field.npz
  --playermodel-bundles $R/content/pm_bundles
  --lod-weld derived --lod-per-frame
  --playermodels $R/inputs/playermodels.json
  --playermodel-weapon-map $R/inputs/weapon_map.json
  --batch ${BATCH:-2} --preset 3 --preset-accept-gaps
  --camera-json ${CAMJSON:-$R/inputs/p0_${v}.camera.json} --tick-begin $tb --tick-end $te
  --fps 32 --width 960 --height 540
  --out "$od/out.mp4" --backend vulkan "$@")
echo "${ARGV[*]}" > "$od/argv.txt"
CUDA_VISIBLE_DEVICES=${GPU:-0} VKR_DEVICE=${VKR_DEVICE:-${GPU:-0}} \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$ROOT/build/python \
  $ROOT/.venv/bin/python ${PYPROF:-} "${ARGV[@]}" > "$od/run.log" 2>&1
rc=$?; echo "RC=$rc" >> "$od/run.log"; echo "RC=$rc $v $od"
