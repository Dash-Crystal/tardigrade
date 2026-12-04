#!/bin/bash
# rgE.sh POSE TAG [extra flags]: one GT pose, derived chain of #16 run D, AOVs to RAM, then the
# per-region ours/GT ratios with regions_derived.py (no fitting; diagnostic only).
P=$1; T=$2; shift 2
W=/home/user/tardigrade-render/content/worlds
O=/dev/shm/wl/rg_${T}_$P
mkdir -p $O
cd /dev/shm/rad/code
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/user/tardigrade-render/.venv/bin/python src/counter_strike_render/gpu_render.py \
 --world $W/de_inferno.pt --irr-npy $W/de_inferno.irradiance.npy --fam-side $W/de_inferno.fam_side.pt \
 --probe-npz $W/de_inferno.probe_field.npz --lod-weld derived --preset 3 --preset-accept-gaps \
 --camera-json /home/user/tardigrade-render/gt/gtq48.camera.json --tick-begin $P --tick-end $((P+1)) --fps 128 \
 --width 960 --height 540 --batch 1 --tonemap filmic --post-order engine --tm-prescale 2.8 --srgb-encode true \
 --post-decode --post-cc /dev/shm/ae/de_inferno.cc_lut.npy --engine-exposure on --engine-exposure-settle on \
 --gt-lm-direction /dev/shm/rad/de_inferno.lm_direction.npy --sky-params /dev/shm/rad/de_inferno.sky_params.json \
 --aov-dump $O/aov --out $O/out.mp4 "$@" > $O/render.log 2>&1
echo "render rc=$?"
S=$(grep -m1 "ENGINE-EXPOSURE" $O/render.log | grep -oE "exposure [0-9.]+" | grep -oE "[0-9.]+")
echo "exposure=$S"
/home/user/tardigrade-render/.venv/bin/python /dev/shm/rad/code/src/vk_render/tools/gt_units/regions_derived.py \
 /dev/shm/ae/de_inferno.cc_lut.npy /home/user/tardigrade-render/gt/gtq/caps/preset3 $O/aov $P ${S:-0.8} 2>&1 | tail -8
