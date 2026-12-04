#!/bin/bash
# usage: verify_map.sh MAP REPLAY_ID GPU
# Cameras from the replay (pipeline gen code), an 8-frame window where p0 is
# alive, torch render at production flags via --content-root, then the same
# window with --backend vulkan --vk-check.
set -u
m=$1; rid=$2; g=$3
cd ~/tardigrade-render/wt-allmaps
PY=../.venv/bin/python
I=inputs/$m; O=vout/$m; mkdir -p $I $O
[ -f $I/p0_ego.camera.json ] || $PY gen_ego.py $PWD ../replays/data/$rid.tard.zst $m $I > $O/gen.log 2>&1
read b e < <($PY -c "
import json; d=json.load(open('$I/p0_ego.camera.json'))['ticks']
alive=[i for i,r in enumerate(d) if r['is_alive']]
i=alive[int(len(alive)*0.4)]
print(d[i]['tick'], d[min(i+8,len(d)-1)]['tick']+1)")
echo "window $b $e" > $O/window.txt
common="--content-root ../content --map $m --lod-weld derived --lod-per-frame
 --playermodels $I/playermodels.json --playermodel-weapon-map $I/weapon_map.json
 --preset 3 --preset-accept-gaps --batch 2 --camera-json $I/p0_ego.camera.json
 --tick-begin $b --tick-end $e --fps 32 --width 960 --height 540"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY src/counter_strike_render/gpu_render.py $common --png-dir $O/png --out $O/torch.mp4 \
  > $O/torch.log 2>&1
echo "torch rc=$?" > $O/rc.txt
CUDA_VISIBLE_DEVICES=$g VKR_DEVICE=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=build/python \
  $PY src/counter_strike_render/gpu_render.py $common --backend vulkan --vk-check \
  --out $O/vk.mp4 > $O/vk.log 2>&1
echo "vk rc=$?" >> $O/rc.txt
cat $O/rc.txt
