#!/bin/bash
# Re-extract materials with the pack's own mat_paths as --want-paths, then let
# build_all_maps run the remaining stages (fam, repack).
set -u
m=$1
cd ~/tardigrade-render-vk/allmaps
P=$PWD/.venv/bin/python; G=$HOME/cs2/game; M=$G/csgo/maps/$m.vpk
L=out/logs/$m.fix.log
$P -I -c "
import json, sys, torch
w = torch.load('out/worlds/$m.pt', map_location='cpu', weights_only=False)
json.dump(list(w['mat_paths']), open('out/mats/$m.want.json', 'w'))
print(len(w['mat_paths']), 'pack mat_paths')" > $L 2>&1
$P -I packtools/fam_analysis/vmat_extract.py --game-dir $G --map $M \
   --want-paths out/mats/$m.want.json --out out/mats/$m.mats.json >> $L 2>&1
echo "vmat rc=$?" >> $L
$P -I packtools/build_all_maps.py --game $G --out-dir out/worlds --ash-dir out/ash \
   --mats-dir out/mats --log-dir out/logs --python $P --maps $m >> $L 2>&1
echo "build rc=$?" >> $L
