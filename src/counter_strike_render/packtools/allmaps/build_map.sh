#!/bin/bash
# Build one map's full render content (DUST2_CONTENT.md recipe) from ws-1's
# CS2 install (build 2000880). Usage: build_map.sh <map>
set -u
m=$1
cd ~/tardigrade-render-vk/allmaps
P=$PWD/.venv/bin/python; G=$HOME/cs2/game; M=$G/csgo/maps/$m.vpk
mkdir -p out/mats out/worlds out/sun out/ash out/logs
L=out/logs/$m.driver.log
: > $L
step() { echo "== $1" >> $L; shift; "$@" >> $L 2>&1; echo "rc=$?" >> $L; }
step vmat   $P -I packtools/fam_analysis/vmat_extract.py --game-dir $G --map $M --out out/mats/$m.mats.json
step irr    $P -I packtools/lightmap_extract.py --map $M --out out/worlds/$m.irradiance.npy --entry lightmaps/irradiance.vtex_c
step shadow $P -I packtools/lightmap_extract.py --map $M --out out/worlds/$m.direct_light_shadows.npy --entry lightmaps/direct_light_shadows.vtex_c
step sun    $P -I packtools/light_environment_extract.py $m --game-dir $G --out-dir out/sun
[ -f out/sun/$m.light_environment.json ] && cp out/sun/$m.light_environment.json out/worlds/ 2>/dev/null
step cube   $P -I packtools/fam_analysis/cube_extract_vpk.py --map $M --out out/worlds/$m.cubeprobes.pt
step probe  $P -I packtools/probe_atlas_build.py --map $M --out out/worlds/$m.probe_field.npz
step build  $P -I packtools/build_all_maps.py --game $G --out-dir out/worlds --ash-dir out/ash \
            --mats-dir out/mats --log-dir out/logs --python $P --maps $m
echo "== done $m" >> $L
