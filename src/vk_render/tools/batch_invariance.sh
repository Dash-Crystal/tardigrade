#!/bin/bash
# Batch-composition invariance of vkr_render --cams-per-pass (tricks #1/#2):
# render BUNDLE with N = 1 and each N in NS, PNGs only, and require every
# frame to be byte-identical to the N = 1 render (the per-chunk path).
#   usage: tools/batch_invariance.sh BUNDLE OUTDIR "1 2 4 8" [vkr_render args...]
set -u
b=$1; od=$2; ns=$3; shift 3
bin=${VKR_RENDER:-build/bin/vkr_render}
mkdir -p "$od"
for n in $ns; do
    rm -rf "$od/n$n"; mkdir -p "$od/n$n"
    "$bin" "$b" --no-video --png-dir "$od/n$n" --cams-per-pass "$n" "$@" > "$od/n$n.log" 2>&1
    echo "N=$n rc=$? $(ls "$od/n$n" | wc -l) png"
done
ref=$(echo $ns | awk '{print $1}')
fail=0
for n in $ns; do
    [ "$n" = "$ref" ] && continue
    d=$(cd "$od/n$ref" && for f in *.png; do cmp -s "$f" "../n$n/$f" || echo "$f"; done | wc -l)
    echo "N=$n vs N=$ref: $d differing frames"
    [ "$d" = 0 ] || fail=1
done
exit $fail
