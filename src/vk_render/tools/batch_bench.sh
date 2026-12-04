#!/bin/bash
# fps vs --cams-per-pass for vkr_render (tricks #1/#2), video off, warm-up excluded.
#   usage: tools/batch_bench.sh BUNDLE OUTDIR DEVICE "1 2 5 10 20" [REPEAT]
# Per N: stats JSON (fps, GPU ms/frame, host record ms/frame) + peak VRAM of the
# process (nvidia-smi --query-compute-apps sampled every 0.2 s).
set -u
b=$1; od=$2; dev=$3; ns=$4; rep=${5:-4}
bin=${VKR_RENDER:-build/bin/vkr_render}
mkdir -p "$od"
printf "%-4s %8s %10s %10s %10s %8s %9s\n" N fps gpu_ms rec_ms wait_ms layers vram_MiB
for n in $ns; do
    "$bin" "$b" --device "$dev" --no-video --cams-per-pass "$n" --repeat "$rep" \
        --stats-json "$od/n$n.json" > "$od/n$n.log" 2>&1 &
    pid=$!
    peak=0
    while kill -0 $pid 2>/dev/null; do
        m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
            awk -F', ' -v p=$pid '$1==p{print $2}')
        [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
        sleep 0.2
    done
    wait $pid; rc=$?
    python3 - "$od/n$n.json" "$n" "$peak" "$rc" <<'EOF'
import json, sys
f, n, peak, rc = sys.argv[1:]
try:
    j = json.load(open(f))
    print("%-4s %8.1f %10.3f %10.3f %10.3f %8.2f %9s" % (n, j["fps"], j["gpu_ms_per_frame"],
          j["record_ms_per_frame"], j["fence_wait_ms_per_frame"], j.get("layers_per_pass", 1), peak))
except Exception as e:
    print("%-4s rc=%s (%s)" % (n, rc, e))
EOF
done
