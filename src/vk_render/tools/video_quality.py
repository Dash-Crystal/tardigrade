#!/usr/bin/env python3
"""Encoder quality matrix: every encoder gets the SAME raw frames (a vkr_render
`--png-dir` sequence), the decoded mp4 is compared to them in RGB (PSNR, SSIM,
ffmpeg filters, rgb24 on both sides), and the bitrate is measured from the file.

    python3 src/vk_render/tools/video_quality.py PNG_DIR OUT_DIR [--device N] [--vkr-video BIN]

Encoders: libx264 (the production argv: preset fast, crf 18, yuv420p from rgb24),
ffmpeg h264_nvenc (p5 vbr cq19 = the torch backend's --encoder h264_nvenc, and
p7 tune hq), and vk-h264 (`vkr_video bench --png-dir`, the same NV12 conversion
+ encoder as `vkr_render --encoder vk-h264`) over a QP / quality-level grid.
Prints one JSON line per encoder; writes OUT_DIR/quality.json.
"""
import argparse
import json
import os
import re
import subprocess
import time


def run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED {' '.join(cmd)}\n{r.stderr[-800:]}")
    return r, time.time() - t0


def score(mp4, png_glob, fps):
    out = {}
    for f, key, rx in (("psnr", "psnr", r"PSNR .* average:([0-9.]+|inf)"),
                       ("ssim", "ssim", r"SSIM .* All:([0-9.]+)")):
        r, _ = run(["ffmpeg", "-v", "info", "-i", mp4, "-framerate", str(fps), "-i", png_glob,
                    "-lavfi", f"[0:v]format=rgb24[a];[1:v]format=rgb24[b];[a][b]{f}", "-f", "null", "-"])
        m = re.search(rx, r.stderr)
        out[key] = float(m.group(1)) if m and m.group(1) != "inf" else float("inf")
    n = int(run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                 "stream=nb_read_frames", "-of", "csv=p=0", mp4])[0].stdout.strip())
    out["frames"] = n
    out["kbps"] = round(os.path.getsize(mp4) * 8 / (n / fps) / 1000, 1)
    out["bytes"] = os.path.getsize(mp4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("png_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--device", default="1")
    ap.add_argument("--fps", type=int, default=32)
    ap.add_argument("--vkr-video", default="build/bin/vkr_video")
    ap.add_argument("--quick", action="store_true", help="fewer vk-h264 grid points")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    png = os.path.join(a.png_dir, "f%05d.png")
    rows = []

    def ff(name, args):
        mp4 = os.path.join(a.out_dir, name + ".mp4")
        _, t = run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps), "-i", png] + args + [mp4])
        row = {"encoder": name, "encode_s_incl_png_decode": round(t, 2), **score(mp4, png, a.fps)}
        rows.append(row)
        print(json.dumps(row), flush=True)

    ff("libx264_fast_crf18", ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"])
    ff("h264_nvenc_p5_cq19", ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0",
                              "-pix_fmt", "yuv420p"])
    ff("h264_nvenc_p7_hq_cq19", ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "19",
                                 "-b:v", "0", "-pix_fmt", "yuv420p"])

    grid = [(18, 20, -1), (16, 18, -1), (14, 16, -1), (12, 14, -1), (18, 20, 0)]
    if a.quick:
        grid = grid[:2]
    for qi, qp, ql in grid:
        name = f"vk_h264_cqp{qi}_{qp}_ql{'max' if ql < 0 else ql}"
        d = os.path.join(a.out_dir, name)
        os.makedirs(d, exist_ok=True)
        cmd = [a.vkr_video, "bench", "--device", a.device, "--png-dir", a.png_dir, "--sessions", "1",
               "--frames", str(len([f for f in os.listdir(a.png_dir) if f.endswith(".png")])),
               "--batch", "8", "--out-dir", d, "--rc", "cqp", "--qp-i", str(qi), "--qp-p", str(qp),
               "--fps", str(a.fps)]
        if ql >= 0:
            cmd += ["--ql", str(ql)]
        r, _ = run(cmd)
        bench = json.loads(r.stdout.strip().splitlines()[-1])
        row = {"encoder": name, "encode_fps_gpu_resident": bench["fps_total"], **score(os.path.join(d, "s00.mp4"), png, a.fps)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(a.out_dir, "quality.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
