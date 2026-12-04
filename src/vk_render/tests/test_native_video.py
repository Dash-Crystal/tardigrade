"""Vulkan Video encode (core/video_encode.*, `vkr_video`, `vkr_render --encoder vk-h264`).

  * probe: the device exposes a VIDEO_ENCODE queue with H.264 encode;
  * bench (synthetic frames, 2 sessions x 300 frames, batch 8): every mp4
    decodes with no decoder errors, holds exactly 300 frames, IDR at 0 and 250
    (gop 250), the rest P;
  * vkr_render on a bundle: `--encoder vk-h264` writes an mp4 with the
    bundle's frame count, and decoded frames match the renderer's own PNGs
    (`--png-dir`, i.e. the exact raw frames) at >= MIN_PSNR dB.

Env: VKR_VIDEO_BIN / VKR_NATIVE_BIN (default build/bin/vkr_video, vkr_render),
VKR_NATIVE_BUNDLE (default ~/tardigrade-render/bundles/inferno_p0_ego_prodw4),
VKR_DEVICE. Skips without the binaries, ffmpeg, an encode-capable device or the bundle.

    VKR_DEVICE=1 python -m pytest -q -s src/vk_render/tests/test_native_video.py
"""
import json
import os
import re
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
VBIN = os.environ.get("VKR_VIDEO_BIN", os.path.join(ROOT, "build", "bin", "vkr_video"))
RBIN = os.environ.get("VKR_NATIVE_BIN", os.path.join(ROOT, "build", "bin", "vkr_render"))
BUNDLE = os.path.expanduser(os.environ.get(
    "VKR_NATIVE_BUNDLE", "~/tardigrade-render/bundles/inferno_p0_ego_prodw4"))
DEVICE = os.environ.get("VKR_DEVICE", "0")
MIN_PSNR = 40.0     # measured 46+ dB at the default CQP 18/20 (BUILD.md)

pytestmark = pytest.mark.skipif(
    not (os.path.exists(VBIN) and shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="vkr_video or ffmpeg/ffprobe missing")


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


@pytest.fixture(scope="module")
def probe():
    r = _run([VBIN, "probe", "--device", DEVICE])
    if r.returncode != 0 or "VIDEO_ENCODE" not in r.stdout:
        pytest.skip("no Vulkan Video encode queue: " + (r.stderr or r.stdout)[-300:])
    return r.stdout


def test_probe(probe):
    assert "enc-h264" in probe
    assert re.search(r"H\.264 High: coded extent", probe)


def _frames(mp4):
    r = _run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_frames",
              "-show_entries", "frame=pict_type", "-of", "csv=p=0", mp4])
    assert r.returncode == 0, r.stderr
    return [x.strip() for x in r.stdout.split() if x.strip()]


def test_bench_sessions_decode_clean(probe, tmp_path):
    r = _run([VBIN, "bench", "--device", DEVICE, "--synthetic", "960", "540", "8", "--sessions", "2",
              "--frames", "300", "--batch", "8", "--out-dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr
    stats = json.loads(r.stdout.strip().splitlines()[-1])
    assert stats["total_frames"] == 600
    for s in ("s00.mp4", "s01.mp4"):
        mp4 = str(tmp_path / s)
        d = _run(["ffmpeg", "-v", "error", "-i", mp4, "-f", "null", "-"])
        assert d.returncode == 0 and d.stderr.strip() == "", d.stderr[-500:]
        types = _frames(mp4)
        assert len(types) == 300
        assert types[0] == "I" and types[250] == "I"
        assert types.count("I") == 2


@pytest.mark.skipif(not (os.path.exists(RBIN) and os.path.isdir(BUNDLE)), reason="vkr_render or bundle missing")
def test_vkr_render_vk_h264_matches_raw_frames(probe, tmp_path):
    png = tmp_path / "png"
    mp4 = str(tmp_path / "vk.mp4")
    r = _run([RBIN, BUNDLE, "--device", DEVICE, "--encoder", "vk-h264", "--out", mp4, "--png-dir", str(png)])
    assert r.returncode == 0, r.stderr[-800:]
    n = len([f for f in os.listdir(png) if f.endswith(".png")])
    assert n > 0 and len(_frames(mp4)) == n
    pat = sorted(os.listdir(png))[0]
    m = re.match(r"(\D*)(\d+)\.png", pat)
    glob = str(png / f"{m.group(1)}%0{len(m.group(2))}d.png")
    q = _run(["ffmpeg", "-v", "info", "-i", mp4, "-framerate", "32", "-start_number", str(int(m.group(2))),
              "-i", glob, "-lavfi", "[0:v]format=rgb24[a];[1:v]format=rgb24[b];[a][b]psnr", "-f", "null", "-"])
    mm = re.search(r"PSNR .* average:([0-9.]+|inf)", q.stderr)
    assert mm, q.stderr[-500:]
    psnr = float("inf") if mm.group(1) == "inf" else float(mm.group(1))
    assert psnr >= MIN_PSNR, psnr
