"""vkr_render multi-frame passes (--cams-per-pass N) and device player placement.

Batch-composition invariance (torch had a batch-dependence bug, #71): every
frame rendered with N cameras per pass -- one ranged raster over N layers, each
kernel dispatched once over all N frames, layers from different session agents
mixed -- must be BYTE-IDENTICAL to the per-chunk path (N = 1). Also: device
player placement (pm_place.comp) must give the same placed vertices as the
host reference (VKR_PM_HOST_PLACE=1), compared through the pm_posw_* AOVs.

Env: VKR_NATIVE_BIN (default build/bin/vkr_render), VKR_BATCH_BUNDLES (comma
list; default the prodw5 single-agent bundle and the 2-agent sess2_ego session
bundle under ~/tardigrade-render/bundles), VKR_DEVICE. Skips when the binary,
a bundle or a Vulkan device is absent.

    VKR_DEVICE=1 python -m pytest -q -s src/vk_render/tests/test_native_batch.py
"""
import os
import subprocess

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BIN = os.environ.get("VKR_NATIVE_BIN", os.path.join(ROOT, "build", "bin", "vkr_render"))
DEVICE = os.environ.get("VKR_DEVICE", "0")
BUNDLES = [os.path.expanduser(b) for b in os.environ.get(
    "VKR_BATCH_BUNDLES",
    "~/tardigrade-render/bundles/inferno_p0_ego_prodw5,~/tardigrade-render/bundles/sess2_ego").split(",")]
BUNDLES = [b for b in BUNDLES if os.path.exists(os.path.join(b, "manifest.json"))]

pytestmark = pytest.mark.skipif(not (os.path.exists(BIN) and BUNDLES),
                                reason="needs build/bin/vkr_render and a scene bundle")


def _render(bundle, out, n, env=None, extra=()):
    os.makedirs(out, exist_ok=True)
    p = subprocess.run([BIN, bundle, "--device", DEVICE, "--no-video", "--cams-per-pass", str(n),
                        *extra], capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ, **(env or {})))
    if p.returncode != 0 and "Vulkan" in p.stderr and "device" in p.stderr:
        pytest.skip("no Vulkan device")
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stderr


def _pngs(d):
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d)) if f.endswith(".png")}


@pytest.mark.parametrize("bundle", BUNDLES, ids=[os.path.basename(b) for b in BUNDLES])
def test_cams_per_pass_byte_identical(bundle, tmp_path):
    ref_dir = str(tmp_path / "n1")
    _render(bundle, ref_dir, 1, extra=("--png-dir", ref_dir))
    ref = _pngs(ref_dir)
    assert ref
    for n in (2, 4, 8, 16):
        d = str(tmp_path / ("n%d" % n))
        log = _render(bundle, d, n, extra=("--png-dir", d))
        got = _pngs(d)
        assert got.keys() == ref.keys()
        bad = [f for f in ref if ref[f] != got[f]]
        print("N=%d: %d frames, %d differ; %s" % (
            n, len(ref), len(bad), [l for l in log.splitlines() if "multi-frame" in l]))
        assert not bad, "N=%d differs from the per-chunk path on %s" % (n, bad[:5])


def _pose_stack_bundle():
    """A bundle the HOST placement reference can render. Since GPU skinning
    (perf-skin) the exporter ships bone palettes by default and host
    placement refuses those bundles; only `--export-pose-stacks` bundles
    (manifest players.mode == "pose-stacks") carry the CPU pose stacks it
    places. VKR_POSE_STACK_BUNDLE names one explicitly; otherwise the first
    such bundle in VKR_BATCH_BUNDLES is used."""
    import json
    cands = [os.path.expanduser(os.environ["VKR_POSE_STACK_BUNDLE"])] \
        if os.environ.get("VKR_POSE_STACK_BUNDLE") else BUNDLES
    for b in cands:
        try:
            m = json.load(open(os.path.join(b, "manifest.json")))
        except OSError:
            continue
        if (m.get("players") or {}).get("mode") == "pose-stacks":
            return b
    return None


def test_device_player_placement_exact(tmp_path):
    bundle = _pose_stack_bundle()
    if bundle is None:
        pytest.skip("host placement (VKR_PM_HOST_PLACE=1) needs a bundle "
                    "exported with --export-pose-stacks (players.mode == "
                    "'pose-stacks'); none given -- set VKR_POSE_STACK_BUNDLE")
    arrs = {}
    for tag, env in (("dev", {}), ("host", {"VKR_PM_HOST_PLACE": "1"})):
        d = str(tmp_path / tag)
        _render(bundle, d, 1, env=env, extra=("--aov-dump", d))
        arrs[tag] = d
    n = 0
    for f in sorted(os.listdir(arrs["dev"])):
        if not f.endswith(".npz"):
            continue
        a = np.load(os.path.join(arrs["dev"], f))
        b = np.load(os.path.join(arrs["host"], f))
        for k in a.files:
            if k.startswith("pm_posw") or k.startswith("pm_cnt"):
                assert a[k].tobytes() == b[k].tobytes(), (f, k)
                n += 1
    if n == 0:
        pytest.skip("bundle draws no players")
