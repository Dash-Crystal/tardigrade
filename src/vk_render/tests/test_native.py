"""vkr_render (native C++ driver) on a scene bundle.

Runs `build/bin/vkr_render BUNDLE --frames 0:2 --aov-dump TMP` and checks:
  * the AOV npz loads with np.load (parity.py reads it unchanged) and holds
    the pipeline's AOV names;
  * against the torch AOV dump of the same window (VKR_NATIVE_DUMP): the
    final-frame gate of parity.py on post_blur_u8, and bit-equality of the
    AOVs that do not depend on raster ties / float64 (sky, csm, env_spec,
    wet_f0, wet_scatter, baked_probe_w);
  * against the Python-driven Vulkan passes (VKR_PYVK_CHECK = a
    VKR_CHECK_SAVE dir (with VKR_CHECK_SAVE_ALWAYS=1) of a `--backend vulkan --vk-check` run of the same
    window, optional): EVERY shared AOV bit-identical
    (tools/native_vs_pyvk.py).

Env: VKR_NATIVE_BIN (default build/bin/vkr_render), VKR_NATIVE_BUNDLE
(default ~/tardigrade-render/bundles/inferno_p0_ego_prodw4), VKR_NATIVE_DUMP
(default ~/tardigrade-render/aov/inferno_p0_ego_prodw4), VKR_PYVK_CHECK,
VKR_DEVICE. Skips when the binary, a Vulkan device or the bundle is absent.

    VKR_DEVICE=1 PYTHONPATH=build/python python -m pytest -q -s src/vk_render/tests/test_native.py
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
VK = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(VK))
sys.path.append(VK)

BIN = os.environ.get("VKR_NATIVE_BIN", os.path.join(ROOT, "build", "bin", "vkr_render"))
BUNDLE = os.path.expanduser(os.environ.get(
    "VKR_NATIVE_BUNDLE", "~/tardigrade-render/bundles/inferno_p0_ego_prodw4"))
DUMP = os.path.expanduser(os.environ.get(
    "VKR_NATIVE_DUMP", "~/tardigrade-render/aov/inferno_p0_ego_prodw4"))
PYVK = os.environ.get("VKR_PYVK_CHECK")
DEVICE = os.environ.get("VKR_DEVICE", "0")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(BIN) and os.path.exists(os.path.join(BUNDLE, "manifest.json"))),
    reason="needs build/bin/vkr_render and a scene bundle")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("native")
    aov = out / "aov"
    p = subprocess.run([BIN, BUNDLE, "--device", DEVICE, "--frames", "0:2", "--aov-dump", str(aov),
                        "--png-dir", str(out / "png"), "--out-dir", str(out / "vid"),
                        "--stats-json", str(out / "stats.json")],
                       capture_output=True, text=True, timeout=1800)
    print(p.stderr[-3000:])
    if p.returncode != 0 and "Vulkan" in p.stderr and "device" in p.stderr:
        pytest.skip("no Vulkan device")
    assert p.returncode == 0, p.stderr
    return out


def test_outputs(run):
    z = np.load(run / "aov" / "chunk0000.npz")
    for k in ("rast_o", "alb", "composed", "post_encode_u8", "post_blur_u8", "world_rows"):
        assert k in z.files, k
    assert z["post_blur_u8"].shape[0] == 2 and z["post_blur_u8"].dtype == np.uint8
    assert len(os.listdir(run / "png")) == 2
    vids = os.listdir(run / "vid")
    assert vids and all(os.path.getsize(run / "vid" / v) > 0 for v in vids)


def test_vs_torch(run):
    ref_p = os.path.join(DUMP, "chunk0000.npz")
    if not os.path.exists(ref_p):
        pytest.skip("no torch dump")
    from parity import frame_gate
    r = np.load(ref_p, mmap_mode="r")
    g = np.load(run / "aov" / "chunk0000.npz")
    gate = frame_gate(np.asarray(r["post_blur_u8"]), g["post_blur_u8"])
    print("frame gate vs torch:", gate)
    assert gate["pass"]
    for k in ("sky", "csm", "env_spec", "wet_f0", "wet_scatter", "baked_probe_w"):
        if k in r.files and k in g.files:
            assert np.array_equal(np.asarray(r[k]), g[k]), k


sys.path.append(os.path.join(VK, "tools"))


def test_vs_python_vulkan_exact(run):
    if not PYVK or not os.path.isdir(PYVK):
        pytest.skip("VKR_PYVK_CHECK not set")
    import native_vs_pyvk
    rc = native_vs_pyvk.main(["x", str(run / "aov"), PYVK])
    assert rc == 0
