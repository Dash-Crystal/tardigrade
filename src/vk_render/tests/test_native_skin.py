"""GPU skinning in vkr_render (players.mode gpu-skin) against torch's CPU poses.

Gated on data, skipped otherwise:
  VKR_SKIN_BUNDLES = "GPU_BUNDLE,STACKS_BUNDLE"  the same run exported twice,
                     normally and with --export-pose-stacks
  VKR_RENDER       = path to the vkr_render binary (default build/bin/vkr_render)
  VKR_CONTENT      = a content root with pm_bundles/ (for the anim_core check)
  VKR_ANIM_LIB     = anim_ref.so built from tools/anim_ref_capi.cpp

Measured (BUILD.md, "GPU skinning"): compose / palette / socket 0 differing
float64 values over 1,144 clips; pm_skin.comp 0 differing float32 values over
every compared pose; all frames byte-identical to the pose-stack bundle once
the two torch-nondeterministic statics (VOL, MAT_UVSCALE) are shared.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
VKR = os.environ.get("VKR_RENDER", os.path.join(HERE, "..", "..", "..", "build", "bin", "vkr_render"))
PAIR = os.environ.get("VKR_SKIN_BUNDLES", "")
NONDET = ("VOL.npy", "MAT_UVSCALE.npy")    # torch setup float atomics (FIXES.md / export notes)


def _pair():
    if not PAIR or "," not in PAIR:
        pytest.skip("VKR_SKIN_BUNDLES not set")
    g, s = PAIR.split(",", 1)
    if not (os.path.isdir(g) and os.path.isdir(s) and os.path.exists(VKR)):
        pytest.skip("bundles or vkr_render missing")
    return g, s


def _hybrid(g, s, d):
    """g with s's two nondeterministic statics (everything else linked)."""
    os.makedirs(os.path.join(d, "static"))
    for n in os.listdir(g):
        if n != "static":
            os.symlink(os.path.realpath(os.path.join(g, n)), os.path.join(d, n))
    for n in os.listdir(os.path.join(g, "static")):
        src = os.path.join(s if n in NONDET else g, "static", n)
        if n in NONDET:
            shutil.copy(src, os.path.join(d, "static", n))
        else:
            os.symlink(os.path.realpath(src), os.path.join(d, "static", n))
    return d


def _render(b, out, extra=(), env=None):
    os.makedirs(out, exist_ok=True)
    subprocess.run([VKR, b, "--device", os.environ.get("VKR_DEVICE", "0"), "--no-video",
                    "--png-dir", out, *extra], check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(os.listdir(out))


def test_frames_identical_to_pose_stacks(tmp_path):
    g, s = _pair()
    h = _hybrid(g, s, str(tmp_path / "hyb"))
    fa = _render(s, str(tmp_path / "stk"))
    fb = _render(h, str(tmp_path / "gpu"))
    assert fa == fb and fa
    diff = [f for f in fa if open(tmp_path / "stk" / f, "rb").read()
            != open(tmp_path / "gpu" / f, "rb").read()]
    assert not diff, f"{len(diff)} of {len(fa)} frames differ"


def test_skinned_vertices_bit_exact(tmp_path):
    g, s = _pair()
    env = dict(os.environ, VKR_SKIN_DUMP="1")
    aov = str(tmp_path / "aov")
    subprocess.run([VKR, g, "--device", os.environ.get("VKR_DEVICE", "0"), "--no-video",
                    "--frames", os.environ.get("VKR_SKIN_FRAMES", "0:16"), "--aov-dump", aov],
                   check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "skin_check.py"), g, s, aov],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_anim_core_matches_numpy():
    content, lib = os.environ.get("VKR_CONTENT"), os.environ.get("VKR_ANIM_LIB")
    if not (content and lib and os.path.exists(lib)):
        pytest.skip("VKR_CONTENT / VKR_ANIM_LIB not set")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "anim_ref_check.py"), content, lib,
                        "--n-t", "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_gpu_skin_bundle_has_no_pose_stacks():
    g, _s = _pair()
    import json
    m = json.load(open(os.path.join(g, "manifest.json")))
    assert m["players"]["mode"] == "gpu-skin"
    for b in m["players"]["bundles"]:
        p = np.load(os.path.join(g, b["poses"]["pos"]), mmap_mode="r")
        assert p.shape[0] == 1, "only the base pose may be stored"
