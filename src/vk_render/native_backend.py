"""The "native" CS2 renderer backend: export a scene bundle with the torch
renderer's own setup and decision code, then render every frame with the C++
Vulkan driver `vkr_render` (README.md in this directory).

    render_session(argv, cwd) -> subprocess.CompletedProcess

`argv` is exactly what the torch backend would receive (`gpu_render.py` argv).
Output files are the same: `--session-out DIR/<agent id>.mp4` per session agent,
or `--out PATH` for a single camera -- vkr_render writes the paths recorded in
the bundle manifest, relative to `cwd` like the torch renderer.

Environment:
  VKR_RENDER       path to the vkr_render executable
                   (default: src/vk_render/build/bin/vkr_render)
  VKR_DEVICE       Vulkan device index for vkr_render (default 0; vkr numbers
                   NVIDIA devices in PCI-bus order -- set CUDA_DEVICE_ORDER=
                   PCI_BUS_ID so CUDA_VISIBLE_DEVICES uses the same numbering)
  VKR_BUNDLE_DIR   where the temporary bundle goes (default: beside the outputs;
                   a bundle is ~4.5 GiB, mostly world static)
  VKR_KEEP_BUNDLE  1 = keep the bundle after rendering (debugging)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_CORE = os.path.join(os.path.dirname(_HERE), "counter_strike_render",
                     "gpu_render.py")
_DEFAULT_EXE = os.path.join(_HERE, "build", "bin", "vkr_render")


def _flag(argv, name):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


def _bundle_parent(argv, cwd):
    if os.environ.get("VKR_BUNDLE_DIR"):
        return os.environ["VKR_BUNDLE_DIR"]
    out = _flag(argv, "--session-out") or os.path.dirname(_flag(argv, "--out") or "")
    return os.path.join(cwd, out) if out else cwd


def render_session(argv, cwd):
    argv = list(argv)
    if "--export-bundle" in argv or "--backend" in argv:
        return subprocess.CompletedProcess(
            argv, 2, "", "REFUSED: the native backend adds --export-bundle "
            "itself and renders with vkr_render; do not pass --export-bundle "
            "or --backend in its argv")
    exe = os.environ.get("VKR_RENDER", _DEFAULT_EXE)
    if not os.access(exe, os.X_OK):
        return subprocess.CompletedProcess(
            argv, 2, "", f"REFUSED: vkr_render not found at {exe}; build it "
            f"(src/vk_render/BUILD.md) or set VKR_RENDER")
    parent = _bundle_parent(argv, cwd)
    os.makedirs(parent, exist_ok=True)
    bundle = tempfile.mkdtemp(prefix=".vkr_bundle_", dir=parent)
    out, err = [], []
    try:
        export = subprocess.run(
            [sys.executable, _CORE, *argv, "--export-bundle", bundle],
            cwd=cwd, capture_output=True, text=True)
        out.append(export.stdout)
        err.append(export.stderr)
        if export.returncode:
            return subprocess.CompletedProcess(
                argv, export.returncode, "".join(out),
                "".join(err) + f"\nnative backend: export failed "
                f"(rc={export.returncode})")
        render = subprocess.run(
            [exe, bundle, "--device", os.environ.get("VKR_DEVICE", "0")],
            cwd=cwd, capture_output=True, text=True)
        out.append(render.stdout)
        err.append(render.stderr)
        return subprocess.CompletedProcess(argv, render.returncode,
                                           "".join(out), "".join(err))
    finally:
        if os.environ.get("VKR_KEEP_BUNDLE") != "1":
            shutil.rmtree(bundle, ignore_errors=True)
