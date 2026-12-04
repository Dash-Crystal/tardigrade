"""End-to-end Vulkan backend: lod/culling equality and the final-frame gate.

Runs the real renderer (`gpu_render.py --backend vulkan --vk-check`) with
the production flags of REFERENCE_DUMPS.md on the first two frames of the
reference window (inferno p0 ego, ticks 530-534, --lod-per-frame, batch 2)
through `tools/e2e_run.sh`, then checks:

  * test_lod_culling_equal: every batch prints `VKCHECK lod/culling: EQUAL`,
    i.e. the visible cluster ids (lod_idx), their LOD levels (lod_lvl),
    clip and every tri_* table of every inner chunk are identical to the
    torch render_window's of the same batch (tolerance 0).
  * test_gate_vs_live_torch: every frame passes parity.frame_gate against
    the torch frame of the same run.
  * test_gate_vs_reference_dump: the Vulkan PNGs pass the gate against the
    reference dump's PNGs (`aov/inferno_p0_ego_prod4/png`, rendered by torch
    on the other GPU), an independent reference.

  * test_surf_fam_window: the surf_fam camera (tests/data/surf_fam.camera.json,
    the only window drawing water / vertexlit / black_unlit /
    lightmappedgeneric): lod/culling EQUAL; all 4 frames pass the gate and
    the raster AOVs (rast_o/k/b) are identical to torch's. Frame 0 used to
    fail on a coplanar reversed-winding duplicate surface (material 297);
    the cudaraster-exact raster (BUILD.md) resolves that tie as nvdiffrast.

If passes_surf.py is absent the run adds the DEBUG option
`--vk-torch-fallback surface_pbr,sfam`; the test says so in its output.

Skips when vkr, the built build/python, the world content or the dump are
absent. Needs about 3 minutes and 30 GB of VRAM on one GPU.

    GPU=0 python -m pytest -q -s src/vk_render/tests/test_e2e.py

Run it in its OWN pytest process: the renderer subprocess needs most of
the GPU's memory, and the other suites keep CUDA/Vulkan contexts alive
(collected together, the subprocess hits cudaMalloc OOM).
"""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_VKR_DIR = os.path.dirname(_HERE)
ROOT = os.path.dirname(os.path.dirname(_VKR_DIR))
sys.path.append(_VKR_DIR)
import parity  # noqa: E402

R = os.path.expanduser(os.environ.get("VKR_RENDER_ROOT", "~/tardigrade-render"))
DUMP = os.path.join(R, "aov", "inferno_p0_ego_prod4")   # torch PNGs after FIXES.md (incl. #6)
OUT = os.environ.get("VKR_E2E_OUT", os.path.join(ROOT, "out", "test_e2e"))
NFRAMES = 2


def _skip_reason():
    if not os.path.exists(os.path.join(ROOT, "build", "python", "vkr")):
        return "vkr not built (build/python/vkr)"
    if not os.path.exists(os.path.join(R, "content", "worlds",
                                       "de_inferno.pt")):
        return "world content absent"
    if not os.path.isdir(os.path.join(DUMP, "png")):
        return "reference dump absent"
    return None


_RUN = {}


def _run():
    if "log" in _RUN:
        return _RUN
    extra = ["--vk-check", "--png-dir", os.path.join(OUT, "png")]
    if not os.path.exists(os.path.join(_VKR_DIR, "passes_surf.py")):
        print("test_e2e: passes_surf not merged -> DEBUG "
              "--vk-torch-fallback surface_pbr,sfam", flush=True)
        extra += ["--vk-torch-fallback", "surface_pbr,sfam"]
    cmd = [os.path.join(_VKR_DIR, "tools", "e2e_run.sh"), "ego", "530",
           str(530 + 2 * NFRAMES), OUT] + extra
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       timeout=3600)
    with open(os.path.join(OUT, "run.log")) as fh:
        log = fh.read()
    _RUN.update(rc=p.returncode, log=log)
    return _RUN


@pytest.fixture(scope="module")
def run():
    why = _skip_reason()
    if why:
        pytest.skip(why)
    r = _run()
    assert "RC=0" in r["log"], r["log"][-3000:]
    return r


def test_lod_culling_equal(run):
    lines = re.findall(r"VKCHECK lod/culling: (\w+) \((\d+) tables", run["log"])
    assert lines, "no VKCHECK lod/culling line"
    for verdict, n in lines:
        assert verdict == "EQUAL" and int(n) > 0, lines
    # and nothing non-identical among the geometry rows of the AOV table
    bad = [m for m in re.finditer(
        r"^((?:lod_idx|lod_lvl|clip|tri_\w+|\w+_attr)(?:@\d+)?)\s+(\S+)",
        run["log"], re.M) if m.group(2) not in ("0.0000",)]
    assert not bad, [m.group(0) for m in bad]


def test_gate_vs_live_torch(run):
    g = re.findall(r"VKCHECK gate f(\d+): (PASS|FAIL) psnr (\S+)", run["log"])
    assert len(g) == NFRAMES, g
    assert all(v == "PASS" for _, v, _ in g), g


def test_gate_vs_reference_dump(run):
    from PIL import Image
    pngs = sorted(os.listdir(os.path.join(OUT, "png")))
    pngs = [p for p in pngs if p.endswith(".png")][:NFRAMES]
    assert len(pngs) == NFRAMES, pngs
    for p in pngs:
        got = np.asarray(Image.open(os.path.join(OUT, "png", p)).convert("RGB"))
        ref = np.asarray(Image.open(os.path.join(DUMP, "png", p)).convert("RGB"))
        gate = parity.frame_gate(ref, got)
        print(f"test_e2e {p}: {gate}", flush=True)
        assert gate["pass"], (p, gate)


def test_surf_fam_window():
    why = _skip_reason()
    if why:
        pytest.skip(why)
    out = OUT + "_fam"
    cmd = [os.path.join(_VKR_DIR, "tools", "e2e_run.sh"), "fam", "0", "8",
           out, "--vk-check"]
    env = dict(os.environ, CAMJSON=os.path.join(_HERE, "data",
                                                "surf_fam.camera.json"))
    subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                   timeout=3600)
    with open(os.path.join(out, "run.log")) as fh:
        log = fh.read()
    assert "RC=0" in log, log[-3000:]
    lod = re.findall(r"VKCHECK lod/culling: (\w+)", log)
    assert lod and all(v == "EQUAL" for v in lod), lod
    g = dict((int(f), v) for f, v, _ in re.findall(
        r"VKCHECK gate f(\d+): (PASS|FAIL) psnr (\S+)", log))
    assert len(g) == 4, g
    assert all(v == "PASS" for v in g.values()), g
    # the raster classes are bit-identical to torch's (cudaraster-exact raster)
    for m in re.finditer(r"^(rast_[okb])(?:@\d+)?\s+(\S+)", log, re.M):
        assert m.group(2) == "0.0000", m.group(0)
