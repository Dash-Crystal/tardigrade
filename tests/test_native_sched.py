"""vk_render_match.py planning/parsing (no hosts needed) and vkr_render
--agents / skip exactness (GPU, opt-in: VKR_SCHED_BIN + VKR_SCHED_BUNDLE)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vk_render_match as M  # noqa: E402


class FakeHost:
    def __init__(self, manifest):
        self.m = manifest

    def run(self, cmd, check=True, **kw):
        m = self.m

        class R:
            stdout = json.dumps(m)
            returncode = 0
        return R()


def test_bundle_units_reads_session_agents():
    m = {"outputs": {"kind": "session", "agents": [
        {"index": 0, "id": "p0_ego", "path": "o/p0_ego.mp4", "n": 444, "rows": [0, 444]},
        {"index": 1, "id": "p1_ego", "path": "o/p1_ego.mp4", "n": 300, "rows": [456, 756]}]}}
    u = M.bundle_units(FakeHost(m), "b", "ego")
    assert u == [("ego", 0, "p0_ego", 444), ("ego", 1, "p1_ego", 300)]


def test_bundle_units_refuses_non_session():
    with pytest.raises(RuntimeError):
        M.bundle_units(FakeHost({"outputs": {"kind": "single"}}), "b", "ego")


def test_plan_lpt_balances_and_covers_every_unit_once():
    units = [("ego", i, f"p{i}", n)
             for i, n in enumerate([900, 800, 700, 600, 500, 400, 300, 200, 100, 50])]
    slots = [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assign, load = M.plan(units, slots)
    assert sorted(u for s in slots for u in assign[s]) == sorted(units)
    assert sum(load.values()) == sum(u[3] for u in units)
    # LPT: no slot exceeds the mean by more than the largest unit
    assert max(load.values()) <= sum(u[3] for u in units) / len(slots) + 900


def test_plan_deterministic():
    units = [("gow", i, f"p{i}", 100) for i in range(10)]
    slots = [("a", 0), ("b", 0)]
    assert M.plan(units, slots) == M.plan(units, slots)


BIN = os.environ.get("VKR_SCHED_BIN")
BUNDLE = os.environ.get("VKR_SCHED_BUNDLE")


def _md5s(d):
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).glob("*")) if p.is_file() and p.suffix in (".mp4", ".png")}


@pytest.mark.skipif(not (BIN and BUNDLE), reason="set VKR_SCHED_BIN and VKR_SCHED_BUNDLE (GPU)")
def test_skip_and_agents_are_exact(tmp_path):
    dev = os.environ.get("VKR_DEVICE", "0")

    def run(*extra, out):
        subprocess.run([BIN, BUNDLE, "--device", dev, "--out-dir", str(tmp_path / out),
                        "--png-dir", str(tmp_path / (out + "_png")), *extra], check=True)
    run("--no-skip", out="full")
    run(out="skip")
    assert _md5s(tmp_path / "full") == _md5s(tmp_path / "skip")
    assert _md5s(tmp_path / "full_png") == _md5s(tmp_path / "skip_png")
    agents = [a["id"] for a in json.load(open(Path(BUNDLE) / "manifest.json"))["outputs"]["agents"]]
    for a in agents:
        run("--agents", a, out="split")
    assert _md5s(tmp_path / "split") == _md5s(tmp_path / "full")
