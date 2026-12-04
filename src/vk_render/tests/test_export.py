"""Scene-bundle writer / reader (export_bundle.py) and, when a real bundle is
available, its schema and pass-key coverage.

    python -m pytest -q src/vk_render/tests/test_export.py
    VKR_BUNDLE=~/tardigrade-render/bundles/inferno_p0_ego_prod \
        VKR_BUNDLE2=<same argv exported again> python -m pytest -q ...

Synthetic tests need only numpy (torch optional). The real-bundle tests
skip when VKR_BUNDLE is unset; VKR_BUNDLE2 (a second export of the same
argv) turns on the byte-determinism check of the full exporter.
"""
import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import export_bundle as xb  # noqa: E402

BUNDLE = os.path.expanduser(os.environ.get("VKR_BUNDLE", ""))
BUNDLE2 = os.path.expanduser(os.environ.get("VKR_BUNDLE2", ""))
TORCH_SETUP_NONDETERMINISTIC = {"static/MAT_UVSCALE.npy", "static/VOL.npy"}


# ------------------------------------------------------------ synthetic --
def _synthetic(root, seed=0):
    rng = np.random.default_rng(seed)
    W = xb.BundleWriter(root)
    G = {
        "SUN_COLOR": rng.random(3),                         # f64 -> f32
        "MAT_FAM": np.arange(7, dtype=np.int64),            # i64 -> i32
        "FLAGS": np.array([True, False, True]),             # bool -> u8
        "EXT2": {"a": 0, "b": 1},
        "GT_CSM": [(rng.random((4, 4)).astype(np.float32), 1.5)],
        "S": 0.0254, "NAME": "x", "NONE": None, "INF": float("inf"),
        "ZERO_D": np.float32(2.5),
        "NAMES": np.array(["p", "q"]),
        "fn": len,
    }
    shared = rng.random((5, 3)).astype(np.float32)
    G["ALIAS_A"] = shared
    G["ALIAS_B"] = shared
    out = {k: W.tree("static", k, v) for k, v in G.items()}
    F = 6
    fr = {"mvp": rng.random((F, 4, 4)).astype(np.float32),
          "row": np.arange(F, dtype=np.int64),
          "call": np.arange(F, dtype=np.int64) // 2,
          "pm_inst_begin": np.zeros(F, np.int64),
          "pm_inst_count": np.zeros(F, np.int64)}
    for k, v in fr.items():
        W.put("frames", k, v)
    W.put("sched", "chunks", np.array([[c, 2 * c, 2 * c + 2, 2 * c, 2, 0, 4, 10]
                                       for c in range(3)], np.int64))
    W.put("sched", "vis_ranges", np.array([[0, 3], [10, 2], [20, 5], [30, 1],
                                           [40, 4], [50, 6]], np.int64))
    W.put("sched", "chunk_t", np.array([0.1, 0.2, 0.3]), keep_f64=True)
    man = {"schema": xb.SCHEMA, "frames": {"count": F}, "globals": out,
           "args": {"lod_per_frame": True}, "decisions": {}}
    W.write_manifest(man)
    return G


def test_schema_and_dtypes(tmp_path):
    G = _synthetic(tmp_path)
    b = xb.load_bundle(tmp_path)
    m = b.manifest
    assert m["schema"] == xb.SCHEMA and b.n_frames == 6
    assert b.global_value("SUN_COLOR").dtype == np.float32
    assert b.global_value("MAT_FAM").dtype == np.int32
    assert b.global_value("FLAGS").dtype == np.uint8
    assert b.sched("chunk_t").dtype == np.float64        # keep_f64
    for rel, ent in m["arrays"].items():
        a = np.load(os.path.join(tmp_path, rel), mmap_mode="r")
        assert a.flags.c_contiguous
        assert a.dtype.str == ent["dtype"] and list(a.shape) == ent["shape"]
        assert a.dtype.byteorder in ("<", "|", "=")
        assert a.dtype.kind != "i" or a.dtype.itemsize <= 4
    # value tree
    assert b.global_value("EXT2") == {"a": 0, "b": 1}
    csm = b.global_value("GT_CSM")
    np.testing.assert_array_equal(csm[0][0], G["GT_CSM"][0][0])
    assert csm[0][1] == 1.5
    assert b.global_value("S") == 0.0254 and b.global_value("NONE") is None
    assert b.global_value("INF") == float("inf")
    assert float(b.global_value("ZERO_D")) == 2.5
    assert list(b.global_value("NAMES")) == ["p", "q"]
    assert m["globals"]["fn"] == {"callable": "len"}
    # aliasing: one file for one storage
    assert m["globals"]["ALIAS_B"].get("alias") is True
    assert m["globals"]["ALIAS_A"]["array"] == m["globals"]["ALIAS_B"]["array"]


def test_round_trip(tmp_path):
    G = _synthetic(tmp_path)
    b = xb.load_bundle(tmp_path)
    np.testing.assert_array_equal(b.global_value("SUN_COLOR"),
                                  G["SUN_COLOR"].astype(np.float32))
    np.testing.assert_array_equal(b.global_value("MAT_FAM"), np.arange(7))
    vf = b.visible_faces(1)
    np.testing.assert_array_equal(vf, [20, 21, 22, 23, 24, 30])


def test_determinism(tmp_path):
    _synthetic(tmp_path / "a")
    _synthetic(tmp_path / "b")
    ha = xb.load_bundle(tmp_path / "a").files_sha1()
    hb = xb.load_bundle(tmp_path / "b").files_sha1()
    assert ha == hb and "manifest.json" in ha


def test_int64_overflow_refused():
    with pytest.raises(OverflowError):
        xb.to_np(np.array([2**40], np.int64))


def test_pass_reads_cover_modules():
    reads = xb.all_pass_reads()
    assert "passes_geom" in reads and "passes_light" in reads
    assert "SKY_CUBE" in reads["passes_geom"]["ns"]
    assert "PROBE_T" in reads["passes_light"]["ns"]
    assert "pm_script" in reads["passes_players"]["ns"]
    assert "playermodels" in reads["passes_players"]["passes"]
    assert "raster" in reads["passes_geom"]["passes"]
    if "passes_surf" in reads:
        assert "T_WWAVES" in reads["passes_surf"]["literals"] + \
            reads["passes_surf"]["ns"]
    # a manifest missing a key the modules read is reported
    man = {"globals": {}, "decisions": {}, "args": {}}
    miss = xb.check_keys(man, reads)
    assert "SKY_CUBE" in miss["passes_geom"]["ns"]


def test_player_vertices_formula(tmp_path):
    """player_vertices reproduces torch's pm_place_batch expression order;
    checked here against a direct float32 evaluation (and against torch
    when available)."""
    rng = np.random.default_rng(3)
    W = xb.BundleWriter(tmp_path)
    nv, P = 7, 2
    pos = rng.normal(size=(P, nv, 3)).astype(np.float32) * 30
    rel = {w: W.put("static", f"pm.team.t.pose_{w}", pos) for w in
           ("pos", "nrm", "tan")}
    W.put("frames", "row", np.arange(1, dtype=np.int64))
    W.put("frames", "call", np.zeros(1, np.int64))
    W.put("frames", "pm_inst_begin", np.zeros(1, np.int64))
    W.put("frames", "pm_inst_count", np.array([1], np.int64))
    W.put("sched", "pm_draws", np.array([[0, 0, 0, 2]], np.int64))
    W.put("sched", "pm_inst_i", np.array([[0, 0, 1, 1, 0, 1]], np.int64))
    yaw = 37.25
    import math
    th = math.radians(yaw)
    inst = np.array([[math.cos(th), math.sin(th), 100.5, -20.25, 3.0]],
                    np.float32)
    W.put("sched", "pm_inst_f", inst)
    W.write_manifest({"schema": xb.SCHEMA, "frames": {"count": 1},
                      "players": {"S": float(np.float32(0.0254)), "bundles": [
                          {"kind": "team", "name": "t", "poses": rel}]}})
    b = xb.load_bundle(tmp_path)
    got = b and xb.player_vertices(b, 0, "team", "t", "pos")[0]
    assert got.shape == (2 * nv, 3)
    assert not got[:nv].any()                    # slot 0: no instance
    c, s, x, y, z = inst[0]
    a0, a1, a2 = pos[1][:, 0], pos[1][:, 1], pos[1][:, 2]
    S = np.float32(0.0254)
    want = np.stack([((a2 * s + a0 * c) + y) * S, (a1 + z) * S,
                     ((a2 * c - a0 * s) + x) * S], -1)
    np.testing.assert_array_equal(got[nv:], want)
    try:
        import torch
    except ImportError:
        return
    src = torch.from_numpy(pos[1])
    ct, st_ = torch.tensor(float(c)), torch.tensor(float(s))
    t0, t1, t2 = src[:, 0], src[:, 1], src[:, 2]
    r0 = t2 * st_ + t0 * ct
    r2 = t2 * ct - t0 * st_
    ref = torch.stack(((r0 + float(y)) * 0.0254, (t1 + float(z)) * 0.0254,
                       (r2 + float(x)) * 0.0254), -1).numpy()
    np.testing.assert_array_equal(got[nv:], ref)


# ----------------------------------------------------------- real bundle --
need_bundle = pytest.mark.skipif(
    not (BUNDLE and os.path.exists(os.path.join(BUNDLE, "manifest.json"))),
    reason="VKR_BUNDLE not set / no bundle")


@need_bundle
def test_real_bundle_schema():
    b = xb.load_bundle(BUNDLE)
    m = b.manifest
    F = b.n_frames
    for k, d in m["frames"]["arrays"].items():
        assert b.array(d["array"]).shape[0] == F, k
    for rel, ent in m["arrays"].items():
        assert os.path.exists(os.path.join(BUNDLE, rel)), rel
    ch = b.sched("chunks")
    assert ch.shape[1] == 8 and len(ch) == m["schedule"]["chunks"]
    assert b.sched("chunk_eye").shape == (len(ch), 3) \
        if "chunk_eye" in m["schedule"]["tables"] else True
    if "vis_ranges" in m["schedule"]["tables"]:       # --export-vis-ranges
        rngs = b.sched("vis_ranges")
        nf = b.static("LOD_FACES").shape[0]
        assert (rngs[:, 0] >= 0).all() and (rngs.sum(1) <= nf).all()
        assert (ch[:, 7] == [int(rngs[r0:r0 + rc, 1].sum())
                             for r0, rc in ch[:, 3:5].tolist()]).all()
    assert not xb.check_keys(b), xb.check_keys(b)
    assert m["selfcheck"]["players_bitexact"]["mismatch"] == 0
    assert m["passes"] and [p["name"] for p in m["passes"]][0] == \
        "cluster_visibility"
    if m["outputs"]["kind"] != "none":
        argv = (m["outputs"]["argv"] if m["outputs"]["kind"] == "single"
                else m["outputs"]["agents"][0]["argv"])
        assert argv[-1].endswith(".mp4") and "-i" in argv


@need_bundle
@pytest.mark.skipif(not (BUNDLE2 and os.path.exists(BUNDLE2)),
                    reason="VKR_BUNDLE2 (second export) not given")
def test_real_bundle_deterministic():
    """Every array file byte-identical; the manifest identical except the
    one value that names the output directory (args.export_bundle)."""
    a, b = xb.load_bundle(BUNDLE), xb.load_bundle(BUNDLE2)
    ha, hb = a.files_sha1(), b.files_sha1()
    ha.pop("manifest.json")
    hb.pop("manifest.json")
    assert set(ha) == set(hb)
    diff = {k for k in ha if ha[k] != hb[k]}
    # The renderer's SETUP is not run-to-run deterministic for these two
    # (float atomics: MAT_UVSCALE = index_add_ in 05_part.py:760, VOL built
    # in 03_part.py); the exporter writes what the namespace holds.
    assert diff <= TORCH_SETUP_NONDETERMINISTIC, diff
    ma, mb = json.loads(json.dumps(a.manifest)), json.loads(json.dumps(b.manifest))
    ma["args"].pop("export_bundle")
    mb["args"].pop("export_bundle")
    assert ma == mb


def test_pipeline_order_applies_module_inserts():
    """passes_surf adds "sfam" after "weather" at register() time, which never
    runs under --backend torch; the exporter must apply the same INSERT_AFTER
    (a bundle without sfam silently skipped the SFAM block in vkr_render)."""
    assert xb.pass_inserts().get("sfam") == "weather"
    order = xb.pipeline_order(["dirocc", "ss_shadow", "weather", "gt_baked"])
    assert order == ["dirocc", "ss_shadow", "weather", "sfam", "gt_baked"]
    assert xb.pipeline_order(order) == order          # idempotent
