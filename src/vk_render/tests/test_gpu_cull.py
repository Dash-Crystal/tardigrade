"""GPU culling / LOD / face-order decision (cull_lod.comp + cull_expand.comp)
against torch -- EXACT equality, no tolerance.

The reference is the renderer's own torch code, re-stated op for op on CUDA
(45_sky.py:317 cluster_visibility, 80_render_window.py:48-66 visibility.any /
bucketize / segment_gather / class split). Data: the world tables and camera
rows of real bundles (env VKR_CULL_BUNDLES, comma list; default the ws-2
bundles), every call's batch shape exactly as exported, plus synthetic batch
shapes and adversarial clusters placed exactly ON the frustum planes and LOD
boundaries.

GPU-gated: skips without a Vulkan device / CUDA / bundles.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
vkr = pytest.importorskip("vkr")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA (torch reference)", allow_module_level=True)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import passes_frame as pf  # noqa: E402

_DEF = ",".join(os.path.expanduser(f"~/tardigrade-render/bundles/{b}") for b in (
    "inferno_p0_ego_prodw5", "surf_fam", "dust2_tower", "geom_check",
    "p0_ego_full"))
BUNDLES = [b for b in os.environ.get("VKR_CULL_BUNDLES", _DEF).split(",")
           if os.path.isdir(b)]
DEV = "cuda"


@pytest.fixture(scope="module")
def ctx():
    try:
        return vkr.Context(device_index=int(os.environ.get("VKR_DEVICE", "0")))
    except Exception as e:     # pragma: no cover
        pytest.skip(f"no Vulkan device: {e}")


def _load(bd):
    st = lambda n: np.load(f"{bd}/static/{n}.npy")  # noqa: E731
    fr = lambda n: np.load(f"{bd}/frames/{n}.npy")  # noqa: E731
    sc = lambda n: np.load(f"{bd}/sched/{n}.npy")   # noqa: E731
    import json
    man = json.load(open(f"{bd}/manifest.json"))
    face0 = list(man["world"]["LOD_FACE0"])
    return dict(centers_h=st("centers_h"), centers=st("centers"),
                radii=st("radii"), lod_dist=st("lod_dist"),
                level_begin=st("level_begin"), level_counts=st("level_counts"),
                mode=st("LOD_MODE"), face0=face0, mvp=fr("mvp"), eye=fr("eye"),
                calls=sc("calls"), chunks=sc("chunks"),
                no_lod=bool(man["args"].get("no_lod", False)))


# ---------------------------------------------------- torch reference ----
def torch_ref(w, mvp, eye, chunks, centers_h=None, radii=None, centers=None,
              lod_dist=None):
    """80_render_window.py:20-66 on CUDA, per inner chunk of ONE call."""
    ch = torch.tensor(w["centers_h"] if centers_h is None else centers_h, device=DEV)
    rad = torch.tensor(w["radii"] if radii is None else radii, device=DEV)
    cen = torch.tensor(w["centers"] if centers is None else centers, device=DEV)
    ld = torch.tensor(w["lod_dist"] if lod_dist is None else lod_dist, device=DEV)
    lb = torch.tensor(w["level_begin"], device=DEV).long()
    lc = torch.tensor(w["level_counts"], device=DEV).long()
    mode = torch.tensor(w["mode"], device=DEV)
    mb = torch.tensor(mvp, device=DEV)
    ey = torch.tensor(eye, device=DEV)
    planes = torch.stack([mb[:, 3] + mb[:, 0], mb[:, 3] - mb[:, 0],
                          mb[:, 3] + mb[:, 1], mb[:, 3] - mb[:, 1],
                          mb[:, 3] + mb[:, 2], mb[:, 3] - mb[:, 2]], dim=1)
    norm = planes[..., :3].norm(dim=-1).clamp(min=1e-9)
    d = torch.einsum("bpk,ck->bpc", planes, ch) / norm[..., None]
    pfv = ~(d < -rad[None, None, :]).any(dim=1)

    def segment_gather(starts, lengths):
        total = int(lengths.sum())
        return torch.repeat_interleave(
            starts - lengths.cumsum(0) + lengths, lengths
        ) + torch.arange(total, device=DEV)

    out = []
    L = lb.shape[0]
    for c0, c1 in chunks:
        visible = pfv[c0:c1].any(dim=0)
        idx = visible.nonzero().squeeze(1)
        if w["no_lod"]:
            lvl = torch.zeros(len(idx), dtype=torch.long, device=DEV)
        else:
            dist = (cen[idx] - ey[c0:c1].mean(dim=0)).norm(dim=1)
            lvl = torch.bucketize(dist, ld[1:], right=True)
        gs = []
        for lv in range(L):
            sel = idx[lvl == lv]
            if not len(sel):
                continue
            gs.append(segment_gather(lb[lv][sel], lc[lv][sel]) + w["face0"][lv])
        G = torch.cat(gs) if gs else torch.zeros(0, dtype=torch.long, device=DEV)
        md = mode[G]
        out.append(dict(idx=idx.cpu().numpy(), lvl=lvl.cpu().numpy(),
                        cls=[G[md == m].cpu().numpy().astype(np.int64)
                             for m in range(3)],
                        eye_mean=ey[c0:c1].mean(dim=0).cpu().numpy()))
    return out


def gpu_run(ctx, cs, w, mvp, chunks, eye_mean):
    pfx, tot, vl = pf.cull_decide(ctx, cs, mvp, chunks, eye_mean,
                                  w["no_lod"], want_vl=True)
    res = []
    for k in range(len(chunks)):
        cls = []
        for m in range(3):
            n = int(tot[k][m])
            cls.append(pf.cull_expand(ctx, cs, pfx, k, m, n).numpy().astype(np.int64)
                       if n else np.zeros(0, np.int64))
        v = vl[k]
        idx = np.nonzero(v >= 0)[0]
        res.append(dict(tot=tot[k], idx=idx, lvl=v[idx], cls=cls))
    return res


def _compare(ref, got, tag):
    bad = []
    for k, (r, g) in enumerate(zip(ref, got)):
        if not np.array_equal(r["idx"], g["idx"]):
            bad.append(f"{tag} chunk {k}: visible set differs "
                       f"({len(r['idx'])} vs {len(g['idx'])})")
            continue
        if not np.array_equal(r["lvl"], g["lvl"]):
            bad.append(f"{tag} chunk {k}: LOD level differs on "
                       f"{int((r['lvl'] != g['lvl']).sum())} clusters")
        if int(g["tot"][3]) != len(r["idx"]):
            bad.append(f"{tag} chunk {k}: n_visible {g['tot'][3]} vs {len(r['idx'])}")
        for m in range(3):
            if not np.array_equal(r["cls"][m], g["cls"][m]):
                bad.append(f"{tag} chunk {k} class {m}: face list differs "
                           f"({len(r['cls'][m])} vs {len(g['cls'][m])})")
    return bad


def _calls(w):
    """Each exported call: (rows, chunks call-relative)."""
    out = []
    ch = w["chunks"]
    for cb, n, c0, cn, _d0, _dn in w["calls"].tolist():
        chunks = [(int(ch[i][1]) - cb, int(ch[i][2]) - cb)
                  for i in range(c0, c0 + cn)]
        out.append((cb, n, chunks))
    return out


@pytest.mark.parametrize("bd", BUNDLES or [pytest.param(None, marks=pytest.mark.skip)])
def test_tables_match_segments(bd):
    w = _load(bd)
    sc, so, rows, base = pf.build_cull_tables(w["level_begin"], w["level_counts"],
                                              w["mode"], w["face0"])
    L, C = w["level_begin"].shape
    rng = np.random.default_rng(0)
    for s in rng.integers(0, L * C, 200).tolist() + [0, L * C - 1]:
        lv, c = divmod(s, C)
        seg = np.arange(w["level_begin"][lv][c],
                        w["level_begin"][lv][c] + w["level_counts"][lv][c]) + w["face0"][lv]
        for m in range(3):
            want = seg[w["mode"][seg] == m]
            got = rows[base[m] + so[m][s]: base[m] + so[m][s] + sc[m][s]]
            assert np.array_equal(want, got), (bd, s, m)


@pytest.mark.parametrize("bd", BUNDLES or [pytest.param(None, marks=pytest.mark.skip)])
def test_bundle_calls_exact(ctx, bd):
    """Every call of the bundle, with its exported batch shape and chunking."""
    w = _load(bd)
    cs = pf.cull_static(ctx, w["centers_h"], w["radii"], w["lod_dist"],
                        w["level_begin"], w["level_counts"], w["mode"], w["face0"])
    bad, nch, nf = [], 0, 0
    for cb, n, chunks in _calls(w):
        mvp, eye = w["mvp"][cb:cb + n], w["eye"][cb:cb + n]
        ref = torch_ref(w, mvp, eye, chunks)
        got = gpu_run(ctx, cs, w, mvp, chunks, np.stack([r["eye_mean"] for r in ref]))
        bad += _compare(ref, got, f"{os.path.basename(bd)} call@{cb}")
        nch += len(chunks)
        nf += sum(len(c) for r in ref for c in r["cls"])
    print(f"{os.path.basename(bd)}: {nch} chunks, {nf:,} faces compared")
    assert not bad, "\n".join(bad[:20])


@pytest.mark.parametrize("B", [1, 2, 3, 5, 24])
def test_batch_shapes(ctx, B):
    """The einsum order switches at B = 3 (cuBLAS); both sides of it."""
    if not BUNDLES:
        pytest.skip("no bundle")
    w = _load(BUNDLES[0])
    cs = pf.cull_static(ctx, w["centers_h"], w["radii"], w["lod_dist"],
                        w["level_begin"], w["level_counts"], w["mode"], w["face0"])
    rng = np.random.default_rng(B)
    F = len(w["mvp"])
    rows = rng.integers(0, F, B)
    mvp = (w["mvp"][rows] * (1 + rng.normal(0, 3e-3, (B, 4, 4)))).astype(np.float32)
    eye = (w["eye"][rows] + rng.normal(0, 2.0, (B, 3))).astype(np.float32)
    for ck in (1, 2, B):
        chunks = [(c0, min(c0 + ck, B)) for c0 in range(0, B, ck)]
        ref = torch_ref(w, mvp, eye, chunks)
        got = gpu_run(ctx, cs, w, mvp, chunks, np.stack([r["eye_mean"] for r in ref]))
        bad = _compare(ref, got, f"B={B} ck={ck}")
        assert not bad, "\n".join(bad[:20])


@pytest.mark.parametrize("B", [1, 2, 3, 8])
def test_adversarial_on_planes(ctx, B):
    """Clusters whose sphere touches a frustum plane EXACTLY (torch's d ==
    -r, and one float32 ulp either side), and clusters whose LOD distance is
    exactly a lod_dist boundary (and one ulp either side)."""
    if not BUNDLES:
        pytest.skip("no bundle")
    w = _load(BUNDLES[0])
    rng = np.random.default_rng(100 + B)
    F = len(w["mvp"])
    mvp = w["mvp"][rng.integers(0, F, B)].astype(np.float32)
    eye = w["eye"][rng.integers(0, F, B)].astype(np.float32)
    C0 = len(w["centers_h"])
    cen = w["centers"][rng.integers(0, C0, 600)].astype(np.float32)
    cen = (cen + rng.normal(0, 5.0, cen.shape)).astype(np.float32)
    ch = np.concatenate([cen, np.ones((len(cen), 1), np.float32)], 1)
    # torch's own d for those centres (same op order as the reference)
    mb = torch.tensor(mvp, device=DEV)
    planes = torch.stack([mb[:, 3] + mb[:, 0], mb[:, 3] - mb[:, 0],
                          mb[:, 3] + mb[:, 1], mb[:, 3] - mb[:, 1],
                          mb[:, 3] + mb[:, 2], mb[:, 3] - mb[:, 2]], dim=1)
    norm = planes[..., :3].norm(dim=-1).clamp(min=1e-9)
    d = (torch.einsum("bpk,ck->bpc", planes, torch.tensor(ch, device=DEV))
         / norm[..., None]).cpu().numpy()                     # (B, 6, C)
    # radius = -d at a random (frame, plane): exactly on the boundary, and
    # the float32 neighbours
    bb = rng.integers(0, B, len(cen))
    pp = rng.integers(0, 6, len(cen))
    r0 = -d[bb, pp, np.arange(len(cen))]
    r0 = np.where(np.isfinite(r0), r0, 1.0).astype(np.float32)
    sel = np.arange(len(cen)) % 3
    rad = np.where(sel == 0, r0, np.where(sel == 1, np.nextafter(r0, np.float32(np.inf)),
                                          np.nextafter(r0, np.float32(-np.inf)))).astype(np.float32)
    rad = np.abs(rad).astype(np.float32)
    # LOD boundary clusters: dist exactly lod_dist[k] along x from the mean eye
    em = torch.tensor(eye, device=DEV).mean(dim=0).cpu().numpy()
    extra = []
    for k in range(1, len(w["lod_dist"])):
        bnd = np.float32(w["lod_dist"][k])
        for v in (bnd, np.nextafter(bnd, np.float32(0)), np.nextafter(bnd, np.float32(1e9))):
            extra.append([em[0] + v, em[1], em[2]])
    extra = np.asarray(extra, np.float32)
    cen2 = np.concatenate([cen, extra]).astype(np.float32)
    ch2 = np.concatenate([cen2, np.ones((len(cen2), 1), np.float32)], 1)
    rad2 = np.concatenate([rad, np.full(len(extra), 1e6, np.float32)])
    C = len(cen2)
    # one face per cluster per level, alternating classes
    L = len(w["lod_dist"])
    lb = np.arange(L * C, dtype=np.int64).reshape(L, C) - np.arange(L)[:, None] * C
    lc = np.ones((L, C), np.int64)
    face0 = [lv * C for lv in range(L + 1)]
    mode = (np.arange(L * C) % 3).astype(np.int32)
    w2 = dict(w, centers_h=ch2, centers=cen2, radii=rad2, level_begin=lb,
              level_counts=lc, face0=face0, mode=mode, no_lod=False)
    cs = pf.cull_static(ctx, ch2, rad2, w["lod_dist"], lb, lc, mode, face0)
    chunks = [(b, b + 1) for b in range(B)] + [(0, B)]
    for chs in ([(b, b + 1) for b in range(B)], [(0, B)]):
        ref = torch_ref(w2, mvp, eye, chs)
        got = gpu_run(ctx, cs, w2, mvp, chs, np.stack([r["eye_mean"] for r in ref]))
        bad = _compare(ref, got, f"adversarial B={B} chunks={len(chs)}")
        assert not bad, "\n".join(bad[:20])
    del chunks
