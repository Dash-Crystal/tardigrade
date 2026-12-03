"""Check a scene bundle's per-frame records against a torch AOV dump of the
same run (same argv minus --export-bundle).

    python src/vk_render/tools/bundle_vs_aov.py BUNDLE AOVDIR [AOVDIR ...]

Per dumped batch (chunkNNNN.npz) and per inner world chunk it rebuilds,
FROM THE BUNDLE ONLY:
  * mvp / eye / fwd / tsec                       -> == the dump's (bitwise)
  * the chunk's face list (sched/vis_ranges into static/LOD_*), then
    render_window's `used, remapped = torch.unique(...)` compaction
    -> tri_o/k/b and every per-face table (tri_mat_o, tri_mid_o, tri_cut_k,
       tri_mat2_o, ...), uv_attr, uv2_attr, vc_attr, vpaint_attr (bitwise)
  * clip = einsum(mvp, VS_VPOS_H[used]) on the render device (torch,
    the renderer's own op)                        -> == the dump's clip
  * playermodels (pm_posw_<team>/pm_nrmw_/pm_tanw_, pm_nslots_, pm_page_*
    when the dump has them): placed vertices from pose + instance records
    (export_bundle.player_vertices)               -> == torch's (bitwise)
Exit 1 on any mismatch. Prints one line per check.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import export_bundle as xb  # noqa: E402

FACE_TABLES = {  # AOV name -> (static table, class)
    "tri_mat_o": ("LOD_MAT", 0), "tri_mid_o": ("LOD_MATID", 0),
    "tri_mat2_o": ("LOD_MAT2", 0), "tri_has2_o": ("LOD_HAS2", 0),
    "tri_params_o": ("LOD_PARAMS", 0), "tri_norm_o": ("LOD_NORM", 0),
    "tri_mat_k": ("LOD_MAT", 1), "tri_norm_k": ("LOD_NORM", 1),
    "tri_mid_k": ("LOD_MATID", 1), "tri_cut_k": ("LOD_CUT", 1),
    "tri_mat_b": ("LOD_MAT", 2), "tri_mat2_b": ("LOD_MAT2", 2),
    "tri_has2_b": ("LOD_HAS2", 2), "tri_params_b": ("LOD_PARAMS", 2),
    "tri_norm_b": ("LOD_NORM", 2), "tri_mid_b": ("LOD_MATID", 2),
}


class Report:
    def __init__(self):
        self.n = self.bad = 0

    def eq(self, tag, got, want):
        self.n += 1
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and np.array_equal(got, want)
        if not ok:
            self.bad += 1
            d = ""
            if got.shape == want.shape and got.size:
                d = (f" max|d| {np.abs(got.astype(np.float64) - want.astype(np.float64)).max():.3g}"
                     f" ndiff {int((got != want).sum())}")
            print(f"  MISMATCH {tag}: {got.shape} {got.dtype} vs "
                  f"{want.shape} {want.dtype}{d}")
        return ok


def _g(bd, name):
    return bd.global_value(name)


def check_dump(bd, aov, rep, torch=None, dev=None):
    rowf = {int(r): i for i, r in enumerate(bd.frames("row"))}
    chunks = bd.sched("chunks")
    uvstage = bool(_g(bd, "UVSTAGE_ON"))
    uvsrc = _g(bd, "UV_ATTR_ALL") if uvstage else _g(bd, "uvs")
    vph = _g(bd, "VS_VPOS_H")
    files = sorted(f for f in os.listdir(aov) if f.startswith("chunk"))
    for fn in files:
        c = np.load(os.path.join(aov, fn))
        f0 = int(c["frame0"])
        B = int(c["mvp"].shape[0])
        fr = [rowf[f0 + i] for i in range(B)]
        okb = all([rep.eq(f"{fn} {k}", bd.frames(k)[fr], c[k])
                   for k in ("mvp", "eye", "fwd", "tsec") if k in c.files])
        nper = 0
        geo = 0
        for (c0, c1) in c["world_rows"].tolist():
            sfx = "" if geo == 0 else f"@{geo}"
            geo += 1
            ci = [i for i in range(len(chunks))
                  if int(chunks[i, 1]) == f0 + c0 and int(chunks[i, 2]) == f0 + c1]
            if len(ci) != 1:
                rep.eq(f"{fn} chunk rows {f0 + c0}:{f0 + c1}", 0, 1)
                continue
            ci = ci[0]
            faces_g = bd.visible_faces(ci)
            F = bd.static("LOD_FACES")[faces_g]
            mode = bd.static("LOD_MODE")[faces_g]
            used, inv = np.unique(F.reshape(-1).astype(np.int64),
                                  return_inverse=True)
            local = inv.reshape(-1, 3).astype(np.int32)
            for nm, cls in (("tri_o", 0), ("tri_k", 1), ("tri_b", 2)):
                if nm + sfx in c.files:
                    rep.eq(f"{fn} {nm + sfx}", local[mode == cls], c[nm + sfx])
                    nper += 1
            for nm, (tab, cls) in FACE_TABLES.items():
                if nm + sfx in c.files:
                    rep.eq(f"{fn} {nm + sfx}",
                           bd.static(tab)[faces_g][mode == cls], c[nm + sfx])
                    nper += 1
            for nm, src in (("uv_attr", uvsrc), ("uv2_attr", _g(bd, "uvs2")),
                            ("vc_attr", _g(bd, "vcolor")),
                            ("vpaint_attr", _g(bd, "VPAINT"))):
                if nm + sfx in c.files and src is not None:
                    rep.eq(f"{fn} {nm + sfx}", np.asarray(src)[used], c[nm + sfx])
                    nper += 1
            if "clip" + sfx in c.files and torch is not None:
                m = torch.from_numpy(np.ascontiguousarray(
                    bd.frames("mvp")[[rowf[r] for r in range(f0 + c0, f0 + c1)]])).to(dev)
                v = torch.from_numpy(np.ascontiguousarray(vph[used])).to(dev)
                clip = torch.einsum("bij,nj->bni", m, v).contiguous().cpu().numpy()
                rep.eq(f"{fn} clip{sfx}", clip, c["clip" + sfx])
                nper += 1
        # players
        pm = [k[len("pm_posw_"):] for k in c.files if k.startswith("pm_posw_")]
        npm = 0
        for team in pm:
            for i in range(B):
                for what, key in (("pos", "pm_posw_"), ("nrm", "pm_nrmw_"),
                                  ("tan", "pm_tanw_")):
                    got = xb.player_vertices(bd, fr[i], "team", team, what)
                    if len(got) != 1:
                        rep.eq(f"{fn} pm draw {team} f{f0 + i}", len(got), 1)
                        continue
                    rep.eq(f"{fn} {key}{team}[{i}]", list(got.values())[0],
                           c[key + team][i])
                    npm += 1
            d = [di for di in range(len(bd.sched("pm_draws")))
                 if int(bd.sched("pm_draws")[di, 0]) == int(bd.frames("call")[fr[0]])
                 and bd.manifest["players"]["bundles"][int(bd.sched("pm_draws")[di, 2])]["name"] == team]
            if f"pm_nslots_{team}" in c.files and d:
                rep.eq(f"{fn} pm_nslots_{team}", int(bd.sched("pm_draws")[d[0], 3]),
                       int(c[f"pm_nslots_{team}"]))
            bm = [b for b in bd.manifest["players"]["bundles"] if b["name"] == team][0]
            for mi, pg in enumerate(bm["pages"]):
                for slot, desc in pg.get("dict", {}).items():
                    k = f"pm_page_{team}_{mi}_{slot}"
                    if k in c.files and isinstance(desc, dict) and "array" in desc:
                        rep.eq(f"{fn} {k}", bd.array(desc["array"]), c[k])
                        npm += 1
        print(f"{fn}: rows {f0}..{f0 + B - 1} camera {'ok' if okb else 'BAD'}, "
              f"{geo} inner chunks / {nper} geometry checks, {npm} player checks"
              f" (running total {rep.n - rep.bad}/{rep.n} equal)", flush=True)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    bd = xb.load_bundle(argv[1])
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch, dev = None, None
    rep = Report()
    for aov in argv[2:]:
        print(f"== {aov}")
        check_dump(bd, aov, rep, torch, dev)
    miss = xb.check_keys(bd)
    print(f"pass-key coverage: {'all covered' if not miss else miss}")
    print(f"TOTAL {rep.n - rep.bad}/{rep.n} checks bit-equal")
    return 1 if (rep.bad or miss) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
