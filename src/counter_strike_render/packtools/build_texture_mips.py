#!/usr/bin/env python3
"""Regrade a world pack's texture pages to a larger edge, with the mip chain
taken from the textures' OWN shipped mips -- every other key unchanged.

HOW. `ash_to_world.py` reads each texture through `read_vtex(path, want)`,
which picks the SMALLEST SHIPPED MIP at least `want` wide and nearest-fits
it to the square. So building the pack once per level edge E, E/2, ..., 1
yields, at every level, the game's own mip of that size (for textures whose
native size is >= the level edge; smaller textures are nearest-upsampled
exactly as the 64-edge pack already did). No re-filtering: the mips are the
Valve-processed ones, including normal maps' mip processing.

WHY THIS IS SAFE TO GRAFT. Each level build re-runs the same builder on the
same ASH extraction, so every non-page key (geometry, face/material
indices, page INDICES such as face_mat/mat_nrm1/mat_ao) must come out
identical across levels -- checked, refused otherwise. The base pack's
non-page keys must also equal the level builds' (checked; `vcolor` is
excluded because the deployed pack predates a vcolor fix and is not
touched). Strongest check: the 64-edge level's pages must be byte-identical
to the base pack's pages when the base is a 64-edge pack.

Tint masks (`ecc_tmask_pages`, written by fam_analysis/colour_graft.py) are
decoded here at every level the same way colour_graft decodes them
(channel G of g_tHeightN, read_vtex with LZ4 allowed, nearest-fit), from
the texture paths in the ASH extraction's materials.pt. Page index k must
map to one texture path; the 64-edge level must equal the base pages.

WRITES (base pack copy):
  textures / aux / mat_normal_pages / mat_ao_pages / ecc_tmask_pages at E
  tex_mips  {key: [level1, level2, ...]}  uint8, same layout per level
  tex_edge  int E
  tex_mip_src str provenance

    python3 build_texture_mips.py --ash X.ash --tex-dir X.ash/textures \\
        --mat-paths X.fam_side.pt --base de_inferno.pt --edge 512 \\
        --work WORKDIR --out de_inferno.t512.pt
"""
import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ash_to_world as a2w  # noqa: E402
import bc_decode  # noqa: E402

PAGE_KEYS = ("textures", "aux", "mat_normal_pages", "mat_ao_pages")
# pack_generation hashes the builder options, which include the edge, so it
# legitimately differs per level; the output takes the top level's value.
NOT_COMPARED = set(PAGE_KEYS) | {"vcolor", "pack_generation"}


def _eq(x, y):
    if torch.is_tensor(x) or torch.is_tensor(y):
        return (torch.is_tensor(x) and torch.is_tensor(y)
                and x.shape == y.shape and torch.equal(x, y))
    return x == y


def build_level(a, e):
    out = os.path.join(a.work, f"lvl_{e}.pt")
    if os.path.exists(out):
        return out
    cmd = [sys.executable, os.path.join(HERE, "ash_to_world.py"),
           "--ash", a.ash, "--out", out + ".tmp", "--tex-dir", a.tex_dir,
           "--mat-paths", a.mat_paths, "--overlay-pages", "--ao-pages",
           "--tex-edge", str(e), "--allow-lz4"]
    log = os.path.join(a.work, f"lvl_{e}.log")
    with open(log, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"REFUSED: ash_to_world at edge {e} failed "
                         f"(rc {r.returncode}); see {log}")
    os.replace(out + ".tmp", out)
    return out


def decode_g(path, e):
    """colour_graft.decode_page at edge e, channel G only."""
    a2w.TEX = e
    r = a2w.read_vtex(path, want=e, allow_lz4=True)
    if r is None:
        raise ValueError(f"{path}: unreadable container")
    name, w, h, blk, fmt = r
    if blk is None:
        raise ValueError(f"{path}: no block bytes ({name})")
    px = bc_decode.decode(blk, fmt, w, h)
    page = a2w._fit(np.asarray(px, np.uint8), px.shape[1], px.shape[0])
    return page[..., 1].copy()


def tint_mask_paths(a, base):
    """page index -> texture path, from the ASH materials' g_tHeightN."""
    rows = torch.load(os.path.join(a.ash, "materials.pt"),
                      map_location="cpu", weights_only=False)["rows"]
    tm = base["ecc_tmask"]
    paths = {}
    for m, mp in enumerate(base["mat_paths"]):
        row = rows.get(mp) or rows.get(mp + "_c") or {}
        tp = row.get("texture_params") or {}
        for k in (0, 1):
            idx = int(tm[m, k])
            if idx < 0:
                continue
            rel = tp.get(f"g_tHeight{k + 1}")
            if not rel:
                raise SystemExit(f"REFUSED: {mp} layer {k + 1} has tint-mask "
                                 f"page {idx} but no g_tHeight{k + 1} in "
                                 f"materials.pt")
            f = os.path.join(a.tex_dir, rel + "_c")
            if paths.setdefault(idx, f) != f:
                raise SystemExit(f"REFUSED: tint-mask page {idx} maps to two "
                                 f"textures: {paths[idx]} and {f}")
    n = int(base["ecc_tmask_pages"].shape[0])
    if sorted(paths) != list(range(n)):
        raise SystemExit(f"REFUSED: tint-mask pages {n} but indices "
                         f"{sorted(paths)[:5]}..")
    return [paths[i] for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ash", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--mat-paths", required=True)
    ap.add_argument("--base", required=True, help="the deployed pack to copy")
    ap.add_argument("--edge", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    E = a.edge
    if E < 1 or E & (E - 1):
        raise SystemExit("--edge must be a power of two")
    os.makedirs(a.work, exist_ok=True)
    edges = [E >> i for i in range(E.bit_length())]          # E .. 1
    if 64 not in edges:
        edges.append(64)
    lv = {}
    for e in edges:
        lv[e] = torch.load(build_level(a, e), map_location="cpu",
                           weights_only=False)
        print(f"level {e}: " + ", ".join(
            f"{k} {tuple(lv[e][k].shape)}" for k in PAGE_KEYS), flush=True)
    ref = lv[E]
    for e, p in lv.items():
        bad = [k for k in ref if k not in NOT_COMPARED and k in p
               and not _eq(ref[k], p[k])]
        bad += [k for k in set(ref) ^ set(p)]
        if bad:
            raise SystemExit(f"REFUSED: level {e} differs from level {E} in "
                             f"non-page keys {bad}")
        for k in PAGE_KEYS:
            if p[k].shape[0] != ref[k].shape[0]:
                raise SystemExit(f"REFUSED: level {e} {k} has "
                                 f"{p[k].shape[0]} pages, level {E} "
                                 f"{ref[k].shape[0]}")
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    bad = [k for k in ref if k not in NOT_COMPARED and k in base
           and not _eq(ref[k], base[k])]
    if bad:
        raise SystemExit(f"REFUSED: base pack differs from the rebuild in "
                         f"non-page keys {bad}; the pages would not line up")
    if int(base["textures"].shape[1]) == 64:
        for k in PAGE_KEYS:
            if not _eq(lv[64][k], base[k]):
                raise SystemExit(f"REFUSED: the 64-edge rebuild's {k} is not "
                                 f"byte-identical to the base pack's")
        print("64-edge rebuild pages == base pages: mapping verified",
              flush=True)
    out = dict(base)
    mips = {}
    for k in PAGE_KEYS:
        out[k] = ref[k]
        mips[k] = [lv[e][k] for e in edges[1:] if e < E]
    if "ecc_tmask_pages" in base:
        paths = tint_mask_paths(a, base)
        tm = {}
        for e in sorted(set(edges)):
            tm[e] = torch.from_numpy(np.stack([decode_g(f, e) for f in paths]))
        if int(base["ecc_tmask_pages"].shape[1]) == 64:
            if not _eq(tm[64], base["ecc_tmask_pages"]):
                raise SystemExit("REFUSED: 64-edge tint masks are not "
                                 "byte-identical to the base pack's")
            print("64-edge tint masks == base: mapping verified", flush=True)
        out["ecc_tmask_pages"] = tm[E]
        mips["ecc_tmask_pages"] = [tm[e] for e in edges[1:] if e < E]
    out["pack_generation"] = ref["pack_generation"]
    out["tex_mips"] = mips
    out["tex_edge"] = E
    h = hashlib.sha256(open(a.base, "rb").read(1 << 20)).hexdigest()[:12]
    out["tex_mip_src"] = (f"build_texture_mips.py: edge {E}, levels "
                          f"{[e for e in edges if e <= E]} each from "
                          f"ash_to_world --tex-edge e --allow-lz4 (shipped "
                          f"mips, nearest-fit); base {os.path.basename(a.base)}"
                          f" head-sha {h}")
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    tot = sum(t.numel() for k in mips for t in [out[k]] + mips[k])
    print(f"wrote {a.out}: pages+mips {tot / 1e9:.3f} GB uint8", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
