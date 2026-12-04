#!/usr/bin/env python3
"""Graft CS2's material colour pipeline (csgo_environment /
csgo_environment_blend) into a COPY of a world pack -- every value read from
the shipped game files, nothing fitted.

WHAT THE SHADER DOES (decompiled csgo_environment_blend_ps.glsl:589-604 and
the layer-2 twin :878-885; csgo_environment_ps_shaderquality1.glsl:486-577),
per layer N, with the colour texture sampled through an sRGB view (linear c):

    c1 = g_bAdjustBaseColorN ? (g_mTextureAdjustN . c) : c
    m  = clamp((g_fTintMaskContrastN*(tintmask - 0.5) + 0.5)
               * g_fTintMaskBrightnessN, 0, 1)
    c2 = mix(c1, g_mTextureColorAdjustN . c, m)
    t  = sRGB->linear(instance tint), w = g_flModelTintAmount*(1 - min(t))
                                  (csgo_environment_blend_vs_base.glsl:124-198)
    c3 = clamp(mix(c2, n * min(L/Ln, 3 L max(t)), w * m * g_bModelTintN), 0, 1)
         n = normalize(max(t, 0.001)), L = dot(c2, Y709), Ln = dot(n, Y709)

Binding, from each shader's .vcs static-combo data (m_allVars entries are
(varIndex << 16) | offsetInFloats):
  csgo_environment_blend, combo 0: g_mTextureColorAdjust1 @528 (= Tint x CC),
      g_mTextureAdjust1 @592 (= CC only), g_bAdjustBaseColor1 @484 =
      (g_nColorCorrectionMode1 == 1)   [mode 0 = "Mask All", 1 = "Mask only
      Tint"], g_fTintMaskContrast1 @436, g_fTintMaskBrightness1 @440,
      g_bModelTint1 @524; layer 2 @716..956.
  csgo_environment, S_MATERIAL_REFERENCE 0: ONE matrix @244 bound to the
      descriptor whose expression has the literal tint (1,1,1) -- CC only;
      no base gate, no tint-mask contrast/brightness, model tint ungated.
The matrices come from the game's own builders (cs2_matrix.py). The tint
mask is channel G of the compiled g_tHeightN texture (features.vcs texture
channel processor: TextureTintMask -> destination channel 1).

WHAT IT WRITES (new keys only; existing keys untouched):
  ecc_fam      (M,)      int8   0 = not graded here, 1 = csgo_environment,
                                2 = csgo_environment_blend
  ecc_mfull    (M,2,16)  f32    masked matrix per layer (row-major, column-
                                vector convention: out_i = sum_j m[4i+j] c_j
                                + m[4i+3])
  ecc_madj     (M,2,16)  f32    base-adjust matrix per layer
  ecc_gate     (M,2)     f32    g_bAdjustBaseColorN (0/1)
  ecc_tm       (M,2,2)   f32    (tint-mask contrast, tint-mask brightness)
  ecc_mtgate   (M,2)     f32    g_bModelTintN (env: 1)
  ecc_amount   (M,)      f32    g_flModelTintAmount
  ecc_tmask    (M,2)     int32  index into ecc_tmask_pages, -1 = texture
                                default (white -> mask 1)
  ecc_tmask_pages (K,TEX,TEX) uint8  G channel of g_tHeightN
  ecc_src      str      provenance

    python3 colour_graft.py --game GAME --map de_inferno --pack in.pt \
        --out out.pt --libdir GAME/bin/linuxsteamrt64
REFUSES (exit != 0) on any referenced texture it cannot decode, and on a
material it cannot read -- never a placeholder.
"""
import argparse
import os
import struct
import sys
import tempfile

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PT = os.path.dirname(_HERE)
sys.path.insert(0, _PT)
sys.path.insert(0, _HERE)
from vpk import VPK  # noqa: E402
import kv3v5  # noqa: E402
import bc_decode  # noqa: E402
import ash_to_world as a2w  # noqa: E402
import cs2_matrix  # noqa: E402

FAM = {"csgo_environment.vfx": 1, "csgo_environment_blend.vfx": 2}


def _params(d):
    vp = {it.get("m_name"): it.get("m_value") for it in d.get("m_vectorParams") or []}
    fp = {it.get("m_name"): it.get("m_flValue", it.get("m_value")) for it in d.get("m_floatParams") or []}
    ip = {it.get("m_name"): it.get("m_nValue", it.get("m_value")) for it in d.get("m_intParams") or []}
    tp = {it.get("m_name"): it.get("m_pValue", it.get("m_value")) for it in d.get("m_textureParams") or []}
    return vp, fp, ip, tp


class Game:
    def __init__(self, game, mapname):
        self.vpks = [VPK(os.path.join(game, "csgo", "maps", mapname + ".vpk")),
                     VPK(os.path.join(game, "csgo", "pak01_dir.vpk"))]

    def read(self, path):
        for v in self.vpks:
            if path in v.entries:
                return v.read(path)
        return None

    def chunk(self, path):
        """Archive index holding `path` in pak01 (None if embedded / map)."""
        v = self.vpks[1]
        if path in v.entries:
            a = v.entries[path][0]
            return None if a == 0x7FFF else a
        return None


def reflectivity(raw):
    """vtex_c DATA header: ver u16, flags u16, reflectivity f32[4], ...
    (ash_extract.texture_format). TextureAverageColor returns its xyz."""
    _fs, _hv, _ver, bo, bc = struct.unpack_from("<IHHII", raw, 0)
    p = 8 + bo
    for _ in range(bc):
        tag = raw[p:p + 4]
        off, _size = struct.unpack_from("<II", raw, p + 4)
        if tag == b"DATA":
            ver, _fl, r0, r1, r2, _r3 = struct.unpack_from("<HH4f", raw, p + 4 + off)
            if ver != 1:
                raise ValueError(f"vtex DATA version {ver}")
            return [r0, r1, r2]
        p += 12
    raise ValueError("no DATA block")


def decode_page(raw, tmpdir):
    """RGBA uint8 (TEX, TEX, 4) from a .vtex_c, through the pack's own reader
    (ash_to_world.read_vtex: smallest mip >= TEX, LZ4 allowed) and
    bc_decode; nearest-fit to the square like every other pack page."""
    f = os.path.join(tmpdir, "t.vtex_c")
    open(f, "wb").write(raw)
    r = a2w.read_vtex(f, want=a2w.TEX, allow_lz4=True)
    if r is None:
        raise ValueError("unreadable container")
    name, w, h, blk, fmt = r
    if blk is None:
        raise ValueError(f"no block bytes ({name})")
    px = bc_decode.decode(blk, fmt, w, h)
    return a2w._fit(np.asarray(px, np.uint8), px.shape[1], px.shape[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--libdir", required=True,
                    help="the game's bin/linuxsteamrt64 (libmaterialsystem2.so, libtier0.so)")
    ap.add_argument("--list-chunks", action="store_true",
                    help="print the pak01 archive indices the colour/height "
                         "textures of the graded materials live in, then exit")
    a = ap.parse_args(argv)
    if a.list_chunks:
        g = Game(a.game, a.map)
        pk = torch.load(a.pack, map_location="cpu", weights_only=False)
        need = set()
        for p in pk["mat_paths"]:
            vc = g.chunk(p + "_c")
            if vc is not None and not os.path.exists(os.path.join(
                    a.game, "csgo", f"pak01_{vc:03d}.vpk")):
                # the vmat's own chunk is missing: list it; its textures'
                # chunks show up on the next --list-chunks pass
                need.add(vc)
                continue
            raw = g.read(p + "_c")
            if raw is None:
                continue
            d = kv3v5.parse(kv3v5.block_bytes(raw)["DATA"], strict=False)
            if d.get("m_shaderName") not in FAM:
                continue
            _vp, _fp, _ip, tp = _params(d)
            for k in (1, 2):
                for key in (f"g_tColor{k}", f"g_tHeight{k}"):
                    if tp.get(key):
                        c = g.chunk(tp[key] + "_c")
                        if c is not None:
                            need.add(c)
        print(" ".join(f"{c:03d}" for c in sorted(need)))
        return
    if os.path.abspath(a.out) == os.path.abspath(a.pack):
        raise SystemExit("REFUSED: --out must not overwrite --pack (write a copy)")
    g = Game(a.game, a.map)
    pk = torch.load(a.pack, map_location="cpu", weights_only=False)
    paths = pk["mat_paths"]
    M = len(paths)
    fam = np.zeros(M, np.int8)
    mfull = np.tile(np.eye(4, dtype=np.float32).reshape(16), (M, 2, 1))
    madj = mfull.copy()
    gate = np.zeros((M, 2), np.float32)
    tm = np.ones((M, 2, 2), np.float32)
    mtgate = np.ones((M, 2), np.float32)
    amount = np.ones(M, np.float32)
    tmask = np.full((M, 2), -1, np.int32)
    pages, page_of = [], {}
    problems = []
    stats = {"env": 0, "blend": 0, "nonidentity_full": 0, "nonidentity_adj": 0,
             "mode1_layers": 0, "masks": 0}
    _tmp = tempfile.TemporaryDirectory(prefix="colour_graft_")
    tmpdir = _tmp.name
    for j, p in enumerate(paths):
        raw = g.read(p + "_c")
        if raw is None:
            if p.startswith("materials/tools/"):
                continue
            problems.append(f"material not found: {p}")
            continue
        d = kv3v5.parse(kv3v5.block_bytes(raw)["DATA"], strict=False)
        f = FAM.get(d.get("m_shaderName"))
        if not f:
            continue
        fam[j] = f
        stats["env" if f == 1 else "blend"] += 1
        vp, fp, ip, tp = _params(d)
        amount[j] = float(fp.get("g_flModelTintAmount", 1.0))
        for k in ((1,) if f == 1 else (1, 2)):
            L = k - 1
            ctex = tp.get(f"g_tColor{k}")
            craw = g.read(ctex + "_c") if ctex else None
            if craw is None:
                problems.append(f"{p}: colour texture g_tColor{k} {ctex!r} not readable")
                continue
            try:
                avg = reflectivity(craw)
            except ValueError as e:
                problems.append(f"{p}: g_tColor{k} reflectivity: {e}")
                continue
            tint = list(vp.get(f"g_vTextureColorTint{k}") or [1.0, 1.0, 1.0])[:3]
            c = float(fp.get(f"g_fTextureColorContrast{k}", 1.0))
            s = float(fp.get(f"g_fTextureColorSaturation{k}", 1.0))
            b = float(fp.get(f"g_fTextureColorBrightness{k}", 1.0))
            full = cs2_matrix.texture_color_adjust(a.libdir, tint, c, s, b, avg)
            adj = cs2_matrix.texture_color_adjust(a.libdir, [1.0, 1.0, 1.0], c, s, b, avg)
            if f == 1:
                # csgo_environment binds the tint-literal (1,1,1) expression.
                mfull[j, L] = adj
                madj[j, L] = adj
            else:
                mfull[j, L] = full
                madj[j, L] = adj
                gate[j, L] = float(int(ip.get(f"g_nColorCorrectionMode{k}", 0)) == 1)
                stats["mode1_layers"] += int(gate[j, L])
                tm[j, L] = (float(fp.get(f"g_fTintMaskContrast{k}", 1.0)),
                            float(fp.get(f"g_fTintMaskBrightness{k}", 1.0)))
                mtgate[j, L] = float(int(ip.get(f"g_bModelTint{k}", 1)) != 0)
            htex = tp.get(f"g_tHeight{k}")
            if htex:
                if htex not in page_of:
                    hraw = g.read(htex + "_c")
                    if hraw is None:
                        problems.append(f"{p}: g_tHeight{k} {htex!r} not readable")
                        continue
                    try:
                        px = decode_page(hraw, tmpdir)
                    except Exception as e:                    # noqa: BLE001
                        problems.append(f"{p}: g_tHeight{k} {htex!r} decode: {type(e).__name__}: {e}")
                        continue
                    page_of[htex] = len(pages)
                    pages.append(px[..., 1].copy())       # G = tint mask
                tmask[j, L] = page_of[htex]
                stats["masks"] += 1
    if problems:
        print("REFUSED: colour graft found unreadable inputs:", file=sys.stderr)
        for q in problems[:60]:
            print("   ", q, file=sys.stderr)
        raise SystemExit(f"{len(problems)} problem(s); no pack written")
    _eye = np.eye(4, dtype=np.float32).reshape(16)
    _live = fam > 0
    stats["nonidentity_full"] = int((np.abs(mfull[_live] - _eye).max(-1) > 1e-6).sum())
    stats["nonidentity_adj"] = int((np.abs(madj[_live] - _eye).max(-1) > 1e-6).sum())
    pk["ecc_fam"] = torch.from_numpy(fam)
    pk["ecc_mfull"] = torch.from_numpy(mfull)
    pk["ecc_madj"] = torch.from_numpy(madj)
    pk["ecc_gate"] = torch.from_numpy(gate)
    pk["ecc_tm"] = torch.from_numpy(tm)
    pk["ecc_mtgate"] = torch.from_numpy(mtgate)
    pk["ecc_amount"] = torch.from_numpy(amount)
    pk["ecc_tmask"] = torch.from_numpy(tmask)
    pk["ecc_tmask_pages"] = torch.from_numpy(np.stack(pages) if pages
                                             else np.zeros((0, a2w.TEX, a2w.TEX), np.uint8))
    lib = cs2_matrix.load(a.libdir)
    pk["ecc_src"] = (f"colour_graft.py: {a.game} map {a.map}; libmaterialsystem2 sha256 "
                     f"{lib['sha']}; {stats}")
    torch.save(pk, a.out)
    print(f"wrote {a.out}: {stats}; {len(pages)} tint-mask pages")


if __name__ == "__main__":
    main()
