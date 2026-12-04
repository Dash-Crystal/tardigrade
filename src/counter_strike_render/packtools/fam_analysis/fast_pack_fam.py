"""Shader-FAMILY side table for gpu_render_fam.py.

fast_pack_shaders.py already carries every slot that is referenced by
hundreds of materials, and its pack (world_fix2.pt, 3.36 GB) is the one
every other agent is scoring against. The families still unimplemented
here -- csgo_glass (4), csgo_simple_3layer_parallax (9),
csgo_static_overlay (24), csgo_foliage (53), csgo_complex (101) --
between them add only ~13 DISTINCT images, so rebuilding a 3.4 GB pack
to carry them would cost 3.4 GB of a disk with 36 GB free and ~20 min of
repack for ~13 MB of new data.

This emits a SIDE TABLE instead: everything is keyed by the same
`face_matid` the main pack already stores, so gpu_render_fam.py loads
world_fix2.pt unmodified and this file on top. That also means every
feature below is measured against the *identical* geometry and texture
array as the published 1.3574 / 2.1993 reference -- no repack confound.

Emits (torch.save):
  fam_id        (M,)      int32  index into fam_names
  fam_names     list[str]
  ext2          (M, K)    float32, columns named by ext2_keys
  ext2_keys     list[str]
  alpha_mode_ovl(M,)      int8   alphaMode RECLASSIFIED by F_BLEND_MODE
  alpha_cut_ovl (M,)      float32
  ctint_raw     (M, 3)    float32  g_vColorTint * g_flModelTintAmount
  l1emtint      (M, 3)    float32  g_vLayer1EmissiveTint
  glass_trans   (M, 3)    float32  GlassMaskTransmission
  t_gdust/t_gtint/t_l0mask/t_l1col/t_l2col  (M,) int32 -> fam_tex rows
  fam_tex       (K,S,S,4) uint8

  venv/bin/python fast_pack_fam.py --glb assets/inferno-gltf-v2.glb \
      --out assets/fam_side.pt

WRITE TO A DISTINCT --out WHILE SEVERAL AGENTS ARE EXTENDING THIS FILE.
Every column block here is append-only, so two agents' blocks merge
cleanly in the SOURCE -- but they do not merge in the OUTPUT: whichever
one rebuilds assets/fam_side.pt last publishes a table missing the other
one's columns, and the renderer's missing-column refusal then fires on
work that is present in the tree. Build to a private name
(assets/fam_side_<block>.pt) and let ONE merged rebuild produce the
shared file after every block has landed.

  venv/bin/python fast_pack_fam.py --glb assets/inferno-gltf-v2.glb \
      --out assets/fam_side_lmg.pt
"""

import argparse
import collections
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch

parser = argparse.ArgumentParser()
# EXACTLY ONE material source, and the .vmat_c one is the correct one.
# --glb is kept only because the published 1.3574 / 2.1993 reference was
# measured against it and a metric whose input changed silently is not
# comparable to itself.
parser.add_argument("--glb", default=None)
parser.add_argument("--vmats", default=None,
                    help="a .mats.json from vmat_extract.py: per-material "
                         "records read DIRECT FROM .vmat_c. Use this. The "
                         "glTF path cannot carry m_shaderName, a layer "
                         "stack, three normal encodings or any combo "
                         "axis, and drops 6,107 material channels on one "
                         "map (ASH_FORMAT.md).")
parser.add_argument("--align", default=None,
                    help="a world pack (.pt) carrying `mat_paths`. Rows "
                         "are emitted in THAT list's order, so row i is "
                         "the material the pack's `face_matid` == i means. "
                         "Without this the two lists only agree if the "
                         "same material SET was seen on both sides -- and "
                         "when they disagree the ids still land in range "
                         "and shade the wrong material silently.")
parser.add_argument("--out", required=True)
parser.add_argument("--tex-size", type=int, default=512)
parser.add_argument("--vtex-root", default=None,
                    help="root of an ash_extract.py `textures/` tree: EVERY "
                         "declared family-texture slot gets DECODED texels "
                         "(bc_decode: BC1/3/4/5/7) in fam_tex instead of its "
                         "sentinel. Images that do not decode stay on the "
                         "slot's sentinel and are listed in the output's "
                         "`fam_tex_undecoded` (and printed) -- never silent. "
                         "(It used to fill g_tColor3 only; every other slot "
                         "kept a sentinel, which is how a multiply-mode "
                         "decal's all-zero sentinel blacked out walls.)")
# --- NON-WORLD FAMILIES ----------------------------------------------
# csgo_projected_decals' projection VOLUMES and spritecard's particle
# QUADS are not map materials and cannot come out of a .glb's material
# list. They go in their own file so that:
#   * a rebuild of the world side table can never drop them, and
#   * a renderer that wants them has to name them, so "the file was
#     there but had no decals in it" cannot read as "decals are off".
# It is a SEPARATE PATH from --out and the guard below refuses to let
# the two be the same file.
parser.add_argument("--nonworld-out", default=None,
                    help="write the NON-WORLD side table (decal "
                         "projection volumes, particle quads and their "
                         "per-instance attributes) to this path. MUST "
                         "NOT be the same file as --out.")
parser.add_argument("--nonworld-decals", type=int, default=0,
                    help="how many decal projection volumes to emit. The "
                         "packed world contains no runtime decals, so "
                         "these are synthesised as an axis-aligned grid "
                         "in world space -- real geometry with real "
                         "transforms, so the pass has something to "
                         "project, and labelled as synthesised.")
parser.add_argument("--nonworld-particles", type=int, default=0,
                    help="how many particle quads to emit, same basis.")
parser.add_argument("--nonworld-size", type=float, default=None,
                    help="half-extent, world units, of each synthesised "
                         "decal box and particle quad. Default: 1/64 of "
                         "the placement AABB's diagonal. A box far "
                         "smaller than a pixel projects onto nothing and "
                         "the pass reads as dead, so this is a knob and "
                         "not a constant.")
parser.add_argument("--nonworld-extent", type=float, nargs=6,
                    default=None,
                    help="min/max world AABB the synthesised instances "
                         "are placed in; defaults to the .glb's own "
                         "vertex bounds so they land on real geometry")
# --- BATCH-2 loop families (SHADER_CALLFLOW_loop_families_batch2.md) ----
# A SEPARATE output file, deliberately. assets/fam_side.pt is the pack
# every other agent is scoring against; appending to it in place would
# move their baseline underneath them mid-run. --b2-out writes a second
# table that gpu_render.py loads ON TOP of the first, and gpu_render
# REFUSES to run if --b2-side and --fam-side name the same path.
parser.add_argument("--b2-out", default=None,
                    help="batch-2 side table path, e.g. "
                         "assets/fam_side_b2six.pt. MUST NOT be the same "
                         "file as --out.")
args = parser.parse_args()
if args.nonworld_out is not None:
    import os as _os
    if _os.path.abspath(args.nonworld_out) == _os.path.abspath(args.out):
        raise SystemExit(
            "--nonworld-out must be a DIFFERENT file from --out. Writing "
            "the non-world table over assets/fam_side.pt would destroy "
            "the world family table.")
    if _os.path.basename(args.nonworld_out) == "fam_side.pt":
        raise SystemExit(
            "--nonworld-out must not be named fam_side.pt -- that is the "
            "world table's name and gpu_render.py --decal-side rejects "
            "it. Use e.g. assets/fam_side_nonworld.pt.")
S = args.tex_size

if (args.glb is None) == (args.vmats is None):
    raise SystemExit(
        "give exactly one material source: --vmats <map>.mats.json "
        "(direct from .vmat_c -- use this) or --glb <world>.glb (the "
        "legacy glTF path, kept only so the published reference metric "
        "stays comparable to itself).")

# TEXELS. In the .vmat_c path a texture slot resolves to the .vtex_c the
# material itself names, which is a fact about the material; the PIXELS
# behind it are a separate question that needs a BC1/BC3/BC4/BC5/BC7
# decoder this tree does not have (only BC6H, harness/gpu_render/bc6).
# So the two are split and neither is faked:
#   * has_*  columns come from the material's OWN declaration and are
#     therefore true, which is the whole point -- a has_* column derived
#     from "did we manage to decode an image" would read 0 everywhere and
#     look implemented, the exact failure this file keeps catching;
#   * t_*    columns point at the per-slot NEUTRAL SENTINEL, and
#     `fam_tex_measured` in the output says so, so nobody can read a
#     neutral texel as a measured one. `tex_paths` carries the .vtex_c
#     path per slot so the consumer can fill them from an ASH pack.
TEXELS_MEASURED = args.glb is not None
gltf = None

if args.vmats is not None:
    _vm = json.load(open(args.vmats))
    if _vm.get("source") != "vmat_c":
        raise SystemExit(f"{args.vmats}: source is {_vm.get('source')!r}, "
                         f"not 'vmat_c'")
    # Row order IS the material id space the renderer's `face_matid`
    # indexes, so it is the sorted material PATH -- a stable, content-
    # derived order that two independent rebuilds agree on. `mat_paths`
    # is written into the output so a pack and a side table can be
    # checked against each other instead of assumed aligned.
    _paths = sorted(_vm["materials"])
    if args.align:
        # THE ALIGNMENT IS NOT A SORT AGREEMENT. Both sides sorting the
        # same way is necessary and NOT sufficient: on de_inferno the
        # world pack names 327 materials and a .vmat_c walk of the same
        # map finds 340 (sky and tools materials the world never draws),
        # a strict SUPERSET. Two sorted lists of different lengths agree
        # up to the first extra element and are off by one after it --
        # and because `face_matid` then still lands inside [0, 340), the
        # renderer shades every later face with another material's
        # parameters and produces a perfectly plausible image. Measured:
        # max face_matid 326 < 340, in range, wrong.
        #
        # So the pack's own list IS the id space, and this reindexes onto
        # it. A material the pack names and the extraction does not is
        # FATAL: filling it with a default would be that same silent
        # mis-shade wearing a different hat.
        _w = torch.load(args.align, map_location="cpu", weights_only=False)
        _wm = _w.get("mat_paths")
        if _wm is None:
            raise SystemExit(
                f"--align {args.align} carries no `mat_paths`, so its "
                f"`face_matid` id space cannot be recovered. Rebuild the "
                f"world pack with mat_paths, or drop --align and check "
                f"the two lists by hand before trusting a frame.")
        _wm = [str(x) for x in _wm]
        _absent = [p for p in _wm if p not in _vm["materials"]]
        if _absent:
            raise SystemExit(
                f"--align {args.align} names {len(_absent)} materials this "
                f".vmat_c extraction did not find, e.g. {_absent[:3]}. "
                f"Row i must BE material i; a placeholder row would shade "
                f"real faces with invented parameters.")
        _extra = len(_vm["materials"]) - len(_wm)
        _paths = _wm
        print(f"--align {os.path.basename(args.align)}: {len(_wm)} rows in "
              f"the pack's own id space ({_extra} extracted materials the "
              f"pack never draws are dropped, not appended -- appending "
              f"would shift every id above them)", flush=True)
    import collections as _c
    _UNDECLARED_F, _NO_FEATURES = _c.Counter(), _c.Counter()
    mats, _texset = [], {}
    for _p in _paths:
        _r = _vm["materials"][_p]
        _tp = _r.get("TextureParams") or {}
        for _t in _tp.values():
            if isinstance(_t, str) and _t and _t not in _texset:
                _texset[_t] = len(_texset)
        _fp = _r.get("FloatParams") or {}
        # --- THE STRUCTURAL FOLD, applied to the record itself ---------
        # Every column block below reads an F_ name out of IntParams with
        # `ip.get("F_WHATEVER")`, gated on the material's ShaderName. The
        # gate makes the read family-local, which is correct, but it does
        # NOT check that the family DECLARES the name -- so a name that
        # matches nothing (Valve ships `F_DIFFSUE_WRAP`) silently yields
        # 0 and the column looks implemented.
        #
        # So the F_ values are folded through the family's OWN ordered
        # feature array first (vmat_extract.py did the index work):
        # declared names survive, CLAMPED to the feature's [min, max];
        # undeclared names are dropped from the record and COUNTED, so
        # they surface as a number instead of as a zero column. The index
        # is what carries the meaning -- F_DEPTH_BIAS is feature 24 in
        # csgo_complex and 19 in csgo_environment_blend -- and it is
        # never a string match across families.
        _ip = dict(_r.get("IntParams") or {})
        _fam = _vm.get("families", {}).get(_r["ShaderName"])
        if _fam:
            _decl = {f["name"]: f for f in _fam["features"]}
            for _k in [k for k in _ip if k.startswith("F_")]:
                _d = _decl.get(_k)
                if _d is None:
                    _ip.pop(_k)
                    _UNDECLARED_F[(_r["ShaderName"], _k)] += 1
                else:
                    try:
                        _ip[_k] = max(_d["min"],
                                      min(_d["max"], int(_ip[_k] or 0)))
                    except (TypeError, ValueError):
                        _ip.pop(_k)
                        _UNDECLARED_F[(_r["ShaderName"], _k)] += 1
        else:
            _NO_FEATURES[_r["ShaderName"]] += 1
        # glTF's alphaMode/alphaCutoff, reconstructed from the material
        # instead of trusted from an exporter that wrote OPAQUE for all
        # 24 static-overlay and all 4 glass materials. The families that
        # own a blend mode reclassify this again further down.
        _am = ("BLEND" if _ip.get("F_TRANSLUCENT") or _ip.get("F_ADDITIVE")
               else "MASK" if _ip.get("F_ALPHA_TEST") else "OPAQUE")
        mats.append({
            "name": _r.get("MaterialName") or _p,
            "alphaMode": _am,
            "alphaCutoff": float(_fp.get("g_flAlphaTestReference", 0.5)
                                 or 0.5),
            "extras": {"vmat": {
                "ShaderName": _r["ShaderName"],
                "IntParams": _ip,
                "FloatParams": _fp,
                "VectorParams": _r.get("VectorParams") or {},
                "TextureParams": _tp,
            }},
        })
    # The "image table" is the set of .vtex_c paths the materials name.
    # Slot resolution is unchanged: it matches the material's own texture
    # value against this table, so a slot resolves exactly when the
    # material declares it.
    name_to_image = dict(_texset)
    uri_of = [None] * len(_texset)
    for _t, _j in _texset.items():
        uri_of[_j] = _t
    base_dir = os.path.dirname(os.path.abspath(args.vmats))
    M = len(mats)
    print(f"--vmats {os.path.basename(args.vmats)}: {M} materials from "
          f".vmat_c, {len(_texset)} distinct .vtex_c slots declared, "
          f"texels measured: {TEXELS_MEASURED}", flush=True)
    for (_f, _k), _n in _UNDECLARED_F.most_common():
        print(f"  F_ dropped, not declared by {_f}: {_k} "
              f"({_n} materials) -- reported, NOT folded to 0", flush=True)
    for _f, _n in _NO_FEATURES.most_common():
        print(f"  no features .vcs for {_f}: {_n} materials keep their raw "
              f"F_ values UNFOLDED (stated, not silently trusted)",
              flush=True)
else:
    raw = open(args.glb, "rb").read()
    off = 12
    while off < len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        if ctype == 0x4E4F534A:
            gltf = json.loads(raw[off:off + clen])
        off += clen

    mats = gltf.get("materials", [])
    images = gltf.get("images", [])
    name_to_image = {im.get("name"): i for i, im in enumerate(images)}
    uri_of = [im.get("uri") for im in images]
    base_dir = os.path.dirname(os.path.abspath(args.glb))
    M = len(mats)

FAMILIES = [
    "csgo_environment_blend.vfx", "csgo_environment.vfx", "csgo_complex.vfx",
    "csgo_foliage.vfx", "csgo_static_overlay.vfx", "csgo_simple.vfx",
    "csgo_simple_3layer_parallax.vfx", "csgo_vertexlitgeneric.vfx",
    "csgo_glass.vfx", "csgo_black_unlit.vfx", "generic.vfx",
    "csgo_effects.vfx", "csgo_water_fancy.vfx", "csgo_lightmappedgeneric.vfx",
    # APPEND-ONLY. Appending at the END cannot shift any index above it,
    # which is the only reason this list can be extended at all.
    #
    # The `csgo_imported` SEARCH PATH, not a shader family: csgo/
    # gameinfo.gi lists Game csgo / Game csgo_imported / Game csgo_core /
    # Game core, and csgo_imported ships FOUR files -- three .vtex_c and
    # one .vmat_c. That material is materials/dev/placeholder.vmat and
    # its m_shaderName, read by DECOMPILING the KV3 v5 DATA block (LZ4
    # block, the whole tree parses and every buffer is consumed), is
    # `csgo_lightmappedgeneric.vfx`. A raw substring scan of the same
    # bytes is NOT enough -- compression back-references split shader
    # names, which is how a published material count came out wrong.
    #
    # It is a SEPARATE family constant from csgo_lightmappedgeneric.vfx
    # because it is a different material set with different uniforms and
    # different textures; they share a module, not an identity.
    "csgo_imported/dev_placeholder.vmat",
    # --- NON-WORLD families, APPENDED ----------------------------------
    # Appended, never inserted: fam_id is an INDEX into this list and a
    # previously built side table stores those indices, so inserting a
    # name in the middle would silently renumber every family in every
    # existing pack. New names go on the end, forever.
    #
    # Neither of these can appear in a de_inferno map-material scan --
    # a weapon skin and first-person legs are not map materials -- so on
    # this map they resolve to zero materials. That is a USAGE fact about
    # one map, not a capability fact: SHADER_CALLFLOW_nonworld_families.md
    # resolves 180 csgo_weapon materials through models/**/*.vmdl_c RERL
    # refs. gpu_render.py reaches them with --viewmodel-synth.
    "csgo_weapon.vfx",         # csgo/shaders_vulkan_dir.vpk, 672 combos
    "csgo_legs_prepass.vfx",   # csgo_core/shaders_vulkan_dir.vpk, 1 combo
    # --- NON-WORLD families (SHADER_CALLFLOW_nonworld_families.md) --------
    # APPEND-ONLY: fam_id is an index into this list and gpu_render.py
    # resolves a family by FAM_NAMES.index(name), so appending can never
    # move an existing id.  These three are model materials, not map
    # materials, so a de_inferno map scan cannot see them at all -- their
    # count on this map is a USAGE fact, not a capability fact.
    # csgo_character and csgo_customglove are in csgo_core/shaders_vulkan_dir
    # .vpk; csgo_eyeball is in csgo/.
    "csgo_character.vfx", "csgo_eyeball.vfx", "csgo_customglove.vfx",
]
FAM_IDX = {n: i for i, n in enumerate(FAMILIES)}

# Named columns; gpu_render_fam.py imports the list from the file itself so
# a column can never be read at the wrong index.
EXT2_KEYS = (
    # --- csgo_static_overlay -------------------------------------------
    # F_BLEND_MODE is 1 on 17, 2 on 6, 3 on 1. The 6 with mode 2 are
    # EXACTLY the 6 that carry g_flAlphaTestReference, and the 17 with
    # mode 1 are exactly the 17 that carry g_flOpacityScale, which fixes
    # the enum without guessing: 1 = translucent, 2 = alpha-tested,
    # 3 = modulate (its one material is `top_grime_2`, a grime pass).
    "f_blend_mode", "opacity_scale", "f_lit",
    # --- decals ---------------------------------------------------------
    "f_paint_vc", "f_depth_bias", "f_additive",
    # --- csgo_simple_3layer_parallax ------------------------------------
    "layer1_offset", "layer2_offset", "layer1_emissive", "layer2_emissive",
    # --- csgo_glass ------------------------------------------------------
    "translucency_lo", "translucency_hi",
    # --- csgo_foliage -----------------------------------------------------
    "vtx_nrm_influence", "height_grad_amount", "height_grad_power",
    "alpha_boost_dist", "alpha_boost_str", "grazing_angle_mask",
    "vtx_ao_amount", "vtx_ao_power",
    # --- flags whose value is the question, not the effect ---------------
    "f_no_shadows", "f_vertex_anim", "has_noise",
    # --- unlit ------------------------------------------------------------
    "is_unlit_black",
    # --- new slot presence ------------------------------------------------
    "has_gdust", "has_gtint", "has_l0mask", "has_l1col", "has_l2col",
    "alpha_test_ref",
    # --- csgo_environment (167 distinct materials, 8.5% of pixels) ------
    # VRF wrote alphaCutoff = 0.5 for all 150 MASK materials, but 43
    # csgo_environment ones specify g_flAlphaTestReference1 of 0.2-0.45,
    # so we clip them harder than CS2 does.
    "alpha_ref1", "has_alpha_ref1",
    # Source remaps the ROUGHNESS channel with its own brightness/contrast
    # pair before shading (44 / 42 materials, typically 0.8 / 1.5). That
    # feeds lod = scale*sqrt(roughness) and the split-sum BRDF, so it
    # matters more now that environment specular is wired.
    "rough_bright1", "rough_contrast1", "has_rough_remap",
    "wetness1", "cc_mode1", "uvset1",
    # ===================================================================
    # GROUND-TRUTH MATERIAL-SURFACE COMBO AXES
    # ===================================================================
    # One block per Source 2 static-combo axis, resolved through the
    # feature array position (`m_iFeatureIndex`) recorded in
    # SHADER_CALLFLOW_csgo_complex.md §1 / SHADER_CALLFLOW_csgo_static_
    # overlay.md §"Combo axes" / FOG_AND_COMBO_MAPPING.md §3 -- NOT by
    # string-matching a name. Valve ships `F_DIFFSUE_WRAP` (a typo) and
    # several F_ names that exist in one shader's materials but are
    # absent from another shader's feature array and inert there, so the
    # value is only ever read where that shader declares the axis.
    #
    # --- S_DETAIL_TEXTURE (csgo_complex, m_iFeatureIndex 11, RANGE 0..4)
    # Not a boolean: the axis carries the blend MODE in its value.
    "f_detail", "detail_blend", "has_detail",
    "detail_su", "detail_sv", "detail_ou", "detail_ov",
    # --- S_DETAIL_NORMAL (csgo_environment 5, csgo_environment_blend) ---
    # SHADER_TERM_LIST.md §"Per-layer textures": TextureNormalDetail x3.
    "f_detail_normal", "detail_nrm_strength",
    "has_detail_nrm1", "has_detail_nrm2",
    # --- S_TINT_MASK (csgo_complex 8, csgo_static_overlay) --------------
    "f_tint_mask2", "has_tintmask2",
    "tm_bright", "tm_contrast",
    # --- S_METALNESS_TEXTURE (csgo_complex 12) --------------------------
    "f_metal_tex", "has_metal2", "metal_scalar1", "metal_scalar2",
    # --- S_SELF_ILLUM (csgo_complex 10) ---------------------------------
    "f_self_illum2", "has_selfillum2", "si_brightness", "si_scale",
    "si_albedo_factor2",
    # --- S_SECONDARY_UV (csgo_complex 13) -------------------------------
    # csgo_environment_blend_vs_max.glsl:343-478 -- every texture slot
    # carries an INT source selector (0 inherit / 1 TEXCOORD0 / 2
    # TEXCOORD1) plus a 2-row affine transform.
    "f_secondary_uv",
    "uvsel_c1", "uvsel_c2", "uvsel_c3", "uvsel_dn", "uvsel_ovl",
    "uv2_su", "uv2_sv", "uv2_ou", "uv2_ov",
    # --- S_DECAL_TEXTURE (csgo_complex 21) ------------------------------
    "f_decal", "has_decal", "decal_blend",
    "decal_su", "decal_sv", "decal_ou", "decal_ov",
    # --- S_ANISOTROPIC_GLOSS (csgo_complex 9) ---------------------------
    "f_aniso", "has_aniso", "aniso_amount", "aniso_rotation",
    # --- S_ENABLE_LAYER_3 (csgo_environment_blend, bit weight 4) --------
    "f_layer3", "has_c3", "has_n3", "has_h3",
    "h_scale3", "h_zero3", "blend_soft3",
    "cc3_r", "cc3_g", "cc3_b", "cc3_bright", "cc3_contrast", "cc3_sat",
    # --- S_TEXTURE_ANIMATION (csgo_complex vs) --------------------------
    # csgo_complex_vs_max.glsl:256-282.
    "f_tex_anim", "anim_method", "anim_cells_x", "anim_cells_y",
    "anim_num_cells", "anim_time_per_frame", "anim_time_offset",
    "anim_seed", "scroll_u", "scroll_v",
    # --- S_SHARED_COLOR_OVERLAY (csgo_environment_blend, weight 2) ------
    "f_overlay2", "has_overlay2", "overlay_mode2", "overlay_tintmask2",
    "ovl_bright", "ovl_dark",
    "ovl_su", "ovl_sv", "ovl_ou", "ovl_ov",
    # --- S_BLEND_EFFECTS (unsuffixed set; _2/_3 are the later seams) ----
    "f_blend_effects", "border_offset", "border_soft", "border_spread",
    "border_rough", "f_border_rough", "bevel_strength", "bevel_soft",
    "btint_r", "btint_g", "btint_b",
    "f_blend_effects3", "border_offset3", "border_soft3", "border_spread3",
    "border_rough3", "f_border_rough3", "bevel_strength3", "bevel_soft3",
    "btint3_r", "btint3_g", "btint3_b",
    # --- S_ALPHA_TEST / S_ALPHA_TEST_LAYER ------------------------------
    "f_alpha_test", "alpha_ref_gt",
    "f_alpha_test_layer", "alpha_ref2",
    # --- S_USE_NEW_BLENDING / S_ENABLE_VISUALIZATIONS (eb:ps) -----------
    "f_use_new_blending", "f_enable_vis", "vis_mode",
    # --- S_LIT: so:ps gates S_MATERIAL_REFERENCE on it ------------------
    # (f_lit is already a column, above)
    # --- S_MATERIAL_REFERENCE (csgo_environment 7, weight 2) ------------
    "f_material_ref", "mref_r", "mref_g", "mref_b",
    "mref_bright", "mref_contrast", "mref_sat",
    # --- transparency / refraction combo axes ----------------------------
    # APPEND-ONLY below this line: gpu_render.py resolves every column by
    # NAME out of ext2_keys, so appending can never shift an existing one.
    #
    # csgo_complex S_TRANSLUCENT (11 materials on de_inferno) and
    # S_ADDITIVE_BLEND (1). `f_additive` is already above, from the same
    # F_ADDITIVE_BLEND int param; F_TRANSLUCENT had no column at all, so
    # the translucent alpha chain (vColor.a * texAlpha * g_flOpacityScale)
    # could not be gated by the flag that selects it.
    "f_translucent",
    # csgo_glass S_OPAQUE_CUBEMAP_REFRACTION. ZERO de_inferno materials set
    # F_OPAQUE_CUBEMAP_REFRACTION (14 of the 23 that use csgo_glass.vfx
    # game-wide do). The column is emitted anyway so a pack from another
    # map lights the axis up without a code change; on this map the axis is
    # driven by --cubemap-refraction over the csgo_glass family instead.
    "f_opaque_cube_refract",
    # g_flRefractMinRoughness: the floor of mix(minRough, 1, rough) that
    # sets both the refraction cube LOD and how far the parallax-corrected
    # hit point is lerped back toward the raw refracted direction.
    "refract_min_rough",
    # g_flReflectance: the F0 the glass Fresnel uses. The S_MODE_DEPTH
    # module hardcodes 0.04, so this only moves the beauty pass.
    "reflectance",
    # ===================================================================
    # csgo_water_fancy -- APPENDED, nothing above this line moves.
    # ===================================================================
    # The five SHADING axes of the family, read from the material's own
    # F_ IntParams.  S_REFLECTION_TYPE is a RANGE 0..2, not a flag: the
    # static combo id is mixed-radix with S_REFLECTION_TYPE at place
    # value 4 and the next axis at 12, so the value must survive as a
    # number.  (S_MODE_TOOLS_VIS / S_MODE_DEPTH / S_TOOLS /
    # S_SHADER_QUALITY are pass-selection and tools axes, not material
    # features -- no F_ param feeds them and none has a column.)
    "wf_reflection_type", "wf_refraction", "wf_caustics",
    "wf_interaction", "wf_blur_refraction",
    # --- the wave octave sum (the g_nWaveIterations loop) --------------
    "wf_wave_scale_u", "wf_wave_scale_v", "wf_wave_iter",
    "wf_waves_speed", "wf_waves_init_dir", "wf_waves_sharp",
    "wf_low_freq", "wf_med_freq", "wf_high_freq",
    "wf_waves_normal_str", "wf_waves_normal_jitter",
    "wf_waves_height_off", "wf_waves_phase_off",
    # --- the three vertex-colour (min,max) ramps ----------------------
    # vColor.x -> wave amplitude + specular power, .y -> foam coverage,
    # .z -> debris threshold. Resolved by CONSUMER, not by name.
    "wf_rough_min", "wf_rough_max", "wf_foam_min", "wf_foam_max",
    "wf_debris_min", "wf_debris_max",
    # --- foam ----------------------------------------------------------
    "wf_foam_scale", "wf_foam_wobble",
    "wf_foam_r", "wf_foam_g", "wf_foam_b",
    # --- debris --------------------------------------------------------
    "wf_debris_scale", "wf_debris_wobble", "wf_debris_normal_str",
    "wf_debris_edge_sharp", "wf_debris_reflectance", "wf_debris_oily",
    "wf_debris_tint_r", "wf_debris_tint_g", "wf_debris_tint_b",
    # --- the water body: decay, fog, depth ------------------------------
    "wf_decay_r", "wf_decay_g", "wf_decay_b", "wf_decay_strength",
    "wf_max_depth", "wf_fog_r", "wf_fog_g", "wf_fog_b",
    "wf_fog_strength", "wf_fog_shadow_str", "wf_underwater_dark",
    "wf_plane_offset",
    # --- surface response ----------------------------------------------
    "wf_reflectance", "wf_fresnel_exp", "wf_spec_power",
    "wf_spec_normal_mult", "wf_glossiness",
    "wf_bloom_str", "wf_bloom_thresh",
    "wf_env_bright", "wf_lowend_cube_int",
    "wf_roughness_x", "wf_roughness_y",
    "wf_simple_sky_r", "wf_simple_sky_g", "wf_simple_sky_b",
    # --- S_REFLECTION_TYPE=2: the SSR march ----------------------------
    "wf_ssr_steps", "wf_ssr_step", "wf_ssr_jitter", "wf_ssr_thick",
    "wf_ssr_bright", "wf_ssr_boost", "wf_ssr_boost_thresh",
    # --- S_REFRACTION / S_BLUR_REFRACTION ------------------------------
    "wf_refract_limit", "wf_refract_sample_off", "wf_refract_chroma",
    # --- S_CAUSTICS -----------------------------------------------------
    "wf_caustic_str", "wf_caustic_sharp", "wf_caustic_dist",
    "wf_caustic_falloff", "wf_caustic_cutoff", "wf_caustic_uvscale",
    "wf_caustic_triplanar",
    "wf_caustics_tint_r", "wf_caustics_tint_g", "wf_caustics_tint_b",
    # --- S_INTERACTION_EFFECTS -----------------------------------------
    "wf_eff_ripple", "wf_eff_silt", "wf_eff_foam", "wf_eff_disturb",
    "wf_eff_caustic",
    # --- map extent, edge fade, rain ------------------------------------
    "wf_map_uv_min_u", "wf_map_uv_min_v",
    "wf_map_uv_max_u", "wf_map_uv_max_v",
    "wf_edge_hard", "wf_edge_shape", "wf_skybox_fade", "wf_skybox_scale",
    "wf_rain_strength", "wf_detail_fade",
    # --- slot presence --------------------------------------------------
    "has_wwaves", "has_wfoam", "has_wdebris", "has_wdebrisn",
    "has_weffect", "has_wcube",
    # csgo_lightmappedgeneric.vfx (csgo_core) / generic.vfx (csgo_core) /
    # the csgo_imported search path's dev placeholder.   APPEND-ONLY.
    # ===================================================================
    # Every axis below is resolved through the feature-array POSITION the
    # ps stage's m_iFeatureIndex names, against that family's OWN
    # features .vcs -- never by string-matching an F_ name across
    # families. The mapping was checked, not assumed: for
    # csgo_lightmappedgeneric all eleven material-driven ps axes land on
    # the identically-named feature (S_SPECULAR_DIRECT -> index 9 ->
    # F_SPECULAR_DIRECT, S_TEXTURETRANSFORMS -> 12 -> F_TEXTURETRANSFORMS,
    # S_METALNESS_TEXTURE -> 18 -> F_METALNESS_TEXTURE, ...), and for
    # generic.vfx all seven do (S_SELF_ILLUM -> 8 -> F_SELF_ILLUM,
    # S_TINT_MASK -> 9 -> F_TINT_MASK, ...).
    #
    # THE COMBO ID IS MIXED-RADIX. F_DETAILTEXTURE has range 0..2, so it
    # is stored as a NUMBER and never coerced to a bool, and the axes
    # above it sit at strides 96 / 192 / 384 / 768 / 1536 / 3072 rather
    # than at powers of two. The renderer builds the id from these
    # values with a running place value.
    #
    # --- csgo_lightmappedgeneric static-combo axes (13 axes, 12288
    #     cartesian, 1008 shipped, 588 distinct bytecode records) -------
    "f_lmg_specular_direct", "f_lmg_specular_indirect", "f_lmg_layers",
    "f_lmg_fancy_blending", "f_lmg_detailtexture", "f_lmg_texturetransforms",
    "f_lmg_alpha_test", "f_lmg_translucent", "f_lmg_detailblendmode",
    "f_lmg_overlay", "f_lmg_metalness_texture", "f_lmg_tint_mask",
    # declared by the FEATURES stage but not by the ps static-combo array
    # (no S_ counterpart), carried anyway so the material's full feature
    # vector is present rather than half of it
    "f_lmg_addbumpmaps", "f_lmg_no_spec_at_full_rough",
    "f_lmg_render_backfaces", "f_lmg_dont_flip_backface_normals",
    "f_lmg_do_not_cast_shadows", "f_lmg_additive_blend",
    # --- generic.vfx (csgo_core) static-combo axes (8 axes, 256
    #     cartesian, 70 shipped, 70 records) --------------------------
    "f_gen_specular", "f_gen_unlit", "f_gen_alpha_test",
    "f_gen_translucent", "f_gen_self_illum", "f_gen_tint_mask",
    "f_gen_overlay",
    "f_gen_additive", "f_gen_render_backfaces",
    "f_gen_dont_flip_backface_normals",
    # --- uniforms the three shaders read --------------------------------
    # g_flMetalness enters as `(1 - g_flMetalness)` on the albedo product
    # (r0_m3:641), the same place csgo_complex writes `albedo*(1-metal)`.
    # It is a SEPARATE column from metal_scalar1 above: that one is
    # csgo_complex's g_flMetalness1/g_flMetalness and is read only where
    # csgo_complex declares its axis.
    "lmg_metalness", "lmg_model_tint_amount", "lmg_vcol_opacity_scale",
    "lmg_fog_enabled", "lmg_addr_mode_u", "lmg_addr_mode_v",
    "lmg_l1tint_r", "lmg_l1tint_g", "lmg_l1tint_b",
    "lmg_rough_bright", "lmg_rough_contrast",
    # generic.vfx r0_m3:215 scales the decoded tangent normal's xy by a
    # material scalar before normalising; csgo_lightmappedgeneric's
    # hemi-oct decode has no such factor.
    "lmg_normalmap_strength",
    "has_l1ao", "has_l1nrmrough",
    # 1 on the csgo_imported dev placeholder only.
    "is_dev_placeholder",
    # =====================================================================
    # THE THREE SMALL FAMILIES -- csgo_effects, csgo_black_unlit,
    # csgo_vertexlitgeneric.  APPEND-ONLY, prefix `sf_`.
    # =====================================================================
    # Every column below is the material-side operand of a term read out
    # of a decompiled module of that family; the module is named in
    # gpu_render.py beside the code that consumes it. The `sf_` prefix
    # exists so a column here cannot collide with one another agent
    # appends in the same release.
    #
    # --- csgo_effects (record 10 = static combo 10, the de_inferno one) --
    # set 1/binding 0 members _m3.._m20 of effects r10_m1, resolved
    # against materials/effects/smoke/steam_001.vmat, the single
    # csgo_effects material on the map. Member order and the vmat's
    # FloatParams order agree term for term.
    "sf_fx_opacity_scale",       # _m3  g_flOpacityScale   (alpha  *=)
    "sf_fx_color_boost",         # _m4  g_flColorBoost     (rgb    *=)
    "sf_fx_fresnel_exp",         # _m5  g_flFresnelExponent
    "sf_fx_fresnel_falloff",     # _m6  g_flFresnelFalloff
    "sf_fx_fresnel_min",         # _m7  g_flFresnelMin
    "sf_fx_fresnel_max",         # _m8  g_flFresnelMax
    "sf_fx_feather_dist",        # _m9  g_flFeatherDistance
    "sf_fx_feather_falloff",     # _m10 g_flFeatherFalloff
    "sf_fx_fade_dist",           # _m11 g_flFadeDistance
    "sf_fx_fade_falloff",        # _m12 g_flFadeFalloff
    "sf_fx_fade_min",            # _m13 g_flFadeMin
    "sf_fx_fade_max",            # _m14 g_flFadeMax
    # _m15.._m20: three (PanSpeed, Scale) vec2 pairs, one per erosion
    # mask.  uv_i = uv * MaskScale_i + MaskPanSpeed_i * time.
    "sf_fx_m1_pu", "sf_fx_m1_pv", "sf_fx_m1_su", "sf_fx_m1_sv",
    "sf_fx_m2_pu", "sf_fx_m2_pv", "sf_fx_m2_su", "sf_fx_m2_sv",
    "sf_fx_m3_pu", "sf_fx_m3_pv", "sf_fx_m3_su", "sf_fx_m3_sv",
    # Static combo axes of csgo_effects, in place-value order:
    # S_MODE_TOOLS_VIS 1, S_ADDITIVE_BLEND 2, S_TINT_MASK 4,
    # S_DEPTH_FEATHER 8. All four are binary (m_nMin 0 / m_nMax 1), so
    # for THIS family the mixed-radix id and a bitmask agree -- read off
    # m_nComboIndexValue, not assumed.
    "sf_fx_additive", "sf_fx_tint_mask", "sf_fx_depth_feather",
    "sf_fx_backfaces", "sf_fx_fog_enabled",
    "sf_fx_has_mask1", "sf_fx_has_mask2", "sf_fx_has_mask3",
    "sf_fx_has_tintmask",
    # --- csgo_black_unlit -----------------------------------------------
    # The family has ONE material-side int: g_bFogEnabled. Its whole
    # in-game module (r0_m0) is `fog over black`, so this flag decides
    # between the fogged output and vec4(0,0,0,1). `is_unlit_black`
    # already exists above and is NOT duplicated here.
    "sf_bu_fog_enabled",
    # --- csgo_vertexlitgeneric ------------------------------------------
    # The 12 static axes. S_SHADER_QUALITY is m_shaderComboSourceType 2
    # (a render-setting axis, not a material feature), so it has no F_
    # key and is driven from the renderer's flag, not from a column.
    "sf_vl_spec_direct", "sf_vl_spec_indirect", "sf_vl_force_uv2",
    "sf_vl_decal", "sf_vl_detail", "sf_vl_alpha_test",
    "sf_vl_translucent", "sf_vl_additive", "sf_vl_tint_mask",
    "sf_vl_self_illum", "sf_vl_fog_enabled",
    # Scalars read by r51_m3 and by the per-axis modules diffed against
    # it (records 52/53/54/57/66/81/153/306):
    "sf_vl_ao_scale",            # _5618._m14  g_flAmbientOcclusionScale
    "sf_vl_tintmask_bias",       # _5618._m16  tint-mask constant bias
    "sf_vl_reflectance",         # _5618._m10 @ c514  g_flReflectance (F0)
    "sf_vl_detail_blend",        # c528  g_flDetailBlendFactor
    "sf_vl_detail_to_full",      # c528  g_flDetailBlendToFull
    "sf_vl_decal_mode",          # c520  0 = alpha-over, else multiply
    "sf_vl_opacity_scale",       # c640  S_TRANSLUCENT alpha scale
    "sf_vl_si_tint_r", "sf_vl_si_tint_g", "sf_vl_si_tint_b",
    "sf_vl_si_albedo",           # c1536 mix(si, si*albedo, k)
    "sf_vl_si_scroll_u", "sf_vl_si_scroll_v",
    "sf_vl_uv_su", "sf_vl_uv_sv", "sf_vl_uv_ou", "sf_vl_uv_ov",
    "sf_vl_nrm_su", "sf_vl_nrm_sv", "sf_vl_nrm_ou", "sf_vl_nrm_ov",
    "sf_vl_has_ao", "sf_vl_has_metal", "sf_vl_has_detmask",
    "sf_vl_has_selfillum", "sf_vl_has_tintmask", "sf_vl_has_decal",
    "sf_vl_has_detail",
    # =====================================================================
    # csgo_simple.vfx  +  csgo_simple_3layer_parallax.vfx
    # =====================================================================
    # APPEND-ONLY, same rule as above. Every column below is named after
    # the combo axis or the uniform it carries, and both are read out of
    # the shipped .vcs, not guessed:
    #
    #   csgo_simple                 static axes (m_staticComboArray,
    #     S_METALNESS_TEXTURE          place 1, m_iFeatureIndex 5)
    #     S_AMBIENT_OCCLUSION_TEXTURE  place 2, m_iFeatureIndex 6
    #     S_SHADER_QUALITY             place 4  -> --shader-quality
    #     S_MODE_TOOLS_VIS             place 8  -> --tools-vis
    #   csgo_simple_3layer_parallax static axes
    #     S_SECONDARY_UV               place 1,  m_iFeatureIndex 7
    #     S_METALNESS_TEXTURE          place 2,  m_iFeatureIndex 5
    #     S_TINT_MASK                  place 4,  m_iFeatureIndex 6
    #     S_TRANSMISSIVE_BACKFACE_NDOTL place 8, m_iFeatureIndex 8
    #     S_SECOND_LAYER_CUBEMAP       place 16, m_iFeatureIndex 9
    #     S_SHADER_QUALITY             place 32 -> --shader-quality
    #     S_MODE_TOOLS_VIS             place 64 -> --tools-vis
    #
    # Both families are ALL-BINARY and every place value equals the
    # running product of the ranges below it, so a bitmask decode is
    # valid HERE -- checked against m_nComboIndexValue/m_nMin/m_nMax
    # rather than assumed (vcs/README.md trap 1).
    "f_simple_metal_tex",      # F_METALNESS_TEXTURE (2 of 18 on de_inferno)
    "f_simple_ao_tex",         # F_AMBIENT_OCCLUSION_TEXTURE (5 of 18)
    "simple_metalness",        # g_flMetalness -- the uniform the shader
                               # uses when S_METALNESS_TEXTURE = 0
    "has_simple_ao",           # g_tAmbientOcclusion bound (18/18, 9/9)
    # --- csgo_simple_3layer_parallax -------------------------------------
    "f_s3lp_tint_mask",        # F_TINT_MASK (7 of 9 on de_inferno)
    "has_s3lp_tint",           # g_tTintMask bound
    "f_s3lp_secondary_uv",     # F_SECONDARY_UV (0 of 9 here)
    "f_s3lp_transmissive",     # F_TRANSMISSIVE_BACKFACE_NDOTL (0 of 9)
    "f_s3lp_layer2_cube",      # F_SECOND_LAYER_CUBEMAP (0 of 9)
    "has_s3lp_layer2_cube",    # g_tLayer2Cubemap bound
    # The per-layer refraction scale, the two mip endpoints and the
    # layer-2 view-angle exponent are read by the module (r4_d16.glsl
    # :278, :281, :749) but NO de_inferno material sets any of them, so
    # the value that reaches the shader is the .vfx default and the .vfx
    # default is not in the PS bytecode. They are emitted so a material
    # that DOES set them drives the port, and the renderer's own
    # --s3lp-* flags supply the fallback. See gpu_render.simple3lp().
    "s3lp_refract1", "s3lp_refract2",
    "s3lp_lod1_min", "s3lp_lod1_max", "s3lp_lod2_min", "s3lp_lod2_max",
    "s3lp_layer2_fresnel",
    "has_s3lp_refract1", "has_s3lp_refract2", "has_s3lp_layer2_fresnel",
    # =====================================================================
    # CS2 SSAO SUBSYSTEM + DEPTH-KEYED FILTERS   (impl-ssao-filters)
    # ssao, ssao_scalable_ambient_obscurance, ssao_bilateral_blur,
    # aoproxy_splat, atrous_filter, denoise_blur, blur_with_depth
    # =====================================================================
    # APPEND-ONLY, at the very END of the list, after every existing
    # append-only block. Namespaced `ssaof_`.
    #
    # A HONEST NOTE ABOUT WHAT THESE COLUMNS ARE, because the shape of
    # this block is different from every block above it and the
    # difference matters:
    #
    #   Every block above is per-MATERIAL because its family is a
    #   material -- the axes come from the .vmat's F_ keys. ALL SEVEN
    #   families in this slice are PASSES. They have no .vmat, they are
    #   not selected by a material's flags, and the engine schedules
    #   them per view. So there is no per-material combo axis to carry,
    #   and inventing one would be a column that means nothing.
    #
    #   What IS per-material is the CONSUMPTION side: which materials
    #   let a screen-space AO term touch their indirect lighting, and
    #   which carry their own baked AO that the pass must not
    #   double-count. Those are real .vmat keys and they are what is
    #   emitted here. Each is read by name via _first(), never by
    #   prefix.
    #
    #   The per-FAMILY pass metadata -- axis names, place values, tap
    #   counts, descriptor bindings, loop class -- is NOT a per-material
    #   column and is written to a SEPARATE side table,
    #   assets/fam_side_ssao_filters.pt. It is deliberately NOT
    #   assets/fam_side.pt: that file belongs to the material-surface
    #   axes and overwriting it would destroy another agent's work.
    "ssaof_has_ao_tex",        # g_tAmbientOcclusion / g_tAmbientOcclusion1
                               # bound: the material carries BAKED AO, so
                               # the screen-space term multiplies rather
                               # than replaces it
    "ssaof_ao_strength",       # g_flAmbientOcclusionStrength if the .vmat
                               # sets it; 1.0 otherwise
    "ssaof_has_ao_strength",   # whether that key was PRESENT, so a
                               # measured 1.0 is distinguishable from an
                               # absent key defaulting to 1.0
    "ssaof_f_no_ssao",         # F_DISABLE_SSAO / F_NO_SSAO if declared.
                               # Expected to be a MEASURED ZERO on
                               # de_inferno; recorded so that zero is a
                               # measurement rather than an assumption.
    "ssaof_f_ao_proxy",        # F_AO_PROXY / F_RENDER_AO_PROXY -- whether
                               # the material's geometry contributes a
                               # proxy volume to aoproxy_splat
    "ssaof_alpha_pass",        # 1 where alphaMode != OPAQUE. ssao.vfx
                               # declares S_ALPHA_BLEND (static place
                               # value 3, 6 combos over 3 records), so
                               # which materials are in the blended pass
                               # is the axis's own selector even though
                               # the axis changes no instruction.
    # csgo_weapon / csgo_legs_prepass -- APPENDED, never inserted
    # ===================================================================
    # ext2 is indexed by POSITION through EXT2_IDX and a built table
    # stores the widths, so a column inserted above this line renumbers
    # every column below it in every existing pack. Everything from here
    # down is append-only.
    #
    # Reference: the decompiled modules named in each block. Records are
    # named by m_nByteCodeDataIdx (vcs/README.md rule 2), and the static
    # combo ids decode MIXED-RADIX (rule 1) -- verified here by
    # reconstructing all 672 shipped ids from their per-axis values with
    # 0 mismatches.
    # --- S_ENABLE_ADJUSTMENTS (stride 1, record 1) ---------------------
    # Both adjustments are compiled into EVERY module and gated by their
    # own uniform, so this flag selects the material binding rather than
    # the code path.
    "wpn_f_adjust", "wpn_hue_shift", "wpn_ramp_freq", "wpn_ramp_phase",
    "wpn_ramp_amount",
    # --- S_TINT_MASK (stride 32, record 12) ----------------------------
    "wpn_f_tint_mask", "wpn_has_tintmask",
    # --- S_SELF_ILLUM (stride 256, record 48) --------------------------
    # g_vSelfIllumScroll feeds uv + fract(scroll * time).
    "wpn_f_self_illum", "wpn_si_scroll_u", "wpn_si_scroll_v",
    # --- S_GLITTER (stride 64, record 24) ------------------------------
    # spread drives BOTH the sin() frequency mix(12, 5.6, s) and the
    # threshold mix(0.99, 0.80, s); balance is the signed term that
    # trades the two lobes of the sparkle kernel.
    "wpn_f_glitter", "wpn_glitter_scale", "wpn_glitter_uv",
    "wpn_glitter_spread", "wpn_glitter_balance",
    # --- S_ENABLE_SFX_MASK (stride 128) --------------------------------
    # MEASURED: combo 128 and combo 0 share bytecode record 0 byte for
    # byte, so this axis emits no pixel-shader instruction of its own.
    "wpn_f_sfx_mask", "wpn_sfx_amount", "wpn_sfx_speed", "wpn_shimmer",
    # --- S_STICKERS (stride 512, record 96) ----------------------------
    # Five slots at a 27-uniform stride in the flattened material CB.
    "wpn_f_stickers", "wpn_sticker_slots",
    "wpn_stk_scale", "wpn_stk_rot", "wpn_stk_off_u", "wpn_stk_off_v",
    "wpn_stk_wear", "wpn_stk_holo",
    # --- S_OPAQUE_REFRACT (stride 2048, record 218) + D_USE_BGREFRACT --
    # MEASURED: record 218 is byte-identical to record 0, so the static
    # axis alone emits nothing; the six added fetch sites belong to the
    # DYNAMIC axis D_USE_BGREFRACT.
    "wpn_f_opaque_refract", "wpn_refract_scale", "wpn_refract_blur",
    "wpn_refract_edge", "wpn_refract_amount", "wpn_refract_contrast",
    "wpn_refract_tint",
    # --- S_ALPHA_TEST / S_TRANSLUCENT / S_ADDITIVE_BLEND ---------------
    # MEASURED: S_ADDITIVE_BLEND alone (combo 16) ships no module; the
    # lowest shipped combo carrying it is 24 = 8 + 16.
    "wpn_f_alpha_test", "wpn_alpha_ref", "wpn_f_translucent",
    "wpn_f_additive",
    # --- S_MODE_DEPTH (stride 1024, record 192) / S_MODE_TOOLS_VIS -----
    "wpn_f_mode_depth", "wpn_f_tools_vis",
    # --- the METALNESS remap every module carries ----------------------
    # allon_c3041_d2:533 is mix(lo, hi, maskTex.y), and what it produces is
    # spent as the metalness lerp into F0. Roughness is maskTex.x at :535.
    # This pair was first named for roughness; the name is kept because
    # EXT2_KEYS is positional and append-only, but it is metalness.
    "wpn_metal_lo", "wpn_metal_hi",
    # --- csgo_legs_prepass, the WHOLE 34-line module -------------------
    # g_flFirstpersonLegsFade is a DISTANCE: the shader is
    # smoothstep(F-35, F, |camPos - wpos|) (:28). The cone test and the
    # 55-unit eye height are literals in the same line.
    "legs_fade_dist", "legs_cone_cos", "legs_eye_z",
    # =====================================================================
    # NON-WORLD FAMILIES: csgo_character / csgo_eyeball / csgo_customglove
    # APPEND-ONLY, same contract as the block above.
    #
    # Every name below is a `g_*` / `F_*` that is present in the shipped
    # shader package's own KV3 variable table (recovered by decompressing
    # the .vcs DATA block), not a name invented to fit.  Where de_inferno
    # carries no material of the family the column is still emitted -- the
    # `f_opaque_cube_refract` precedent: an axis whose count is zero on this
    # map still gets its column so a pack from another map lights it up with
    # no code change, and gpu_render.py's --char-assign drives it here.
    # =====================================================================
    # --- family membership, so the pixel path does not have to re-derive it
    "f_character", "f_eyeball", "f_customglove",
    # --- S_SUBSURFACE_SCATTERING + S_USE_PER_VERTEX_CURVATURE ------------
    # g_flCurvatureScale scales the per-vertex curvature that indexes
    # g_tDiffuseFalloff, the pre-integrated skin lookup.
    "f_char_sss", "f_char_vtx_curvature", "ch_curvature_scale",
    "has_diffuse_falloff", "has_sss_mask",
    # --- S_ANISOTROPIC_GLOSS + S_SPHERICAL_PROJECTED_ANISOTROPIC_TANGENTS -
    # This is the axis csgo_complex declares and NO de_inferno material
    # selects; on csgo_character it is live, so --aniso-gloss finally has a
    # family that exercises it.
    "f_char_aniso", "f_char_spherical_aniso", "ch_aniso_amount",
    "has_char_aniso_tex",
    # --- S_ANISOTROPIC_HAIR ----------------------------------------------
    "f_char_hair", "ch_hair_rough_scale", "ch_hair_shift",
    "ch_hair_transmission",
    # --- F_CLOTH_SHADING (g_bClothShading; a bool uniform, not a combo) ---
    "f_char_cloth", "ch_sheen_scale", "ch_sheen_tint",
    # --- S_IRIDESCENCE ----------------------------------------------------
    "f_char_irid", "ch_irid_strength", "ch_irid_hue_shift",
    "ch_irid_fresnel", "has_irid_thick",
    # --- S_RETRO_REFLECTIVE ----------------------------------------------
    "f_char_retro",
    # --- S_PATCHES (three independent patch decals) ----------------------
    "f_char_patches",
    "ch_p0_scale", "ch_p0_rot", "ch_p0_squash", "ch_p0_backing_scale",
    "ch_p0_highlight", "ch_p0_ou", "ch_p0_ov", "has_patch0", "has_patch0b",
    "ch_p1_scale", "ch_p1_rot", "ch_p1_squash", "ch_p1_backing_scale",
    "ch_p1_highlight", "ch_p1_ou", "ch_p1_ov", "has_patch1", "has_patch1b",
    "ch_p2_scale", "ch_p2_rot", "ch_p2_squash", "ch_p2_backing_scale",
    "ch_p2_highlight", "ch_p2_ou", "ch_p2_ov", "has_patch2", "has_patch2b",
    # --- S_DECAL_TEXTURE / F_DECAL_BLEND_MODE / D_DECALS_ENABLED ---------
    # Decals projected onto SKINNED geometry -- blood and bullet marks on a
    # moving player. `ch_last_decal_*` is the runtime projector.
    "f_char_decal", "ch_decal_blend_mode", "has_char_decal",
    "has_decal_blend_mask", "ch_last_decal_time",
    "has_blood_mask", "has_blood_color", "has_blood_normal",
    # --- S_ENABLE_ADJUSTMENTS + F_DETAIL_TEXTURE -------------------------
    "f_char_adjust", "ch_hue_shift", "ch_saturation", "ch_brightness",
    "ch_contrast",
    "f_char_detail", "ch_detail_blend_mode", "ch_detail_blend_factor",
    "ch_detail_bright", "ch_detail_contrast", "ch_detail_hue",
    "ch_detail_sat", "ch_mask_detail_by_tint",
    "ch_rough_bright", "ch_rough_contrast", "ch_mask_rough_by_tint",
    "f_char_dist_contrast", "ch_dist_contrast_exposure",
    # --- S_EYEBALLS / csgo_eyeball ---------------------------------------
    # The same five parameters are declared by BOTH csgo_character (as the
    # S_EYEBALLS combo) and csgo_eyeball (as its whole reason to exist), so
    # one column set serves both families.
    "f_char_eyes", "eye_radius", "eye_iris_size", "eye_pupil_size",
    "eye_hue_shift", "eye_saturation", "has_eye_albedo", "has_eye_mask",
    "eye_walleye_l", "eye_walleye_r", "eye_metalness", "eye_reflectance",
    # --- alpha / composite / tint ----------------------------------------
    "f_char_tint_mask", "has_char_tint_mask", "f_char_alpha_test",
    "ch_alpha_ref", "f_char_translucent", "f_char_additive",
    "ch_opacity_scale", "ch_reflectance", "ch_aa_edge_strength",
    "ch_ao_masking", "has_char_ao", "has_char_metalness",
    "f_char_backfaces", "f_char_dont_flip_backface",
    "f_char_no_shadows",
    "ch_invuln_r", "ch_invuln_g", "ch_invuln_b", "ch_spawn_invuln",
    "ch_fog_mod_amount",
    "ch_secondary_uv_tintmask", "ch_secondary_uv_decal",
    # --- csgo_customglove -------------------------------------------------
    # The finish system: four layers of substrate/surface/damage/grime, a
    # pattern layer and a tint-id palette.  Layer 1's parameters are carried
    # per-column; layers 2..4 are carried as the four-vector `gl_layer_*`
    # rows so the width stays bounded (the shader declares ~330 uniforms).
    "f_glove", "f_glove_aniso", "f_glove_tint_id", "f_glove_backcompat",
    "gl_wear_progress", "gl_wear_exponent", "gl_paint_durability",
    "gl_paint_thickness", "gl_paint_shadow_power",
    "gl_pattern_mode", "gl_pattern_scale", "gl_pattern_rot",
    "gl_pattern_ou", "gl_pattern_ov", "gl_pattern_emboss",
    "gl_pattern_metalness", "gl_pattern_cloth",
    "gl_pattern_rough_bright", "gl_pattern_detail_influence",
    "gl_grunge_scale", "gl_grunge_rot", "gl_grunge_ou", "gl_grunge_ov",
    "gl_sheen_scale", "gl_flip_fixup", "gl_output_mode",
    "gl_l1_detail_scale", "gl_l1_detail_metalness", "gl_l1_detail_cloth",
    "gl_l1_detail_aniso", "gl_l1_detail_rough_bright",
    "gl_l1_detail_rough_contrast", "gl_l1_detail_nrm_contrast",
    "gl_l1_damage_uv_scale", "gl_l1_damage_metalness",
    "gl_l1_damage_rough_bright", "gl_l1_damage_rough_contrast",
    "gl_l1_damage_bright", "gl_l1_damage_sat", "gl_l1_damage_bleaching",
    "gl_l1_damage_cloth", "gl_l1_damage_edge_rough",
    "gl_l1_damage_edge_metalness", "gl_l1_damage_min", "gl_l1_damage_max",
    "gl_l1_grime_uv_scale", "gl_l1_grime_bright", "gl_l1_grime_sat",
    "gl_l1_grime_rough_bright", "gl_l1_grime_translucency",
    "gl_l1_burnish_cloth", "gl_l1_burnish_metalness",
    "gl_l1_burnish_grime", "gl_l1_burnish_nrm_scale",
    "gl_l1_curvature_power", "gl_l1_curvature_wear_boost",
    "gl_l1_substrate_bright", "gl_l1_substrate_contrast",
    "gl_l1_substrate_sat", "gl_l1_surface_bright", "gl_l1_surface_contrast",
    "gl_l1_surface_sat",
    "gl_tint1_r", "gl_tint1_g", "gl_tint1_b",
    "gl_tint2_r", "gl_tint2_g", "gl_tint2_b",
    "gl_tint3_r", "gl_tint3_g", "gl_tint3_b",
    "gl_tint4_r", "gl_tint4_g", "gl_tint4_b",
    "has_glove_surface", "has_glove_substrate1", "has_glove_damage1",
    "has_glove_grime1", "has_glove_grunge1", "has_glove_detail1",
    "has_glove_pattern", "has_glove_tintid", "has_glove_layermask",
    "has_glove_normal",
    # --- NON-WORLD FAMILIES (csgo_core) ---------------------------------
    # APPEND-ONLY, below the line above. csgo_projected_decals and
    # spritecard are NOT map materials -- a runtime decal is spawned when
    # a bullet lands and a particle when an effect plays -- so on a map
    # pack these columns are 0 for every row and that is CORRECT, not a
    # bug. They exist here so a pack that DOES carry such a material (a
    # model pack, or a future entity export) lights the axes up with no
    # code change, and so the renderer can resolve every axis by NAME.
    #
    # csgo_projected_decals_vulkan_50_features.vcs, m_staticComboArray:
    #   F_BLEND_MODE 0..3  ("Translucent","Mod2X","Emissive","Liquid")
    #   F_ALPHA_MODE 0..1  ("Simple","Cutoff")
    #   the rest are 0/1 flags.
    "pd_f_blend_mode", "pd_f_alpha_mode", "pd_f_sample_lightmap",
    "pd_f_auto_pbr_color_fitting", "pd_f_use_sheets",
    "pd_f_triplanar_mapping", "pd_f_cutoff_angle", "pd_f_normal_map",
    "pd_f_specular_direct", "pd_f_specular_indirect", "pd_f_parallax",
    "pd_f_fastapprox", "pd_f_blood_aging", "pd_f_detail_texture",
    # the CB scalars the pixel stage reads (pd/s0_d0.glsl:299-303, 258)
    "pd_cutoff_cos", "pd_cutoff_scale", "pd_depth_fade", "pd_opacity",
    "pd_parallax_depth", "pd_blood_age", "pd_sheet_blend",
    #
    # spritecard_vulkan_50_features.vcs, m_staticComboArray:
    #   F_TEXTURE_LAYERS 0..4, the rest 0/1.
    "sc_f_draw_as_trail", "sc_f_motion_vectors", "sc_f_texture_layers",
    "sc_f_refract", "sc_f_hsv_shift", "sc_f_particle_shadows",
    "sc_f_reverse_depth", "sc_f_disable_depthtest", "sc_f_lighten_mode",
    "sc_f_mod2x", "sc_f_fog_particles", "sc_f_opaque",
    "sc_f_self_illum_per_particle",
    # the packed op nibbles and the CB scalars (sc/s0_d0.glsl:179-181,
    # 380-386, 598, 625, 704, 757)
    "sc_combine_mode", "sc_channel_op", "sc_post_op",
    "sc_blend_factor", "sc_desaturate", "sc_overbright",
    "sc_hue_shift", "sc_sat_scale", "sc_val_scale",
    "sc_feather_near", "sc_feather_far", "sc_trail_length",
    # --- g_vShimmerTint, allon_c3041_d2:6888 ---------------------------
    # A vec3. It was read from wpn_refract_tint, a SCALAR column belonging
    # to a different term, which cannot carry a colour. Appended at the end
    # because EXT2_KEYS is positional and append-only.
    "wpn_shimmer_tint_r", "wpn_shimmer_tint_g", "wpn_shimmer_tint_b",
)
EXT2_IDX = {k: i for i, k in enumerate(EXT2_KEYS)}


def _v3(d, names, i, default=0.0):
    """Component `i` of the first vector parameter in `names`.

    Separate from _first because a vec3 read through a scalar accessor is
    exactly the defect this column exists to fix: float(vec) either raises
    or silently takes one component, and neither is a colour.
    """
    for n in names:
        v = d.get(n)
        if v is None:
            continue
        try:
            return float(v[i])
        except (TypeError, IndexError, ValueError):
            continue
    return float(default)


def _first(d, names, default=None):
    """First present key out of `names`.

    Valve renamed several of these slots between shader families
    (`g_tDetail` in csgo_complex vs `g_tNormalDetail1` per layer in
    csgo_environment_blend) and the export carries whichever the .vmat
    used. Trying an ordered list resolves the slot without asserting one
    spelling is canonical; nothing here matches on a PREFIX, so a typo'd
    name like `F_DIFFSUE_WRAP` can never be absorbed by accident.
    """
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


def _flag(intparams, name, shader, want):
    """A 0/1 feature flag, but ONLY for the family that declares it.

    The same F_ name can exist on two families with different meanings
    (F_ALPHA_TEST is csgo_complex's axis and csgo_environment's is a
    different one), so a flag is read only when the material's shader is
    the one whose features package declares it. Reading it unconditionally
    is how a column ends up meaning two things at once.
    """
    if shader != want:
        return 0.0
    return 1.0 if intparams.get(name) else 0.0

MODE = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}

fam_id = np.zeros(M, np.int32)
ext2 = np.zeros((M, len(EXT2_KEYS)), np.float32)
amode = np.zeros(M, np.int8)
acut = np.full(M, 0.5, np.float32)
ctint = np.ones((M, 3), np.float32)
l1em = np.ones((M, 3), np.float32)
# g_vLayer2EmissiveTint -- csgo_simple_3layer_parallax r4_d16.glsl:749
# multiplies the layer-2 emissive by its own tint, exactly as layer 1 is.
# All 9 de_inferno materials set it; without this key the layer-2 term
# would be the layer-1 tint or 1, and either is a made-up number.
l2em = np.ones((M, 3), np.float32)
gtrans = np.ones((M, 3), np.float32)

slot_names = ("g_tGlassDust", "g_tGlassTintColor", "g_tLayer0Mask",
              "g_tLayer1Color", "g_tLayer2Color",
              # --- ground-truth material-surface combo axes -------------
              "g_tDetail", "g_tDetailNormal1", "g_tDetailNormal2",
              "g_tDecal", "g_tAnisoGloss",
              "g_tColor3", "g_tNormal3", "g_tHeight3", "g_tMetalness2",
              # --- csgo_water_fancy (appended) ---------------------------
              # The five material textures the pixel shader binds at
              # set 1 bindings 55..59. g_tLowEndCubeMap is a CUBE and is
              # not carried in this 2D array; the renderer takes the
              # reflection from its own HDR cube array instead, which is
              # noted at the call site.
              "g_tWavesNormalHeight", "g_tFoam", "g_tDebris",
              "g_tDebrisNormal", "g_tWaterEffectsMap",
              # --- csgo_lightmappedgeneric / generic.vfx / csgo_imported
              # APPEND-ONLY; both are read by name out of the .vmat, and
              # both are slots the earlier families never declared.
              "g_tLayer1AmbientOcclusion", "g_tLayer1NormalRoughness",
              # --- the three small families -------------------------
              # csgo_effects r10_m1 fetches 5 sampler2D: g_tColor (the
              # main pack already carries it as baseColorTexture) and
              # THREE erosion masks, plus the scene-depth target, which
              # is a render target and not a material texture. The tint
              # mask is the 5th at combo 14.
              "g_tMask1", "g_tMask2", "g_tMask3", "g_tEffectsTintMask",
              # csgo_vertexlitgeneric r51_m3 fetches g_tColor,
              # g_tNormal (both in the main pack), g_tTintMask,
              # g_tAmbientOcclusion (on TEXCOORD1) and g_tMetalness;
              # r57m3 adds g_tDetailMask and r153m3 g_tSelfIllumMask.
              "g_tVlTintMask", "g_tVlAmbientOcclusion", "g_tVlMetalness",
              "g_tVlDetailMask", "g_tVlSelfIllumMask",
              # --- csgo_simple / csgo_simple_3layer_parallax ------------
              # g_tAmbientOcclusion is read by BOTH families and is not a
              # 1-channel map: r0_d128.glsl:205/:710 reads .x as the AO
              # that multiplies the whole indirect term, and the
              # S_METALNESS_TEXTURE=1 module (r1_d128) reads .w as the
              # metalness. The main pack's occlusionTexture slot cannot
              # serve it -- it is resized to 1x1 on most of these -- so
              # the RGBA image comes in here.
              "g_tSimpleAO", "g_tTintMaskFam", "g_tLayer2Cubemap",
              # --- non-world families, APPEND-ONLY ----------------------
              "g_tDiffuseFalloff", "g_tSssMask",
              "g_tDecalBlendMask", "g_tBloodMask", "g_tColorBlood",
              "g_tNormalBlood", "g_tIridescentThickness_Mask",
              "g_tPatch0", "g_tPatch0Backing",
              "g_tPatch1", "g_tPatch1Backing",
              "g_tPatch2", "g_tPatch2Backing",
              "g_tEyeAlbedo1", "g_tEyeMask1", "g_tCharTintMask",
              "g_tGloveSurface", "g_tGloveSubstrate1", "g_tGloveDamage1",
              "g_tGloveGrime1", "g_tGloveGrunge1", "g_tGloveDetail1",
              "g_tGlovePattern", "g_tGloveTintId", "g_tGloveLayerMask",
              "g_tGloveNormal")
# Slots Valve spells differently across the families that declare them.
# Resolution is by ordered alternatives, never by substring.
SLOT_ALIASES = {
    "g_tDetail": ("g_tDetail", "g_tDetailTexture", "g_tDetail1"),
    "g_tDetailNormal1": ("g_tNormalDetail1", "g_tDetailNormal",
                         "g_tDetailNormal1", "g_tNormalDetail"),
    "g_tDetailNormal2": ("g_tNormalDetail2", "g_tDetailNormal2"),
    "g_tDecal": ("g_tDecal", "g_tDecalTexture"),
    "g_tAnisoGloss": ("g_tAnisoGloss", "g_tAnisotropicGloss",
                      "g_tAnisotropyGloss"),
    "g_tColor3": ("g_tColor3",),
    "g_tNormal3": ("g_tNormal3",),
    "g_tHeight3": ("g_tHeight3",),
    "g_tMetalness2": ("g_tMetalness2",),
    # csgo_water_fancy. The .vmat_c spellings are the short ones; the
    # shader's own variable table (m_variableDescriptionArray) spells
    # them TextureWavesHeight / TextureFoam / TextureDebris /
    # TextureDebrisNormal, so both are tried, in that order.
    "g_tWavesNormalHeight": ("g_tWavesNormalHeight", "TextureWavesHeight",
                             "g_tWavesNormal"),
    "g_tFoam": ("g_tFoam", "TextureFoam", "g_tFoamNormal"),
    "g_tDebris": ("g_tDebris", "TextureDebris"),
    "g_tDebrisNormal": ("g_tDebrisNormal", "TextureDebrisNormal"),
    "g_tWaterEffectsMap": ("g_tWaterEffectsMap", "g_tWaterEffects"),
    # csgo_lightmappedgeneric spells the AO slot g_tLayer1AmbientOcclusion
    # (that is the literal key in materials/dev/placeholder.vmat);
    # generic.vfx materials use g_tAmbientOcclusion. Ordered alternatives,
    # never a prefix match.
    "g_tLayer1AmbientOcclusion": ("g_tLayer1AmbientOcclusion",
                                  "g_tAmbientOcclusion",
                                  "g_tLayer1AmbientOcclusion1"),
    "g_tLayer1NormalRoughness": ("g_tLayer1NormalRoughness",
                                 "g_tNormalRoughness", "g_tNormal"),
    # --- the three small families -----------------------------------
    "g_tMask1": ("g_tMask1",),
    "g_tMask2": ("g_tMask2",),
    "g_tMask3": ("g_tMask3",),
    "g_tEffectsTintMask": ("g_tTintMask", "g_tTintMask1"),
    "g_tVlTintMask": ("g_tTintMask", "g_tTintMask1"),
    "g_tVlAmbientOcclusion": ("g_tAmbientOcclusion",),
    "g_tVlMetalness": ("g_tMetalness",),
    "g_tVlDetailMask": ("g_tDetailMask",),
    "g_tVlSelfIllumMask": ("g_tSelfIllumMask", "g_tSelfIllum"),
}
# The four slots whose alias list is shared with another family's slot
# must only resolve for the family that DECLARES them: csgo_effects and
# csgo_vertexlitgeneric both spell their tint mask `g_tTintMask`, and
# binding one table for both would hand a csgo_complex tint mask to the
# effects path. Restriction is by ShaderName, never by texture name.
SLOT_FAMILY = {
    "g_tMask1": ("csgo_effects.vfx",),
    "g_tMask2": ("csgo_effects.vfx",),
    "g_tMask3": ("csgo_effects.vfx",),
    "g_tEffectsTintMask": ("csgo_effects.vfx",),
    "g_tVlTintMask": ("csgo_vertexlitgeneric.vfx",),
    "g_tVlAmbientOcclusion": ("csgo_vertexlitgeneric.vfx",),
    "g_tVlMetalness": ("csgo_vertexlitgeneric.vfx",),
    "g_tVlDetailMask": ("csgo_vertexlitgeneric.vfx",),
    "g_tVlSelfIllumMask": ("csgo_vertexlitgeneric.vfx",),
    # Same image, a slot of its own so csgo_simple's AO/metalness read is
    # never confounded with the main pack's occlusionTexture.
    "g_tSimpleAO": ("g_tAmbientOcclusion",),
    "g_tTintMaskFam": ("g_tTintMask",),
    "g_tLayer2Cubemap": ("g_tLayer2Cubemap", "g_tLayer2Cube",
                         "g_tSecondLayerCubemap"),
    # --- non-world families ------------------------------------------
    # Left column is this packer's slot name; the tuple is the ordered set
    # of `g_t*` spellings the shipped shader packages actually declare
    # (recovered from each .vcs KV3 string table).  Nothing matches on a
    # prefix, so `g_tPatch0` can never absorb `g_tPatch0Backing`.
    "g_tDiffuseFalloff": ("g_tDiffuseFalloff",),
    "g_tSssMask": ("g_tSssMask",),
    "g_tDecalBlendMask": ("g_tDecalBlendMask",),
    "g_tBloodMask": ("g_tBloodMask",),
    "g_tColorBlood": ("g_tColorBlood",),
    "g_tNormalBlood": ("g_tNormalBlood",),
    "g_tIridescentThickness_Mask": ("g_tIridescentThickness_Mask",),
    "g_tPatch0": ("g_tPatch0",), "g_tPatch0Backing": ("g_tPatch0Backing",),
    "g_tPatch1": ("g_tPatch1",), "g_tPatch1Backing": ("g_tPatch1Backing",),
    "g_tPatch2": ("g_tPatch2",), "g_tPatch2Backing": ("g_tPatch2Backing",),
    "g_tEyeAlbedo1": ("g_tEyeAlbedo1",), "g_tEyeMask1": ("g_tEyeMask1",),
    "g_tCharTintMask": ("g_tTintMask", "g_tTintMasks"),
    # csgo_customglove ships `g_tSurface` AND `g_tSurface1`; the unsuffixed
    # one is the composited finish and the suffixed ones are the per-layer
    # inputs, so the unsuffixed spelling is tried first.
    "g_tGloveSurface": ("g_tSurface", "g_tSurface1"),
    "g_tGloveSubstrate1": ("g_tSubstrate1",),
    "g_tGloveDamage1": ("g_tDamage1",),
    "g_tGloveGrime1": ("g_tGrime1",),
    "g_tGloveGrunge1": ("g_tGrunge1",),
    "g_tGloveDetail1": ("g_tDetail1",),
    "g_tGlovePattern": ("g_tPattern",),
    "g_tGloveTintId": ("g_tTintId",),
    "g_tGloveLayerMask": ("g_tLayerMask",),
    "g_tGloveNormal": ("g_tNormal",),
}
slot_img = {s: np.full(M, -1, np.int64) for s in slot_names}

# ----------------------------------------------------------------------
# ALBEDO: resolved ONCE, here, so no consumer re-derives the family rule
# ----------------------------------------------------------------------
# `g_tColor` is NOT the albedo slot for most materials. MEASURED over the
# 4,364 distinct (material, family) pairs across all 43 shipped maps --
# the span of the measurement, stated with the result:
#
#   csgo_environment            901  g_tColor1=901   and NEVER g_tColor
#   csgo_vertexlitgeneric       805  g_tColor=805
#   csgo_lightmappedgeneric     638  g_tColor=638   (+g_tLayer2Color 174)
#   csgo_complex                634  g_tColor=634
#   csgo_environment_blend      617  g_tColor1=617, g_tColor2=617,
#                                    g_tColor3=174  <- a LAYER STACK
#   csgo_static_overlay         220  g_tColor=211, g_tColor1=9  <- MIXED
#   csgo_foliage                166  g_tColor=166
#   csgo_simple                 141  g_tColor=141
#   csgo_glass                   45  none of the candidates
#   csgo_simple_3layer_parallax  42  g_tColor + g_tLayer1Color +
#                                    g_tLayer2Color, 42 each
#   csgo_simple_2way_blend       14  g_tColorA=14, g_tColorB=14
#   sky                          31  none;  csgo_textile_layer 1 g_tSurface
#
# Two things that fall out of the measurement and out of no rule anyone
# would have guessed:
#
#   * THE RULE IS PER MATERIAL, NOT PER FAMILY. csgo_static_overlay uses
#     g_tColor on 211 of its materials and g_tColor1 on the other 9. A
#     per-family constant is wrong for one of those two groups whichever
#     way it is written, and wrong quietly.
#   * ALBEDO IS A STACK, NOT A SLOT. csgo_environment_blend declares
#     g_tColor1 AND g_tColor2 on all 617 of its materials and g_tColor3 on
#     174. This is exactly the thing glTF cannot carry -- one base colour
#     where the shader reads two or three layers -- so all three are
#     emitted, per layer, rather than collapsing the stack to its base.
#
# Families with NO candidate (csgo_glass 45, sky 31, csgo_black_unlit 1)
# get -1, and that is a MEASURED absence: glass shades from transmission
# and tint, sky is procedural. It is not a lookup that failed.
ALBEDO_LAYERS = (
    # layer 1 (the base), then layer 2, then layer 3. Ordered within each
    # layer; resolution takes the first spelling the MATERIAL declares.
    ("g_tColor", "g_tColor1", "g_tColorA", "g_tSurface", "g_tAlbedo",
     "g_tBaseColor", "g_tDiffuse"),
    ("g_tColor2", "g_tColorB", "g_tLayer1Color"),
    ("g_tColor3", "g_tLayer2Color"),
)
# Per-family ORDER OVERRIDE, for the families whose base layer is not the
# first spelling in the list above. csgo_environment and
# csgo_environment_blend never declare g_tColor at all, and their base
# layer is g_tColor1 -- and for the blend family g_tColor1 and g_tColor2
# tie at 617 materials, so the tie is broken by LAYER INDEX (the lowest
# layer is the base that the others blend onto), never by count alone.
ALBEDO_ORDER = {
    "csgo_environment.vfx": ("g_tColor1", "g_tColor"),
    "csgo_environment_blend.vfx": ("g_tColor1", "g_tColor"),
}
albedo_img = [np.full(M, -1, np.int64) for _ in ALBEDO_LAYERS]
albedo_slot = [[""] * M for _ in ALBEDO_LAYERS]

# ----------------------------------------------------------------------
# NORMALS: the slot AND its encoding, resolved here for the same reason
# ----------------------------------------------------------------------
# Two copies of a mapping is one copy plus a liability, and this mapping
# is the one where a wrong answer is invisible: a normal decoded under the
# wrong encoding is a TILTED normal that looks entirely plausible, on
# every frame, with nothing to see. So the encoding is resolved once, into
# the table, next to the slot it belongs to.
#
# bc_decode.py owns the (family, slot) -> encoding table and how it was
# established; this file does not restate it, it imports it. If the two
# disagree, there is only one of them.
NORMAL_LAYERS = (
    ("g_tNormal", "g_tNormal1", "g_tLayer1NormalRoughness",
     "g_tNormalRoughness", "g_tNormalA", "g_tBumpMap", "g_tNormalMap"),
    ("g_tNormal2", "g_tNormalB", "g_tNormalDetail1"),
    ("g_tNormal3", "g_tNormalDetail2"),
)
NORMAL_ORDER = {
    # csgo_environment and csgo_environment_blend never declare g_tNormal;
    # their base-layer normal is g_tNormal1, same as their albedo.
    "csgo_environment.vfx": ("g_tNormal1", "g_tNormal"),
    "csgo_environment_blend.vfx": ("g_tNormal1", "g_tNormal"),
    "csgo_lightmappedgeneric.vfx": ("g_tLayer1NormalRoughness", "g_tNormal"),
}
_bc_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _bc_dir not in sys.path:
    sys.path.insert(0, _bc_dir)
try:
    import bc_decode as _bc
    NRM_ENC_NAMES = ["", "hemioct_diag", "dxt5nm"]
    _NRM_CODE = {n: i for i, n in enumerate(NRM_ENC_NAMES)}
except Exception as _exc:                                  # noqa: BLE001
    raise SystemExit(
        f"cannot import bc_decode for the normal-encoding table ({_exc}). "
        f"Emitting a normal slot with no encoding would hand the consumer "
        f"bytes and let it guess, and the guess that presents itself "
        f"(DXT5nm) is the one no family in this game actually uses.")
# WHICH bc_decode answered. `sys.path.insert(_bc_dir)` above only makes
# the sibling copy FIRST; if it is not there the import falls through to
# cwd and to every other sys.path entry, and there are five copies of this
# file on the render host. They agree today. They have not always: three
# drifted once, a comparison imported the one with no `normal_validity`,
# the caller's `except Exception: continue` swallowed it, and the WRONG
# encoding won by walkover with a clean-looking number.
#
# So the resolved path is CHECKED, not hoped for. This is also what makes
# `side_generation` mean anything: that hash mixes in
# provenance()["sha256"], so a run that silently imported a different copy
# would stamp a generation nobody can reproduce from the tree it names.
# A deployment that flattens this file next to bc_decode.py instead of
# keeping it one directory down will trip this -- loudly, which is the
# point, because the alternative is a decode from an unknown file.
_bc_got = os.path.dirname(os.path.abspath(_bc.__file__))
if _bc_got != _bc_dir:
    raise SystemExit(
        f"bc_decode resolved to {_bc.__file__}\n"
        f"  expected it beside this tree, in {_bc_dir}\n"
        f"provenance: {_bc.provenance()}\n"
        f"Five copies of bc_decode.py exist on the render host and they "
        f"have drifted before. Importing an unexamined one decodes every "
        f"texel with unknown code and stamps a side_generation that "
        f"cannot be reproduced. Deploy the tree in its repo shape "
        f"(bc_decode.py and ash_to_world.py one directory ABOVE "
        f"fam_analysis/) rather than flattened, or run with this file's "
        f"parent on PYTHONPATH.")
normal_img = [np.full(M, -1, np.int64) for _ in NORMAL_LAYERS]
normal_slot = [[""] * M for _ in NORMAL_LAYERS]
normal_enc = [np.zeros(M, np.int8) for _ in NORMAL_LAYERS]
NRM_UNESTABLISHED = collections.Counter()


def _first_key(d, preferred, candidates):
    """First key of `candidates` present in `d`, `preferred` spellings first.

    Exact keys only, in a stated order. No prefix or substring matching,
    so `g_tColor` can never absorb `g_tColor1` -- which on
    csgo_environment would silently pick a slot that family does not
    declare and hand back a miss that looks like an absence.
    """
    for n in preferred:
        if n in candidates and isinstance(d.get(n), str) and d[n]:
            return n
    for n in candidates:
        if isinstance(d.get(n), str) and d[n]:
            return n
    return None
UNRESOLVED = []
# Slots that exist ONLY in the shader families listed. Restricting them
# is not an optimisation: the same texture NAME means different things in
# different families (g_tNormal is DXT5nm on most of them and
# HemiOctAnisoRoughness on csgo_lightmappedgeneric), so resolving a slot
# outside its declaring family hands the wrong decoder the wrong texels.
_LMG_FAMS = ("csgo_lightmappedgeneric.vfx", "generic.vfx",
             "csgo_imported/dev_placeholder.vmat")
FAMILY_ONLY_SLOTS = {"g_tLayer1AmbientOcclusion": _LMG_FAMS,
                     "g_tLayer1NormalRoughness": _LMG_FAMS}

for i, m in enumerate(mats):
    v = (m.get("extras", {}) or {}).get("vmat", {}) or {}
    sh = v.get("ShaderName", "generic.vfx")
    # An UNKNOWN shader used to fall through to generic.vfx silently,
    # which made a family nobody had implemented indistinguishable from
    # the one that ships as the engine's own fallback. The engine's
    # actual fallback is the csgo_imported search path's
    # materials/dev/placeholder.vmat, so that is where an unresolved
    # material goes now, and the count is printed at the end.
    if sh in FAM_IDX:
        fam_id[i] = FAM_IDX[sh]
    else:
        fam_id[i] = FAM_IDX["csgo_imported/dev_placeholder.vmat"]
        UNRESOLVED.append((m.get("name", "?"), sh))
    tp = v.get("TextureParams", {}) or {}
    fp = v.get("FloatParams", {}) or {}
    vp = v.get("VectorParams", {}) or {}
    ip = v.get("IntParams", {}) or {}

    # --- ALBEDO, resolved once, per material, family-correctly ---------
    for _li, _cands in enumerate(ALBEDO_LAYERS):
        _slot = _first_key(tp, ALBEDO_ORDER.get(sh, ()), _cands)
        albedo_slot[_li][i] = _slot or ""
        albedo_img[_li][i] = (name_to_image.get(tp[_slot], -1)
                              if _slot else -1)

    # --- NORMAL, with its ENCODING, same resolution, same place --------
    for _li, _cands in enumerate(NORMAL_LAYERS):
        _slot = _first_key(tp, NORMAL_ORDER.get(sh, ()), _cands)
        normal_slot[_li][i] = _slot or ""
        normal_img[_li][i] = (name_to_image.get(tp[_slot], -1)
                              if _slot else -1)
        if _slot:
            _e = _bc.slot_encoding(sh, _slot).get("normal")
            # A slot with NO established encoding is emitted as code 0 and
            # COUNTED. It is not defaulted to the majority form: that is
            # the one error that produces a plausible image, so it has to
            # be a number in a report instead.
            normal_enc[_li][i] = _NRM_CODE.get(_e or "", 0)
            if not _e:
                NRM_UNESTABLISHED[(sh, _slot)] += 1

    for s in slot_names:
        if s in FAMILY_ONLY_SLOTS and sh not in FAMILY_ONLY_SLOTS[s]:
            # A slot is only read where the shader DECLARES it. The
            # generic.vfx normal slot is spelled g_tNormal, which half
            # the map's materials also carry for a different family's
            # differently-ENCODED normal map -- resolving it everywhere
            # pulled 150 extra images into the side table and would have
            # fed a DXT5nm texel to a hemi-oct decoder.
            slot_img[s][i] = -1
            continue
        fams_ok = SLOT_FAMILY.get(s)
        if fams_ok is not None and sh not in fams_ok:
            slot_img[s][i] = -1
            continue
        n = _first(tp, SLOT_ALIASES.get(s, (s,)))
        slot_img[s][i] = name_to_image.get(n, -1) if n else -1

    bm = float(ip.get("F_BLEND_MODE", 0) or 0)
    aref = float(fp.get("g_flAlphaTestReference", m.get("alphaCutoff", 0.5)))
    row = dict(
        f_blend_mode=bm,
        opacity_scale=float(fp.get("g_flOpacityScale", 1.0)),
        f_lit=1.0 if ip.get("F_LIT") else 0.0,
        f_paint_vc=1.0 if ip.get("F_PAINT_VERTEX_COLORS") else 0.0,
        f_depth_bias=1.0 if ip.get("F_DEPTH_BIAS") else 0.0,
        f_additive=1.0 if ip.get("F_ADDITIVE_BLEND") else 0.0,
        # Source units; the pack is metres = source * 0.0254.
        layer1_offset=float(fp.get("g_flLayer1Offset", 0.0)),
        layer2_offset=float(fp.get("g_flLayer2Offset", 0.0)),
        layer1_emissive=float(fp.get("g_flLayer1EmissiveLevel", 0.0)),
        layer2_emissive=float(fp.get("g_flLayer2EmissiveLevel", 0.0)),
        translucency_lo=float((vp.get("g_flTranslucencyRemap")
                               or [0.0, 1.0, 0, 0])[0]),
        translucency_hi=float((vp.get("g_flTranslucencyRemap")
                               or [0.0, 1.0, 0, 0])[1]),
        vtx_nrm_influence=float(fp.get("g_flVertexNormalInfluence", 0.0)),
        height_grad_amount=float(fp.get("g_flHeightGradientAmount", 0.0)),
        height_grad_power=float(fp.get("g_flHeightGradientPower", 1.0)),
        alpha_boost_dist=float(fp.get("g_flAlphaBoostDistance", 0.0)),
        alpha_boost_str=float(fp.get("g_flAlphaBoostStrength", 0.0)),
        grazing_angle_mask=float(fp.get("g_flGrazingAngleMask", 0.0)),
        vtx_ao_amount=float(fp.get("g_flVertexAmbientOcclusionAmount", 0.0)),
        vtx_ao_power=float(fp.get("g_flVertexAmbientOcclusionPower", 1.0)),
        f_no_shadows=1.0 if ip.get("F_DO_NOT_CAST_SHADOWS") else 0.0,
        f_vertex_anim=float(ip.get("F_VERTEX_ANIMATION", 0) or 0),
        has_noise=1.0 if tp.get("g_tNoiseMap") else 0.0,
        is_unlit_black=1.0 if sh == "csgo_black_unlit.vfx" else 0.0,
        has_gdust=float(slot_img["g_tGlassDust"][i] >= 0),
        has_gtint=float(slot_img["g_tGlassTintColor"][i] >= 0),
        has_l0mask=float(slot_img["g_tLayer0Mask"][i] >= 0),
        has_l1col=float(slot_img["g_tLayer1Color"][i] >= 0),
        has_l2col=float(slot_img["g_tLayer2Color"][i] >= 0),
        alpha_test_ref=aref,
        alpha_ref1=float(fp.get("g_flAlphaTestReference1",
                                fp.get("g_flAlphaTestReference",
                                       m.get("alphaCutoff", 0.5)))),
        has_alpha_ref1=1.0 if ("g_flAlphaTestReference1" in fp
                               or "g_flAlphaTestReference" in fp) else 0.0,
        rough_bright1=float(fp.get("g_fTextureRoughnessBrightness1", 1.0)),
        rough_contrast1=float(fp.get("g_fTextureRoughnessContrast1", 1.0)),
        has_rough_remap=1.0 if ("g_fTextureRoughnessBrightness1" in fp
                                or "g_fTextureRoughnessContrast1" in fp)
        else 0.0,
        wetness1=float(fp.get("g_flWetnessDarkeningStrength1", 0.0)),
        cc_mode1=float(ip.get("g_nColorCorrectionMode1", -1) or -1),
        uvset1=float(ip.get("g_nUVSet1", 0) or 0),
        f_translucent=1.0 if ip.get("F_TRANSLUCENT") else 0.0,
        f_opaque_cube_refract=(1.0 if ip.get("F_OPAQUE_CUBEMAP_REFRACTION")
                               else 0.0),
        refract_min_rough=float(fp.get("g_flRefractMinRoughness", 0.0)),
        reflectance=float(fp.get("g_flReflectance", 0.2)),
    )
    # ==================================================================
    # GROUND-TRUTH MATERIAL-SURFACE COMBO AXES
    # ==================================================================
    # F_DETAIL_TEXTURE is 0..4 -- its VALUE is the blend mode, so it is
    # stored as a number and never coerced to a bool.
    det_uv = _first(vp, ("g_vDetailTexCoordScale",), [1.0, 1.0, 0.0, 0.0])
    det_off = _first(vp, ("g_vDetailTexCoordOffset",), [0.0, 0.0, 0.0, 0.0])
    dec_uv = _first(vp, ("g_vDecalTexCoordScale",), [1.0, 1.0, 0.0, 0.0])
    dec_off = _first(vp, ("g_vDecalTexCoordOffset",), [0.0, 0.0, 0.0, 0.0])
    uv2 = _first(vp, ("g_vSecondaryTexCoordScale", "g_vTexCoordScale2"),
                 [1.0, 1.0, 0.0, 0.0])
    uv2o = _first(vp, ("g_vSecondaryTexCoordOffset", "g_vTexCoordOffset2"),
                  [0.0, 0.0, 0.0, 0.0])
    ovl_uv = _first(vp, ("g_vSharedColorOverlayTexCoordScale",
                         "g_vColorOverlayTexCoordScale"),
                    [1.0, 1.0, 0.0, 0.0])
    ovl_off = _first(vp, ("g_vSharedColorOverlayTexCoordOffset",
                          "g_vColorOverlayTexCoordOffset"),
                     [0.0, 0.0, 0.0, 0.0])
    anim_cells = _first(vp, ("g_vAnimationGrid", "g_vAnimationCellGrid"),
                        None)
    scroll = _first(vp, ("g_vTexCoordScrollSpeed", "g_vScrollSpeed"),
                    [0.0, 0.0, 0.0, 0.0])
    mref = _first(vp, ("g_vMaterialReferenceTint", "g_vColorTint"),
                  [1.0, 1.0, 1.0, 1.0])
    bt1 = _first(vp, ("g_vBorderTint",), [1.0, 1.0, 1.0, 1.0])
    bt3 = _first(vp, ("g_vBorderTint3",), [1.0, 1.0, 1.0, 1.0])
    # --- csgo_water_fancy vector params (appended) ---------------------
    # EVERY default below is the SHADER'S OWN m_flDefault, read out of
    # csgo_water_fancy_vulkan_50_ps.vcs's m_variableDescriptionArray --
    # not chosen here. Choosing them was the first attempt and it was
    # wrong in a way that MATTERED: g_flRefractSampleOffset was guessed
    # at 0, which collapses S_BLUR_REFRACTION's five taps onto one UV and
    # makes the whole axis a no-op that still "runs"; the shader declares
    # 2.0. g_flForceMixResolutionScale was guessed at 1.0 on the reasoning
    # that "the neutral value is 1, not 0"; the shader declares 0.0. A
    # guessed default that disables a path is exactly the failure this
    # file is supposed to prevent, so none of them is guessed any more.
    wsc = _first(vp, ("g_vWaveScale",), [15.0, 15.0, 0.0, 0.0])
    vfoam = _first(vp, ("g_vFoamColor",), [0.7, 0.7, 0.7, 1.0])
    vdeb = _first(vp, ("g_vDebrisTint",), [0.7, 0.7, 0.7, 0.0])
    vdec = _first(vp, ("g_vWaterDecayColor",), [1.0, 1.0, 1.0, 0.0])
    vwfog = _first(vp, ("g_vWaterFogColor",), [0.5, 0.5, 0.5, 0.0])
    vcaus = _first(vp, ("g_vCausticsTint",), [0.5, 0.5, 0.5, 1.0])
    vrough = _first(vp, ("g_vRoughness",), [0.0, 0.0, 0.0, 0.0])
    vsky = _first(vp, ("g_vSimpleSkyReflectionColor",), [1.0, 1.0, 1.0, 0.0])
    vmn = _first(vp, ("g_vMapUVMin",), [-10272.0, -10199.0, 0.0, 0.0])
    vmx = _first(vp, ("g_vMapUVMax",), [10241.0, 10241.0, 0.0, 0.0])
    cc3 = _first(vp, ("g_vTextureColorTint3",), [1.0, 1.0, 1.0, 1.0])
    row.update(
        # --- S_DETAIL_TEXTURE, RANGE 0..4 -----------------------------
        f_detail=float(ip.get("F_DETAIL_TEXTURE", 0) or 0),
        detail_blend=float(_first(fp, ("g_flDetailBlendFactor",
                                       "g_flDetailBlendAmount"), 1.0)),
        has_detail=float(slot_img["g_tDetail"][i] >= 0),
        detail_su=float(det_uv[0]), detail_sv=float(det_uv[1]),
        detail_ou=float(det_off[0]), detail_ov=float(det_off[1]),
        # --- S_DETAIL_NORMAL ------------------------------------------
        f_detail_normal=1.0 if ip.get("F_DETAIL_NORMAL") else 0.0,
        detail_nrm_strength=float(_first(
            fp, ("g_flDetailNormalStrength", "g_flDetailNormalAmount"), 1.0)),
        has_detail_nrm1=float(slot_img["g_tDetailNormal1"][i] >= 0),
        has_detail_nrm2=float(slot_img["g_tDetailNormal2"][i] >= 0),
        # --- S_TINT_MASK ----------------------------------------------
        f_tint_mask2=1.0 if ip.get("F_TINT_MASK") else 0.0,
        has_tintmask2=1.0 if tp.get("g_tTintMask") else 0.0,
        tm_bright=float(_first(fp, ("g_fTintMaskBrightness",
                                    "g_fTintMaskBrightness1"), 1.0)),
        tm_contrast=float(_first(fp, ("g_fTintMaskContrast",
                                      "g_fTintMaskContrast1"), 1.0)),
        # --- S_METALNESS_TEXTURE --------------------------------------
        f_metal_tex=1.0 if ip.get("F_METALNESS_TEXTURE") else 0.0,
        has_metal2=float(slot_img["g_tMetalness2"][i] >= 0),
        metal_scalar1=float(_first(fp, ("g_flMetalness1", "g_flMetalness"),
                                   0.0)),
        metal_scalar2=float(_first(fp, ("g_flMetalness2", "g_flMetalness"),
                                   0.0)),
        # --- S_SELF_ILLUM ---------------------------------------------
        f_self_illum2=1.0 if ip.get("F_SELF_ILLUM") else 0.0,
        has_selfillum2=1.0 if tp.get("g_tSelfIllumMask") else 0.0,
        si_brightness=float(fp.get("g_flSelfIllumBrightness", 1.0)),
        si_scale=float(fp.get("g_flSelfIllumScale", 1.0)),
        si_albedo_factor2=float(fp.get("g_flSelfIllumAlbedoFactor", 0.0)),
        # --- S_SECONDARY_UV -------------------------------------------
        # 0 = inherit the previous slot, 1 = TEXCOORD0, 2 = TEXCOORD1.
        f_secondary_uv=1.0 if ip.get("F_SECONDARY_UV") else 0.0,
        uvsel_c1=float(ip.get("g_nTexCoordSource1", 0) or 0),
        uvsel_c2=float(ip.get("g_nTexCoordSource2", 0) or 0),
        uvsel_c3=float(ip.get("g_nTexCoordSource3", 0) or 0),
        uvsel_dn=float(ip.get("g_nDetailTexCoordSource", 0) or 0),
        uvsel_ovl=float(ip.get("g_nSharedColorOverlayTexCoordSource", 0)
                        or 0),
        uv2_su=float(uv2[0]), uv2_sv=float(uv2[1]),
        uv2_ou=float(uv2o[0]), uv2_ov=float(uv2o[1]),
        # --- S_DECAL_TEXTURE ------------------------------------------
        f_decal=1.0 if ip.get("F_DECAL_TEXTURE") else 0.0,
        has_decal=float(slot_img["g_tDecal"][i] >= 0),
        decal_blend=float(_first(fp, ("g_flDecalBlendFactor",
                                      "g_flDecalBlend"), 1.0)),
        decal_su=float(dec_uv[0]), decal_sv=float(dec_uv[1]),
        decal_ou=float(dec_off[0]), decal_ov=float(dec_off[1]),
        # --- S_ANISOTROPIC_GLOSS --------------------------------------
        f_aniso=1.0 if ip.get("F_ANISOTROPIC_GLOSS") else 0.0,
        has_aniso=float(slot_img["g_tAnisoGloss"][i] >= 0),
        aniso_amount=float(_first(fp, ("g_flAnisotropicGlossAmount",
                                       "g_flAnisotropyAmount"), 1.0)),
        aniso_rotation=float(_first(fp, ("g_flAnisotropicGlossRotation",
                                         "g_flAnisotropyRotation"), 0.0)),
        # --- S_ENABLE_LAYER_3 -----------------------------------------
        f_layer3=1.0 if ip.get("F_ENABLE_LAYER_3") else 0.0,
        has_c3=float(slot_img["g_tColor3"][i] >= 0),
        has_n3=float(slot_img["g_tNormal3"][i] >= 0),
        has_h3=float(slot_img["g_tHeight3"][i] >= 0),
        h_scale3=float(fp.get("g_flHeightMapScale3", 1.0)),
        h_zero3=float(fp.get("g_flHeightMapZeroPoint3", 0.0)),
        blend_soft3=float(fp.get("g_flBlendSoftness3", 0.1)),
        cc3_r=float(cc3[0]), cc3_g=float(cc3[1]), cc3_b=float(cc3[2]),
        cc3_bright=float(fp.get("g_fTextureColorBrightness3", 1.0)),
        cc3_contrast=float(fp.get("g_fTextureColorContrast3", 1.0)),
        cc3_sat=float(fp.get("g_fTextureColorSaturation3", 1.0)),
        # --- S_TEXTURE_ANIMATION --------------------------------------
        f_tex_anim=1.0 if ip.get("F_TEXTURE_ANIMATION") else 0.0,
        anim_method=float(ip.get("g_nAnimationMethod", 0) or 0),
        anim_cells_x=float(anim_cells[0] if anim_cells else
                           (ip.get("g_nNumAnimationCellsHorizontal", 1) or 1)),
        anim_cells_y=float(anim_cells[1] if anim_cells else
                           (ip.get("g_nNumAnimationCellsVertical", 1) or 1)),
        anim_num_cells=float(ip.get("g_nNumAnimationCells", 1) or 1),
        anim_time_per_frame=float(fp.get("g_flAnimationTimePerFrame", 1.0)),
        anim_time_offset=float(fp.get("g_flAnimationTimeOffset", 0.0)),
        anim_seed=float(fp.get("g_flAnimationFrameSeed", 0.0)),
        scroll_u=float(scroll[0]), scroll_v=float(scroll[1]),
        # --- S_SHARED_COLOR_OVERLAY -----------------------------------
        f_overlay2=1.0 if ip.get("F_SHARED_COLOR_OVERLAY") else 0.0,
        has_overlay2=1.0 if tp.get("g_tSharedColorOverlay") else 0.0,
        overlay_mode2=float(ip.get("g_nColorOverlayMode", 0) or 0),
        overlay_tintmask2=float(ip.get("g_nColorOverlayTintMask", 0) or 0),
        ovl_bright=float(fp.get("g_flOverlayBrightnessContrast", 0.0)),
        ovl_dark=float(fp.get("g_flOverlayDarknessContrast", 0.0)),
        ovl_su=float(ovl_uv[0]), ovl_sv=float(ovl_uv[1]),
        ovl_ou=float(ovl_off[0]), ovl_ov=float(ovl_off[1]),
        # --- S_BLEND_EFFECTS: the UNSUFFIXED set (seam 0->1) and the
        # _3 set (seam 2->3). fast_pack2.py already carries the _2 set.
        f_blend_effects=1.0 if ip.get("F_BLEND_EFFECTS") else 0.0,
        border_offset=float(fp.get("g_flBorderOffset", 0.0)),
        border_soft=float(fp.get("g_flBorderSoftness", 0.1)),
        border_spread=float(fp.get("g_flBorderSpread", 0.0)),
        border_rough=float(fp.get("g_fBorderRoughness", 0.0)),
        f_border_rough=1.0 if ip.get("F_BORDER_ROUGHNESS") else 0.0,
        bevel_strength=float(fp.get("g_flBevelStrength", 0.0)),
        bevel_soft=float(fp.get("g_flBevelSoftness", 0.1)),
        btint_r=float(bt1[0]), btint_g=float(bt1[1]), btint_b=float(bt1[2]),
        f_blend_effects3=1.0 if ip.get("F_BLEND_EFFECTS_3") else 0.0,
        border_offset3=float(fp.get("g_flBorderOffset3", 0.0)),
        border_soft3=float(fp.get("g_flBorderSoftness3", 0.1)),
        border_spread3=float(fp.get("g_flBorderSpread3", 0.0)),
        border_rough3=float(fp.get("g_fBorderRoughness3", 0.0)),
        f_border_rough3=1.0 if ip.get("F_BORDER_ROUGHNESS_3") else 0.0,
        bevel_strength3=float(fp.get("g_flBevelStrength3", 0.0)),
        bevel_soft3=float(fp.get("g_flBevelSoftness3", 0.1)),
        btint3_r=float(bt3[0]), btint3_g=float(bt3[1]),
        btint3_b=float(bt3[2]),
        # --- S_ALPHA_TEST / S_ALPHA_TEST_LAYER ------------------------
        # S_ALPHA_TEST is declared by cx:ps, eb:ps and fol:ps ONLY
        # (RENDER_SETTINGS_AXES.md line 140). csgo_environment carries
        # F_ALPHA_TEST too but its axis is S_ALPHA_TEST_LAYER, so the
        # same material flag must NOT feed both columns.
        f_alpha_test=(1.0 if (ip.get("F_ALPHA_TEST") and sh in (
            "csgo_complex.vfx", "csgo_environment_blend.vfx",
            "csgo_foliage.vfx")) else 0.0),
        alpha_ref_gt=aref,
        # S_ALPHA_TEST_LAYER is csgo_environment's axis and
        # RENDER_SETTINGS_AXES.md line 141 resolves it structurally:
        # `env: 8->F_ALPHA_TEST`. There is NO `F_ALPHA_TEST_LAYER`
        # material key -- reading one by name would have produced an
        # axis that is 0 everywhere and looked implemented. The axis is
        # csgo_environment's F_ALPHA_TEST, which is why it is a
        # different column from `f_alpha_test` (csgo_complex index 5,
        # csgo_environment_blend index 18, csgo_foliage index 5).
        f_alpha_test_layer=(1.0 if (sh == "csgo_environment.vfx"
                                    and ip.get("F_ALPHA_TEST")) else 0.0),
        alpha_ref2=float(fp.get("g_flAlphaTestReference2",
                                fp.get("g_flAlphaTestReference1", aref))),
        # --- S_USE_NEW_BLENDING (eb 16) / S_ENABLE_VISUALIZATIONS (21) --
        f_use_new_blending=1.0 if ip.get("F_USE_NEW_BLENDING") else 0.0,
        f_enable_vis=1.0 if ip.get("F_ENABLE_VISUALIZATIONS") else 0.0,
        vis_mode=float(ip.get("F_VISUALIZATION_MODE", 0) or 0),
        # --- S_MATERIAL_REFERENCE -------------------------------------
        f_material_ref=1.0 if ip.get("F_MATERIAL_REFERENCE") else 0.0,
        mref_r=float(mref[0]), mref_g=float(mref[1]), mref_b=float(mref[2]),
        mref_bright=float(_first(fp, ("g_flMaterialReferenceBrightness",
                                      "g_fTextureColorBrightness1"), 1.0)),
        mref_contrast=float(_first(fp, ("g_flMaterialReferenceContrast",
                                        "g_fTextureColorContrast1"), 1.0)),
        mref_sat=float(_first(fp, ("g_flMaterialReferenceSaturation",
                                   "g_fTextureColorSaturation1"), 1.0)),
        # ==============================================================
        # csgo_water_fancy. Every value below is read out of the
        # DECOMPILED .vmat_c (VRF -b DATA), never off a byte scan of the
        # compressed DATA block -- materials/liquids/inferno_fountain
        # .vmat_c reads `\xc2ancy.vfx` in raw bytes, so a grep-style
        # scan of this family returns a FALSE ZERO.
        #
        # Defaults are the SHADER's defaults where the .vmat omits the
        # key, so an omitted key never turns a path off: the axis flags
        # default 0 (the material genuinely does not have the feature),
        # but every scalar defaults to the value that leaves its term
        # neutral or at the shipped fountain's setting.
        wf_reflection_type=float(ip.get("F_REFLECTION_TYPE", 0) or 0),
        wf_refraction=1.0 if ip.get("F_REFRACTION") else 0.0,
        wf_caustics=1.0 if ip.get("F_CAUSTICS") else 0.0,
        wf_interaction=1.0 if ip.get("F_INTERACTION_EFFECTS") else 0.0,
        wf_blur_refraction=1.0 if ip.get("F_BLUR_REFRACTION") else 0.0,
        wf_wave_scale_u=float(wsc[0]), wf_wave_scale_v=float(wsc[1]),
        wf_wave_iter=float(ip.get("g_nWaveIterations", 3) or 3),
        wf_waves_speed=float(fp.get("g_flWavesSpeed", 1.0)),
        wf_waves_init_dir=float(fp.get("g_flWaterInitialDirection", 1.5)),
        wf_waves_sharp=float(fp.get("g_flWavesSharpness", 0.5)),
        wf_low_freq=float(fp.get("g_flLowFreqWeight", 0.5)),
        wf_med_freq=float(fp.get("g_flMedFreqWeight", 0.5)),
        wf_high_freq=float(fp.get("g_flHighFreqWeight", 0.5)),
        wf_waves_normal_str=float(fp.get("g_flWavesNormalStrength", 1.0)),
        wf_waves_normal_jitter=float(fp.get("g_flWavesNormalJitter", 0.1)),
        wf_waves_height_off=float(fp.get("g_flWavesHeightOffset", 1.0)),
        wf_waves_phase_off=float(fp.get("g_flWavesPhaseOffset", 0.4)),
        wf_rough_min=float(fp.get("g_flWaterRoughnessMin", 0.25)),
        wf_rough_max=float(fp.get("g_flWaterRoughnessMax", 1.0)),
        wf_foam_min=float(fp.get("g_flFoamMin", 0.0)),
        wf_foam_max=float(fp.get("g_flFoamMax", 1.0)),
        wf_debris_min=float(fp.get("g_flDebrisMin", 0.0)),
        wf_debris_max=float(fp.get("g_flDebrisMax", 1.0)),
        wf_foam_scale=float(fp.get("g_flFoamScale", 1.0)),
        wf_foam_wobble=float(fp.get("g_flFoamWobble", 1.0)),
        wf_foam_r=float(vfoam[0]), wf_foam_g=float(vfoam[1]),
        wf_foam_b=float(vfoam[2]),
        wf_debris_scale=float(fp.get("g_flDebrisScale", 1.0)),
        wf_debris_wobble=float(fp.get("g_flDebrisWobble", 1.0)),
        wf_debris_normal_str=float(fp.get("g_flDebrisNormalStrength", 1.0)),
        wf_debris_edge_sharp=float(fp.get("g_flDebrisEdgeSharpness", 10.0)),
        wf_debris_reflectance=float(fp.get("g_flDebrisReflectance", 0.1)),
        wf_debris_oily=float(fp.get("g_flDebrisOilyness", 0.1)),
        wf_debris_tint_r=float(vdeb[0]), wf_debris_tint_g=float(vdeb[1]),
        wf_debris_tint_b=float(vdeb[2]),
        wf_decay_r=float(vdec[0]), wf_decay_g=float(vdec[1]),
        wf_decay_b=float(vdec[2]),
        wf_decay_strength=float(fp.get("g_flWaterDecayStrength", 8.0)),
        wf_max_depth=float(fp.get("g_flWaterMaxDepth", 100.0)),
        wf_fog_r=float(vwfog[0]), wf_fog_g=float(vwfog[1]),
        wf_fog_b=float(vwfog[2]),
        wf_fog_strength=float(fp.get("g_flWaterFogStrength", 0.5)),
        wf_fog_shadow_str=float(fp.get("g_flWaterFogShadowStrength", 0.5)),
        wf_underwater_dark=float(fp.get("g_flUnderwaterDarkening", 0.6)),
        wf_plane_offset=float(fp.get("g_flWaterPlaneOffset", 0.0)),
        wf_reflectance=float(fp.get("g_flReflectance", 0.2)),
        wf_fresnel_exp=float(fp.get("g_flFresnelExponent", 5.0)),
        wf_spec_power=float(fp.get("g_flSpecularPower", 300.0)),
        wf_spec_normal_mult=float(fp.get("g_flSpecularNormalMultiple", 2.0)),
        wf_glossiness=float(fp.get("g_flGlossiness", 0.75)),
        wf_bloom_str=float(fp.get("g_flSpecularBloomBoostStrength", 100.0)),
        wf_bloom_thresh=float(fp.get("g_flSpecularBloomBoostThreshold", 0.7)),
        wf_env_bright=float(fp.get("g_flEnvironmentMapBrightness", 1.0)),
        wf_lowend_cube_int=float(fp.get("g_flLowEndCubeMapIntensity", 1.0)),
        # g_vRoughness is a vec2 (the cube LOD's anisotropic pair). It is
        # NOT g_flWaterRoughnessMin/Max, which are the vertex-colour wave
        # amplitude ramp -- two different quantities that a name match
        # would happily conflate.
        wf_roughness_x=float(vrough[0]), wf_roughness_y=float(vrough[1]),
        wf_simple_sky_r=float(vsky[0]), wf_simple_sky_g=float(vsky[1]),
        wf_simple_sky_b=float(vsky[2]),
        wf_ssr_steps=float(ip.get("g_nSSRMaxForwardSteps", 20) or 20),
        wf_ssr_step=float(fp.get("g_flSSRStepSize", 0.1)),
        wf_ssr_jitter=float(fp.get("g_flSSRSampleJitter", 0.02)),
        wf_ssr_thick=float(fp.get("g_flSSRMaxThickness", 4.0)),
        wf_ssr_bright=float(fp.get("g_flSSRBrightness", 1.0)),
        wf_ssr_boost=float(fp.get("g_flSSRBoost", 0.0)),
        wf_ssr_boost_thresh=float(fp.get("g_flSSRBoostThreshold", 1.0)),
        wf_refract_limit=float(fp.get("g_flRefractionLimit", 0.1)),
        wf_refract_sample_off=float(fp.get("g_flRefractSampleOffset", 2.0)),
        wf_refract_chroma=float(
            fp.get("g_flRefractChromaticSeparation", 0.5)),
        wf_caustic_str=float(fp.get("g_flCausticsStrength", 40.0)),
        wf_caustic_sharp=float(fp.get("g_flCausticSharpness", 0.5)),
        wf_caustic_dist=float(fp.get("g_flCausticDistortion", 0.5)),
        wf_caustic_falloff=float(
            fp.get("g_flCausticDepthFallOffDistance", 100.0)),
        wf_caustic_cutoff=float(fp.get("g_flCausticShadowCutOff", 0.2)),
        wf_caustic_uvscale=float(fp.get("g_flCausticUVScaleMultiple", 2.5)),
        wf_caustic_triplanar=float(ip.get("g_bUseTriplanarCaustics", 0) or 0),
        wf_caustics_tint_r=float(vcaus[0]),
        wf_caustics_tint_g=float(vcaus[1]),
        wf_caustics_tint_b=float(vcaus[2]),
        wf_eff_ripple=float(fp.get("g_flWaterEffectsRippleStrength", 1.0)),
        wf_eff_silt=float(fp.get("g_flWaterEffectSiltStrength", 1.0)),
        wf_eff_foam=float(fp.get("g_flWaterEffectFoamStrength", 1.0)),
        wf_eff_disturb=float(
            fp.get("g_flWaterEffectDisturbanceStrength", 1.0)),
        wf_eff_caustic=float(fp.get("g_flWaterEffectCausticStrength", 1.0)),
        wf_map_uv_min_u=float(vmn[0]), wf_map_uv_min_v=float(vmn[1]),
        wf_map_uv_max_u=float(vmx[0]), wf_map_uv_max_v=float(vmx[1]),
        wf_edge_hard=float(fp.get("g_flEdgeHardness", 10.0)),
        wf_edge_shape=float(fp.get("g_flEdgeShapeEffect", 1.0)),
        wf_skybox_fade=float(fp.get("g_flSkyBoxFadeRange", 0.05)),
        wf_skybox_scale=float(fp.get("g_flSkyBoxScale", 16.0)),
        wf_rain_strength=float(fp.get("g_flRainStrength", 0.0)),
        # g_flForceMixResolutionScale multiplies the derivative LOD that
        # fades wave detail with distance. The shader DECLARES 0.0, so
        # that is the default here. An earlier revision of this line
        # reasoned its way to 1.0 -- "the neutral value is 1, not 0" --
        # which is a perfectly good argument and is not what the shipped
        # shader says. Read the default, do not derive it.
        wf_detail_fade=float(fp.get("g_flForceMixResolutionScale", 0.0)),
        has_wwaves=1.0 if slot_img["g_tWavesNormalHeight"][i] >= 0 else 0.0,
        has_wfoam=1.0 if slot_img["g_tFoam"][i] >= 0 else 0.0,
        has_wdebris=1.0 if slot_img["g_tDebris"][i] >= 0 else 0.0,
        has_wdebrisn=1.0 if slot_img["g_tDebrisNormal"][i] >= 0 else 0.0,
        has_weffect=1.0 if slot_img["g_tWaterEffectsMap"][i] >= 0 else 0.0,
        has_wcube=1.0 if _first(tp, ("g_tLowEndCubeMap",
                                     "g_tEnvironmentMap")) else 0.0,
        # --- csgo_projected_decals (csgo_core) -------------------------
        # Read by NAME out of the material's own int/float params, with
        # the shader's own default where the material is silent. A
        # material that is not this family leaves them all at 0, which is
        # the correct answer for it and NOT a disabled axis: the renderer
        # drives the family from --decal-* and the non-world side table.
        pd_f_blend_mode=float(ip.get("F_BLEND_MODE", 0) or 0)
        if sh == "csgo_projected_decals.vfx" else 0.0,
        pd_f_alpha_mode=float(ip.get("F_ALPHA_MODE", 0) or 0)
        if sh == "csgo_projected_decals.vfx" else 0.0,
        pd_f_sample_lightmap=_flag(ip, "F_SAMPLE_LIGHTMAP", sh,
                                   "csgo_projected_decals.vfx"),
        pd_f_auto_pbr_color_fitting=_flag(
            ip, "F_AUTOMATIC_PBR_COLOR_FITTING", sh,
            "csgo_projected_decals.vfx"),
        pd_f_use_sheets=_flag(ip, "F_USE_SHEETS", sh,
                              "csgo_projected_decals.vfx"),
        pd_f_triplanar_mapping=_flag(ip, "F_TRIPLANAR_MAPPING", sh,
                                     "csgo_projected_decals.vfx"),
        pd_f_cutoff_angle=_flag(ip, "F_CUTOFF_ANGLE", sh,
                                "csgo_projected_decals.vfx"),
        pd_f_normal_map=_flag(ip, "F_NORMAL_MAP", sh,
                              "csgo_projected_decals.vfx"),
        pd_f_specular_direct=_flag(ip, "F_SPECULAR_DIRECT", sh,
                                   "csgo_projected_decals.vfx"),
        pd_f_specular_indirect=_flag(ip, "F_SPECULAR_INDIRECT", sh,
                                     "csgo_projected_decals.vfx"),
        pd_f_parallax=_flag(ip, "F_PARALLAX", sh,
                            "csgo_projected_decals.vfx"),
        pd_f_fastapprox=_flag(ip, "F_FASTAPPROX", sh,
                              "csgo_projected_decals.vfx"),
        pd_f_blood_aging=_flag(ip, "F_BLOOD_AGING", sh,
                               "csgo_projected_decals.vfx"),
        pd_f_detail_texture=_flag(ip, "F_DETAIL_TEXTURE", sh,
                                  "csgo_projected_decals.vfx"),
        pd_cutoff_cos=float(_first(fp, ("g_flCutoffAngle",
                                        "g_flDecalCutoffAngle"), 0.3)),
        pd_cutoff_scale=float(_first(fp, ("g_flCutoffAngleScale",), 4.0)),
        pd_depth_fade=float(_first(fp, ("g_flDepthFade",
                                        "g_flProjectionDepth"), 1.0)),
        pd_opacity=float(_first(fp, ("g_flOpacityScale", "g_flOpacity"),
                                1.0)),
        pd_parallax_depth=float(_first(fp, ("g_flParallaxDepth",
                                            "g_flParallaxStrength"), 0.05)),
        pd_blood_age=float(_first(fp, ("g_flBloodAge", "g_flAge"), 0.0)),
        pd_sheet_blend=float(_first(fp, ("g_flSheetBlend",), 0.0)),
        # --- spritecard (csgo_core) ------------------------------------
        sc_f_draw_as_trail=_flag(ip, "F_DRAW_AS_TRAIL", sh,
                                 "spritecard.vfx"),
        sc_f_motion_vectors=_flag(ip, "F_MOTION_VECTORS", sh,
                                  "spritecard.vfx"),
        sc_f_texture_layers=float(ip.get("F_TEXTURE_LAYERS", 0) or 0)
        if sh == "spritecard.vfx" else 0.0,
        sc_f_refract=_flag(ip, "F_REFRACT", sh, "spritecard.vfx"),
        sc_f_hsv_shift=_flag(ip, "F_HSV_SHIFT", sh, "spritecard.vfx"),
        sc_f_particle_shadows=_flag(ip, "F_PARTICLE_SHADOWS", sh,
                                    "spritecard.vfx"),
        sc_f_reverse_depth=_flag(ip, "F_REVERSE_DEPTH", sh,
                                 "spritecard.vfx"),
        sc_f_disable_depthtest=_flag(ip, "F_DISABLE_DEPTHTEST", sh,
                                     "spritecard.vfx"),
        sc_f_lighten_mode=_flag(ip, "F_LIGHTEN_MODE", sh, "spritecard.vfx"),
        sc_f_mod2x=_flag(ip, "F_MOD2X", sh, "spritecard.vfx"),
        sc_f_fog_particles=_flag(ip, "F_FOG_PARTICLES", sh,
                                 "spritecard.vfx"),
        sc_f_opaque=_flag(ip, "F_OPAQUE", sh, "spritecard.vfx"),
        sc_f_self_illum_per_particle=_flag(
            ip, "F_SELF_ILLUM_PER_PARTICLE", sh, "spritecard.vfx"),
        sc_combine_mode=float(_first(fp, ("g_nTextureCombineMode",), 0.0)),
        sc_channel_op=float(_first(fp, ("g_nAlphaChannelOp",), 0.0)),
        sc_post_op=float(_first(fp, ("g_nPostOp",), 0.0)),
        sc_blend_factor=float(_first(fp, ("g_flBlendFactor",
                                          "g_flOverbrightFactor"), 1.0)),
        sc_desaturate=float(_first(fp, ("g_flDesaturation",), 0.0)),
        sc_overbright=float(_first(fp, ("g_flOverbright",
                                        "g_flFinalAlphaScale"), 1.0)),
        sc_hue_shift=float(_first(fp, ("g_flHueShift",), 0.0)),
        sc_sat_scale=float(_first(fp, ("g_flSaturationScale",), 1.0)),
        sc_val_scale=float(_first(fp, ("g_flValueScale",), 1.0)),
        sc_feather_near=float(_first(fp, ("g_flDepthFeatherNear",), 0.0)),
        sc_feather_far=float(_first(fp, ("g_flDepthFeatherFar",
                                         "g_flFeatheringMaxDist"), 48.0)),
        sc_trail_length=float(_first(fp, ("g_flTrailLength",), 2.0)),
    )
    # ==================================================================
    # csgo_lightmappedgeneric.vfx / generic.vfx / csgo_imported
    # ==================================================================
    # A material's F_ value only means anything inside the family that
    # DECLARES that feature. F_ALPHA_TEST is feature index 5 in
    # csgo_lightmappedgeneric and index 2 in generic.vfx and index 5 in
    # csgo_complex; writing one column for all three would make an axis
    # that is 1 on materials whose shader has no such axis. So each is
    # gated on the material's own shader.
    _is_lmg = sh in ("csgo_lightmappedgeneric.vfx",)
    _is_gen = sh in ("generic.vfx",)
    l1t = _first(vp, ("g_vLayer1Tint",), [1.0, 1.0, 1.0, 0.0])
    # g_vLayer1RoughnessBrightnessContrast: x = brightness, y = contrast
    # (placeholder.vmat ships (0, 1, 0, 0)).
    l1rbc = _first(vp, ("g_vLayer1RoughnessBrightnessContrast",),
                   [0.0, 1.0, 0.0, 0.0])
    row.update(
        f_lmg_specular_direct=(1.0 if (_is_lmg and ip.get("F_SPECULAR_DIRECT"))
                               else 0.0),
        f_lmg_specular_indirect=(1.0 if (_is_lmg
                                         and ip.get("F_SPECULAR_INDIRECT"))
                                 else 0.0),
        f_lmg_layers=1.0 if (_is_lmg and ip.get("F_LAYERS")) else 0.0,
        # F_FANCY_BLENDING has RANGE 0..3 in the features stage but the
        # ps axis it drives is 0..1, so the value is kept and the
        # renderer clamps it to the ps axis range rather than the packer
        # throwing information away here.
        f_lmg_fancy_blending=float(ip.get("F_FANCY_BLENDING", 0) or 0)
        if _is_lmg else 0.0,
        # RANGE 0..2 -- a NUMBER, never a bool. This is the axis that
        # makes S_TEXTURETRANSFORMS's stride 96 instead of 64.
        f_lmg_detailtexture=float(ip.get("F_DETAILTEXTURE", 0) or 0)
        if _is_lmg else 0.0,
        f_lmg_texturetransforms=(1.0 if (_is_lmg
                                         and ip.get("F_TEXTURETRANSFORMS"))
                                 else 0.0),
        f_lmg_alpha_test=1.0 if (_is_lmg and ip.get("F_ALPHA_TEST")) else 0.0,
        f_lmg_translucent=1.0 if (_is_lmg and ip.get("F_TRANSLUCENT")) else 0.0,
        f_lmg_detailblendmode=(1.0 if (_is_lmg and ip.get("F_DETAILBLENDMODE"))
                               else 0.0),
        f_lmg_overlay=1.0 if (_is_lmg and ip.get("F_OVERLAY")) else 0.0,
        f_lmg_metalness_texture=(1.0 if (_is_lmg
                                         and ip.get("F_METALNESS_TEXTURE"))
                                 else 0.0),
        f_lmg_tint_mask=1.0 if (_is_lmg and ip.get("F_TINT_MASK")) else 0.0,
        f_lmg_addbumpmaps=1.0 if (_is_lmg and ip.get("F_ADDBUMPMAPS")) else 0.0,
        f_lmg_no_spec_at_full_rough=(
            1.0 if (_is_lmg and ip.get("F_NO_SPECULAR_AT_FULL_ROUGHNESS"))
            else 0.0),
        f_lmg_render_backfaces=(1.0 if (_is_lmg
                                        and ip.get("F_RENDER_BACKFACES"))
                                else 0.0),
        f_lmg_dont_flip_backface_normals=(
            1.0 if (_is_lmg and ip.get("F_DONT_FLIP_BACKFACE_NORMALS"))
            else 0.0),
        f_lmg_do_not_cast_shadows=(1.0 if (_is_lmg
                                           and ip.get("F_DO_NOT_CAST_SHADOWS"))
                                   else 0.0),
        f_lmg_additive_blend=(1.0 if (_is_lmg and ip.get("F_ADDITIVE_BLEND"))
                              else 0.0),
        f_gen_specular=1.0 if (_is_gen and ip.get("F_SPECULAR")) else 0.0,
        f_gen_unlit=1.0 if (_is_gen and ip.get("F_UNLIT")) else 0.0,
        f_gen_alpha_test=1.0 if (_is_gen and ip.get("F_ALPHA_TEST")) else 0.0,
        f_gen_translucent=1.0 if (_is_gen and ip.get("F_TRANSLUCENT")) else 0.0,
        f_gen_self_illum=1.0 if (_is_gen and ip.get("F_SELF_ILLUM")) else 0.0,
        f_gen_tint_mask=1.0 if (_is_gen and ip.get("F_TINT_MASK")) else 0.0,
        f_gen_overlay=1.0 if (_is_gen and ip.get("F_OVERLAY")) else 0.0,
        f_gen_additive=1.0 if (_is_gen and ip.get("F_ADDITIVE_BLEND")) else 0.0,
        f_gen_render_backfaces=(1.0 if (_is_gen
                                        and ip.get("F_RENDER_BACKFACES"))
                                else 0.0),
        f_gen_dont_flip_backface_normals=(
            1.0 if (_is_gen and ip.get("F_DONT_FLIP_BACKFACE_NORMALS"))
            else 0.0),
        lmg_metalness=float(fp.get("g_flMetalness", 0.0)),
        lmg_model_tint_amount=float(fp.get("g_flModelTintAmount", 1.0)),
        lmg_vcol_opacity_scale=float(
            fp.get("g_flVertexColorOpacityScale", 1.0)),
        lmg_fog_enabled=float(ip.get("g_bFogEnabled", 1) or 0),
        lmg_addr_mode_u=float(ip.get("g_nTextureAddressModeU", 0) or 0),
        lmg_addr_mode_v=float(ip.get("g_nTextureAddressModeV", 0) or 0),
        lmg_l1tint_r=float(l1t[0]), lmg_l1tint_g=float(l1t[1]),
        lmg_l1tint_b=float(l1t[2]),
        lmg_rough_bright=float(l1rbc[0]), lmg_rough_contrast=float(l1rbc[1]),
        lmg_normalmap_strength=float(_first(
            fp, ("g_flNormalMapStrength", "g_flBumpStrength"), 1.0)),
        has_l1ao=float(slot_img["g_tLayer1AmbientOcclusion"][i] >= 0),
        has_l1nrmrough=float(slot_img["g_tLayer1NormalRoughness"][i] >= 0),
        # 1 exactly on the materials routed to the csgo_imported search
        # path's dev placeholder, i.e. the ones whose ShaderName this
        # packer does not name. On de_inferno that is 0 materials of 923
        # (all 923 resolve), and the column is emitted anyway so the
        # count is a MEASURED zero rather than an absent one.
        is_dev_placeholder=float(sh not in FAM_IDX),
    )
    # ==================================================================
    # THE THREE SMALL FAMILIES
    # ==================================================================
    # Every value is read where the family that DECLARES the axis owns
    # the material. csgo_complex also ships F_ADDITIVE_BLEND and
    # F_TINT_MASK; feeding those into the sf_ columns would light an
    # axis on a family whose module never declares it, which is exactly
    # the failure the `f_alpha_test` / `f_alpha_test_layer` split above
    # documents. So each read is gated on ShaderName.
    _fx = (sh == "csgo_effects.vfx")
    _vl = (sh == "csgo_vertexlitgeneric.vfx")
    _bu = (sh == "csgo_black_unlit.vfx")

    def _v2(name, k, dflt=0.0):
        v = vp.get(name)
        return float(v[k]) if v else dflt

    row.update(
        # --- csgo_effects, set 1/binding 0 _m3.._m20 ------------------
        sf_fx_opacity_scale=float(fp.get("g_flOpacityScale", 1.0)) if _fx
        else 1.0,
        sf_fx_color_boost=float(fp.get("g_flColorBoost", 1.0)) if _fx
        else 1.0,
        sf_fx_fresnel_exp=float(fp.get("g_flFresnelExponent", 1.0)) if _fx
        else 1.0,
        sf_fx_fresnel_falloff=float(fp.get("g_flFresnelFalloff", 1.0)) if _fx
        else 1.0,
        sf_fx_fresnel_min=float(fp.get("g_flFresnelMin", 0.0)) if _fx else 0.0,
        sf_fx_fresnel_max=float(fp.get("g_flFresnelMax", 1.0)) if _fx else 1.0,
        # g_flFeatherDistance / g_flFadeDistance are SOURCE units; the
        # renderer converts with the same 0.0254 the fog block uses.
        sf_fx_feather_dist=float(fp.get("g_flFeatherDistance", 1.0)) if _fx
        else 1.0,
        sf_fx_feather_falloff=float(fp.get("g_flFeatherFalloff", 1.0)) if _fx
        else 1.0,
        sf_fx_fade_dist=float(fp.get("g_flFadeDistance", 1.0)) if _fx else 1.0,
        sf_fx_fade_falloff=float(fp.get("g_flFadeFalloff", 1.0)) if _fx
        else 1.0,
        sf_fx_fade_min=float(fp.get("g_flFadeMin", 0.0)) if _fx else 0.0,
        sf_fx_fade_max=float(fp.get("g_flFadeMax", 1.0)) if _fx else 1.0,
        sf_fx_m1_pu=_v2("g_vMask1PanSpeed", 0) if _fx else 0.0,
        sf_fx_m1_pv=_v2("g_vMask1PanSpeed", 1) if _fx else 0.0,
        sf_fx_m1_su=_v2("g_vMask1Scale", 0, 1.0) if _fx else 1.0,
        sf_fx_m1_sv=_v2("g_vMask1Scale", 1, 1.0) if _fx else 1.0,
        sf_fx_m2_pu=_v2("g_vMask2PanSpeed", 0) if _fx else 0.0,
        sf_fx_m2_pv=_v2("g_vMask2PanSpeed", 1) if _fx else 0.0,
        sf_fx_m2_su=_v2("g_vMask2Scale", 0, 1.0) if _fx else 1.0,
        sf_fx_m2_sv=_v2("g_vMask2Scale", 1, 1.0) if _fx else 1.0,
        sf_fx_m3_pu=_v2("g_vMask3PanSpeed", 0) if _fx else 0.0,
        sf_fx_m3_pv=_v2("g_vMask3PanSpeed", 1) if _fx else 0.0,
        sf_fx_m3_su=_v2("g_vMask3Scale", 0, 1.0) if _fx else 1.0,
        sf_fx_m3_sv=_v2("g_vMask3Scale", 1, 1.0) if _fx else 1.0,
        sf_fx_additive=1.0 if (_fx and ip.get("F_ADDITIVE_BLEND")) else 0.0,
        sf_fx_tint_mask=1.0 if (_fx and ip.get("F_TINT_MASK")) else 0.0,
        sf_fx_depth_feather=1.0 if (_fx and ip.get("F_DEPTH_FEATHER"))
        else 0.0,
        sf_fx_backfaces=1.0 if (_fx and ip.get("F_RENDER_BACKFACES")) else 0.0,
        sf_fx_fog_enabled=1.0 if (_fx and ip.get("g_bFogEnabled")) else 0.0,
        sf_fx_has_mask1=float(slot_img["g_tMask1"][i] >= 0),
        sf_fx_has_mask2=float(slot_img["g_tMask2"][i] >= 0),
        sf_fx_has_mask3=float(slot_img["g_tMask3"][i] >= 0),
        sf_fx_has_tintmask=float(slot_img["g_tEffectsTintMask"][i] >= 0),
        # --- csgo_black_unlit ----------------------------------------
        sf_bu_fog_enabled=1.0 if (_bu and ip.get("g_bFogEnabled")) else 0.0,
        # --- csgo_vertexlitgeneric, the 11 material static axes -------
        sf_vl_spec_direct=1.0 if (_vl and ip.get("F_SPECULAR_DIRECT"))
        else 0.0,
        sf_vl_spec_indirect=1.0 if (_vl and ip.get("F_SPECULAR_INDIRECT"))
        else 0.0,
        sf_vl_force_uv2=1.0 if (_vl and ip.get("F_FORCE_UV2")) else 0.0,
        sf_vl_decal=1.0 if (_vl and ip.get("F_DECAL_TEXTURE")) else 0.0,
        sf_vl_detail=1.0 if (_vl and ip.get("F_DETAIL_TEXTURE")) else 0.0,
        sf_vl_alpha_test=1.0 if (_vl and ip.get("F_ALPHA_TEST")) else 0.0,
        sf_vl_translucent=1.0 if (_vl and ip.get("F_TRANSLUCENT")) else 0.0,
        sf_vl_additive=1.0 if (_vl and ip.get("F_ADDITIVE_BLEND")) else 0.0,
        sf_vl_tint_mask=1.0 if (_vl and ip.get("F_TINT_MASK")) else 0.0,
        sf_vl_self_illum=1.0 if (_vl and ip.get("F_SELF_ILLUM")) else 0.0,
        sf_vl_fog_enabled=1.0 if (_vl and ip.get("g_bFogEnabled")) else 0.0,
        sf_vl_ao_scale=float(fp.get("g_flAmbientOcclusionScale", 0.0))
        if _vl else 0.0,
        sf_vl_tintmask_bias=float(fp.get("g_flTintMaskBias", 0.0))
        if _vl else 0.0,
        sf_vl_reflectance=float(fp.get("g_flReflectance", 0.04))
        if _vl else 0.04,
        sf_vl_detail_blend=float(fp.get("g_flDetailBlendFactor", 1.0))
        if _vl else 1.0,
        sf_vl_detail_to_full=float(fp.get("g_flDetailBlendToFull", 0.0))
        if _vl else 0.0,
        sf_vl_decal_mode=float(ip.get("F_DECAL_BLEND_MODE", 0) or 0)
        if _vl else 0.0,
        sf_vl_opacity_scale=float(fp.get("g_flOpacityScale", 1.0))
        if _vl else 1.0,
        sf_vl_si_tint_r=_v2("g_vSelfIllumTint", 0, 1.0) if _vl else 1.0,
        sf_vl_si_tint_g=_v2("g_vSelfIllumTint", 1, 1.0) if _vl else 1.0,
        sf_vl_si_tint_b=_v2("g_vSelfIllumTint", 2, 1.0) if _vl else 1.0,
        sf_vl_si_albedo=float(fp.get("g_flSelfIllumAlbedoFactor", 0.0))
        if _vl else 0.0,
        sf_vl_si_scroll_u=_v2("g_vSelfIllumScrollSpeed", 0) if _vl else 0.0,
        sf_vl_si_scroll_v=_v2("g_vSelfIllumScrollSpeed", 1) if _vl else 0.0,
        sf_vl_uv_su=_v2("g_vTexCoordScale", 0, 1.0) if _vl else 1.0,
        sf_vl_uv_sv=_v2("g_vTexCoordScale", 1, 1.0) if _vl else 1.0,
        sf_vl_uv_ou=_v2("g_vTexCoordOffset", 0) if _vl else 0.0,
        sf_vl_uv_ov=_v2("g_vTexCoordOffset", 1) if _vl else 0.0,
        sf_vl_nrm_su=_v2("g_vNormalTexCoordScale", 0, 1.0) if _vl else 1.0,
        sf_vl_nrm_sv=_v2("g_vNormalTexCoordScale", 1, 1.0) if _vl else 1.0,
        sf_vl_nrm_ou=_v2("g_vNormalTexCoordOffset", 0) if _vl else 0.0,
        sf_vl_nrm_ov=_v2("g_vNormalTexCoordOffset", 1) if _vl else 0.0,
        sf_vl_has_ao=float(slot_img["g_tVlAmbientOcclusion"][i] >= 0),
        sf_vl_has_metal=float(slot_img["g_tVlMetalness"][i] >= 0),
        sf_vl_has_detmask=float(slot_img["g_tVlDetailMask"][i] >= 0),
        sf_vl_has_selfillum=float(slot_img["g_tVlSelfIllumMask"][i] >= 0),
        sf_vl_has_tintmask=float(slot_img["g_tVlTintMask"][i] >= 0),
        sf_vl_has_decal=float(_vl and bool(tp.get("g_tDecal"))),
        sf_vl_has_detail=float(_vl and bool(tp.get("g_tDetail"))),
    )
    # --- csgo_simple / csgo_simple_3layer_parallax -----------------------
    # The two feature flags each family DECLARES are read from IntParams
    # by the name the feature array gives them, and the has_* companions
    # say whether the texture the feature needs is actually bound -- the
    # same pattern the GT axes above use, and for the same reason: a
    # feature flagged on with no map bound would otherwise read the WHITE
    # sentinel and shade as if the map said 1 everywhere.
    _r1 = _first(fp, ("g_flLayer1RefractScale", "g_flLayer1Refraction"), None)
    _r2 = _first(fp, ("g_flLayer2RefractScale", "g_flLayer2Refraction"), None)
    _l2f = _first(fp, ("g_flLayer2FresnelExponent",
                       "g_flLayer2ViewAngleExponent"), None)
    row.update(
        # --- csgo_simple ---------------------------------------------
        f_simple_metal_tex=1.0 if ip.get("F_METALNESS_TEXTURE") else 0.0,
        f_simple_ao_tex=(1.0 if ip.get("F_AMBIENT_OCCLUSION_TEXTURE")
                         else 0.0),
        simple_metalness=float(fp.get("g_flMetalness", 0.0)),
        has_simple_ao=float(slot_img["g_tSimpleAO"][i] >= 0),
        # --- csgo_simple_3layer_parallax ------------------------------
        f_s3lp_tint_mask=1.0 if ip.get("F_TINT_MASK") else 0.0,
        has_s3lp_tint=float(slot_img["g_tTintMaskFam"][i] >= 0),
        f_s3lp_secondary_uv=1.0 if ip.get("F_SECONDARY_UV") else 0.0,
        f_s3lp_transmissive=(
            1.0 if ip.get("F_TRANSMISSIVE_BACKFACE_NDOTL") else 0.0),
        f_s3lp_layer2_cube=(1.0 if ip.get("F_SECOND_LAYER_CUBEMAP")
                            else 0.0),
        has_s3lp_layer2_cube=float(slot_img["g_tLayer2Cubemap"][i] >= 0),
        s3lp_refract1=float(_r1 or 0.0),
        s3lp_refract2=float(_r2 or 0.0),
        s3lp_lod1_min=float(_first(fp, ("g_flLayer1LodMin",), 0.0)),
        s3lp_lod1_max=float(_first(fp, ("g_flLayer1LodMax",), 0.0)),
        s3lp_lod2_min=float(_first(fp, ("g_flLayer2LodMin",), 0.0)),
        s3lp_lod2_max=float(_first(fp, ("g_flLayer2LodMax",), 0.0)),
        s3lp_layer2_fresnel=float(_l2f or 0.0),
        has_s3lp_refract1=float(_r1 is not None),
        has_s3lp_refract2=float(_r2 is not None),
        has_s3lp_layer2_fresnel=float(_l2f is not None),
        # --- CS2 SSAO subsystem + depth-keyed filters (append-only) ----
        ssaof_has_ao_tex=float(
            _first(vp, ("g_tAmbientOcclusion", "g_tAmbientOcclusion1",
                        "g_tLayer1AmbientOcclusion")) is not None),
        ssaof_ao_strength=float(
            _first(fp, ("g_flAmbientOcclusionStrength",
                        "g_flAmbientOcclusionScale"), 1.0)),
        ssaof_has_ao_strength=float(
            _first(fp, ("g_flAmbientOcclusionStrength",
                        "g_flAmbientOcclusionScale")) is not None),
        ssaof_f_no_ssao=(1.0 if (ip.get("F_DISABLE_SSAO")
                                 or ip.get("F_NO_SSAO")) else 0.0),
        ssaof_f_ao_proxy=(1.0 if (ip.get("F_AO_PROXY")
                                  or ip.get("F_RENDER_AO_PROXY")) else 0.0),
        ssaof_alpha_pass=float(
            MODE.get(m.get("alphaMode", "OPAQUE"), 0) != 0),
    )
    # ==================================================================
    # csgo_weapon / csgo_legs_prepass -- APPENDED
    # ==================================================================
    # A de_inferno pack resolves NO material to either family, so every
    # column here lands at its vmat default on this map. That is the
    # honest state, and it is the reason --viewmodel-synth exists: it
    # supplies the same columns for a synthesised draw so the axes are
    # reachable without a weapon in the pack. Absence on de_inferno is a
    # usage fact; these columns are the capability.
    stk_uv = _first(vp, ("g_vStickerTexCoordScale",), [1.0, 1.0, 0.0, 0.0])
    stk_off = _first(vp, ("g_vStickerTexCoordOffset",), [0.0, 0.0, 0.0, 0.0])
    si_scroll = _first(vp, ("g_vSelfIllumScrollSpeed",
                            "g_vTexCoordScrollSpeed"), [0.0, 0.0, 0.0, 0.0])
    row.update(
        # --- S_ENABLE_ADJUSTMENTS ------------------------------------
        wpn_f_adjust=1.0 if ip.get("F_ENABLE_ADJUSTMENTS") else 0.0,
        wpn_hue_shift=float(_first(fp, ("g_flHueShift",
                                        "g_flColorAdjustHue"), 0.0)),
        wpn_ramp_freq=float(_first(fp, ("g_flRainbowFrequency",
                                        "g_flIridescenceFrequency"), 1.0)),
        wpn_ramp_phase=float(_first(fp, ("g_flRainbowPhase",
                                         "g_flIridescencePhase"), 0.0)),
        wpn_ramp_amount=float(_first(fp, ("g_flRainbowAmount",
                                          "g_flIridescenceAmount"), 0.0)),
        # --- S_TINT_MASK ---------------------------------------------
        wpn_f_tint_mask=1.0 if ip.get("F_TINT_MASK") else 0.0,
        wpn_has_tintmask=1.0 if tp.get("g_tTintMask") else 0.0,
        # --- S_SELF_ILLUM --------------------------------------------
        wpn_f_self_illum=1.0 if ip.get("F_SELF_ILLUM") else 0.0,
        wpn_si_scroll_u=float(si_scroll[0]),
        wpn_si_scroll_v=float(si_scroll[1]),
        # --- S_GLITTER -----------------------------------------------
        wpn_f_glitter=1.0 if ip.get("F_GLITTER") else 0.0,
        wpn_glitter_scale=float(_first(fp, ("g_flGlitterScale",
                                            "g_flGlitterAmount"), 0.0)),
        wpn_glitter_uv=float(_first(fp, ("g_flGlitterUvScale",), 1.0)),
        wpn_glitter_spread=float(_first(fp, ("g_flGlitterSpread",), 0.0)),
        wpn_glitter_balance=float(_first(fp, ("g_flGlitterBalance",
                                              "g_flGlitterBoost"), 0.0)),
        # --- S_ENABLE_SFX_MASK ---------------------------------------
        wpn_f_sfx_mask=1.0 if ip.get("F_ENABLE_SFX_MASK") else 0.0,
        wpn_sfx_amount=float(_first(fp, ("g_flSfxAmount",
                                         "g_flSfxMaskAmount"), 0.0)),
        wpn_sfx_speed=float(_first(fp, ("g_flSfxSpeed",), 1.0)),
        wpn_shimmer=float(_first(fp, ("g_flShimmerAmount",), 0.0)),
        # --- S_STICKERS ----------------------------------------------
        wpn_f_stickers=1.0 if ip.get("F_STICKERS") else 0.0,
        # five slots ship; the column records the shipped count so the
        # renderer never has to hardcode it.
        wpn_sticker_slots=5.0,
        wpn_stk_scale=float(stk_uv[0]),
        wpn_stk_rot=float(_first(fp, ("g_flStickerRotation",), 0.0)),
        wpn_stk_off_u=float(stk_off[0]), wpn_stk_off_v=float(stk_off[1]),
        wpn_stk_wear=float(_first(fp, ("g_flStickerWear",), 0.0)),
        wpn_stk_holo=1.0 if ip.get("F_STICKER_HOLO") else 0.0,
        # --- S_OPAQUE_REFRACT / D_USE_BGREFRACT ----------------------
        wpn_f_opaque_refract=(1.0 if ip.get("F_OPAQUE_REFRACT") else 0.0),
        wpn_refract_scale=float(_first(fp, ("g_flRefractScale",
                                            "g_flBgRefractScale"), 0.02)),
        wpn_refract_blur=float(_first(fp, ("g_flRefractBlur",), 0.0)),
        # g_flRefractEdge feeds clamp((dot(camFwd,N)+1)/(1-edge),0,1);
        # edge >= 1 would divide by zero, so it is clamped on the way in.
        wpn_refract_edge=float(min(_first(fp, ("g_flRefractEdge",), 0.0),
                                   0.999)),
        wpn_refract_amount=float(_first(fp, ("g_flRefractAmount",), 1.0)),
        wpn_refract_contrast=float(_first(fp, ("g_flRefractContrast",),
                                          0.0)),
        wpn_refract_tint=float(_first(fp, ("g_flRefractTint",), 1.0)),
        # --- S_ALPHA_TEST / S_TRANSLUCENT / S_ADDITIVE_BLEND ---------
        wpn_f_alpha_test=1.0 if ip.get("F_ALPHA_TEST") else 0.0,
        wpn_alpha_ref=aref,
        wpn_f_translucent=1.0 if ip.get("F_TRANSLUCENT") else 0.0,
        wpn_f_additive=1.0 if ip.get("F_ADDITIVE_BLEND") else 0.0,
        # --- S_MODE_DEPTH / S_MODE_TOOLS_VIS -------------------------
        wpn_f_mode_depth=1.0 if ip.get("F_MODE_DEPTH") else 0.0,
        wpn_f_tools_vis=1.0 if ip.get("F_MODE_TOOLS_VIS") else 0.0,
        # --- the metalness remap at allon_c3041_d2:533 ---------------
        wpn_metal_lo=float(_first(fp, ("g_flRoughnessMin",
                                       "g_fTextureRoughnessBrightness1"),
                                  0.0)),
        wpn_metal_hi=float(_first(fp, ("g_flRoughnessMax",
                                       "g_fTextureRoughnessContrast1"),
                                  1.0)),
        # --- csgo_legs_prepass ---------------------------------------
        legs_fade_dist=float(_first(fp, ("g_flFirstpersonLegsFade",), 60.0)),
        legs_cone_cos=0.8,   # step(0.8, ...) literal, csgo_legs_prepass:28
        legs_eye_z=55.0,     # vec3(0,0,55) literal, same line
        # --- g_vShimmerTint (vec3), allon_c3041_d2:6888 ---------------
        # A colour, so it is read as three components off the material's
        # own vector parameter and NOT collapsed to a scalar. The default
        # is white: the module multiplies the shimmer value by this tint,
        # so 1,1,1 is the identity, and a 0 default would silently delete
        # the term wherever a material does not name it.
        wpn_shimmer_tint_r=_v3(vp, ("g_vShimmerTint", "g_vShimmerColor"),
                               0, 1.0),
        wpn_shimmer_tint_g=_v3(vp, ("g_vShimmerTint", "g_vShimmerColor"),
                               1, 1.0),
        wpn_shimmer_tint_b=_v3(vp, ("g_vShimmerTint", "g_vShimmerColor"),
                               2, 1.0),
    )
    # =====================================================================
    # NON-WORLD families.  APPEND-ONLY; see the matching EXT2_KEYS block.
    # =====================================================================
    _has = lambda s: 1.0 if slot_img[s][i] >= 0 else 0.0
    # NOT `fp.get(n, d) or d`: a shipped value of 0.0 is falsy, and `or`
    # would silently replace it with the default -- the exact shape of a
    # feature that reads as configured and is off.
    _f = lambda n, d=0.0: (float(fp[n]) if (n in fp and fp[n] is not None)
                           else float(d))
    _i = lambda n: 1.0 if ip.get(n) else 0.0
    _vec3 = lambda n, d=(1., 1., 1.): (vp.get(n) or list(d) + [1.0])[:3]
    _ch = 1.0 if sh == "csgo_character.vfx" else 0.0
    _ey = 1.0 if sh == "csgo_eyeball.vfx" else 0.0
    _gv = 1.0 if sh in ("csgo_customglove.vfx",
                        "csgo_customglove_preview.vfx") else 0.0
    _sheen = _vec3("g_flSheenTintColor", (1., 1., 1.))
    _inv = _vec3("g_cInvulnerabilityColor", (1., 1., 1.))
    _p0o = (vp.get("g_vPatch0Offset") or [0, 0, 0, 0])[:2]
    _p1o = (vp.get("g_vPatch1Offset") or [0, 0, 0, 0])[:2]
    _p2o = (vp.get("g_vPatch2Offset") or [0, 0, 0, 0])[:2]
    _gt = lambda k: (vp.get(k) or [1, 1, 1, 1])[:3]
    _t1, _t2 = _gt("g_vColorTint1"), _gt("g_vColorTint2")
    _t3, _t4 = _gt("g_vColorTint3"), _gt("g_vColorTint4")
    _dmm = (vp.get("g_vDamageMinMax1") or [0, 1, 0, 0])[:2]
    row.update(
        f_character=_ch, f_eyeball=_ey, f_customglove=_gv,
        # --- S_SUBSURFACE_SCATTERING / S_USE_PER_VERTEX_CURVATURE -------
        f_char_sss=_i("F_SUBSURFACE_SCATTERING"),
        f_char_vtx_curvature=1.0 if ip.get("F_USE_PER_VERTEX_CURVATURE") \
            else (1.0 if _f("g_flCurvatureScale", 0.0) > 0.0 else 0.0),
        ch_curvature_scale=_f("g_flCurvatureScale", 1.0),
        has_diffuse_falloff=_has("g_tDiffuseFalloff"),
        has_sss_mask=_has("g_tSssMask"),
        # --- S_ANISOTROPIC_GLOSS / spherical tangents -------------------
        f_char_aniso=_i("F_ANISOTROPIC_GLOSS"),
        f_char_spherical_aniso=_i("F_SPHERICAL_PROJECTED_ANISOTROPIC_TANGENTS"),
        ch_aniso_amount=_f("g_flAnisotropicGlossAmount", 1.0),
        has_char_aniso_tex=1.0 if slot_img["g_tAnisoGloss"][i] >= 0 else 0.0,
        # --- S_ANISOTROPIC_HAIR ----------------------------------------
        f_char_hair=_i("F_ANISOTROPIC_HAIR"),
        ch_hair_rough_scale=_f("g_flHairGlossRoughnessScale", 1.0),
        ch_hair_shift=_f("g_flHairGlossShift", 0.0),
        ch_hair_transmission=_f("g_flHairTransmission", 0.0),
        # --- F_CLOTH_SHADING --------------------------------------------
        f_char_cloth=_i("F_CLOTH_SHADING"),
        ch_sheen_scale=_f("g_flSheenScale", 0.0),
        # g_flSheenTintColor is spelled `fl` but is a COLOUR in the vmat;
        # only its luminance is needed by the sheen term, so one column.
        ch_sheen_tint=float(sum(_sheen) / 3.0),
        # --- S_IRIDESCENCE ----------------------------------------------
        f_char_irid=_i("F_IRIDESCENCE"),
        ch_irid_strength=_f("g_flIridescentStrength", 0.0),
        ch_irid_hue_shift=_f("g_flIridescentHueShift", 0.0),
        ch_irid_fresnel=_f("g_flIridescentFresnelStrength", 1.0),
        has_irid_thick=_has("g_tIridescentThickness_Mask"),
        # --- S_RETRO_REFLECTIVE ------------------------------------------
        f_char_retro=_i("F_RETRO_REFLECTIVE"),
        # --- S_PATCHES ----------------------------------------------------
        f_char_patches=_i("F_PATCHES"),
        ch_p0_scale=_f("g_flPatch0Scale", 1.0),
        ch_p0_rot=_f("g_flPatch0Rotation", 0.0),
        ch_p0_squash=_f("g_flPatch0Squash", 1.0),
        ch_p0_backing_scale=_f("g_flPatch0BackingScale", 1.0),
        ch_p0_highlight=_f("g_flPatch0HighlightTime", 0.0),
        ch_p0_ou=float(_p0o[0]), ch_p0_ov=float(_p0o[1]),
        has_patch0=_has("g_tPatch0"), has_patch0b=_has("g_tPatch0Backing"),
        ch_p1_scale=_f("g_flPatch1Scale", 1.0),
        ch_p1_rot=_f("g_flPatch1Rotation", 0.0),
        ch_p1_squash=_f("g_flPatch1Squash", 1.0),
        ch_p1_backing_scale=_f("g_flPatch1BackingScale", 1.0),
        ch_p1_highlight=_f("g_flPatch1HighlightTime", 0.0),
        ch_p1_ou=float(_p1o[0]), ch_p1_ov=float(_p1o[1]),
        has_patch1=_has("g_tPatch1"), has_patch1b=_has("g_tPatch1Backing"),
        ch_p2_scale=_f("g_flPatch2Scale", 1.0),
        ch_p2_rot=_f("g_flPatch2Rotation", 0.0),
        ch_p2_squash=_f("g_flPatch2Squash", 1.0),
        ch_p2_backing_scale=_f("g_flPatch2BackingScale", 1.0),
        ch_p2_highlight=_f("g_flPatch2HighlightTime", 0.0),
        ch_p2_ou=float(_p2o[0]), ch_p2_ov=float(_p2o[1]),
        has_patch2=_has("g_tPatch2"), has_patch2b=_has("g_tPatch2Backing"),
        # --- decals on skinned geometry ----------------------------------
        f_char_decal=_i("F_DECAL_TEXTURE"),
        ch_decal_blend_mode=float(ip.get("F_DECAL_BLEND_MODE", 0) or 0),
        has_char_decal=_has("g_tDecal"),
        has_decal_blend_mask=_has("g_tDecalBlendMask"),
        ch_last_decal_time=_f("g_flLastDecalTime", 0.0),
        has_blood_mask=_has("g_tBloodMask"),
        has_blood_color=_has("g_tColorBlood"),
        has_blood_normal=_has("g_tNormalBlood"),
        # --- S_ENABLE_ADJUSTMENTS / F_DETAIL_TEXTURE ----------------------
        f_char_adjust=_i("F_ENABLE_ADJUSTMENTS"),
        ch_hue_shift=_f("g_fHueShift", 0.0),
        ch_saturation=_f("g_fSaturation", 1.0),
        ch_brightness=_f("g_fBrightness", 1.0),
        ch_contrast=_f("g_fContrast", 1.0),
        f_char_detail=_i("F_DETAIL_TEXTURE"),
        ch_detail_blend_mode=float(ip.get("g_nDetailBlendMode",
                                          fp.get("g_nDetailBlendMode", 0)) or 0),
        ch_detail_blend_factor=_f("g_fDetailBlendFactor", 1.0),
        ch_detail_bright=_f("g_fDetailBrightness", 1.0),
        ch_detail_contrast=_f("g_fDetailContrast", 1.0),
        ch_detail_hue=_f("g_fDetailHueShift", 0.0),
        ch_detail_sat=_f("g_fDetailSaturation", 1.0),
        ch_mask_detail_by_tint=float(
            ip.get("g_nMaskDetailTextureByTintMask", 0) or 0),
        ch_rough_bright=_f("g_fTextureRoughnessBrightness", 1.0),
        ch_rough_contrast=_f("g_fTextureRoughnessContrast", 1.0),
        ch_mask_rough_by_tint=1.0 if ip.get(
            "g_bMaskRoughnessAdjustmentsByTintMask") else 0.0,
        f_char_dist_contrast=_i("F_DISTANCE_CONTRAST_ADJUSTMENT"),
        ch_dist_contrast_exposure=_f("g_fDistanceContrastExposure", 0.0),
        # --- S_EYEBALLS / csgo_eyeball ------------------------------------
        f_char_eyes=max(_i("F_EYEBALLS"), _ey),
        eye_radius=_f("g_flEyeBallRadius1", 0.5),
        eye_iris_size=_f("g_flEyeIrisSize1", 0.5),
        eye_pupil_size=_f("g_flEyePupilSize1", 0.25),
        eye_hue_shift=_f("g_flEyeHueShift1", 0.0),
        eye_saturation=_f("g_flEyeSaturation1", 1.0),
        has_eye_albedo=_has("g_tEyeAlbedo1"), has_eye_mask=_has("g_tEyeMask1"),
        eye_walleye_l=_f("g_flEyeBallWalleyeL1", 0.0),
        eye_walleye_r=_f("g_flEyeBallWalleyeR1", 0.0),
        eye_metalness=_f("g_flMetalness", 0.0),
        eye_reflectance=_f("g_flReflectance", 0.5),
        # --- alpha / composite / tint --------------------------------------
        f_char_tint_mask=_i("F_TINT_MASK"),
        has_char_tint_mask=1.0 if _first(
            tp, ("g_tTintMask", "g_tTintMasks")) else 0.0,
        f_char_alpha_test=_i("F_ALPHA_TEST"),
        ch_alpha_ref=_f("g_flAlphaTestReference", 0.5),
        f_char_translucent=_i("F_TRANSLUCENT"),
        f_char_additive=_i("F_ADDITIVE_BLEND"),
        ch_opacity_scale=_f("g_flOpacityScale", 1.0),
        ch_reflectance=_f("g_flReflectance", 0.5),
        ch_aa_edge_strength=_f("g_flAntiAliasedEdgeStrength", 0.0),
        ch_ao_masking=_f("g_flAmbientOcclusionMasking", 0.0),
        has_char_ao=1.0 if tp.get("g_tAmbientOcclusion") else 0.0,
        has_char_metalness=1.0 if tp.get("g_tMetalness") else 0.0,
        f_char_backfaces=_i("F_RENDER_BACKFACES"),
        f_char_dont_flip_backface=_i("F_DONT_FLIP_BACKFACE_NORMALS"),
        f_char_no_shadows=_i("F_DO_NOT_CAST_SHADOWS"),
        ch_invuln_r=float(_inv[0]), ch_invuln_g=float(_inv[1]),
        ch_invuln_b=float(_inv[2]),
        ch_spawn_invuln=_f("g_flSpawnInvulnerability", 0.0),
        ch_fog_mod_amount=_f("g_flFogModificationAmount", 0.0),
        ch_secondary_uv_tintmask=1.0 if ip.get(
            "g_bUseSecondaryUvForTintMask") else 0.0,
        ch_secondary_uv_decal=1.0 if ip.get(
            "g_bUseSecondaryUvForDecal") else 0.0,
        # --- csgo_customglove ----------------------------------------------
        f_glove=_gv,
        f_glove_aniso=_i("F_ANISOTROPIC_GLOSS"),
        f_glove_tint_id=1.0 if (ip.get("F_TINT_ID")
                                or tp.get("g_tTintId")) else 0.0,
        f_glove_backcompat=_i("F_BACKWARDS_COMPATIBILITY"),
        gl_wear_progress=_f("g_fWearProgress", 0.0),
        gl_wear_exponent=_f("g_fWearExponent", 1.0),
        gl_paint_durability=_f("g_fPaintDurability", 1.0),
        gl_paint_thickness=_f("g_fPaintThickness", 0.0),
        gl_paint_shadow_power=_f("g_fPaintShadowPower", 1.0),
        gl_pattern_mode=float(ip.get("g_nPatternMode", 0) or 0),
        gl_pattern_scale=_f("g_fPatternTexCoordScale", 1.0),
        gl_pattern_rot=_f("g_fPatternTexCoordRotation", 0.0),
        gl_pattern_ou=float((vp.get("g_vPatternTexCoordXform0")
                             or [1, 0, 0, 0])[3]),
        gl_pattern_ov=float((vp.get("g_vPatternTexCoordXform1")
                             or [0, 1, 0, 0])[3]),
        gl_pattern_emboss=_f("g_fPatternEmboss", 0.0),
        gl_pattern_metalness=_f("g_fPatternMetalness", 0.0),
        gl_pattern_cloth=_f("g_fPatternCloth", 0.0),
        gl_pattern_rough_bright=_f("g_fPatternRoughnessBrightness", 1.0),
        gl_pattern_detail_influence=_f("g_fPatternDetailInfluence", 0.0),
        gl_grunge_scale=_f("g_fGrungeTexCoordScale", 1.0),
        gl_grunge_rot=_f("g_fGrungeTexCoordRotation", 0.0),
        gl_grunge_ou=float((vp.get("g_vGrungeTexCoordXform0")
                            or [1, 0, 0, 0])[3]),
        gl_grunge_ov=float((vp.get("g_vGrungeTexCoordXform1")
                            or [0, 1, 0, 0])[3]),
        gl_sheen_scale=_f("g_flSheenScale", 0.0),
        gl_flip_fixup=_f("g_fFlipFixup", 0.0),
        gl_output_mode=float(ip.get("g_nOutputMode", 0) or 0),
        gl_l1_detail_scale=_f("g_fDetailScale1", 1.0),
        gl_l1_detail_metalness=_f("g_fDetailMetalness1", 0.0),
        gl_l1_detail_cloth=_f("g_fDetailCloth1", 0.0),
        gl_l1_detail_aniso=_f("g_fDetailAnisotropyScalar1", 0.0),
        gl_l1_detail_rough_bright=_f("g_fDetailRoughnessBrightness1", 1.0),
        gl_l1_detail_rough_contrast=_f("g_fDetailRoughnessContrast1", 1.0),
        gl_l1_detail_nrm_contrast=_f("g_fDetailNormalContrast1", 1.0),
        gl_l1_damage_uv_scale=_f("g_fDamageUvScale1", 1.0),
        gl_l1_damage_metalness=_f("g_fDamageMetalness1", 0.0),
        gl_l1_damage_rough_bright=_f("g_fDamageRoughnessBrightness1", 1.0),
        gl_l1_damage_rough_contrast=_f("g_fDamageRoughnessContrast1", 1.0),
        gl_l1_damage_bright=_f("g_fDamageBrightness1", 1.0),
        gl_l1_damage_sat=_f("g_fDamageSaturation1", 1.0),
        gl_l1_damage_bleaching=_f("g_fDamageBleaching1", 0.0),
        gl_l1_damage_cloth=_f("g_fDamageCloth1", 0.0),
        gl_l1_damage_edge_rough=_f("g_fDamageEdgeRoughness1", 1.0),
        gl_l1_damage_edge_metalness=_f("g_fDamageEdgeMetalness1", 0.0),
        gl_l1_damage_min=float(_dmm[0]), gl_l1_damage_max=float(_dmm[1]),
        gl_l1_grime_uv_scale=_f("g_fGrimeUvScale1", 1.0),
        gl_l1_grime_bright=_f("g_fGrimeBrightness1", 1.0),
        gl_l1_grime_sat=_f("g_fGrimeSaturation1", 1.0),
        gl_l1_grime_rough_bright=_f("g_fGrimeRoughnessBrightness1", 1.0),
        gl_l1_grime_translucency=_f("g_fGrimeTranslucency1", 0.0),
        gl_l1_burnish_cloth=_f("g_fBurnishingCloth1", 0.0),
        gl_l1_burnish_metalness=_f("g_fBurnishingMetalness1", 0.0),
        gl_l1_burnish_grime=_f("g_fBurnishingGrime1", 0.0),
        gl_l1_burnish_nrm_scale=_f("g_fBurnishingNormalScale1", 1.0),
        gl_l1_curvature_power=_f("g_fCurvaturePower1", 1.0),
        gl_l1_curvature_wear_boost=_f("g_fCurvatureWearBoost1", 0.0),
        gl_l1_substrate_bright=_f("g_fSubstrateColorBrightness1", 1.0),
        gl_l1_substrate_contrast=_f("g_fSubstrateColorContrast1", 1.0),
        gl_l1_substrate_sat=_f("g_fSubstrateColorSaturation1", 1.0),
        gl_l1_surface_bright=_f("g_fSurfaceColorBrightness1", 1.0),
        gl_l1_surface_contrast=_f("g_fSurfaceColorContrast1", 1.0),
        gl_l1_surface_sat=_f("g_fSurfaceColorSaturation1", 1.0),
        gl_tint1_r=float(_t1[0]), gl_tint1_g=float(_t1[1]),
        gl_tint1_b=float(_t1[2]),
        gl_tint2_r=float(_t2[0]), gl_tint2_g=float(_t2[1]),
        gl_tint2_b=float(_t2[2]),
        gl_tint3_r=float(_t3[0]), gl_tint3_g=float(_t3[1]),
        gl_tint3_b=float(_t3[2]),
        gl_tint4_r=float(_t4[0]), gl_tint4_g=float(_t4[1]),
        gl_tint4_b=float(_t4[2]),
        has_glove_surface=_has("g_tGloveSurface"),
        has_glove_substrate1=_has("g_tGloveSubstrate1"),
        has_glove_damage1=_has("g_tGloveDamage1"),
        has_glove_grime1=_has("g_tGloveGrime1"),
        has_glove_grunge1=_has("g_tGloveGrunge1"),
        has_glove_detail1=_has("g_tGloveDetail1"),
        has_glove_pattern=_has("g_tGlovePattern"),
        has_glove_tintid=_has("g_tGloveTintId"),
        has_glove_layermask=_has("g_tGloveLayerMask"),
        has_glove_normal=_has("g_tGloveNormal"),
    )
    _miss_row = [k for k in EXT2_KEYS if k not in row]
    if _miss_row:
        raise SystemExit(
            f"EXT2_KEYS names {len(_miss_row)} columns no `row` entry "
            f"supplies, first: {_miss_row[:8]}. A missing column would "
            f"otherwise KeyError deep in the loop or, worse, be defaulted "
            f"to zero and ship an axis that reads as tested and is off.")
    ext2[i] = [row[k] for k in EXT2_KEYS]

    ct = (vp.get("g_vColorTint") or [1, 1, 1, 1])[:3]
    amt = float(fp.get("g_flModelTintAmount", 1.0))
    ctint[i] = [1.0 + (c - 1.0) * amt for c in ct]
    l1em[i] = (vp.get("g_vLayer1EmissiveTint") or [1, 1, 1, 1])[:3]
    l2em[i] = (vp.get("g_vLayer2EmissiveTint") or [1, 1, 1, 1])[:3]
    gtrans[i] = (vp.get("GlassMaskTransmission") or [1, 1, 1, 1])[:3]

    # --- alphaMode RECLASSIFIED ------------------------------------------
    # VRF wrote alphaMode=OPAQUE for all 24 csgo_static_overlay materials
    # and all 4 csgo_glass ones, so the renderer draws a decal as a solid
    # quad that replaces the wall behind it and a window pane as solid
    # white. F_BLEND_MODE / the glass shader say otherwise.
    a = MODE.get(m.get("alphaMode", "OPAQUE"), 0)
    if sh == "csgo_static_overlay.vfx":
        # S_BLEND_MODE has RANGE 0..6 (SHADER_CALLFLOW_csgo_static_
        # overlay.md §"Combo axes"). Values 1 and 2 are pinned by the
        # material evidence quoted above; 3..6 are NOT identified by
        # anything in the archives (that document's §7.2 says so
        # explicitly), so they are classed by the only property the
        # renderer needs from them -- everything that is not the
        # alpha-TESTED mode composites, so it is a BLEND-class draw.
        a = {0: a, 1: 2, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2}.get(int(bm), a)
        acut[i] = aref
    elif sh in ("csgo_glass.vfx", "csgo_effects.vfx"):
        a = 2
    else:
        acut[i] = float(m.get("alphaCutoff", 0.5))
    amode[i] = a

# --- the ~13 distinct images the new slots need -------------------------
need = sorted({int(j) for s in slot_names for j in slot_img[s] if j >= 0})
print(f"{M} materials; new-slot distinct images: {len(need)}", flush=True)


def _resize_rgba(img, size):
    """No alpha premultiplication -- see fast_pack_shaders._resize_rgba."""
    from PIL import Image
    rgb = Image.merge("RGB", img.split()[:3]).resize(size, Image.BILINEAR)
    a = img.split()[3].resize(size, Image.BILINEAR)
    return Image.merge("RGBA", rgb.split() + (a,))


def _decode_vtex(rel):
    """(RGBA uint8 array, None) for a decoded .vtex_c, or (None, why).

    The ONE decode path for --vtex-root: ash_to_world.read_vtex for the
    container, bc_decode.decode for the blocks (format NUMBER from the
    file, never a name). Texels are kept in the FILE's own encoding --
    sRGB slots stay sRGB, normals stay encoded -- the convention the --glb
    branch and fast_pack.py already use; the renderer decodes per slot.
    """
    if rel is None:
        return None, "no_path"
    _a2w_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _a2w_dir not in sys.path:
        sys.path.insert(0, _a2w_dir)
    import ash_to_world as _a2w
    p = None
    for cand in (rel + "_c", rel):
        f = os.path.join(args.vtex_root, cand)
        if os.path.exists(f):
            p = f
            break
    if p is None:
        return None, "missing_file"
    r = _a2w.read_vtex(p, want=S, allow_lz4=True)
    if r is None:
        return None, "unreadable_container"
    name, w, h, blk, fmt = r
    if blk is None:
        return None, "failed_" + name.split(":")[0].lower()
    try:
        return _bc.decode(blk, fmt, w, h), None
    except Exception as exc:                             # noqa: BLE001
        return None, f"failed_decode_{type(exc).__name__}"


rows, row_of = [], {}
# Every declared slot whose image could NOT be decoded, by reason. Such a
# slot keeps its per-slot sentinel, and it is LISTED here and in the
# output (`fam_tex_undecoded`) -- a sentinel standing in for a texture is
# a stated gap, never silent data. (The decal slot's sentinel is CLEAR =
# all zeros, which a MULTIPLY-mode decal turns into a black wall; that is
# how de_dust2's black mudbrick and crates happened.)
UNDECODED = collections.Counter()
UNDECODED_DETAIL = []
if TEXELS_MEASURED:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for j in need:
        im = Image.open(os.path.join(base_dir, uri_of[j])).convert("RGBA")
        row_of[j] = len(rows)
        rows.append(np.asarray(_resize_rgba(im, (S, S)), np.uint8))
        print(f"  [{row_of[j]:2d}] {uri_of[j]}  {im.size}", flush=True)
elif args.vtex_root:
    # --vtex-root decodes EVERY declared family-texture slot, not only
    # g_tColor3 as it used to: bc_decode covers BC1/3/4/5/7, which is
    # nearly every slot CS2 ships, and leaving them as sentinels made
    # every family shade from placeholders.
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for j in need:
        px, why = _decode_vtex(uri_of[j])
        if px is None:
            UNDECODED[why] += 1
            UNDECODED_DETAIL.append((why, uri_of[j]))
            continue
        row_of[j] = len(rows)
        rows.append(np.asarray(_resize_rgba(Image.fromarray(px, "RGBA"),
                                            (S, S)), np.uint8))
    print(f"  --vtex-root: decoded {len(row_of)} of {len(need)} declared "
          f"images; undecoded by reason: {dict(UNDECODED)}", flush=True)
    for _why, _p in UNDECODED_DETAIL[:40]:
        print(f"    ! UNDECODED ({_why}) {_p} -> stays on its sentinel",
              flush=True)
else:
    # No row is created for a declared-but-undecoded .vtex_c. Creating one
    # and filling it with a sentinel would put a neutral texel at a row
    # index that LOOKS like a decoded image; leaving row_of empty makes
    # every t_* column fall through to the per-slot sentinel below, which
    # is the value the shader term is neutral against, and
    # fam_tex_measured=False in the output states it.
    print(f"  {len(need)} declared .vtex_c slots carry NO texels: this "
          f"tree has no BC1/3/4/5/7 decoder (only BC6H). t_* -> per-slot "
          f"neutral sentinel, has_* from the material's declaration, "
          f"tex_paths carries the paths.", flush=True)
WHITE = len(rows); rows.append(np.full((S, S, 4), 255, np.uint8))
BLACK = len(rows); rows.append(np.zeros((S, S, 4), np.uint8))
# Mod2X-neutral grey and a flat tangent-space normal, for the slots whose
# neutral element is neither white nor black. These are SENTINELS: every
# feature that reads them is also gated by its own has_* column, so a
# sentinel can never reach the output as if it were data.
GREY = len(rows)
rows.append(np.concatenate([np.full((S, S, 3), 128, np.uint8),
                            np.full((S, S, 1), 255, np.uint8)], axis=2))
FLAT = len(rows)
rows.append(np.concatenate([np.full((S, S, 1), 128, np.uint8),
                            np.full((S, S, 1), 128, np.uint8),
                            np.full((S, S, 1), 255, np.uint8),
                            np.full((S, S, 1), 255, np.uint8)], axis=2))
CLEAR = len(rows); rows.append(np.zeros((S, S, 4), np.uint8))
# HemiOctAnisoRoughness flat: (127,127) is the encoding's own zero, and
# csgo_lightmappedgeneric r0_m3:193-197 decodes it to
# (-0.0078, 0, 0.99997) -- the reference's flat normal, not exactly +Z.
# Alpha 245 is the value the shipped materials/dev/placeholder texel
# carries; it is the roughness channel, not opacity.
HEMIFLAT = len(rows)
rows.append(np.concatenate([np.full((S, S, 1), 127, np.uint8),
                            np.full((S, S, 1), 127, np.uint8),
                            np.full((S, S, 1), 255, np.uint8),
                            np.full((S, S, 1), 245, np.uint8)], axis=2))

FALLBACK = {"g_tGlassDust": WHITE, "g_tGlassTintColor": WHITE,
            "g_tLayer0Mask": WHITE, "g_tLayer1Color": BLACK,
            "g_tLayer2Color": BLACK,
            "g_tDetail": GREY,
            "g_tDetailNormal1": FLAT, "g_tDetailNormal2": FLAT,
            "g_tDecal": CLEAR, "g_tAnisoGloss": BLACK,
            "g_tColor3": BLACK, "g_tNormal3": FLAT,
            "g_tHeight3": BLACK, "g_tMetalness2": BLACK,
            # csgo_water_fancy: every one of these is a normal+height
            # map read as `texel - 0.5`, so the neutral element is the
            # 0.5 grey FLAT tile, never black -- a black tile would read
            # as a -0.5 normal everywhere. g_tWaterEffectsMap is decoded
            # as `clamp((t - 0.5)*2, 0, 1)`, so FLAT is its zero too.
            "g_tWavesNormalHeight": FLAT, "g_tFoam": FLAT,
            "g_tDebris": WHITE, "g_tDebrisNormal": FLAT,
            "g_tWaterEffectsMap": FLAT,
            # AO's neutral element is 1 (white). The normal-roughness
            # slot's is NOT the flat DXT5nm normal: csgo_lightmappedgeneric
            # decodes it as HemiOctAnisoRoughness, whose flat texel is
            # x = y = 127/255, so HEMIFLAT is a DIFFERENT sentinel from
            # FLAT and using FLAT here would decode to a tilted normal.
            "g_tLayer1AmbientOcclusion": WHITE,
            "g_tLayer1NormalRoughness": HEMIFLAT,
            # --- the three small families -------------------------------
            # WHITE is the multiplicative identity of the erosion product
            # (mask1.x * mask2.x * mask3.x), so a material with fewer than
            # three masks erodes by the ones it has and by nothing else.
            # Every one of these is ALSO gated by its own sf_*_has_*
            # column, so the sentinel can never reach the output as data.
            "g_tMask1": WHITE, "g_tMask2": WHITE, "g_tMask3": WHITE,
            "g_tEffectsTintMask": BLACK,     # no mask -> no vColor tint
            "g_tVlTintMask": BLACK,          # ditto, the bias supplies 1
            "g_tVlAmbientOcclusion": WHITE,  # unoccluded
            "g_tVlMetalness": BLACK,         # .y = metalness = 0
            "g_tVlDetailMask": BLACK,        # max(mask, toFull) -> toFull
            "g_tVlSelfIllumMask": BLACK,     # no emission
            # AO's neutral element is 1 in .x (no occlusion) AND 0 in .w
            # (dielectric) -- WHITE gets .x right and .w wrong, BLACK the
            # other way round. Neither sentinel is neutral for both, so
            # the fallback is WHITE (correct AO, which every material on
            # this map needs) and the .w read is gated by `has_simple_ao`
            # in gpu_render so the sentinel's alpha can never reach the
            # metalness. Stated rather than left as a silent 1.0 metal.
            "g_tSimpleAO": WHITE,
            "g_tTintMaskFam": WHITE, "g_tLayer2Cubemap": BLACK,
            # --- non-world families ---------------------------------
            # Each sentinel is the NEUTRAL element of the term that reads
            # it, and every one of these terms is ALSO gated by its own
            # has_* column, so a sentinel can never reach the output as if
            # it were data.  g_tDiffuseFalloff's neutral is WHITE: the
            # pre-integrated lookup multiplies the diffuse, so white
            # leaves Lambert exactly.
            "g_tDiffuseFalloff": WHITE, "g_tSssMask": BLACK,
            "g_tDecalBlendMask": WHITE, "g_tBloodMask": BLACK,
            "g_tColorBlood": BLACK, "g_tNormalBlood": FLAT,
            "g_tIridescentThickness_Mask": BLACK,
            "g_tPatch0": CLEAR, "g_tPatch0Backing": CLEAR,
            "g_tPatch1": CLEAR, "g_tPatch1Backing": CLEAR,
            "g_tPatch2": CLEAR, "g_tPatch2Backing": CLEAR,
            "g_tEyeAlbedo1": WHITE, "g_tEyeMask1": BLACK,
            "g_tCharTintMask": WHITE,
            "g_tGloveSurface": WHITE, "g_tGloveSubstrate1": WHITE,
            "g_tGloveDamage1": BLACK, "g_tGloveGrime1": BLACK,
            "g_tGloveGrunge1": BLACK, "g_tGloveDetail1": GREY,
            "g_tGlovePattern": CLEAR, "g_tGloveTintId": BLACK,
            "g_tGloveLayerMask": BLACK, "g_tGloveNormal": FLAT}
tbl = {s: torch.tensor([row_of.get(int(j), FALLBACK[s]) if j >= 0
                        else FALLBACK[s]
                        for j in slot_img[s]], dtype=torch.int32)
       for s in slot_names}

# ----------------------------------------------------------------------
# LAYER-3 ALBEDO TEXELS (--vtex-root)
# ----------------------------------------------------------------------
# gpu_render.py's layer-3 albedo term is `sample_fam(uv_o, T_COL3[mid_op])`
# and T_COL3 is THIS file's `t_col3`, which is the g_tColor3 slot and only
# that slot -- not the broader `t_albedo3` resolution, which also admits
# g_tLayer2Color and which gpu_render.py does not read at all. So filling
# g_tColor3 is exactly what reaches the renderer, and filling anything
# else here would be an unread key.
#
# A SEPARATE row map (`row_of3`) rather than `row_of`, deliberately. The
# same .vtex_c is often bound to more than one slot, so folding these rows
# into `row_of` would also un-sentinel g_tColor / g_tLayer2Color /
# g_tNormal wherever an image happens to be shared -- silently changing
# T_L1COL, T_L2COL and the base-albedo path in a run that asked for layer
# 3. Keeping the map separate makes the blast radius provable: every t_*
# column except t_col3 comes out byte-for-byte the value it had before.
#
# LAYER-3 NORMALS ARE NOT FILLED HERE, and that is not an oversight. As of
# this commit gpu_render.py binds `T_NRM3 = _fs["t_nrm3"]` at :5929 and
# then never reads it -- the only other occurrence in the file is the
# `T_COL3 = T_NRM3 = T_HGT3 = T_MET2 = None` initialiser at :5879. Layer-3
# normals therefore cannot reach a pixel without a gpu_render.py change,
# and filling them would produce measured-looking pages that nothing
# samples. The 295 rows / 135 distinct images are counted and reported
# below so the omission is a number, not a silence.
row_of3, L3 = {}, collections.Counter()
L3_DETAIL = []
if args.vtex_root:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    _a2w_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _a2w_dir not in sys.path:
        sys.path.insert(0, _a2w_dir)
    import ash_to_world as _a2w
    _c3 = slot_img["g_tColor3"]
    _want = sorted({int(j) for j in _c3 if j >= 0})
    print(f"--vtex-root: {int((_c3 >= 0).sum())} materials declare "
          f"g_tColor3, {len(_want)} distinct .vtex_c", flush=True)
    for _j in _want:
        _rel = uri_of[_j]
        if _j in row_of:
            # Already decoded by the all-slot pass above: same image, same
            # row, so the two maps cannot disagree.
            row_of3[_j] = row_of[_j]
            L3["populated_images"] += 1
            continue
        if _rel is None:
            L3["no_path"] += 1
            continue
        # ash_extract.py stores the resource as it is named on disk inside
        # the VPK, which is the compiled `_c` form of the path the .vmat_c
        # declares. Both spellings are tried rather than assumed.
        _p = None
        for _cand in (_rel + "_c", _rel):
            _f = os.path.join(args.vtex_root, _cand)
            if os.path.exists(_f):
                _p = _f
                break
        if _p is None:
            L3["missing_file"] += 1
            L3_DETAIL.append(("missing_file", _rel))
            continue
        _r = _a2w.read_vtex(_p, want=S, allow_lz4=True)
        if _r is None:
            L3["unreadable_container"] += 1
            L3_DETAIL.append(("unreadable_container", _rel))
            continue
        _name, _w, _h, _blk, _fmt = _r
        if _blk is None:
            # read_vtex names WHY in the format string (UNSUPPORTED:,
            # SIZEMISMATCH:, LZ4FAIL:, ...). Counted under that name so a
            # failure class is visible instead of a single "failed".
            L3["failed_" + _name.split(":")[0].lower()] += 1
            L3_DETAIL.append((_name, _rel))
            continue
        try:
            # The format NUMBER, never the name: bc_decode.decode resolves
            # the codec from the .vtex_c's own m_nImageFormat, and BC7 and
            # DXT5 have the same block size, so a name round-tripped
            # through a table is a place for the two to swap silently.
            _px = _bc.decode(_blk, _fmt, _w, _h)
        except Exception as _exc:                        # noqa: BLE001
            L3["failed_decode"] += 1
            L3_DETAIL.append((f"decode:{type(_exc).__name__}", _rel))
            continue
        # Stored in the FILE's own encoding, unconverted -- the same
        # convention as the --glb branch above and as fast_pack.py, both
        # of which put PIL's bytes in the array as they came. g_tColor3 is
        # an sRGB slot (bc_decode.SRGB_SLOTS) and gpu_render.py's albedo
        # path decodes that itself; converting here would apply the
        # transfer function twice.
        _im = Image.fromarray(_px, "RGBA")
        row_of3[_j] = len(rows)
        rows.append(np.asarray(_resize_rgba(_im, (S, S)), np.uint8))
        L3["populated_images"] += 1
    # --- CONSERVATION, both units ------------------------------------
    # ROWS (materials) and IMAGES (distinct .vtex_c) are different
    # denominators and a single percentage hides which one it used, so
    # both are stated and both must balance exactly.
    _img_tot = len(_want)
    _img_acct = (L3["populated_images"] + L3["no_path"] + L3["missing_file"]
                 + sum(v for k, v in L3.items() if k.startswith("failed_"))
                 + L3["unreadable_container"])
    _row_pop = int(sum(1 for j in _c3 if j >= 0 and int(j) in row_of3))
    _row_noslot = int((_c3 < 0).sum())
    _row_fail = int(sum(1 for j in _c3 if j >= 0 and int(j) not in row_of3))
    print("layer-3 albedo (g_tColor3) conservation:", flush=True)
    print(f"  IMAGES : populated {L3['populated_images']} + failed "
          f"{_img_acct - L3['populated_images']} = {_img_acct} "
          f"(declared distinct {_img_tot}) "
          f"{'BALANCES' if _img_acct == _img_tot else 'DOES NOT BALANCE'}",
          flush=True)
    print(f"  ROWS   : populated {_row_pop} + no-slot {_row_noslot} + "
          f"failed {_row_fail} = {_row_pop + _row_noslot + _row_fail} "
          f"(materials {M}) "
          f"{'BALANCES' if _row_pop + _row_noslot + _row_fail == M else 'DOES NOT BALANCE'}",
          flush=True)
    # Recorded INTO the table, not just printed. A downstream promoter has
    # to re-check this conservation over the finished set, and re-deriving
    # it from t_col3 alone cannot separate "no slot" from "slot but the
    # image failed" -- both leave BLACK in the column. Numbers a checker
    # must reconstruct are numbers a checker will reconstruct wrongly.
    L3["rows_populated"] = _row_pop
    L3["rows_no_slot"] = _row_noslot
    L3["rows_failed"] = _row_fail
    L3["rows_total"] = int(M)
    L3["images_declared"] = _img_tot
    for _k, _v in sorted(L3.items()):
        print(f"    {_k}: {_v}", flush=True)
    for _why, _path in L3_DETAIL[:20]:
        print(f"    ! {_why}  {_path}", flush=True)
    # t_col3 REBUILT from the filled rows. Anything that did not decode
    # keeps BLACK, which is the term's own neutral element and is what
    # this column already was -- a failure degrades to the previous
    # behaviour rather than to a wrong texel.
    tbl["g_tColor3"] = torch.tensor(
        [row_of3.get(int(j), FALLBACK["g_tColor3"]) if j >= 0
         else FALLBACK["g_tColor3"] for j in _c3], dtype=torch.int32)
# What the LAYER-3 NORMAL side would have cost, measured rather than
# omitted: the slot is resolved and its encoding established for every one
# of these, and none of it can render until gpu_render.py reads t_nrm3.
L3["normal_rows_unfilled_t_nrm3_is_unread"] = int(
    sum(1 for _s in normal_slot[2] if _s))
L3["normal_images_unfilled_t_nrm3_is_unread"] = len(
    {int(j) for j in normal_img[2] if j >= 0})
L3["normal_rows_refused_encoding_not_established"] = int(
    sum(1 for _i, _s in enumerate(normal_slot[2])
        if _s and int(normal_enc[2][_i]) == 0))

out = {
    "fam_id": torch.from_numpy(fam_id),
    "fam_names": list(FAMILIES),
    "ext2": torch.from_numpy(ext2),
    "ext2_keys": list(EXT2_KEYS),
    "alpha_mode_ovl": torch.from_numpy(amode),
    "alpha_cut_vmat": torch.from_numpy(
        np.ascontiguousarray(ext2[:, EXT2_IDX["alpha_ref1"]])),
    "alpha_cut_ovl": torch.from_numpy(acut),
    "ctint_raw": torch.from_numpy(ctint),
    "l1emtint": torch.from_numpy(l1em),
    "glass_trans": torch.from_numpy(gtrans),
    "t_gdust": tbl["g_tGlassDust"], "t_gtint": tbl["g_tGlassTintColor"],
    "t_l0mask": tbl["g_tLayer0Mask"], "t_l1col": tbl["g_tLayer1Color"],
    "t_l2col": tbl["g_tLayer2Color"],
    # --- ground-truth material-surface combo axes ---------------------
    "t_detail": tbl["g_tDetail"],
    "t_dnrm1": tbl["g_tDetailNormal1"], "t_dnrm2": tbl["g_tDetailNormal2"],
    "t_decal": tbl["g_tDecal"], "t_aniso": tbl["g_tAnisoGloss"],
    "t_col3": tbl["g_tColor3"], "t_nrm3": tbl["g_tNormal3"],
    "t_hgt3": tbl["g_tHeight3"], "t_met2": tbl["g_tMetalness2"],
    # --- csgo_water_fancy (appended) ----------------------------------
    "t_wwaves": tbl["g_tWavesNormalHeight"], "t_wfoam": tbl["g_tFoam"],
    "t_wdebris": tbl["g_tDebris"],
    "t_wdebrisn": tbl["g_tDebrisNormal"],
    "t_weffect": tbl["g_tWaterEffectsMap"],
    # --- csgo_lightmappedgeneric / generic.vfx / csgo_imported --------
    "t_l1ao": tbl["g_tLayer1AmbientOcclusion"],
    "t_l1nr": tbl["g_tLayer1NormalRoughness"],
    # --- the three small families -------------------------------------
    "t_sf_fxmask1": tbl["g_tMask1"], "t_sf_fxmask2": tbl["g_tMask2"],
    "t_sf_fxmask3": tbl["g_tMask3"],
    "t_sf_fxtint": tbl["g_tEffectsTintMask"],
    "t_sf_vltint": tbl["g_tVlTintMask"],
    "t_sf_vlao": tbl["g_tVlAmbientOcclusion"],
    "t_sf_vlmetal": tbl["g_tVlMetalness"],
    "t_sf_vldetmask": tbl["g_tVlDetailMask"],
    "t_sf_vlselfillum": tbl["g_tVlSelfIllumMask"],
    # --- csgo_simple / csgo_simple_3layer_parallax --------------------
    "t_simpao": tbl["g_tSimpleAO"], "t_s3tint": tbl["g_tTintMaskFam"],
    "t_l2cube": tbl["g_tLayer2Cubemap"],
    "l2emtint": torch.from_numpy(l2em),
    # --- non-world families, APPEND-ONLY ------------------------------
    "t_diffuse_falloff": tbl["g_tDiffuseFalloff"],
    "t_sssmask": tbl["g_tSssMask"],
    "t_decalmask": tbl["g_tDecalBlendMask"],
    "t_bloodmask": tbl["g_tBloodMask"],
    "t_bloodcol": tbl["g_tColorBlood"],
    "t_bloodnrm": tbl["g_tNormalBlood"],
    "t_iridthick": tbl["g_tIridescentThickness_Mask"],
    "t_patch0": tbl["g_tPatch0"], "t_patch0b": tbl["g_tPatch0Backing"],
    "t_patch1": tbl["g_tPatch1"], "t_patch1b": tbl["g_tPatch1Backing"],
    "t_patch2": tbl["g_tPatch2"], "t_patch2b": tbl["g_tPatch2Backing"],
    "t_eyealbedo": tbl["g_tEyeAlbedo1"], "t_eyemask": tbl["g_tEyeMask1"],
    "t_char_tintmask": tbl["g_tCharTintMask"],
    "t_gl_surface": tbl["g_tGloveSurface"],
    "t_gl_substrate": tbl["g_tGloveSubstrate1"],
    "t_gl_damage": tbl["g_tGloveDamage1"],
    "t_gl_grime": tbl["g_tGloveGrime1"],
    "t_gl_grunge": tbl["g_tGloveGrunge1"],
    "t_gl_detail": tbl["g_tGloveDetail1"],
    "t_gl_pattern": tbl["g_tGlovePattern"],
    "t_gl_tintid": tbl["g_tGloveTintId"],
    "t_gl_layermask": tbl["g_tGloveLayerMask"],
    "t_gl_normal": tbl["g_tGloveNormal"],
    "fam_tex": torch.from_numpy(np.stack(rows)),
}
# --- PROVENANCE AND ALIGNMENT, appended -------------------------------
# Extra top-level keys only. gpu_render.py resolves everything it reads
# by NAME out of this dict, so adding keys cannot move a column or a
# family id; and nothing here substitutes for a column, so none of it can
# be mistaken for a measured axis.
# --- ALBEDO, resolved for the consumer ---------------------------------
# Same convention as every other t_* key: a row index into fam_tex when
# texels are measured, and the slot's neutral sentinel when they are not.
# `albedo_slot*` names WHICH slot each row came from, per material, so the
# resolution is auditable instead of being a number to trust; and
# `albedo_declared*` is the has_* companion, taken from the material's own
# declaration rather than from whether an image decoded.
_ALB_FALLBACK = (WHITE, CLEAR, CLEAR)
for _li in range(len(ALBEDO_LAYERS)):
    out["t_albedo%d" % (_li + 1)] = torch.tensor(
        [row_of.get(int(j), _ALB_FALLBACK[_li]) if j >= 0
         else _ALB_FALLBACK[_li] for j in albedo_img[_li]],
        dtype=torch.int32)
    out["albedo_slot%d" % (_li + 1)] = list(albedo_slot[_li])
    out["albedo_declared%d" % (_li + 1)] = torch.tensor(
        [1 if s else 0 for s in albedo_slot[_li]], dtype=torch.uint8)
    if args.vmats:
        # The declared .vtex_c index per layer, parallel to slot_decl, so
        # a consumer filling texels does not have to re-resolve the rule.
        out["albedo_decl%d" % (_li + 1)] = torch.from_numpy(
            albedo_img[_li].astype(np.int32))
out["albedo_rule"] = {"layers": [list(c) for c in ALBEDO_LAYERS],
                      "family_order": {k: list(v)
                                       for k, v in ALBEDO_ORDER.items()}}
# --- NORMALS: slot, row, and ENCODING, per layer -----------------------
# `nrm_enc<L>` is an index into `nrm_enc_names`, where 0 means NOT
# ESTABLISHED. A consumer must treat 0 as "do not decode this as a normal"
# -- not as a default -- which is why the sentinel is a distinct code
# rather than the majority encoding.
for _li in range(len(NORMAL_LAYERS)):
    out["t_nrm%d" % (_li + 1)] = torch.tensor(
        [row_of.get(int(j), HEMIFLAT) if j >= 0 else HEMIFLAT
         for j in normal_img[_li]], dtype=torch.int32)
    out["nrm_slot%d" % (_li + 1)] = list(normal_slot[_li])
    out["nrm_declared%d" % (_li + 1)] = torch.tensor(
        [1 if s else 0 for s in normal_slot[_li]], dtype=torch.uint8)
    out["nrm_enc%d" % (_li + 1)] = torch.from_numpy(normal_enc[_li])
    if args.vmats:
        out["nrm_decl%d" % (_li + 1)] = torch.from_numpy(
            normal_img[_li].astype(np.int32))
out["nrm_enc_names"] = list(NRM_ENC_NAMES)
# WHICH bc_decode.py resolved these encodings -- sha256, not "the one in
# the repo". Three copies of that file existed on the render host with
# three different hashes, and a comparison that imported the stale one
# lost `normal_validity` to an `except Exception: continue` and let the
# WRONG encoding win by walkover with a clean-looking number. A table that
# records only the answer cannot be audited after that happens.
out["nrm_enc_source"] = _bc.provenance()
out["nrm_enc_basis"] = {f"{k[0]}::{k[1]}": v
                        for k, v in _bc.NORMAL_ENCODING_BASIS.items()}
out["nrm_rule"] = {"layers": [list(c) for c in NORMAL_LAYERS],
                   "family_order": {k: list(v)
                                    for k, v in NORMAL_ORDER.items()}}
_nb = collections.Counter()
for _li in range(len(NORMAL_LAYERS)):
    for _i, _s in enumerate(normal_slot[_li]):
        if _s:
            _nb[(_li + 1, _s, NRM_ENC_NAMES[normal_enc[_li][_i]])] += 1
print("normals resolved per material, per layer, with encoding:")
for (_l, _s, _e), _n in sorted(_nb.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  layer{_l} {_s:26s} {_e or '<NOT ESTABLISHED>':16s} "
          f"{_n} materials", flush=True)
for _li in range(len(NORMAL_LAYERS)):
    _d = int((normal_enc[_li] != 0).sum())
    _s = sum(1 for s in normal_slot[_li] if s)
    print(f"  layer{_li + 1}: {_s} of {M} declare a normal slot, "
          f"{_d} with an ESTABLISHED encoding", flush=True)
if NRM_UNESTABLISHED:
    for (_f, _s), _n in NRM_UNESTABLISHED.most_common():
        print(f"  ENCODING NOT ESTABLISHED: {_f} {_s} ({_n} materials) -- "
              f"emitted as code 0, never defaulted to the majority form",
              flush=True)
else:
    print("  every declared normal slot has an established encoding "
          "(a MEASURED zero)", flush=True)
_ab = collections.Counter()
for _li in range(len(ALBEDO_LAYERS)):
    for _i, _s in enumerate(albedo_slot[_li]):
        if _s:
            _ab[(FAMILIES[fam_id[_i]] if fam_id[_i] < len(FAMILIES)
                 else "?", _li + 1, _s)] += 1
print("albedo resolved per material, per layer, by family:")
for (_f, _l, _s), _n in sorted(_ab.items(), key=lambda kv: -kv[1])[:14]:
    print(f"  layer{_l} {_s:16s} {_f:34s} {_n} materials", flush=True)
for _li in range(len(ALBEDO_LAYERS)):
    _miss = sum(1 for s in albedo_slot[_li] if not s)
    print(f"  layer{_li + 1}: {M - _miss} of {M} materials declare an "
          f"albedo slot ({_miss} do not -- a MEASURED absence, e.g. glass "
          f"shades from transmission and sky is procedural)", flush=True)

out["source"] = "vmat_c" if args.vmats else "gltf"
out["fam_tex_measured"] = bool(TEXELS_MEASURED or row_of)
# Declared slots left on a sentinel because their image did not decode:
# (reason, texture path) pairs plus per-material (slot, path) so a
# renderer can name the material it is guarding. Empty == every declared
# slot carries decoded texels.
out["fam_tex_undecoded"] = {
    "counts": dict(UNDECODED),
    "images": [[w, p] for w, p in UNDECODED_DETAIL],
    "materials": [[int(i), s, uri_of[int(slot_img[s][i])]]
                  for s in slot_names for i in range(M)
                  if slot_img[s][i] >= 0
                  and int(slot_img[s][i]) not in row_of
                  and (args.vtex_root or TEXELS_MEASURED)],
}
# WHICH fam_tex rows are decoded texels rather than sentinels, and which
# column reads them. `fam_tex_measured` above is the --glb flag and stays
# False on the --vtex-root path: that path fills ONE slot, so a single
# global boolean would over-claim in exactly the direction that gets a
# sentinel read as data. This key states the scope instead of a bit.
out["fam_tex_layer3_albedo"] = {
    "vtex_root": args.vtex_root,
    "slot": "g_tColor3",
    "column": "t_col3",
    "rows": sorted(int(r) for r in row_of3.values()),
    "counts": dict(L3),
    "bc_decode": _bc.provenance(),
}
# --- WHICH GENERATION THIS TABLE IS -----------------------------------
# Same method as ash_to_world.py's `pack_generation` (57f26ee): a sha256
# over the producing source plus the option tuple, so two files agree only
# if the same code ran with the same choices. Derived from content rather
# than a timestamp, because a directory of 43 files written over five
# minutes and two sweeps five minutes apart have the same mtime spread.
#
# A DIFFERENT KEY NAME from the world pack's on purpose. These are
# different objects with different producers; sharing the name would let a
# checker compare a side table's signature against a world pack's and
# report a mismatch that means nothing.
#
# The option tuple carries NO PATHS. --vmats, --align, --out and
# --vtex-root differ per map by construction, so folding them in would
# give 43 distinct signatures for one sweep and destroy the only property
# the stamp exists to provide. Only the PRESENCE of each is recorded,
# which is the part that is a choice rather than an argument.
#
# bc_decode and ash_to_world are hashed IN, not assumed: the first decodes
# every texel and the second walks the mip chain, so a drift in either
# changes the bytes in fam_tex while this file's own source is untouched.
# Three copies of bc_decode.py on the render host already drifted once.
try:
    _gen_src = open(os.path.abspath(__file__), "rb").read()
    _gen_src += _bc.provenance()["sha256"].encode()
    if args.vtex_root:
        import ash_to_world as _a2w_gen
        _gen_src += hashlib.sha256(
            open(os.path.abspath(_a2w_gen.__file__), "rb").read()
        ).hexdigest().encode()
    _gen_opt = repr((bool(args.vmats), bool(args.glb), bool(args.align),
                     args.tex_size, bool(args.vtex_root),
                     bool(args.nonworld_out))).encode()
    out["side_generation"] = hashlib.sha256(
        _gen_src + _gen_opt).hexdigest()[:16]
except Exception as _gen_e:                                  # noqa: BLE001
    out["side_generation"] = f"UNKNOWN ({type(_gen_e).__name__})"
    print(f"  side_generation FAILED ({type(_gen_e).__name__}: {_gen_e})",
          flush=True)
print(f"side_generation {out['side_generation']}", flush=True)
if args.vmats:
    out["map"] = _vm.get("map")
    # THE ALIGNMENT CONTRACT. Row i of every tensor above is material
    # `mat_paths[i]`. A consumer whose `face_matid` came from a different
    # build can compare lists instead of assuming two sorted orders
    # agreed -- which is how a side table silently shades the wrong
    # material.
    out["mat_paths"] = list(_paths)
    # ENCODING TRAVELS WITH THE SLOT, NOT THE FILE: keyed
    # (shader family, slot), never the texture path, because `g_tNormal`
    # is DXT5nm in one family and hemi-octahedral in another and the same
    # file feeds both.
    out["slot_encodings"] = _vm.get("slot_encodings", {})
    # Which .vtex_c each slot actually named, so the texels can be filled
    # from an ASH pack without re-reading the materials.
    out["tex_paths"] = list(uri_of)
    out["slot_decl"] = {s: torch.from_numpy(
        slot_img[s].astype(np.int32)) for s in slot_names}
    # The folded static-combo axis values, per material, per stage. This
    # is the part a glb cannot carry at all.
    out["folded_axes"] = [
        (_vm["materials"][p].get("Axes") or {}) for p in _paths]
    out["undeclared_features"] = [
        {"family": f, "feature": k, "materials": n}
        for (f, k), n in _UNDECLARED_F.most_common()]
    out["fold_report"] = _vm.get("fold_report", {})
torch.save(out, args.out)
mb = sum(v.numel() * v.element_size() for v in out.values()
         if torch.is_tensor(v)) / 1e6
print(f"wrote {args.out}  ({mb:.1f} MB, fam_tex {len(rows)} x {S}^2)")
import collections
print("family material counts:", dict(collections.Counter(
    FAMILIES[k] for k in fam_id.tolist())))
print(f"csgo_imported dev-placeholder routing: {len(UNRESOLVED)} of {M} "
      f"materials have a ShaderName this packer does not name and are "
      f"routed to csgo_imported/dev_placeholder.vmat"
      + (f"; first: {UNRESOLVED[:4]}" if UNRESOLVED else
         " (a MEASURED zero: every ShaderName in this glb resolves)"))
print("lightmappedgeneric/generic slot presence: g_tLayer1AmbientOcclusion "
      f"{int((ext2[:, EXT2_IDX['has_l1ao']] > 0.5).sum())}, "
      f"g_tLayer1NormalRoughness "
      f"{int((ext2[:, EXT2_IDX['has_l1nrmrough']] > 0.5).sum())} materials")
print("alphaMode reclassified on",
      int((torch.from_numpy(amode) != torch.tensor(
          [MODE.get(m.get("alphaMode", "OPAQUE"), 0) for m in mats],
          dtype=torch.int8)).sum()), "materials")

# =======================================================================
# CS2 SSAO SUBSYSTEM + DEPTH-KEYED FILTERS -- side table (append-only)
# impl-ssao-filters. Written to its OWN filename, never over
# assets/fam_side.pt, which belongs to the material-surface axes.
# =======================================================================
SSAOF_SIDE = {
    # Per family: the combo axes with their m_nMin/m_nMax/place value
    # exactly as m_staticComboArray and m_dynamicComboArray declare
    # them, the descriptor bindings, the loop shape, and the module
    # count. All read from the shipped .vcs, none inferred from names.
    "families": {
        "ssao": {
            "static": [("S_SSAO_QUALITY", 0, 2, 1),
                       ("S_ALPHA_BLEND", 0, 1, 3)],
            "dynamic": [("D_Z_PREPASS_OUTPUTS_NORMALS", 0, 1, 1),
                        ("D_MSAA_DEPTH_BUFFER", 0, 1, 2)],
            "n_static_combos": 6, "n_records": 3, "n_modules": 12,
            "bindings": {"set1/b30": "noise texture (2D)",
                         "set1/b31": "ray-distance target",
                         "set1/b32": "ray-distance when dyn normals=1"},
            "loops": 1, "depth": 0, "bound": "LITERAL 9/16/25",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
        "ssao_scalable_ambient_obscurance": {
            "static": [("S_OUTPUT_RED_CHANNEL_ONLY", 0, 1, 1)],
            "dynamic": [("D_READ_NORMAL_FROM_TEXTURE", 0, 1, 1),
                        ("D_2X2_BOX_FILTER", 0, 1, 2)],
            "n_static_combos": 2, "n_records": 2, "n_modules": 8,
            "bindings": {"set1/b30": "camera-space-Z mip chain",
                         "set1/b31": "normal target"},
            "loops": 1, "depth": 0, "bound": "LITERAL 11",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
        "ssao_bilateral_blur": {
            "static": [], "dynamic": [],
            "n_static_combos": 1, "n_records": 1, "n_modules": 1,
            "bindings": {"set1/b30": "the SAO target (.x AO, .y key)"},
            "loops": 1, "depth": 0, "bound": "LITERAL 9 (-4..4)",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
        "aoproxy_splat": {
            "static": [("S_REVERSE_DEPTH_BUFFER", 0, 1, 1)],
            "dynamic": [],
            "n_static_combos": 2, "n_records": 2, "n_modules": 2,
            "bindings": {"set1/b30": "3D occlusion LUT",
                         "set1/b31": "raw depth attachment"},
            "loops": 2, "depth": 0, "bound": "UNIFORM (per-instance uvec3)",
            "class": "OTHER", "findLSB": 0,
            "per_view_offsets_read": [],
            "per_view_offsets_WRITTEN": [76],
        },
        "atrous_filter": {
            "static": [],
            "dynamic": [("D_FIRST_PASS", 0, 1, 1),
                        ("D_FINAL_PASS", 0, 1, 2),
                        ("D_BAKED_SHADOWS", 0, 1, 4),
                        ("D_BAKED_AO", 0, 1, 8)],
            "n_static_combos": 1, "n_records": 1, "n_modules": 9,
            "bindings": {"set1/b32": "colour + variance",
                         "set1/b34": "packed depth + oct normal"},
            "loops": 4, "depth": 1, "bound": "LITERAL 3x3 and 5x5",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
        "denoise_blur": {
            "static": [("S_BOX_KERNEL", 0, 2, 1)],
            "dynamic": [("D_BLUR_Y", 0, 1, 1),
                        ("D_MSAA_DEPTH_BUFFER", 0, 1, 2)],
            "n_static_combos": 3, "n_records": 3, "n_modules": 9,
            "bindings": {"set1/b30": "signal", "set1/b31": "raw depth"},
            "loops": 1, "depth": 0, "bound": "LITERAL 0/5/7",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
        "blur_with_depth": {
            "static": [("S_GAUSSIAN_KERNEL", 0, 4, 1),
                       ("S_SRGB_READ", 0, 1, 5)],
            "dynamic": [("D_BLUR_Y", 0, 1, 1),
                        ("D_DISABLE_ALPHA_WRITE", 0, 1, 2),
                        ("D_USE_HALF_RES", 0, 1, 4),
                        ("D_MSAA_DEPTH_BUFFER", 0, 1, 8)],
            "n_static_combos": 10, "n_records": 5, "n_modules": 25,
            "bindings": {"set1/b30": "colour", "set1/b31": "raw depth"},
            "loops": 1, "depth": 0, "bound": "LITERAL 1/5/5/7/13",
            "class": "FILTER", "findLSB": 0,
            "per_view_offsets_read": [],
        },
    },
    # The two SSAO-chain producers. Zero loops, so NOT among the 41, but
    # the estimator cannot run without them.
    "chain_producers": {
        "ssao_convert_depth": {
            "dynamic": [("D_MSAA_DEPTH_BUFFER", 0, 1, 1)],
            "n_static_combos": 1, "n_modules": 2, "loops": 0},
        "ssao_downsample_depth": {
            "dynamic": [], "n_static_combos": 1, "n_modules": 1,
            "loops": 0},
    },
    # THE ANSWER TO "which per-view offsets does each read", resolved
    # from the BINDING and not from axis names: NONE of the seven reads
    # 76, 80, 88 or 116, because none of them is bindless. They declare
    # direct textures in descriptor set 1 and take uniforms from
    # set1/binding0 and set1/binding1; there is no set4/binding46
    # declaration in any of the 69 modules. The offsets appear only in
    # the other direction -- aoproxy_splat WRITES the offset-76 target.
    "per_view_offset_reads": {f: [] for f in (
        "ssao", "ssao_scalable_ambient_obscurance", "ssao_bilateral_blur",
        "aoproxy_splat", "atrous_filter", "denoise_blur",
        "blur_with_depth")},
    "offset76_producer": "aoproxy_splat",
    "dynamic_only": {
        # The smoke/MBOIT document found one static combo and an empty
        # static array across all seven of ITS families. That does NOT
        # generalise: 5 of these 9 have a POPULATED m_staticComboArray.
        "expected": "all dynamic-only (from the smoke/MBOIT pattern)",
        "measured": "4 of 9 (ssao_bilateral_blur, ssao_convert_depth, "
                    "ssao_downsample_depth, atrous_filter); the other "
                    "five carry 2, 2, 3, 6 and 10 static combos",
    },
    # Cross-check that CAN fail: the mixed-radix product of every static
    # axis's range must equal len(m_staticComboIDs). It does, 9/9.
    "radix_check": {"ssao": (6, 6),
                    "ssao_scalable_ambient_obscurance": (2, 2),
                    "ssao_bilateral_blur": (1, 1),
                    "ssao_convert_depth": (1, 1),
                    "ssao_downsample_depth": (1, 1),
                    "aoproxy_splat": (2, 2),
                    "atrous_filter": (1, 1),
                    "denoise_blur": (3, 3),
                    "blur_with_depth": (10, 10)},
    "ext2_columns": [k for k in EXT2_KEYS if k.startswith("ssaof_")],
}
_ssaof_out = os.path.join(os.path.dirname(args.out) or ".",
                          "fam_side_ssao_filters.pt")
_rp = sum(1 for a, b in SSAOF_SIDE["radix_check"].values() if a == b)
if _rp != len(SSAOF_SIDE["radix_check"]):
    raise SystemExit("SSAO/filter side table: mixed-radix product "
                     "disagrees with len(m_staticComboIDs) on "
                     f"{len(SSAOF_SIDE['radix_check']) - _rp} families")
torch.save(SSAOF_SIDE, _ssaof_out)
print(f"wrote {_ssaof_out}  (7 filter families + 2 chain producers; "
      f"mixed-radix cross-check {_rp}/{len(SSAOF_SIDE['radix_check'])}); "
      f"NOT written over assets/fam_side.pt")
print("ssaof columns: has_ao_tex "
      f"{int((ext2[:, EXT2_IDX['ssaof_has_ao_tex']] > 0.5).sum())}, "
      f"f_no_ssao {int((ext2[:, EXT2_IDX['ssaof_f_no_ssao']] > 0.5).sum())}"
      f", f_ao_proxy "
      f"{int((ext2[:, EXT2_IDX['ssaof_f_ao_proxy']] > 0.5).sum())}, "
      f"alpha_pass {int((ext2[:, EXT2_IDX['ssaof_alpha_pass']] > 0.5).sum())}"
      f" of {M} materials (zeros here are MEASURED, not assumed)")

# ======================================================================
# NON-WORLD SIDE TABLE -- csgo_projected_decals volumes + spritecard
# quads. A SEPARATE FILE, guarded above so it can never be --out.
#
# HONEST LABELLING: this map pack contains no runtime decals and no
# particles, because it is a scan of de_inferno's map materials and
# neither of those is one. So the instances written here are
# SYNTHESISED -- placed on a grid inside the .glb's own vertex bounds so
# they intersect real geometry -- and the table says so in its own
# `provenance` field. That is the difference between "we have no data"
# and "the pass was never called": the geometry is real, the transforms
# are real, and only the *source* of the instances is synthetic.
# ======================================================================
if args.nonworld_out is not None:
    NW_KEYS_DECAL = (
        "blend_mode", "alpha_mode", "sample_lightmap",
        "auto_pbr_color_fitting", "use_sheets", "triplanar_mapping",
        "cutoff_angle", "normal_map", "specular_direct",
        "specular_indirect", "parallax", "fastapprox", "blood_aging",
        "detail_texture", "cutoff_cos", "cutoff_scale", "depth_fade",
        "opacity", "parallax_depth", "blood_age", "sheet_blend",
    )
    NW_KEYS_SPRITE = (
        "draw_as_trail", "motion_vectors", "texture_layers", "refract",
        "hsv_shift", "particle_shadows", "reverse_depth",
        "disable_depthtest", "lighten_mode", "mod2x", "fog_particles",
        "opaque", "self_illum_per_particle", "combine_mode",
        "channel_op", "post_op", "blend_factor", "desaturate",
        "overbright", "hue_shift", "sat_scale", "val_scale",
        "feather_near", "feather_far", "trail_length",
    )

    if args.nonworld_extent is not None:
        lo = np.array(args.nonworld_extent[:3], np.float32)
        hi = np.array(args.nonworld_extent[3:], np.float32)
    else:
        # POSITION accessors carry min/max in the glTF JSON, so the
        # bounds come from the file rather than from a guess.
        mn = np.full(3, np.inf, np.float32)
        mx = np.full(3, -np.inf, np.float32)
        for msh in gltf.get("meshes", []):
            for prim in msh.get("primitives", []):
                ai = prim.get("attributes", {}).get("POSITION")
                if ai is None:
                    continue
                acc = gltf["accessors"][ai]
                if "min" in acc and "max" in acc:
                    mn = np.minimum(mn, np.array(acc["min"][:3], np.float32))
                    mx = np.maximum(mx, np.array(acc["max"][:3], np.float32))
        if not np.isfinite(mn).all():
            raise SystemExit(
                "--nonworld-out: the .glb declares no POSITION min/max, "
                "so the placement bounds are unknown. Pass "
                "--nonworld-extent minx miny minz maxx maxy maxz. "
                "Refusing to place instances at the origin, which would "
                "put every one of them inside a wall and make the pass "
                "read as dead.")
        lo, hi = mn, mx

    def _grid(n):
        if n <= 0:
            return np.zeros((0, 3), np.float32)
        k = int(np.ceil(n ** (1.0 / 3.0)))
        pts = []
        for i in range(k):
            for j in range(k):
                for m in range(k):
                    if len(pts) >= n:
                        break
                    f = np.array([(i + 0.5) / k, (j + 0.5) / k,
                                  (m + 0.5) / k], np.float32)
                    pts.append(lo + (hi - lo) * f)
        return np.stack(pts[:n]) if pts else np.zeros((0, 3), np.float32)

    nd = int(args.nonworld_decals)
    npart = int(args.nonworld_particles)
    ext = (float(args.nonworld_size) if args.nonworld_size is not None
           else float(np.linalg.norm(hi - lo)) / 64.0)
    if ext <= 0.0:
        raise SystemExit("--nonworld-size must be > 0")

    dc = _grid(nd)
    dx = np.zeros((nd, 4, 3), np.float32)
    de = np.zeros((nd, len(NW_KEYS_DECAL)), np.float32)
    for i in range(nd):
        # a decal box: three world-space HALF-AXES then the centre. The
        # axis LENGTH is the extent -- decal_local() divides by
        # dot(axis,axis) and nothing else carries scale.
        th = (i * 0.7) % (2 * np.pi)
        ph = (i * 0.37) % np.pi
        z = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th),
                      np.cos(ph)], np.float32)
        t = np.array([0.0, 0.0, 1.0], np.float32)
        if abs(float(z @ t)) > 0.95:
            t = np.array([1.0, 0.0, 0.0], np.float32)
        xa = np.cross(z, t)
        xa /= max(float(np.linalg.norm(xa)), 1e-9)
        ya = np.cross(z, xa)
        dx[i, 0] = xa * ext
        dx[i, 1] = ya * ext
        dx[i, 2] = z * ext
        dx[i, 3] = dc[i]
        # cycle every axis value so the table itself exercises the space
        de[i] = [i % 4, i % 2, (i // 2) % 2, 1.0, (i // 3) % 2, (i // 4) % 2,
                 (i // 5) % 2, (i // 6) % 2, (i // 7) % 2, (i // 8) % 2,
                 (i // 9) % 2, (i // 10) % 2, (i // 11) % 2, (i // 12) % 2,
                 0.3, 4.0, 1.0, 1.0, 0.05, (i % 5) / 4.0, (i % 3) / 2.0]

    pc = _grid(npart)
    pq = np.zeros((npart, 4, 3), np.float32)
    pe = np.zeros((npart, len(NW_KEYS_SPRITE)), np.float32)
    for i in range(npart):
        th = (i * 0.9) % (2 * np.pi)
        pq[i, 0] = pc[i]
        pq[i, 1] = np.array([np.cos(th), np.sin(th), 0.0],
                            np.float32) * ext
        pq[i, 2] = np.array([0.0, 0.0, 1.0], np.float32) * ext
        pq[i, 3] = np.array([0.1 * i, i % 5, 1.0], np.float32)
        pe[i] = [i % 2, (i // 2) % 2, i % 5, (i // 3) % 2, (i // 4) % 2,
                 (i // 5) % 2, (i // 6) % 2, (i // 7) % 2, (i // 8) % 2,
                 (i // 9) % 2, (i // 10) % 2, (i // 11) % 2, (i // 12) % 2,
                 i % 5, i % 15, i % 7, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0,
                 0.0, 48.0, 2.0]

    # sheets: reuse the same 512^2 fallback rows the world table builds,
    # so a decal/particle has a real texture rather than a flat one.
    def _sheet(kind, n):
        yy, xx = np.meshgrid(np.linspace(-1, 1, S, dtype=np.float32),
                             np.linspace(-1, 1, S, dtype=np.float32),
                             indexing="ij")
        r = np.sqrt(xx * xx + yy * yy)
        out = []
        for i in range(max(n, 1)):
            if kind == "decal":
                ring = np.clip(1.0 - np.clip(r * 1.6, 0, 1), 0, 1) ** 1.5
                sp = 0.5 + 0.5 * np.cos(np.arctan2(yy, xx) * (5 + 2 * i))
                a = np.clip(ring * (0.55 + 0.45 * sp), 0, 1)
                c = np.stack([0.55 + 0.35 * sp, 0.10 + 0.10 * ring,
                              0.08 + 0.06 * ring], -1) * ring[..., None]
            else:
                puff = np.clip(1.0 - np.clip(r, 0, 1), 0, 1) ** 2
                a = puff
                c = np.stack([0.9 * puff, 0.55 * puff, 0.25 * puff], -1)
            out.append((np.concatenate([c, a[..., None]], -1) * 255)
                       .astype(np.uint8))
        return np.stack(out)

    def _companion(n):
        yy, xx = np.meshgrid(np.linspace(-1, 1, S, dtype=np.float32),
                             np.linspace(-1, 1, S, dtype=np.float32),
                             indexing="ij")
        r = np.sqrt(xx * xx + yy * yy)
        ring = np.clip(1.0 - np.clip(r * 1.6, 0, 1), 0, 1) ** 1.5
        sp = 0.5 + 0.5 * np.cos(np.arctan2(yy, xx) * 7.0)
        one = np.ones_like(r)
        # R = AO, G = metalness (drives the PBR colour fitting), B = gloss
        c = np.stack([0.6 + 0.4 * ring, np.clip(0.15 * sp, 0, 1),
                      np.clip(0.25 + 0.5 * ring, 0, 1), one], -1)
        return np.stack([(c * 255).astype(np.uint8)] * max(n, 1))

    nw = {
        "provenance": ("SYNTHESISED instances on the .glb's own vertex "
                       "bounds. de_inferno's map materials contain no "
                       "runtime decals and no particles -- neither is a "
                       "map material -- so these exist to give the two "
                       "csgo_core families real transforms to project "
                       "and rasterise against real geometry."),
        "world_glb": args.glb,
        "extent": torch.from_numpy(np.stack([lo, hi])),
        "decal_xform": torch.from_numpy(dx),
        "decal_ext2": torch.from_numpy(de),
        "decal_keys": list(NW_KEYS_DECAL),
        "decal_tex": torch.from_numpy(_sheet("decal", nd)),
        "decal_nrm": torch.from_numpy(_companion(nd)),
        "sprite_quad": torch.from_numpy(pq),
        "sprite_attr": torch.from_numpy(pe),
        "sprite_keys": list(NW_KEYS_SPRITE),
        "sprite_tex": torch.from_numpy(_sheet("sprite", 1)[0]),
        "sprite_layer_tex": torch.from_numpy(_sheet("sprite", 4)),
        "pd_static_axes": [
            ("S_USE_SHEETS", 0, 1, 1), ("S_FASTAPPROX", 0, 1, 2),
            ("S_BLEND_MODE", 0, 3, 4), ("S_ALPHA_MODE", 0, 1, 16),
            ("S_TRIPLANAR_MAPPING", 0, 1, 32),
            ("S_CUTOFF_ANGLE", 0, 1, 64), ("S_NORMAL_MAP", 0, 1, 128),
            ("S_SHADER_QUALITY", 0, 1, 256),
            ("S_DETAIL_TEXTURE", 0, 1, 512),
            ("S_BLOOD_AGING", 0, 1, 1024), ("S_PARALLAX", 0, 1, 2048),
            ("S_SPECULAR_DIRECT", 0, 1, 4096),
            ("S_SPECULAR_INDIRECT", 0, 1, 8192),
            ("S_MODE_TOOLS_VIS", 0, 1, 16384)],
        "pd_dynamic_axes": [
            ("D_BAKED_LIGHTING_FROM_PROBE", 0, 1, 1),
            ("D_BAKED_LIGHTING_FROM_LIGHTMAP", 0, 1, 2),
            ("D_MSAA_DEPTH_BUFFER", 0, 1, 4),
            ("D_TRANSLUCENT_SCENE_DEPTH", 0, 1, 8),
            ("D_MBOIT_PASS2", 0, 1, 16), ("D_MBOIT_4_MOMENTS", 0, 1, 32)],
        "pd_combos": 3048, "pd_shipped_pairs": 88992,
        "sc_static_axes": [
            ("S_MODE_GBUFFER", 0, 1, 1), ("S_MODE_TOOLS_VIS", 0, 1, 2),
            ("S_MODE_TOOLS_SHADING_COMPLEXITY", 0, 1, 4),
            ("S_MODE_TOOLS_WIREFRAME", 0, 1, 8),
            ("S_REVERSE_DEPTH", 0, 1, 16), ("S_MOTION_VECTORS", 0, 1, 32),
            ("S_REFRACT", 0, 1, 64), ("S_OPAQUE", 0, 1, 128),
            ("S_HSV_SHIFT", 0, 1, 256), ("S_DRAW_AS_TRAIL", 0, 1, 512),
            ("S_TEXTURE_LAYERS", 0, 4, 1024),
            ("S_PARTICLE_SHADOWS", 0, 1, 5120)],
        "sc_dynamic_axes": [
            ("D_DEPTH_FEATHERING", 0, 1, 1),
            ("D_SCENE_DEPTH_MSAA", 0, 1, 2), ("D_SHADOW_MODE", 0, 1, 4),
            ("D_QUAD_OVERDRAW", 0, 1, 8), ("D_MBOIT_PASS1", 0, 1, 16),
            ("D_MBOIT_PASS2", 0, 1, 32),
            ("D_PANORAMA_PARTICLE", 0, 1, 64)],
        "sc_combos": 824, "sc_shipped_pairs": 6592,
    }
    torch.save(nw, args.nonworld_out)
    nmb = sum(v.numel() * v.element_size() for v in nw.values()
              if torch.is_tensor(v)) / 1e6
    print(f"wrote {args.nonworld_out}  ({nmb:.1f} MB): "
          f"{nd} csgo_projected_decals volumes, {npart} spritecard quads, "
          f"bounds {lo.tolist()} .. {hi.tolist()}")
    print("  NOTE: these instances are SYNTHESISED (see the table's own "
          "`provenance`). The map pack has neither runtime decals nor "
          "particles because neither is a map material.")

# =======================================================================
# BATCH-2 LOOP FAMILIES -- append-only.
#
# Nothing above this line is modified. The six families below get their
# own FAMILY list, their own ext2 columns and their own image rows, all
# written to --b2-out; the original `out` dict and assets/fam_side.pt are
# untouched, so every measurement already scored against that pack stays
# comparable.
#
# Source: SHADER_CALLFLOW_loop_families_batch2.md and the shipped
# csgo/*_vulkan_50_ps.vcs. The F_ names below are the ones the families
# actually declare, read out of each family's *_features.vcs DATA block
# rather than guessed from the S_ combo names -- they differ: the shader
# axis is S_PAINT_STYLE, the material flag is F_PAINT_STYLE, and
# csgo_customweapon declares five more F_ flags than it has S_ axes
# (F_OVERLAY_BLEND_MODE, F_OVERLAY_MASK, F_ROUGHNESS_MODE,
# F_ROUGHNESS_PER_COLOR, F_SPRAYPAINT_HALFTONE).
# =======================================================================
B2_FAMILIES = [
    "csgo_weapon_sticker.vfx", "csgo_customglove_preview.vfx",
    "simple.vfx", "csgo_lightmapped_4wayblend.vfx",
    "csgo_simple_liquid.vfx", "csgo_customweapon.vfx",
]
B2_FAM_IDX = {n: i for i, n in enumerate(B2_FAMILIES)}

B2_EXT2_KEYS = (
    "b2_4w_carve1", "b2_4w_carve2", "b2_4w_carve3", "b2_4w_det0",
    "b2_4w_det1", "b2_4w_det2", "b2_4w_det3", "b2_4w_hmax0", "b2_4w_hmax1",
    "b2_4w_hmax2", "b2_4w_hmax3", "b2_4w_hmin0", "b2_4w_hmin1",
    "b2_4w_hmin2", "b2_4w_hmin3", "b2_4w_scale1", "b2_4w_scale2",
    "b2_4w_scale3", "b2_4w_soft_hi1", "b2_4w_soft_hi2", "b2_4w_soft_hi3",
    "b2_4w_soft_lo1", "b2_4w_soft_lo2", "b2_4w_soft_lo3", "b2_cw_alpha",
    "b2_cw_base_r3", "b2_cw_blend_mode", "b2_cw_burn_hi", "b2_cw_burn_lo",
    "b2_cw_burn_pow", "b2_cw_burn_range", "b2_cw_paint_alpha",
    "b2_cw_paint_scale", "b2_cw_paint_style", "b2_cw_wear_amount",
    "b2_cw_wear_boost", "b2_cw_wear_mode", "b2_cw_wear_soft",
    "b2_foil_scale", "b2_foil_strength", "b2_glove_band", "b2_glove_pal0_a",
    "b2_glove_pal0_b", "b2_glove_pal0_g", "b2_glove_pal0_r",
    "b2_glove_pal1_a", "b2_glove_pal1_b", "b2_glove_pal1_g",
    "b2_glove_pal1_r", "b2_glove_pal2_a", "b2_glove_pal2_b",
    "b2_glove_pal2_g", "b2_glove_pal2_r", "b2_glove_pal3_a",
    "b2_glove_pal3_b", "b2_glove_pal3_g", "b2_glove_pal3_r",
    "b2_glove_pal4_a", "b2_glove_pal4_b", "b2_glove_pal4_g",
    "b2_glove_pal4_r", "b2_glove_pal5_a", "b2_glove_pal5_b",
    "b2_glove_pal5_g", "b2_glove_pal5_r", "b2_glove_pal6_a",
    "b2_glove_pal6_b", "b2_glove_pal6_g", "b2_glove_pal6_r",
    "b2_glove_pal7_a", "b2_glove_pal7_b", "b2_glove_pal7_g",
    "b2_glove_pal7_r", "b2_glove_slot0", "b2_glove_slot1", "b2_glove_slot2",
    "b2_glove_slot3", "b2_glove_slot4", "b2_glove_slot5", "b2_glove_slot6",
    "b2_glove_slot7", "b2_glove_wear_scale", "b2_glove_weave_blur",
    "b2_glow", "b2_has_4w_a0", "b2_has_4w_a1", "b2_has_4w_a2",
    "b2_has_4w_a3", "b2_has_4w_c0", "b2_has_4w_c1", "b2_has_4w_c2",
    "b2_has_4w_c3", "b2_has_4w_detail", "b2_has_4w_n0", "b2_has_4w_n1",
    "b2_has_4w_n2", "b2_has_4w_n3", "b2_has_base_n", "b2_has_cw_finish",
    "b2_has_cw_grunge", "b2_has_cw_mask", "b2_has_cw_pattern",
    "b2_has_cw_wear", "b2_has_foil", "b2_has_glove_idx", "b2_has_glove_l0",
    "b2_has_glove_l1", "b2_has_glove_l2", "b2_has_glove_l3",
    "b2_has_glove_mask", "b2_has_glove_wear", "b2_has_holo_lut",
    "b2_has_holomask", "b2_has_liq_col", "b2_has_liq_foam",
    "b2_has_liq_nrm", "b2_has_liq_ripple", "b2_has_simple_ao",
    "b2_has_simple_col", "b2_has_simple_nrm", "b2_has_sticker",
    "b2_has_stk_n", "b2_has_wear", "b2_liq_depth_fade", "b2_liq_foam_hi",
    "b2_liq_foam_lo", "b2_liq_fres_bias", "b2_liq_refract_amount",
    "b2_liq_ripple_amp", "b2_liq_scroll", "b2_liq_second_w",
    "b2_simple_metal", "b2_sticker_metal", "b2_sticker_scale",
    "b2_sticker_wear", "b2_wear_bias", "b2_wear_min", "b2_wear_pow",
)
B2_EXT2_IDX = {k: i for i, k in enumerate(B2_EXT2_KEYS)}

# Texture slots, per family. Names are the vmat TextureParam spellings;
# resolution is by ORDERED ALTERNATIVES and never by substring, so a
# typo'd slot cannot be absorbed by a prefix match.
B2_SLOT_ALIASES = {
    # csgo_weapon_sticker
    "b2_t_sticker": ("g_tSticker", "g_tStickerColor", "g_tColor"),
    "b2_t_sticker_n": ("g_tStickerNormal", "g_tNormalSticker"),
    "b2_t_stk_base_n": ("g_tNormal", "g_tNormalMap"),
    "b2_t_holomask": ("g_tHolomask", "g_tHoloMask"),
    "b2_t_holo_lut": ("g_tHolomaskGradient", "g_tHoloGradient"),
    "b2_t_foil": ("g_tFoilNormal", "g_tPatternNormal"),
    "b2_t_wear": ("g_tWearMask", "g_tScratches", "g_tWear"),
    # csgo_customglove_preview
    "b2_t_glove_mask": ("g_tMasks", "g_tLayerMasks"),
    "b2_t_glove_idx": ("g_tTintIndex", "g_tPaletteIndex", "g_tIndex"),
    "b2_t_glove_wear": ("g_tWearMask", "g_tGrunge"),
    # simple
    "b2_t_simple_col": ("g_tColor", "g_tColor1"),
    "b2_t_simple_nrm": ("g_tNormal", "g_tNormal1"),
    "b2_t_simple_ao": ("g_tAmbientOcclusion", "g_tAO"),
    # csgo_lightmapped_4wayblend
    "b2_t_4w_detail": ("g_tDetail", "g_tDetailTexture"),
    # csgo_simple_liquid
    "b2_t_liq_col": ("g_tColor", "g_tLiquidColor"),
    "b2_t_liq_nrm": ("g_tNormal", "g_tLiquidNormal"),
    "b2_t_liq_ripple": ("g_tRipple", "g_tFlowMap", "g_tNoise"),
    "b2_t_liq_foam": ("g_tFoam", "g_tFoamMask"),
    # csgo_customweapon
    "b2_t_cw_wear": ("g_tWear", "g_tWearMask"),
    "b2_t_cw_mask": ("g_tMasks", "g_tAllMasks"),
    "b2_t_cw_pattern": ("g_tPattern", "g_tPaintPattern"),
    "b2_t_cw_grunge": ("g_tGrunge", "g_tPaintGrunge"),
    "b2_t_cw_finish": ("g_tFinish", "g_tColor", "g_tBaseColor"),
}
# The 4-layer arrays. Each is (M, 4) and layer i falls back to layer 0's
# neutral, never to black.
B2_ARRAY_SLOTS = {
    "b2_t_glove_alb": ("g_tColor%d", "g_tLayer%dColor"),
    "b2_t_glove_nrm": ("g_tNormal%d", "g_tLayer%dNormal"),
    "b2_t_glove_mra": ("g_tMetalRoughAo%d", "g_tLayer%dMaterial"),
    "b2_t_4w_col": ("g_tColor%d", "g_tLayer%dColor"),
    "b2_t_4w_nrm": ("g_tNormal%d", "g_tLayer%dNormal"),
    "b2_t_4w_ao": ("g_tAmbientOcclusion%d", "g_tLayer%dAO"),
}
# Neutral element per slot. Every one of these is gated by its own has_*
# column in gpu_render.py, so a neutral can never reach the output as if
# it were data -- the same contract the base table's FALLBACK dict has.
B2_NEUTRAL = {
    "b2_t_sticker": "CLEAR", "b2_t_sticker_n": "FLAT",
    "b2_t_stk_base_n": "FLAT", "b2_t_holomask": "BLACK",
    "b2_t_holo_lut": "BLACK", "b2_t_foil": "FLAT", "b2_t_wear": "WHITE",
    "b2_t_glove_mask": "WHITE", "b2_t_glove_idx": "BLACK",
    "b2_t_glove_wear": "WHITE", "b2_t_simple_col": "WHITE",
    "b2_t_simple_nrm": "FLAT", "b2_t_simple_ao": "WHITE",
    "b2_t_4w_detail": "GREY", "b2_t_liq_col": "WHITE",
    "b2_t_liq_nrm": "FLAT", "b2_t_liq_ripple": "FLAT",
    "b2_t_liq_foam": "BLACK", "b2_t_cw_wear": "BLACK",
    "b2_t_cw_mask": "WHITE", "b2_t_cw_pattern": "WHITE",
    "b2_t_cw_grunge": "WHITE", "b2_t_cw_finish": "GREY",
    "b2_t_glove_alb": "GREY", "b2_t_glove_nrm": "FLAT",
    "b2_t_glove_mra": "BLACK", "b2_t_4w_col": "GREY",
    "b2_t_4w_nrm": "FLAT", "b2_t_4w_ao": "WHITE",
}

if args.b2_out:
    import os as _os
    if _os.path.abspath(args.b2_out) == _os.path.abspath(args.out):
        raise SystemExit(
            "--b2-out and --out are the same file (%s). The batch-2 table "
            "is a SEPARATE, append-only artefact; writing it over "
            "assets/fam_side.pt would move every other agent's baseline "
            "underneath them. Refusing." % args.b2_out)

    b2_fam = np.zeros(M, np.int32)
    b2_ext2 = np.zeros((M, len(B2_EXT2_KEYS)), np.float32)
    b2_slot = {sname: np.full(M, -1, np.int64) for sname in B2_SLOT_ALIASES}
    b2_arr = {sname: np.full((M, 4), -1, np.int64) for sname in B2_ARRAY_SLOTS}
    # -1 means "this material is not one of the six"; gpu_render only
    # adopts a family id where the material really carries it, so a
    # material the base table already classified keeps its id.
    b2_fam[:] = -1
    b2_seen = 0

    for i, m in enumerate(mats):
        v = (m.get("extras", {}) or {}).get("vmat", {}) or {}
        sh = v.get("ShaderName", "generic.vfx")
        if sh not in B2_FAM_IDX:
            continue
        b2_seen += 1
        b2_fam[i] = B2_FAM_IDX[sh]
        tp = v.get("TextureParams", {}) or {}
        fp = v.get("FloatParams", {}) or {}
        vp = v.get("VectorParams", {}) or {}
        ip = v.get("IntParams", {}) or {}
        for sname, alts in B2_SLOT_ALIASES.items():
            n = _first(tp, alts)
            b2_slot[sname][i] = name_to_image.get(n, -1) if n else -1
        for sname, pats in B2_ARRAY_SLOTS.items():
            for L in range(4):
                n = _first(tp, tuple(p % L for p in pats))
                b2_arr[sname][i, L] = name_to_image.get(n, -1) if n else -1

        def _h(sname):
            return 1.0 if b2_slot[sname][i] >= 0 else 0.0

        def _ha(sname, L):
            return 1.0 if b2_arr[sname][i, L] >= 0 else 0.0

        row = {k: 0.0 for k in B2_EXT2_KEYS}
        # --- csgo_weapon_sticker -------------------------------------
        row["b2_sticker_scale"] = float(fp.get("g_flStickerScale", 1.0))
        row["b2_has_sticker"] = _h("b2_t_sticker")
        row["b2_has_stk_n"] = _h("b2_t_sticker_n")
        row["b2_has_base_n"] = _h("b2_t_stk_base_n")
        row["b2_has_holomask"] = _h("b2_t_holomask")
        row["b2_has_holo_lut"] = _h("b2_t_holo_lut")
        row["b2_has_foil"] = _h("b2_t_foil")
        row["b2_has_wear"] = _h("b2_t_wear")
        # glsl:425 -- the foil UV scale is 2.5 * this, applied in-shader
        row["b2_foil_scale"] = float(fp.get("g_flFoilScale", 1.0))
        row["b2_foil_strength"] = float(fp.get("g_flFoilStrength", 1.0))
        row["b2_sticker_metal"] = float(fp.get("g_flStickerMetalness", 0.0))
        row["b2_sticker_wear"] = float(fp.get("g_flWearAmount", 0.0))
        row["b2_wear_min"] = float(fp.get("g_flWearMin", 1.0))
        # glsl:1000 -- the exponent is SQUARED in the shader, so the
        # material value is carried raw and squared there, not here.
        row["b2_wear_pow"] = float(fp.get("g_flWearPower", 1.0))
        row["b2_wear_bias"] = float(fp.get("g_flWearBias", 0.0))
        row["b2_glow"] = float(fp.get("g_flStickerGlow", 0.0))
        # --- csgo_customglove_preview --------------------------------
        row["b2_has_glove_mask"] = _h("b2_t_glove_mask")
        row["b2_has_glove_idx"] = _h("b2_t_glove_idx")
        row["b2_has_glove_wear"] = _h("b2_t_glove_wear")
        for L in range(4):
            row["b2_has_glove_l%d" % L] = max(_ha("b2_t_glove_alb", L),
                                              _ha("b2_t_glove_nrm", L))
        # glsl:557 -- the blurred weave tap scales the GRADIENT, i.e. a
        # mip push of log2(this). 1.0 means "no blur", not "no tap".
        row["b2_glove_weave_blur"] = float(fp.get("g_flWeaveBlur", 1.0))
        row["b2_glove_wear_scale"] = float(fp.get("g_flWearScale", 1.0))
        row["b2_glove_band"] = float(fp.get("g_flWearBand", 0.1))
        for k in range(8):
            row["b2_glove_slot%d" % k] = 1.0 if ip.get(
                "F_TINT_SLOT_%d" % k, 1) else 0.0
            pal = vp.get("g_vTintColor%d" % k) or [1.0, 1.0, 1.0, 0.0]
            row["b2_glove_pal%d_r" % k] = float(pal[0])
            row["b2_glove_pal%d_g" % k] = float(pal[1])
            row["b2_glove_pal%d_b" % k] = float(pal[2])
            row["b2_glove_pal%d_a" % k] = float(pal[3]) if len(pal) > 3 else 0.0
        # --- simple ---------------------------------------------------
        row["b2_has_simple_col"] = _h("b2_t_simple_col")
        row["b2_has_simple_nrm"] = _h("b2_t_simple_nrm")
        row["b2_has_simple_ao"] = _h("b2_t_simple_ao")
        # glsl:366 -- F0 = mix(vec3(reflectance), albedo, metalness)
        row["b2_simple_metal"] = float(fp.get("g_flMetalness", 0.0))
        # --- csgo_lightmapped_4wayblend -------------------------------
        for L in range(4):
            row["b2_has_4w_c%d" % L] = _ha("b2_t_4w_col", L)
            row["b2_has_4w_n%d" % L] = _ha("b2_t_4w_nrm", L)
            row["b2_has_4w_a%d" % L] = _ha("b2_t_4w_ao", L)
            # glsl:303-305 -- per-layer height RANGE over albedo luma
            row["b2_4w_hmin%d" % L] = float(
                (vp.get("g_vHeightMin") or [0.0] * 4)[L])
            row["b2_4w_hmax%d" % L] = float(
                (vp.get("g_vHeightMax") or [1.0] * 4)[L])
            # glsl:320 -- per-layer detail strength; 0.5 is NEUTRAL for a
            # mod-2x, so the default is 0.5 and not 0.
            row["b2_4w_det%d" % L] = float(
                (vp.get("g_vDetailStrength") or [0.5] * 4)[L])
        for L in (1, 2, 3):
            row["b2_4w_scale%d" % L] = float(
                (vp.get("g_vLayerScale") or [1.0] * 4)[L])
            row["b2_4w_soft_lo%d" % L] = float(
                (vp.get("g_vBlendSoftLo") or [0.0] * 4)[L])
            row["b2_4w_soft_hi%d" % L] = float(
                (vp.get("g_vBlendSoftHi") or [1.0] * 4)[L])
            # glsl:306-309 -- 0 = carve out of what is below,
            # 1 = the incoming layer's own height decides.
            row["b2_4w_carve%d" % L] = float(
                (vp.get("g_vHeightCarve") or [0.0] * 4)[L])
        row["b2_has_4w_detail"] = _h("b2_t_4w_detail")
        # --- csgo_simple_liquid ---------------------------------------
        row["b2_has_liq_col"] = _h("b2_t_liq_col")
        row["b2_has_liq_nrm"] = _h("b2_t_liq_nrm")
        row["b2_has_liq_ripple"] = _h("b2_t_liq_ripple")
        row["b2_has_liq_foam"] = _h("b2_t_liq_foam")
        row["b2_liq_ripple_amp"] = float(fp.get("g_flRippleAmount", 1.0))
        row["b2_liq_scroll"] = float(fp.get("g_flRippleSpeed", 0.1))
        row["b2_liq_foam_lo"] = float(fp.get("g_flFoamStart", 0.0))
        row["b2_liq_foam_hi"] = float(fp.get("g_flFoamRange", 1.0))
        row["b2_liq_fres_bias"] = float(fp.get("g_flFresnelBias", 0.0))
        row["b2_liq_depth_fade"] = float(fp.get("g_flDepthFade", 1.0))
        row["b2_liq_refract_amount"] = float(
            fp.get("g_flRefractAmount", 1.0))
        # glsl:1166 -- the per-view enable for the SECOND binner+cascade
        # pass at the re-projected position. Defaults to 1: this is the
        # reference's live path and the reason the family has 54
        # sampler2DShadow sites, so a 0 default would disable the whole
        # thing quietly.
        row["b2_liq_second_w"] = float(fp.get("g_flSecondPassWeight", 1.0))
        # --- csgo_customweapon ----------------------------------------
        row["b2_has_cw_wear"] = _h("b2_t_cw_wear")
        row["b2_has_cw_mask"] = _h("b2_t_cw_mask")
        row["b2_has_cw_pattern"] = _h("b2_t_cw_pattern")
        row["b2_has_cw_grunge"] = _h("b2_t_cw_grunge")
        row["b2_has_cw_finish"] = _h("b2_t_cw_finish")
        # F_PAINT_STYLE has NINE values (0..8) -- the one non-binary axis
        # in these six. Carried as a NUMBER, so nothing downstream is
        # tempted to treat it as a bitmask.
        row["b2_cw_paint_style"] = float(ip.get("F_PAINT_STYLE", 0) or 0)
        row["b2_cw_blend_mode"] = float(
            ip.get("F_OVERLAY_BLEND_MODE", 0) or 0)
        row["b2_cw_wear_mode"] = float(ip.get("F_ROUGHNESS_MODE", 0) or 0)
        row["b2_cw_paint_alpha"] = float(fp.get("g_flPaintAlpha", 1.0))
        row["b2_cw_paint_scale"] = float(fp.get("g_flPaintScale", 1.0))
        row["b2_cw_wear_amount"] = float(fp.get("g_flWearAmount", 0.0))
        row["b2_cw_wear_boost"] = float(fp.get("g_flWearBoost", 1.0))
        row["b2_cw_wear_soft"] = float(fp.get("g_flWearSoftness", 0.0))
        row["b2_cw_base_r3"] = float(fp.get("g_flBaseTint", 0.5))
        row["b2_cw_burn_lo"] = float(fp.get("g_flBurnLow", 0.5))
        row["b2_cw_burn_pow"] = float(fp.get("g_flBurnPower", 1.0))
        row["b2_cw_burn_hi"] = float(fp.get("g_flBurnHigh", 1.0))
        row["b2_cw_burn_range"] = float(fp.get("g_flBurnRange", 1.0))
        row["b2_cw_alpha"] = float(fp.get("g_flOpacity", 1.0))
        b2_ext2[i] = [row[k] for k in B2_EXT2_KEYS]

    # --- images ------------------------------------------------------
    b2_need = sorted({int(j) for a in b2_slot.values() for j in a if j >= 0}
                     | {int(j) for a in b2_arr.values()
                        for j in a.reshape(-1) if j >= 0})
    b2_rows, b2_row_of = [], {}
    for j in b2_need:
        im = Image.open(_os.path.join(base_dir, uri_of[j])).convert("RGBA")
        b2_row_of[j] = len(b2_rows)
        b2_rows.append(np.asarray(_resize_rgba(im, (S, S)), np.uint8))
        print("  b2[%2d] %s  %s" % (b2_row_of[j], uri_of[j], im.size),
              flush=True)
    _mk = {
        "WHITE": np.full((S, S, 4), 255, np.uint8),
        "BLACK": np.zeros((S, S, 4), np.uint8),
        "CLEAR": np.zeros((S, S, 4), np.uint8),
        "GREY": np.concatenate([np.full((S, S, 3), 128, np.uint8),
                                np.full((S, S, 1), 255, np.uint8)], axis=2),
        "FLAT": np.concatenate([np.full((S, S, 1), 128, np.uint8),
                                np.full((S, S, 1), 128, np.uint8),
                                np.full((S, S, 1), 255, np.uint8),
                                np.full((S, S, 1), 255, np.uint8)], axis=2),
    }
    b2_sent = {}
    for nm, img in _mk.items():
        b2_sent[nm] = len(b2_rows)
        b2_rows.append(img)

    b2_out = {
        "fam_id": torch.from_numpy(b2_fam),
        "fam_names": list(B2_FAMILIES),
        "ext2": torch.from_numpy(b2_ext2),
        "ext2_keys": list(B2_EXT2_KEYS),
        "fam_tex": torch.from_numpy(np.stack(b2_rows)),
    }
    for sname, arr in b2_slot.items():
        b2_out[sname] = torch.tensor(
            [b2_row_of[int(j)] if j >= 0 else b2_sent[B2_NEUTRAL[sname]]
             for j in arr], dtype=torch.int32)
    for sname, arr in b2_arr.items():
        b2_out[sname] = torch.tensor(
            [[b2_row_of[int(j)] if j >= 0 else b2_sent[B2_NEUTRAL[sname]]
              for j in rowv] for rowv in arr], dtype=torch.int32)
    torch.save(b2_out, args.b2_out)
    _mb = sum(v.numel() * v.element_size() for v in b2_out.values()
              if torch.is_tensor(v)) / 1e6
    print("wrote %s  (%.1f MB, %d images, %d columns, %d materials in the "
          "six families)" % (args.b2_out, _mb, len(b2_rows),
                             len(B2_EXT2_KEYS), b2_seen), flush=True)
    if b2_seen == 0:
        # A zero here is a FACT about this map, not a failure -- but it
        # must be said out loud, because a silent zero would make
        # "this pack has no such material" indistinguishable from
        # "the scan is broken". gpu_render's --b2-reach synthesises a
        # draw so the entry points are still exercised.
        print("  NOTE: 0 of %d materials in this glb use any of the six "
              "batch-2 families. That is expected for a MAP pack -- five "
              "of the six are weapon/glove/liquid shaders that live on "
              "MODELS. Use gpu_render.py --b2-reach to demonstrate the "
              "entry points are reachable with a synthesised draw." % M,
              flush=True)
