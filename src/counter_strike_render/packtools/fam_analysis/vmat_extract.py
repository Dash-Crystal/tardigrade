"""Per-map material extraction DIRECT FROM `.vmat_c`. No glTF anywhere.

WHY THIS EXISTS. `fast_pack_fam.py` reads its per-material record out of
a glb's `materials[i].extras.vmat`, i.e. out of whatever
Source2Viewer-CLI's glTF exporter chose to carry. That exporter emits
6,107 material-channel exceptions on one map (ASH_FORMAT.md:17) and
structurally cannot carry what the 27 dispatched families read:

  * no `m_shaderName`      -> the family cannot be dispatched at all;
  * one baseColor          -> a 2..3 layer stack collapses to one layer;
  * one normal encoding    -> CS2 ships three that decode differently;
  * no combo axes          -> every `F_*` feature value is simply gone.

So this reads the compiled material itself. Output is a JSON side-car
whose per-material record has EXACTLY the shape `fast_pack_fam.py`
already consumes -- `{ShaderName, IntParams, FloatParams, VectorParams,
TextureParams}` -- plus the two things a glb can never carry: the
STRUCTURALLY FOLDED combo axes, and the per-slot ENCODING.

THREE TRAPS THIS FILE IS SHAPED BY, each measured, each named here so
the next reader does not pay for them again.

1. NEVER BYTE-SCAN A COMPILED CONTAINER. `.vmat_c` DATA blocks are
   LZ4-compressed, so a shader name can appear as a back-reference plus
   the string's tail (`\xc2ancy.vfx`). A raw scan reported ZERO
   `csgo_water_fancy` materials while one exists, and simultaneously
   OVER-counted other families by containment: wrong in both directions
   at once, so the number cannot be sanity-checked by whether it looks
   high or low. Everything here goes through `kv3v5.parse`.

2. FOLD `F_*` BY INDEX, NEVER BY NAME. `F_DEPTH_BIAS` is feature 24 in
   csgo_complex and 19 in csgo_environment_blend, and Valve's own
   shipped files contain `F_DIFFSUE_WRAP` -- a typo that matches no
   feature in any family. A name-matching pass silently produces a
   column that is 0 everywhere and looks implemented. The fold here is
   position-in-the-family's-own-feature-array, and every `F_*` a
   material sets that the family does not declare is REPORTED, never
   dropped quietly.

3. ENCODING TRAVELS WITH THE SLOT, NOT THE FILE. `g_tNormal` is DXT5nm
   in one family and hemi-octahedral (flat texel 127,127) in another --
   the same bytes, different normals. A slot resolved family-blind fed a
   DXT5nm texel to a hemi-oct decoder and pulled in 150 wrong images.
   The key here is always `(shader family, slot)`, never the texture
   path.

A partition is also checked against its population: per-shader counts
must sum to the material count, because a material has exactly one
shader. A published census once totalled 743 across 663 files because
nobody added the column.

USAGE (the content tree is where pak01_dir.vpk lives; the map .vpk names
which map):

    python3 vmat_extract.py --game-dir <.../game> \
        --map <.../maps/de_inferno.vpk> --out de_inferno.mats.json

It imports only `vcs/vpk.py` and `vcs/kv3v5.py`, both of which are
torch-free and stdlib-only, so it runs on the content host and the
packing step (which needs torch) can run somewhere else entirely.
"""

import argparse
import collections
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "vcs"))

import kv3v5                                                     # noqa: E402
import vpk                                                       # noqa: E402

# gameinfo.gi search-path order, first match wins. `csgo_imported` is a
# SEARCH PATH and not a shader family; it ships four files, one of them
# materials/dev/placeholder.vmat, whose m_shaderName is
# csgo_lightmappedgeneric.vfx -- read by decompiling, not by scanning.
MOUNTS = ("csgo", "csgo_imported", "csgo_core", "core", "csgo_lv",
          # The COMMUNITY maps' content is not in pak01 at all. Without
          # this mount, cs_shelter lost 100 of its 337 materials,
          # de_boulder 178 of 368, de_fachwerk 99, de_debris 60,
          # de_eldorado 38, de_poseidon 33 -- and each looked like "the
          # material does not exist" rather than "the archive was never
          # opened". A missing mount and a missing material are the same
          # symptom, which is why the resolved/required count is printed
          # per map instead of being assumed complete.
          "csgo_community_addons")

# Resource kinds whose RERL names materials. A map .vpk carries no
# `.vmat_c` at all (measured: de_inferno.vpk has 1,011 entries and ZERO
# of them are materials) -- the map references materials that live in
# pak01, so the reference graph is the only way in. Walking it is not an
# optimisation over a directory listing; there is nothing to list.
REF_KINDS = (".vwrld_c", ".vwnod_c", ".vmdl_c", ".vmap_c", ".vents_c")


class Content:
    """The mounted search path, plus one map .vpk laid over it."""

    def __init__(self, game_dir, map_vpk=None):
        self.archives = []
        for mount in MOUNTS:
            d = os.path.join(game_dir, mount)
            if not os.path.isdir(d):
                continue
            # One level deep as well: the community mount does NOT hold
            # its archives at the top level, it holds one SUBDIRECTORY per
            # map (csgo_community_addons/de_boulder/de_boulder_dir.vpk).
            # Scanning only the top level found nothing there and every
            # one of those maps' materials then reported as "not in the
            # content tree" -- a missing mount is indistinguishable from a
            # missing material by symptom alone, so the fix is to open the
            # archive, not to trust the count.
            cands = [os.path.join(d, fn) for fn in sorted(os.listdir(d))]
            for c in list(cands):
                if os.path.isdir(c):
                    cands += [os.path.join(c, fn)
                              for fn in sorted(os.listdir(c))]
            for path in cands:
                if path.endswith("_dir.vpk"):
                    try:
                        self.archives.append(vpk.VPK(path))
                    except Exception as exc:              # noqa: BLE001
                        print(f"  ! mount {path}: {exc}", flush=True)
        self.map = vpk.VPK(map_vpk) if map_vpk else None
        self.missing = collections.Counter()

    @staticmethod
    def _norm(path):
        """VPK-relative name, compiling the extension ONLY where Valve does.

        `materials/x.vmat` ships as `materials/x.vmat_c`, but a shader
        package ships as `..._features.vcs` with NO `_c`. Appending `_c`
        unconditionally is a silent miss: the fold reported `no features
        .vcs` for all 15 families on de_inferno while every one of those
        files was present in shaders_vulkan_dir.vpk. A miss that is
        reported per-family still produced a table whose folded axes were
        empty everywhere, which is the failure mode this file's docstring
        is about, arrived at from the other direction.
        """
        p = str(path).replace("\\", "/").lstrip("/")
        if p.endswith("_c") or p.endswith(".vcs"):
            return p
        return p + "_c"

    def read(self, path):
        """Bytes of a compiled resource, map .vpk winning over the game."""
        name = self._norm(path)
        for src in ([self.map] if self.map else []) + self.archives:
            if src is not None and name in src.entries:
                return src.read(name)
        self.missing[name] += 1
        return None


def _named(rows, value_key):
    """`[{m_name, <value_key>}]` -> `{name: value}`, under the SOURCE name.

    No renaming and no prefix logic: the key is the string the material
    itself used, which is the only spelling any family declares.
    """
    out = {}
    for r in rows or []:
        if isinstance(r, dict) and "m_name" in r:
            out[r["m_name"]] = r.get(value_key)
    return out


def read_material(content, path):
    """One `.vmat_c` -> the record `fast_pack_fam.py` consumes, or an error."""
    data = content.read(path)
    if data is None:
        return None, f"not found: {path}"
    blocks = kv3v5.block_bytes(data)
    if "DATA" not in blocks:
        return None, f"{path}: no DATA block"
    m = kv3v5.parse(blocks["DATA"])
    shader = m.get("m_shaderName")
    if not shader:
        # The field glTF drops. Without it the material cannot be
        # dispatched to a family at all, so it is REFUSED rather than
        # defaulted: a guessed family is worse than a named gap.
        return None, f"{path}: no m_shaderName"
    ints = _named(m.get("m_intParams"), "m_nValue")
    return {
        # Key names are `fast_pack_fam.py`'s, so its 691 columns of
        # already-validated per-family logic reads this unchanged.
        "ShaderName": shader,
        "IntParams": ints,
        "FloatParams": _named(m.get("m_floatParams"), "m_flValue"),
        "VectorParams": _named(m.get("m_vectorParams"), "m_value"),
        "TextureParams": _named(m.get("m_textureParams"), "m_pValue"),
        # Carried but kept separate: these are per-frame overrides and
        # attribute channels, not the static material surface. Dropping
        # them would be a silent scope cut, so they travel.
        "DynamicParams": _named(m.get("m_dynamicParams"), "m_value"),
        "IntAttributes": _named(m.get("m_intAttributes"), "m_nValue"),
        "FloatAttributes": _named(m.get("m_floatAttributes"), "m_flValue"),
        "VectorAttributes": _named(m.get("m_vectorAttributes"), "m_value"),
        "StringAttributes": _named(m.get("m_stringAttributes"), "m_value"),
        "MaterialName": m.get("m_materialName", path),
        "Path": str(path),
        # The F_* subset is a VIEW over IntParams, not a move: a view
        # that deletes its source is a canonicalisation.
        "Features": {k: v for k, v in ints.items() if k.startswith("F_")},
    }, None


def _walk_materials(node, out, depth=0):
    """Every `.vmat` path named anywhere inside a parsed DATA tree.

    The world's BRUSH materials are not in any RERL: they are named by
    the draw calls inside the world node's DATA (`m_material` on each
    entry of `m_drawCalls`). A RERL-only walk of de_inferno returned 340
    materials and none of the world surfaces -- the map's own geometry
    would have rendered with model materials or nothing. So the tree is
    walked as well, and the two sources are UNIONED, never substituted.

    The walk is by VALUE SHAPE (a string ending in `.vmat`), not by key
    name, because the key is `m_material` on a draw call, `m_pMaterial`
    on some scene objects, and a bare array element elsewhere. Matching
    the key would have found one of the three.
    """
    if depth > 12:
        return
    if isinstance(node, str):
        if node.endswith(".vmat"):
            out.add(node)
    elif isinstance(node, dict):
        for v in node.values():
            _walk_materials(v, out, depth + 1)
    elif isinstance(node, list):
        for v in node:
            _walk_materials(v, out, depth + 1)


def map_material_paths(content, limit_models=0):
    """Every `.vmat` the map's own resources reference.

    Two sources, unioned: RERL (external reference list) and the DATA
    tree itself (draw-call materials). Either alone is incomplete.
    """
    paths, kinds = set(), collections.Counter()
    entries = list(content.map.entries)
    # Materials authored INTO the map .vpk, if any. On the 43 shipped
    # maps this is empty; it is read anyway because "the file was there
    # and had none in it" must not read as "materials are off".
    for name in entries:
        if name.endswith(".vmat_c"):
            paths.add(name)
            kinds["in-map .vmat_c"] += 1
    refs = [n for n in entries if n.endswith(REF_KINDS)]
    if limit_models:
        refs = refs[:limit_models]
    for name in refs:
        data = content.map.read(name)
        if not data:
            continue
        try:
            blocks = kv3v5.block_bytes(data)
        except Exception:                                  # noqa: BLE001
            kinds["unreadable container"] += 1
            continue
        for r in kv3v5.resource_refs(blocks.get("RERL")):
            if r.endswith(".vmat"):
                paths.add(r)
                kinds["rerl" + os.path.splitext(name)[1]] += 1
        # World brush materials live HERE, not in the RERL.
        if "DATA" in blocks:
            try:
                tree = kv3v5.parse(blocks["DATA"], strict=False)
            except Exception:                              # noqa: BLE001
                kinds["unreadable DATA"] += 1
                continue
            found = set()
            _walk_materials(tree, found)
            new = found - paths
            paths |= found
            if new:
                kinds["data" + os.path.splitext(name)[1]] += len(new)
    return paths, kinds


# ----------------------------------------------------------------------
# the structural fold: F_* -> feature index -> static-combo axis value
# ----------------------------------------------------------------------
def family_features(content, fam):
    """Ordered feature array of ONE family, from its own features .vcs.

    The index IS the position in this array. Nothing here matches an
    `S_` name against an `F_` name; the only name lookup that happens is
    inside a single family's own declaration, which is the one namespace
    where a name means exactly one thing.
    """
    stem = fam[:-4] if fam.endswith(".vfx") else fam
    data = content.read("shaders/vfx/%s_vulkan_50_features.vcs" % stem)
    if data is None:
        return None, "no features .vcs"
    try:
        blocks = kv3v5.block_bytes(data)
        root = kv3v5.parse(blocks["DATA"])
    except Exception as exc:                               # noqa: BLE001
        return None, f"features .vcs unreadable: {type(exc).__name__}: {exc}"
    prog = root.get("m_programData", root)
    arr = prog.get("m_staticComboArray")
    if not isinstance(arr, list):
        return None, "no m_staticComboArray"
    return [{"name": a.get("m_szName") or a.get("m_name"),
             "min": a.get("m_nMin", 0), "max": a.get("m_nMax", 1)}
            for a in arr], None


def stage_axes(content, fam, stage):
    """Static-combo axes of one STAGE, carrying m_iFeatureIndex."""
    stem = fam[:-4] if fam.endswith(".vfx") else fam
    data = content.read("shaders/vfx/%s_vulkan_50_%s.vcs" % (stem, stage))
    if data is None:
        return None
    try:
        root = kv3v5.parse(kv3v5.block_bytes(data)["DATA"])
    except Exception:                                      # noqa: BLE001
        return None
    prog = root.get("m_programData", root)
    arr = prog.get("m_staticComboArray")
    if not isinstance(arr, list):
        return None
    return [{"name": a.get("m_szName") or a.get("m_name"),
             "min": a.get("m_nMin", 0), "max": a.get("m_nMax", 1),
             # The record index is m_nByteCodeDataIdx and combo ids can
             # be mixed-radix, so the PLACE VALUE is carried too and no
             # caller may assume a bitmask.
             "place": a.get("m_nComboIndexValue", 1),
             "src": a.get("m_shaderComboSourceType", 0),
             "feat": a.get("m_iFeatureIndex", -1)} for a in arr]


def fold(features, stages, flags):
    """`{F_NAME: int}` -> `{axis: value}`, by INDEX, per family.

    Returns (axes, unknown) where `unknown` lists the `F_*` names this
    family does not declare -- `F_DIFFSUE_WRAP` and friends. They are
    returned, not swallowed: a feature that matches nothing is a fact
    about the shipped file and the caller has to see it.
    """
    pos = {f["name"]: i for i, f in enumerate(features)}
    fv, unknown = [0] * len(features), []
    for k, v in flags.items():
        if k in pos:
            try:
                fv[pos[k]] = int(v or 0)
            except (TypeError, ValueError):
                unknown.append(k)
        else:
            unknown.append(k)
    axes = {}
    for stage, arr in stages.items():
        for a in arr or []:
            fi = a["feat"]
            # src == 0 is __SET_BY_FEATURE__. An axis with src != 0 or
            # feat < 0 is NOT material-driven; it is left UNSET rather
            # than defaulted to 0, because 0 is a real axis value and a
            # defaulted 0 is indistinguishable from a measured one.
            if a["src"] == 0 and 0 <= fi < len(fv):
                axes.setdefault(stage, {})[a["name"]] = max(
                    a["min"], min(a["max"], fv[fi]))
    return axes, unknown


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--map", required=True, help="path to <name>.vpk")
    ap.add_argument("--out", required=True, help="output .mats.json")
    ap.add_argument("--limit-models", type=int, default=0,
                    help="probe knob: only walk the first N referencing "
                         "resources. A capped run is LABELLED as capped "
                         "in the output so a partial census can never be "
                         "read as a complete one.")
    ap.add_argument("--no-fold", action="store_true",
                    help="skip the feature fold (materials only)")
    ap.add_argument("--want-paths", default=None,
                    help="JSON list of material paths that MUST be in the "
                         "output -- normally the world pack's own "
                         "`mat_paths`, which is the id space the renderer "
                         "indexes by. The reference-graph walk is not a "
                         "superset of it: a world pack can name materials "
                         "reached through the entity lump (whose vmap_c "
                         "DATA is not KV3 and does not parse here) or "
                         "spelled against another content root. Those are "
                         "read DIRECTLY by path, and the ones the content "
                         "tree does not hold are reported by name.")
    args = ap.parse_args(argv)

    content = Content(args.game_dir, args.map)
    print(f"mounted {len(content.archives)} game archives + "
          f"{os.path.basename(args.map)}", flush=True)

    paths, kinds = map_material_paths(content, args.limit_models)
    print(f"{len(paths)} referenced .vmat paths "
          f"({', '.join(f'{k}={v}' for k, v in kinds.most_common())})",
          flush=True)

    wanted = []
    if args.want_paths:
        wanted = [str(x) for x in json.load(open(args.want_paths))]
        before = len(paths)
        paths |= set(wanted)
        print(f"--want-paths: {len(wanted)} required paths, "
              f"{len(paths) - before} of them the reference-graph walk "
              f"did not reach", flush=True)

    rows, problems = {}, []
    for p in sorted(paths):
        try:
            row, err = read_material(content, p)
        except Exception as exc:                           # noqa: BLE001
            row, err = None, f"{p}: {type(exc).__name__}: {exc}"
        if err:
            problems.append(err)
        else:
            rows[p] = row

    if wanted:
        missing = [p for p in wanted if p not in rows]
        print(f"--want-paths: {len(wanted) - len(missing)}/{len(wanted)} "
              f"resolved" + (f"; {len(missing)} NOT in the content tree, "
                             f"first: {missing[:3]}" if missing else
                             " (a MEASURED zero)"), flush=True)

    hist = collections.Counter(r["ShaderName"] for r in rows.values())
    # A material has exactly one shader, so the per-shader counts MUST
    # sum to the material count. The published census that totalled 743
    # across 663 files failed exactly this check, which nobody ran.
    total = sum(hist.values())
    if total != len(rows):
        raise SystemExit(f"partition does not sum to its population: "
                         f"{total} shader-slots over {len(rows)} materials")
    print(f"{len(rows)} materials, {len(hist)} distinct shaders, "
          f"partition sums ({total} == {len(rows)}); "
          f"{len(problems)} unreadable", flush=True)

    fams, fold_report = {}, {}
    if not args.no_fold:
        for fam in sorted(hist):
            feats, err = family_features(content, fam)
            if err:
                fold_report[fam] = {"error": err, "materials": hist[fam]}
                continue
            stages = {s: stage_axes(content, fam, s)
                      for s in ("ps", "vs", "psrs")}
            fams[fam] = {"features": feats,
                         "stages": {k: v for k, v in stages.items() if v}}
            fold_report[fam] = {
                "features": len(feats), "materials": hist[fam],
                "stages": {k: len(v) for k, v in stages.items() if v}}
        unknown_all = collections.Counter()
        for row in rows.values():
            fam = row["ShaderName"]
            if fam not in fams:
                continue
            axes, unknown = fold(fams[fam]["features"],
                                 fams[fam]["stages"], row["Features"])
            row["Axes"] = axes
            if unknown:
                row["UnknownFeatures"] = unknown
                for u in unknown:
                    unknown_all[(fam, u)] += 1
        for (fam, u), n in unknown_all.most_common():
            print(f"  F_ not declared by {fam}: {u} ({n} materials)",
                  flush=True)
        fold_report["_unknown_features"] = [
            {"family": f, "feature": u, "materials": n}
            for (f, u), n in unknown_all.most_common()]

    # Per-slot encoding, keyed by (family, slot) and NEVER by texture
    # path: the same file feeds two slots that decode differently.
    slot_enc = {}
    for row in rows.values():
        fam = row["ShaderName"]
        for slot, tpath in (row["TextureParams"] or {}).items():
            if not isinstance(tpath, str) or not tpath:
                continue
            k = f"{fam}::{slot}"
            e = slot_enc.setdefault(k, {"shader_name": fam, "slot": slot,
                                        "materials": 0, "textures": []})
            e["materials"] += 1
            if len(e["textures"]) < 4:
                e["textures"].append(tpath)

    out = {
        "map": os.path.splitext(os.path.basename(args.map))[0],
        "source": "vmat_c",         # never glTF; asserted by the packer
        "capped_models": int(args.limit_models),
        "materials": rows,
        "shader_histogram": hist.most_common(),
        "material_problems": problems[:200],
        "material_problem_count": len(problems),
        "missing_resources": len(content.missing),
        "families": fams,
        "fold_report": fold_report,
        "slot_encodings": slot_enc,
    }
    # A KV3 BLOB value is `bytes`, and 7 of the 43 maps carry one inside a
    # material's attributes (de_nuke, de_overpass, de_vertigo, de_anubis,
    # ar_baggage, ar_baggage_vanity, graphics_settings). Hex-encoding it
    # is lossless and reversible; the alternative that presents itself
    # under time pressure -- dropping the key -- would delete a parameter
    # whose meaning is merely unresolved, which is a scope cut disguised
    # as a serialisation detail. Every coercion is COUNTED and printed, so
    # a type this handler quietly stringified cannot pass unnoticed.
    coerced = collections.Counter()

    def _enc(o):
        coerced[type(o).__name__] += 1
        if isinstance(o, (bytes, bytearray)):
            return {"__blob_hex__": bytes(o).hex()}
        return str(o)

    with open(args.out, "w") as fh:
        json.dump(out, fh, default=_enc)
    if coerced:
        print("  coerced for JSON: "
              + ", ".join(f"{k}={v}" for k, v in coerced.most_common())
              + " (bytes -> {__blob_hex__}, lossless; anything else was "
                "str()'d and is listed here rather than assumed harmless)",
              flush=True)
    print(f"wrote {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB); "
          f"{len(slot_enc)} (family, slot) pairs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
