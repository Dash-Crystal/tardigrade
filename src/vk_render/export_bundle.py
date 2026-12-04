"""Scene-bundle writer/reader for the native driver (CONTRACT.md "Native driver").

The renderer side (stages/82_vk_export.py) walks the batch schedule and calls
the same per-frame decision functions as a real render; this module holds
everything that does not need the renderer namespace:

  * `BundleWriter`  -- npy conversion (int64 -> int32, bool -> uint8,
    float64 -> float32 unless asked to keep it, C-contiguous little-endian),
    the array table, a value-tree serializer for namespace globals, the
    manifest writer. Output is byte-deterministic (no timestamps, sorted
    nothing that is not already ordered, `np.save` headers are stable).
  * `pass_reads(module_path)` -- the keys a pass module reads from the
    renderer namespace (`ns`) and from `args`, by scanning its source for the
    access idioms the modules use. A module may also declare
    `NS_READS = (...)` / `ARGS_READS = (...)` at top level; those are taken
    verbatim (the hook for passes_surf.py / passes_frame.py).
  * `load_bundle(dir)` -- reader for tests and tools (memory-mapped arrays).
  * `check_keys(bundle)` -- every key each pass module reads is covered:
    a static global (possibly recorded as null = absent in this run), an
    `args` value, a per-frame record replacing a decision function, or a
    per-batch state / AOV name produced by an earlier pass.

Layout (all paths relative to the bundle dir):
  manifest.json          schema vkr/scene-bundle/v1 (see build_manifest docs)
  static/*.npy           uploaded once
  frames/*.npy           leading dim F = rendered frames, schedule order
  sched/*.npy            ragged tables (calls, chunks, visible face ranges,
                         player draws/instances, HUD pixels), CSR-indexed
                         from frames/ or from sched/chunks
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re

import numpy as np

SCHEMA = "vkr/scene-bundle/v1"
GROUPS = ("static", "frames", "sched")
PASS_MODULES = ("passes_frame", "passes_geom", "passes_surf", "passes_light",
                "passes_players")
_HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------- conversion ----
def to_np(x, keep_f64=False):
    """torch / numpy / python value -> numpy in bundle dtype rules."""
    if hasattr(x, "detach"):                       # torch tensor
        x = x.detach()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.cpu().numpy()
    a = np.asarray(x)
    if a.dtype == np.bool_:
        a = a.astype(np.uint8)
    elif a.dtype.kind in "iu" and a.dtype.itemsize == 8:
        if a.size:
            lo, hi = int(a.min()), int(a.max())
            if a.dtype.kind == "i" and (lo < -2**31 or hi >= 2**31):
                raise OverflowError(f"int64 array out of int32 range "
                                    f"[{lo}, {hi}]")
            if a.dtype.kind == "u" and hi >= 2**32:
                raise OverflowError(f"uint64 array out of uint32 range ({hi})")
        a = a.astype(np.int32 if a.dtype.kind == "i" else np.uint32)
    elif a.dtype.kind in "iu" and a.dtype.itemsize < 4 and a.dtype != np.uint8 \
            and a.dtype != np.int8:
        a = a.astype(np.int32 if a.dtype.kind == "i" else np.uint32)
    elif a.dtype == np.float64 and not keep_f64:
        a = a.astype(np.float32)
    elif a.dtype.kind not in "iuf":
        raise TypeError(f"unsupported dtype {a.dtype} for a bundle array")
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(a)


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(name))
    return s or "_"


def _is_tensor(v):
    return hasattr(v, "detach") and hasattr(v, "dtype") and hasattr(v, "shape")


class BundleWriter:
    """Writes arrays into static/ frames/ sched/ and keeps the array table."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        for g in GROUPS:
            os.makedirs(os.path.join(self.root, g), exist_ok=True)
        self.table = {}                 # rel path -> {dtype, shape, bytes}
        self._alias = {}                # tensor identity -> rel path
        self.nbytes = 0

    def put(self, group, name, value, keep_f64=False, note=None):
        assert group in GROUPS, group
        rel = f"{group}/{_safe(name)}.npy"
        if rel in self.table:
            raise KeyError(f"bundle array {rel} written twice")
        a = to_np(value, keep_f64=keep_f64)
        path = os.path.join(self.root, rel)
        with open(path, "wb") as fh:
            np.save(fh, a, allow_pickle=False)
        ent = {"dtype": a.dtype.str, "shape": list(a.shape),
               "bytes": int(a.nbytes)}
        if note:
            ent["note"] = note
        self.table[rel] = ent
        self.nbytes += int(a.nbytes)
        return rel

    # -- namespace value trees ---------------------------------------------
    def tree(self, group, name, v, _depth=0):
        """Serialize a namespace value. Returns a JSON-able descriptor:
        null | scalar | {"array": rel, dtype, shape} | {"list": [...]} |
        {"dict": {k: ...}} | {"callable": qualname} | {"opaque": type}.
        Arrays are deduplicated by tensor storage identity ({"array": rel,
        "alias": true} for a repeat)."""
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            f = float(v)
            return f if np.isfinite(f) else {"float": str(f)}
        if _is_tensor(v) or isinstance(v, np.ndarray):
            if isinstance(v, np.ndarray) and v.dtype == object:
                return {"opaque": "object ndarray"}
            if isinstance(v, np.ndarray) and v.dtype.kind in "US":
                return {"strings": [str(s) for s in v.reshape(-1).tolist()],
                        "shape": list(v.shape)}
            if _is_tensor(v):
                key = ("t", int(v.data_ptr()), tuple(v.shape),
                       tuple(v.stride()), str(v.dtype)) if v.numel() else None
            else:
                key = ("n", v.__array_interface__["data"][0], v.shape,
                       v.strides, v.dtype.str) if v.size else None
            if key is not None and key in self._alias:
                rel = self._alias[key]
                return {"array": rel, "alias": True,
                        **{k: self.table[rel][k] for k in ("dtype", "shape")}}
            a = to_np(v)
            if a.ndim == 0:
                return {"scalar": a.item(), "dtype": a.dtype.str}
            rel = self.put(group, name, a)
            if key is not None:
                self._alias[key] = rel
            return {"array": rel, "dtype": self.table[rel]["dtype"],
                    "shape": self.table[rel]["shape"]}
        if _depth > 6:
            return {"opaque": f"{type(v).__name__} (nesting > 6)"}
        if isinstance(v, (list, tuple)):
            return {"list": [self.tree(group, f"{name}.{i}", x, _depth + 1)
                             for i, x in enumerate(v)]}
        if isinstance(v, dict):
            return {"dict": {str(k): self.tree(group, f"{name}.{k}", x,
                                               _depth + 1)
                             for k, x in v.items()}}
        if isinstance(v, (set, frozenset)):
            try:
                items = sorted(v)
            except TypeError:
                items = sorted(v, key=repr)
            return {"set": [self.tree(group, f"{name}.{i}", x, _depth + 1)
                            for i, x in enumerate(items)]}
        if callable(v):
            return {"callable": getattr(v, "__qualname__", type(v).__name__)}
        return {"opaque": type(v).__name__}

    def write_manifest(self, manifest):
        manifest = dict(manifest)
        manifest["arrays"] = {k: self.table[k] for k in sorted(self.table)}
        path = os.path.join(self.root, "manifest.json")
        with open(path, "w") as fh:
            json.dump(manifest, fh, indent=1, sort_keys=False,
                      default=_json_default)
            fh.write("\n")
        return path


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if _is_tensor(o):
        return o.detach().cpu().tolist()
    return str(o)


def args_json(args):
    """vars(args) as JSON-safe values (the resolved flags, all of them)."""
    out = {}
    for k, v in sorted(vars(args).items()):
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = (list(v) if isinstance(v, (tuple, set)) else str(v))
    return out


# ------------------------------------------------------- pass key scan ----
_NS_PATTERNS = (
    r"_g\(st,\s*\"(\w+)\"",                   # passes_geom: st, then ns
    r"\.(?:g|gnp|gf|gi)\(\"(\w+)\"",          # passes_light LightEnv
    r"\bns\[\"(\w+)\"\]", r"\bns\.get\(\"(\w+)\"",
    r"\bG\[\"(\w+)\"\]", r"\bG\.get\(\"(\w+)\"",
    r"_ns\(\w*,?\s*\"(\w+)\"",
)
_ARGS_PATTERNS = (
    r"_flag\(st,\s*\"(\w+)\"",
    r"\bargs\.([a-z_][a-z0-9_]*)",
)


def module_path(name):
    return os.path.join(_HERE, f"{name}.py")


def pass_reads(path):
    """(ns_keys, args_keys, passes, literals) a pass module reads /
    registers.
    `passes` = VK_PASSES entries it fills (module-level *_PASSES tuples and
    `VK_PASSES["x"] = ...` assignments)."""
    src = open(path).read()
    ns, ar = set(), set()
    for p in _NS_PATTERNS:
        ns.update(m for m in re.findall(p, src) if not m.endswith("_"))
    for p in _ARGS_PATTERNS:
        ar.update(re.findall(p, src))
    # names passed through helpers (_tab(env, "T_X", M), ttab_buf(env,
    # ("T_A", ...)), fam_id(env, "FAM_X", ..), self._attr(.., "VS_VNRM", ..)):
    # every UPPER_CASE string literal. Exported only when the namespace
    # holds it (pass_reads()[...]["literals"]), never required by the check.
    lit = {m for m in re.findall(r"\"(_?[A-Z][A-Z0-9_]*[A-Z0-9])\"", src)
           if not m.endswith("_PASSES") and not m.startswith("VK_")}
    passes = []
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if not isinstance(t, ast.Name):
                    continue
                vals = _const_strs(node.value)
                if t.id.endswith("_PASSES") and vals:
                    passes += vals
                elif t.id == "NS_READS" and vals:
                    ns.update(vals)
                elif t.id == "ARGS_READS" and vals:
                    ar.update(vals)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                        and t.value.id == "VK_PASSES"
                        and isinstance(t.slice, ast.Constant)
                        and isinstance(t.slice.value, str)):
                    passes.append(t.slice.value)
    seen = []
    for p in passes:
        if p not in seen:
            seen.append(p)
    return sorted(ns), sorted(ar), seen, sorted(lit - ns)


def _const_strs(v):
    if isinstance(v, (ast.Tuple, ast.List)) and v.elts and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str)
            for e in v.elts):
        return [e.value for e in v.elts]
    return None


def pass_inserts():
    """{entry: after} for registry entries the pass modules ADD at register()
    time (module-level `INSERT_AFTER = {...}` literals, read statically)."""
    out = {}
    for m in PASS_MODULES:
        p = module_path(m)
        if not os.path.exists(p):
            continue
        for node in ast.parse(open(p).read()).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "INSERT_AFTER"):
                out.update(ast.literal_eval(node.value))
    return out


def pipeline_order(names):
    """VK_PASSES order as it is AFTER every module's register(): `names` (the
    stage's declared registry) with pass_inserts() applied the way
    passes_surf.insert_entries does."""
    order = list(names)
    for name, after in pass_inserts().items():
        if name in order:
            continue
        order.insert(order.index(after) + 1 if after in order
                     else len(order), name)
    return order


def all_pass_reads():
    """{module: {"ns": [...], "args": [...], "passes": [...]}} for the pass
    modules present in this checkout."""
    out = {}
    for m in PASS_MODULES:
        p = module_path(m)
        if os.path.exists(p):
            ns, ar, ps, lit = pass_reads(p)
            out[m] = {"ns": ns, "args": ar, "passes": ps, "literals": lit}
    return out


def aov_names():
    """Every AOV / state name listed in AOVS.md tables (first column)."""
    p = os.path.join(_HERE, "AOVS.md")
    names = set()
    if not os.path.exists(p):
        return names
    skip = False
    for line in open(p):
        if line.startswith("#"):
            skip = "globals" in line        # the globals.npz table = ns names
            continue
        if skip or not line.startswith("|"):
            continue
        cell = line.split("|")[1]
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cell):
            names.add(tok)
    return names


# Per-batch state keys the pass modules exchange that are not AOV names
# (the driver's own keys, CONTRACT.md / 81_vk_backend.py).
STATE_KEYS = {"ctx", "mvp", "eye", "fwd", "tsec", "aov", "aov_on", "check",
              "dims", "frame", "wpos_torch", "lm_attr_used", "fg_f",
              "pre_blur_u8", "post_encode_u8", "post_blur_u8", "zfc",
              "scene_rgb", "hdr", "composed", "depth_o", "fg_o", "zl_o",
              "uv_rast_o", "alb_b", "w_eff", "unlit", "vpos_attr"}


# -------------------------------------------------------------- reader ----
class Bundle:
    def __init__(self, root, mmap=True):
        self.root = os.path.abspath(root)
        with open(os.path.join(self.root, "manifest.json")) as fh:
            self.manifest = json.load(fh)
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError(f"{root}: schema {self.manifest.get('schema')!r}"
                             f" != {SCHEMA!r}")
        self._mmap = "r" if mmap else None
        self._cache = {}

    def array(self, rel):
        if not rel.endswith(".npy"):
            rel = rel + ".npy"
        a = self._cache.get(rel)
        if a is None:
            a = np.load(os.path.join(self.root, rel), mmap_mode=self._mmap,
                        allow_pickle=False)
            self._cache[rel] = a
        return a

    def frames(self, name):
        return self.array(f"frames/{name}")

    def sched(self, name):
        return self.array(f"sched/{name}")

    def static(self, name):
        return self.array(f"static/{name}")

    @property
    def n_frames(self):
        return int(self.manifest["frames"]["count"])

    def global_value(self, name):
        """Resolve a namespace global's descriptor into python/numpy."""
        return self._resolve(self.manifest["globals"][name])

    def _resolve(self, d):
        if isinstance(d, dict):
            if "array" in d:
                return self.array(d["array"])
            if "scalar" in d:
                return np.array(d["scalar"], dtype=d["dtype"])[()]
            if "list" in d:
                return [self._resolve(x) for x in d["list"]]
            if "set" in d:
                return [self._resolve(x) for x in d["set"]]
            if "dict" in d:
                return {k: self._resolve(x) for k, x in d["dict"].items()}
            if "strings" in d:
                return np.array(d["strings"]).reshape(d["shape"])
            if "float" in d:
                return float(d["float"])
            return d
        return d

    def visible_faces(self, chunk):
        """Global face ids (into static/LOD_FACES) of inner chunk `chunk`,
        in the order render_window concatenates them."""
        ch = self.sched("chunks")[chunk]
        r = self.sched("vis_ranges")[int(ch[3]):int(ch[3]) + int(ch[4])]
        if not len(r):
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(b, b + n, dtype=np.int64)
                               for b, n in r.tolist()])

    def files_sha1(self):
        """{rel: sha1} over every file (determinism checks)."""
        out = {}
        for dp, _dn, fn in os.walk(self.root):
            for f in fn:
                p = os.path.join(dp, f)
                h = hashlib.sha1()
                with open(p, "rb") as fh:
                    for blk in iter(lambda: fh.read(1 << 22), b""):
                        h.update(blk)
                out[os.path.relpath(p, self.root)] = h.hexdigest()
        return dict(sorted(out.items()))


def load_bundle(root, mmap=True):
    return Bundle(root, mmap=mmap)


def check_keys(bundle, reads=None):
    """Keys some pass module reads that the bundle does not cover.
    Returns {module: {"ns": [...], "args": [...]}} (empty dicts = all
    covered). Covered = recorded in manifest globals (null allowed: absent
    in this run, as in the namespace), replaced by a per-frame decision
    record (manifest["decisions"]), a pass state / AOV name, or an args
    key in manifest["args"]."""
    m = bundle.manifest if isinstance(bundle, Bundle) else bundle
    reads = reads or m.get("pass_reads") or all_pass_reads()
    have_ns = set(m.get("globals", {})) | set(m.get("decisions", {}))
    state = STATE_KEYS | aov_names()
    have_args = set(m.get("args", {}))
    out = {}
    for mod, r in reads.items():
        miss_ns = [k for k in r["ns"] if k not in have_ns and k not in state]
        miss_a = [k for k in r["args"] if k not in have_args]
        if miss_ns or miss_a:
            out[mod] = {"ns": miss_ns, "args": miss_a}
    return out


def player_vertices(bundle, frame, draw_kind="team", name=None,
                    what="pos"):
    """Rebuild the placed (nslots*nv, 3) vertex array of one draw for one
    frame from the bundle (pose + instance), with torch's float32 op order
    (pm_place_batch / pm_rotate_dirs_batch, 29_part.py:455-483):
        r0 = a2*s + a0*c ; r2 = a2*c - a0*s
        pos = ((r0 + y)*S, (a1 + z)*S, (r2 + x)*S) ; dirs = (r0, a1, r2)
    Slots without an instance are zero. Returns {draw_index: array}."""
    m = bundle.manifest
    pm = m["players"]
    if pm.get("mode") == "gpu-skin":
        raise ValueError(
            "player_vertices needs the CPU pose stacks; this bundle is "
            "GPU-skinned (players.mode gpu-skin). Re-export with "
            "--export-pose-stacks to verify placement against torch; the "
            "GPU skinning itself is checked by tools/skin_check.py.")
    S = np.float32(pm["S"])
    F = bundle.frames("row").shape[0]
    assert 0 <= frame < F
    call = int(bundle.frames("call")[frame])
    draws = bundle.sched("pm_draws")
    ib = int(bundle.frames("pm_inst_begin")[frame])
    ic = int(bundle.frames("pm_inst_count")[frame])
    inst_i = bundle.sched("pm_inst_i")[ib:ib + ic]
    inst_f = bundle.sched("pm_inst_f")[ib:ib + ic]
    out = {}
    for d in np.nonzero(draws[:, 0] == call)[0].tolist():
        kind, bi, nslots = (int(draws[d, 1]), int(draws[d, 2]),
                            int(draws[d, 3]))
        bmeta = pm["bundles"][bi]
        if (draw_kind is not None and bmeta["kind"] != draw_kind) or \
                (name is not None and bmeta["name"] != name):
            continue
        poses = bundle.array(bmeta["poses"][what])
        nv = poses.shape[1]
        o = np.zeros((nslots, nv, 3), np.float32)
        for row_i, row_f in zip(inst_i, inst_f):
            if int(row_i[1]) != d:
                continue
            slot, pid = int(row_i[2]), int(row_i[3])
            c, s, x, y, z = (np.float32(v) for v in row_f[:5])
            src = poses[pid]
            a0, a1, a2 = src[:, 0], src[:, 1], src[:, 2]
            r0 = (a2 * s).astype(np.float32) + (a0 * c).astype(np.float32)
            r2 = (a2 * c).astype(np.float32) - (a0 * s).astype(np.float32)
            if what == "pos":
                o[slot, :, 0] = (r0 + y) * S
                o[slot, :, 1] = (a1 + z) * S
                o[slot, :, 2] = (r2 + x) * S
            else:
                o[slot, :, 0] = r0
                o[slot, :, 1] = a1
                o[slot, :, 2] = r2
        out[d] = o.reshape(nslots * nv, 3)
    return out
