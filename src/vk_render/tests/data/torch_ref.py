"""Run individual torch stage functions outside the renderer (diagnostics).

`build_ns(fn_names, G)` extracts the named top-level function definitions
(and, transitively, every top-level function / simple module constant they
reference) from src/counter_strike_render/stages/*.py and execs them into a
namespace seeded with `G` (dump globals as CUDA tensors, `args` from
args_json).  Lets a diagnostic run e.g. torch's water_fancy_shade on dumped
inputs with extra prints, to locate a per-pixel divergence.
"""
import ast
import builtins
import glob
import json
import math
import os
import types

import numpy as np

STAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                      "counter_strike_render", "stages")


def _index():
    defs, consts = {}, {}
    for f in sorted(glob.glob(os.path.join(STAGES, "*.py"))):
        src = open(f).read()
        try:
            t = ast.parse(src)
        except SyntaxError:
            continue
        for n in t.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for al in n.names:
                    consts.setdefault(al.asname or al.name.split(".")[0],
                                      ast.get_source_segment(src, n))
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs.setdefault(n.name, ast.get_source_segment(src, n))
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 \
                    and isinstance(n.targets[0], ast.Name):
                consts.setdefault(n.targets[0].id, ast.get_source_segment(src, n))
    return defs, consts


def _free(src):
    t = ast.parse(src)
    stored = {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    stored |= {n.arg for n in ast.walk(t) if isinstance(n, ast.arg)}
    loads = {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    glob_ = {g for n in ast.walk(t) if isinstance(n, ast.Global) for g in n.names}
    return (loads - stored - set(dir(builtins))) | glob_


def build_ns(fn_names, G, device="cuda", override=None):
    import sys
    import torch
    src_root = os.path.abspath(os.path.join(STAGES, "..", ".."))
    if src_root not in sys.path:
        sys.path.append(src_root)
    defs, consts = _index()
    ns = {"torch": torch, "math": math, "np": np, "device": torch.device(device),
          "F": torch.nn.functional}
    for k, v in G.items():
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiub" and v.ndim > 0:
            t = torch.from_numpy(np.ascontiguousarray(v)).to(device)
            if v.dtype.kind in "iu" and k.startswith(("T_", "MAT_NRM", "MAT_AO", "MAT_FAM")):
                t = t.long()
            ns[k] = t
        elif isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype.kind in "fiu":
            ns[k] = v.item()
        else:
            ns[k] = v
    a = json.loads(str(G["args_json"]))
    ns["args"] = types.SimpleNamespace(**a)
    if "EXT2_NAMES" in G:
        ns["EXT2"] = {str(n): int(c) for n, c in zip(G["EXT2_NAMES"], G["EXT2_COLS"])}
    ns.update(override or {})
    todo, done = list(fn_names), set()
    order = []
    while todo:
        n = todo.pop()
        if n in done or (n in ns and n not in fn_names):
            continue
        done.add(n)
        src = defs.get(n) or consts.get(n)
        if src is None:
            continue
        order.append(src)
        todo.extend(_free(src))
    unresolved = set()
    for src in order:
        unresolved |= {n for n in _free(src) if n not in ns and n not in defs
                       and n not in consts}
    for n in sorted(unresolved):            # runtime globals, None in production
        ns[n] = None
    if unresolved:
        print("torch_ref: unresolved -> None:", sorted(unresolved))
    for src in reversed(order):
        try:
            exec(src, ns)
        except Exception as e:                      # constant needing runtime
            print("torch_ref: skip", src.split("\n")[0][:70], "->", e)
    return ns
