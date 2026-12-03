#!/usr/bin/env python3
"""Graft DECODED family texels onto an existing fam_side table.

    graft_fam_tex.py --base OLD.fam_side.pt --texels NEW.fam_side.pt --out OUT.pt

WHY. A deployed fam_side can come from an older fast_pack_fam lineage
(de_inferno's carries 21 csgo_customglove columns the vendored builder does
not emit, and 4 secondary-UV columns differ on 11 materials). Rebuilding it
wholesale to get decoded texels would ALSO move those columns, so a render
diff could not say which change did what. This takes every column from
--base and ONLY the texture side from --texels (a table built by the
current fast_pack_fam.py with --vtex-root): `fam_tex`, every `t_*` row
index into it, and the `fam_tex_*` metadata. The two must be aligned to
the same pack (same material count and the same `fam_id`); anything else
is refused rather than silently remapped.
"""
import argparse

import torch

TEXEL_KEYS_PREFIX = ("t_", "fam_tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--texels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    tex = torch.load(a.texels, map_location="cpu", weights_only=False)
    if base["fam_id"].shape != tex["fam_id"].shape or \
            not bool((base["fam_id"] == tex["fam_id"]).all()):
        raise SystemExit("REFUSED: --base and --texels are not aligned to the "
                         "same pack (fam_id differs); rebuild --texels with "
                         "--align <the base's pack>.")
    if not tex.get("fam_tex_measured"):
        raise SystemExit("REFUSED: --texels carries no decoded texels "
                         "(fam_tex_measured is False); build it with "
                         "--vtex-root.")
    out = dict(base)
    moved = sorted(k for k in tex if k.startswith(TEXEL_KEYS_PREFIX))
    missing = [k for k in base if k.startswith("t_") and k not in tex]
    if missing:
        raise SystemExit(f"REFUSED: --texels lacks texture columns the base "
                         f"has: {missing[:8]}")
    for k in moved:
        out[k] = tex[k]
    out["fam_tex_grafted_from"] = {"base": a.base, "texels": a.texels,
                                   "keys": moved}
    torch.save(out, a.out)
    print(f"wrote {a.out}: {len(moved)} texture keys from {a.texels}, "
          f"everything else from {a.base}; fam_tex "
          f"{tuple(base['fam_tex'].shape)} -> {tuple(tex['fam_tex'].shape)}")


if __name__ == "__main__":
    main()
