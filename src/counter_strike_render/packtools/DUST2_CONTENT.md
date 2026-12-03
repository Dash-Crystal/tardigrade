# de_dust2 render content: how it was built, from what, and what is still wrong

Built 2026-12-03 on ws-2 (`~/tardigrade-render/wt-dust2/`), delivered to
`ws-2:~/tardigrade-render/content/worlds/de_dust2.*`.

## Game build
Source: CS2 install at `/mnt/steam/steamapps/common/Counter-Strike Global Offensive/game`
on the coordinator's machine, **ClientVersion 2000951, PatchVersion 1.42.0.1**.
Copied to ws-2 (`wt-dust2/game/`): `csgo/maps/de_dust2.vpk`, `csgo/pak01_*.vpk` (548),
`core/pak01_*.vpk`, `csgo_lv/pak01_*.vpk` (the mounts `ash_extract.Content` and
`vmat_extract` open; `csgo_core`/`csgo_imported` do not exist in this build).

**The existing de_inferno content on ws-2 came from build 2000880 (1.41.7.4, ws-1
`~/cs2/game`).** The builds differ in content, not only version: e.g. Inferno's cube
probe SH changed by up to 0.128 between them (placement identical).

## Artifacts (sha256 prefix)
| file | size | sha256 |
|---|---|---|
| de_dust2.pt | 585 MB (4,378,283 verts, 4,531,489 tris, 276 materials, repacked with normals) | e3b473f9f85b03e6 |
| de_dust2.fam_side.pt | 7.4 MB (276 x 694 ext2) | b0e6b04552fbb292 |
| de_dust2.irradiance.npy | 403 MB (8192², fp16) | 602906a041158750 |
| de_dust2.direct_light_shadows.npy | 268 MB (8192², u8x4) | 3f63529c550bbd05 |
| de_dust2.light_environment.json | 4.5 KB | ba0ac7f10e89192e |
| de_dust2.sky_cube.npz | 3.4 MB | 078f8ad3a41ff204 |
| de_dust2.probe_field.npz | 146 MB (43 volumes) | 658a0f2c8c9ce260 |
| de_dust2.cubeprobes.pt | 9 KB (43 probes, SH only) | 3d4ca9b0dda52ecc |

## Commands (ws-2, `wt-dust2/`; venv = shared venv + lz4, pillow, zstandard, imagecodecs)
```
P=.venv/bin/python; M=game/csgo/maps/de_dust2.vpk
$P -I packtools/fam_analysis/vmat_extract.py --game-dir game --map $M --out out/mats/de_dust2.mats.json
$P -I packtools/lightmap_extract.py --map $M --out out/worlds/de_dust2.irradiance.npy --entry lightmaps/irradiance.vtex_c
$P -I packtools/lightmap_extract.py --map $M --out out/worlds/de_dust2.direct_light_shadows.npy --entry lightmaps/direct_light_shadows.vtex_c
$P -I packtools/light_environment_extract.py de_dust2 --game-dir game --out-dir out/sun
$P -I packtools/fam_analysis/cube_extract_vpk.py --map $M --out out/worlds/de_dust2.cubeprobes.pt
$P -I packtools/probe_atlas_build.py --map $M --out out/worlds/de_dust2.probe_field.npz
$P -I packtools/build_all_maps.py --game game --out-dir out/worlds --ash-dir out/ash \
   --mats-dir out/mats --log-dir out/logs --python $PWD/.venv/bin/python --maps de_dust2
```
`build_all_maps` ran ash, pack, sky, fam, repack (irr/shadow/sun already present).
`bc6/libbc6.so` is compiled from the vendored sources: `gcc -O2 -shared -fPIC -o libbc6.so bc6lib.c`.
libmeshoptimizer comes from the `imagecodecs` wheel (`meshopt/meshopt.py` finds it).

## Provenance of out-of-repo pieces (now vendored)
All copied read-only from ws-1 (this user's own working trees).
| vendored file | source on ws-1 | md5 at source | notes |
|---|---|---|---|
| fam_analysis/fast_pack_fam.py | `~/w4main/harness/gpu_render/fam_analysis/` (Aug 9 14:23) | 7200eb618f | newest of 3 lineages; the Inferno fam_side (Aug 9 23:30) postdates it. **Patched** (see below) |
| fam_analysis/vmat_extract.py | same tree | 1329c2a0bd | identical in all 8 ws-1 copies |
| fam_analysis/cube_extract_fam.py | same tree | 6fe19bb163 | needs Source2Viewer-CLI dumps; kept for reference, superseded by cube_extract_vpk.py |
| bc6/bc6.py, bc6/bc6lib.c | same tree | 31be416309, a10b706666 | |
| bc6/bcdec.h | `~/cubework/bc6/` | a3cd62c65b | bcdec v0.97, MIT / Unlicense (third-party, public domain alternative) |

The other packtools (ash_extract, ash_to_world, lightmap_extract, probe_atlas_build,
build_all_maps, light_environment_extract, sky_extract, kv3v5) are byte-identical to
ws-1 `~/packtools` and `~/matchrender/code/.../packtools`.

## Fixes made to get here
1. **`vcs/` shim package.** lightmap_extract, light_environment_extract, sky_extract
   and vmat_extract import `vcs.vpk` / `vcs.kv3v5`; this repo keeps them beside the
   packtools. The shims exec the parent file (vmat_extract puts `vcs/` itself on
   sys.path, so a by-name re-export would import itself).
2. **KV3 node types 26/27** (`kv3v5.py`). Build 2000951's entity lumps use them;
   2000880's do not. Measured: the only strict-parse reading is "zero-width", and the
   same entities' keys in the old lump are 0 (46/46) and 1 (1/1). Without this,
   light_environment_extract (the `sun` stage) fails on every map of the new build.
3. **`fast_pack_fam.py` name collision.** A per-material lambda `_v3` (reassigned at
   loop level) replaced the module's `_v3(d, names, i, default)`, so the shimmer-tint
   columns raised `TypeError` from the second material on. Renamed the lambda `_vec3`.
   This also means the Inferno fam_side was not produced by this exact file (most
   likely an earlier version plus `extend_side_shimmer_tint.py`).
4. **`cube_extract_vpk.py`** (new): cube probe table read from the map VPK (VTEX extra
   data type 5 + entity lump), no Source2Viewer-CLI. **Bit-identical** to the existing
   ws-2 `de_inferno.cubeprobes.pt` when run on the same (2000880) build.

## Verification (torch renderer, ws-2 GPU 1, code at vulkan-backend 072027b)
Replay 19 (Dust2 by callouts + radar fit), player 0 ego camera from the pipeline's own
timeline code; production-style flags (`--preset 3 --lod-weld derived --lod-per-frame
--fam-side --probe-npz --playermodels`), no weapons content. Windows at ticks
31488, 38080, 25272: all render, no refusals. CLASS COVERAGE: vertexlitgeneric 91.3%
of faces (DREW), lightmappedgeneric (DREW), foliage, complex.

## Gaps
- **Black surfaces (the "black walls").** `fam_tex` holds no measured texels: this
  tree has no BC1/3/4/5/7 decoder, so 297 declared slots get neutral sentinels and the
  decal slot's sentinel is layer 4 = all zeros. `csgo_vertexlitgeneric` materials with
  `F_DECAL_BLEND_MODE=1` MULTIPLY albedo by the decal (`stages/58_vertexlit.py:157-163`),
  so albedo x 0 = black. On Dust2 that is 10 materials / **9.26% of all faces**
  (mudbrick tower plaster + edges, shipping crates). On Inferno: 0 materials, which is
  why Inferno never showed it. Same sentinel layout in Inferno's fam_side, so this is
  a lineage property, not this build. **FIXED** (src/vk_render/FIXES.md #6):
  `fast_pack_fam.py --vtex-root` now decodes every declared slot with `bc_decode`
  (297/297 on Dust2) and lists any it cannot; the renderer clears the decal gate for
  a zero sentinel page with a named warning; the Vulkan/C++ vertexlit kernel now ports
  S_DECAL_TEXTURE and S_SELF_ILLUM. Deployed `de_dust2.fam_side.pt` is the decoded
  table (sha256 80bd2be035fea133...); the previous one is kept beside it as
  `de_dust2.fam_side.nodecode.pt` (b0e6b04552fbb292...). Rebuild command:
  `fast_pack_fam.py --vmats out/mats/de_dust2.mats.json --align out/worlds/de_dust2.pt
  --out de_dust2.fam_side.pt --vtex-root out/ash/de_dust2.ash/textures`.
  The B-site white flag triangles were the same gap (undecoded textures on a WHITE
  sentinel) and are textured now.
- ext2 lacks 21 csgo_customglove columns (`gl_tint5..8_*`, `gl_tint*_a`,
  `gl_tintid_texel`) that Inferno's table has; only required under NONWORLD (character
  shaders, off in production). No ws-1 file produces them.
- No `weapons/`/`vm/` content (separate task).
- Third-person cameras (gow/sm64/ac) for Dust2 replays were not generated.
