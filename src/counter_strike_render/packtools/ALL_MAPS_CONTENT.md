# World content for every map the replays use

Built 2026-12-03. Per-replay map assignment: `src/vk_render/REPLAY_MAPS.md`.

## Game build — and why not the newer one
Source: ws-1 `~/cs2/game`, **CS2 ClientVersion 2000880 (1.41.7.4)** — the same build as
the existing de_inferno content, the player models and the 48-pose GT screenshots.
The intended source, the coordinator machine's install at
`/mnt/steam/steamapps/common/Counter-Strike Global Offensive/game` (2000951), was
unreadable during this work: every directory read under `/mnt/steam` (ext4 on
`/dev/mapper/a`) returned `Input/output error`. de_dust2 (built earlier from 2000951)
and de_inferno (2000880) were left as deployed.

## Built and deployed
To `ws-2:~/tardigrade-render/content/worlds/` and `ws-1:~/tardigrade-render-vk/content/worlds/`
(8 files per map: `.pt`, `.fam_side.pt`, `.irradiance.npy`, `.direct_light_shadows.npy`,
`.light_environment.json`, `.sky_cube.npz`, `.probe_field.npz`, `.cubeprobes.pt`).

| map | size | vertices | triangles | materials | family images (all decoded) | replays |
|---|---|---|---|---|---|---|
| de_train | 1.9 GB | 7,723,745 | 7,577,251 | 480 | 64 | 23 |
| de_vertigo | 1.1 GB | 2,132,474 | 1,902,225 | 171 | 135 | 20 |
| de_nuke | 1.3 GB | 3,098,943 | 2,600,853 | 265 | 69 | 18 |
| de_ancient | 1.9 GB | 7,568,370 | 9,182,278 | 192 | 34 | 12 |
| de_anubis | 1.6 GB | 3,870,481 | 3,642,967 | 268 | 292 | 10 |
| cs_office | 1.1 GB | 1,054,212 | 909,307 | 230 | 195 | 10 |
| cs_italy | 1.5 GB | 5,762,159 | 5,894,024 | 300 | 54 | 4 |
| de_mirage | 1.1 GB | 1,462,019 | 1,215,764 | 339 | 236 | 3 |
| de_overpass | 1.5 GB | 4,694,422 | 3,866,077 | 401 | 104 | 3 |
| de_eldorado | 1.6 GB | 6,062,157 | 7,321,098 | 191 | 75 | 0 (built as a candidate; no replay fits it) |

Every declared family-texture image decoded (`fam_tex_undecoded` empty on every map).
de_mirage is new from 2000880 here; the old ws-1 copy in `~/matchrender/assets/` was not
touched. `content/map_places.json` (both hosts) is the place table `src/map_identity.py`
reads (`packtools/extract_map_places.py`).

## Recipe (ws-1, `~/tardigrade-render-vk/allmaps/`)
venv: uv Python 3.12 + torch (cu130) + numpy, lz4, zstandard, pillow, imagecodecs (its
wheel ships libmeshoptimizer); `packtools/bc6/libbc6.so` from `gcc -O2 -shared -fPIC`.
Per map (`build_map.sh`, same steps as DUST2_CONTENT.md):
```
P=.venv/bin/python; G=~/cs2/game; M=$G/csgo/maps/$m.vpk
$P -I packtools/fam_analysis/vmat_extract.py --game-dir $G --map $M --out out/mats/$m.mats.json
$P -I packtools/lightmap_extract.py --map $M --out out/worlds/$m.irradiance.npy --entry lightmaps/irradiance.vtex_c
$P -I packtools/lightmap_extract.py --map $M --out out/worlds/$m.direct_light_shadows.npy --entry lightmaps/direct_light_shadows.vtex_c
$P -I packtools/light_environment_extract.py $m --game-dir $G --out-dir out/sun   # -> copy .json to out/worlds
$P -I packtools/fam_analysis/cube_extract_vpk.py --map $M --out out/worlds/$m.cubeprobes.pt
$P -I packtools/probe_atlas_build.py --map $M --out out/worlds/$m.probe_field.npz
$P -I packtools/build_all_maps.py --game $G --out-dir out/worlds --ash-dir out/ash \
   --mats-dir out/mats --log-dir out/logs --python $P --maps $m
```
**Required fix for 4 maps** (de_nuke, de_ancient, de_anubis, de_overpass): the material
reference-graph walk misses one shared-pak material each (e.g.
`materials/effects/smoke/lightshaft_001.vmat`), and the fam stage then correctly refuses
("Row i must BE material i"). Re-run `vmat_extract.py` with `--want-paths` = the pack's own
`mat_paths` (dumped to JSON), then `build_all_maps.py` again (it resumes at fam + repack).
All 4 then resolve every path ("a MEASURED zero" missing). Build time: ~20–30 s per map
on 32 cores.

## Verification (ws-1, production flags via `--content-root ../content --map <map>`)
One replay per map, 9 frames where player 0 is alive (`allmaps/verify_map.sh`: pipeline
gen code for cameras/playermodels/weapon map, torch render, then the same window with
`--backend vulkan --vk-check`). No content-root refusals on any map; all 10 families
resolved (incl. weapons/vm/pm_bundles). Images: scratchpad `allmaps/img/mont{1,2,3}.png`.

| map | replay | ticks | near-black px | `--vk-check` |
|---|---|---|---|---|
| cs_italy | 212 | 7436–7453 | ≤0.01% | 9/9 pass, lod/culling equal |
| cs_office | 100 | 15162–15179 | 0.26–2.0% (dark garage interior) | 9/9 pass, first diff None |
| de_ancient | 109 | 24282–24299 | 0.02% | 9/9 pass (needs `--batch 1` under --vk-check: 9.2 M tris, torch+vk in one process OOMs at batch 2) |
| de_anubis | 105 | 9316–9333 | 0.01% | 9/9 pass, first diff None |
| de_mirage | 2 | 25418–25435 | 0.01% | 9/9 pass, first diff None |
| de_nuke | 118 | 22336–22353 | 0.3–0.4% | 9/9 pass, first diff None |
| de_overpass | 151 | 39066–39083 | ≤0.11% | 9/9 pass, first diff None |
| de_train | 143 | 20244–20261 | 0.00% | 9/9 pass, first diff None |
| de_vertigo | 128 | 33260–33277 | 0.35–0.68% | 9/9 pass, first diff pre_blur_u8 (players) |

Every frame looked at shows plausibly lit, textured walls/floors/sky; no black or garbled
surfaces. Families drawn are all ones already ported and validated on Inferno/Dust2.

**Two shader families are NOT implemented** (builder or renderer): their materials are
routed by `fast_pack_fam.py` to the engine fallback `csgo_imported/dev_placeholder.vmat`
and shaded through the lightmappedgeneric path, an approximation:
- `csgo_simple_2way_blend.vfx` — cs_italy 2, de_overpass 8, de_anubis 1, cs_office 1
  materials (blended cobblestone/brick/sandstone/crate). Draws 117 k px over 9 Italy
  frames, 44 k px over 9 Overpass frames.
- `csgo_unlitgeneric.vfx` — de_ancient 1 (waterfall cascades), de_mirage 2 (lit window
  backings), de_anubis 1.
Both need a torch implementation and a Vulkan port before those surfaces are faithful.

## Gaps
- **27 replays are UNIDENTIFIED** — their maps are not in build 2000880: 13 whose callouts
  include `CTBar`, `Foyer`, `Warehouse`, `BackEntrance`; 1 with `SeaCliff`, `PopDog`,
  `DoubleDoors`, `Upper/LowerCatwalks` (none of these names exist in any map's
  `env_cs_place` set); 13 with no callouts at all. Their positions stand on no built map's
  floors (best floor fit 0.37–0.47, vs 0.54–1.0 for identified replays). **Checked
  against 2000951 too (after the drive was remounted): not there either.** Its maps
  (`allmaps/map_places_2000951.json`) add only `de_cbble` and `rush_001`; neither's callouts
  or overview square fits any of the 27 (details and the three replay groups in
  `src/vk_render/REPLAY_MAPS.md`). Nothing was copied from or built from 2000951 for this.
- de_eldorado has no cube probes: `cube_extract_vpk.py` fails (`bc6.VTex` expects an
  extra-data block 4 its cubemap texture lacks). Production does not read cube probes.
- The `de_ancient_night` variant is indistinguishable from `de_ancient` (identical place
  names and overview calibration); replays are assigned to `de_ancient`.

## Engine material colour (`fam_analysis/colour_graft.py`, `src/vk_render/FIXES.md` #9)
- The world packs built above carry NO per-layer colour matrices, tint masks or model-tint
  gates. `colour_graft.py --game ~/cs2/game --map M --pack content/worlds/M.pt --out COPY
  --libdir DIR` (DIR: build 2000880's `libmaterialsystem2.so` + `libtier0.so`) writes a
  copy with the `ecc_*` tables and the real tint-mask pages (height `.g`). It needs the
  pak01 chunks holding each material's .vmat_c and its colour/height textures:
  `--list-chunks` prints them (run it twice: the first pass lists missing vmat chunks, the
  second the texture chunks); copy only those from ws-1.
- **Only `csgo_environment` / `csgo_environment_blend` materials are graded** (the chain
  is derived from those two shaders). de_inferno: 217 graded. de_dust2 and de_mirage:
  1 each (they use `csgo_lightmappedgeneric` / `csgo_vertexlitgeneric`, whose chains are
  NOT derived yet; their `g_flModelTintAmount` is 1.0 on 228/229 dust2 materials, so
  instance model tint matters there). Other maps: run `--list-chunks` + the graft and
  read the `{'env': .., 'blend': ..}` count it prints.
- Not in any pack: the world meshes' COLOR_0 vertex stream (csgo_environment's
  `g_vColorTint x mix(1, COLOR_0.rgb, COLOR_0.a)` term); needs a geometry re-extraction.
