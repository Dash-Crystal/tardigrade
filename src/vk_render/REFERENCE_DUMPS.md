# Production-flag AOV reference dumps (Inferno, p0, 4 views)

These are reference dumps for checking the Vulkan backend against the torch
renderer. They were rendered with the production render flags of
`scripts/cs_match_three_view_videos.py`. The earlier dump
`aov/inferno_p0_ego/` (see `AOVS.md`) was rendered without `--lod-per-frame`
and without playermodels, and only for the ego view. These four dumps fill
those gaps. Array names and conventions are listed in `AOVS.md`.

Host: `ws-2`, GPU 1. Code: branch `vulkan-backend` @ b6cf321, synced to
`~/tardigrade-render/wt-ref/`. The renderer code was not modified.

| dump (`ws-2:~/tardigrade-render/aov/...`) | camera | frames | ticks | size |
|---|---|---|---|---|
| `inferno_p0_ego_prod/`  | `inputs/p0_ego.camera.json`  | 0-7 | 530,532,...,544 | 5.23 GiB |
| `inferno_p0_gow_prod/`  | `inputs/p0_gow.camera.json`  | 0-7 | 530,532,...,544 | 5.25 GiB |
| `inferno_p0_sm64_prod/` | `inputs/p0_sm64.camera.json` | 0-7 | 530,532,...,544 | 5.22 GiB |
| `inferno_p0_ac_prod/`   | `inputs/p0_ac.camera.json`   | 0-7 | 530,532,...,544 | 5.24 GiB |

Each dump directory contains:
- `chunk0000..0003.npz`: 2 frames each, about 1.25 GB each, 134 arrays.
- `globals.npz`: 614 MB.
- `png/f00000..f00007.png`: the frames.
- `out.mp4`: the run's normal video output.
- `run.log`: full stdout and stderr, ending in `RC=0`.
- `argv.txt`: the exact command.

The camera JSONs declare tick_rate 32, so with `--fps 32` the stride is 1 and
there is one frame per camera row. Camera rows are 2 ticks apart, so
`tick = 530 + 2*frame` (the log line is `[ticks] ... 8 of 8 ticks in [530,546)`).

**Window choice.** The window was picked by projecting `playermodels.json`
positions through each camera JSON. It is the only 8-frame window where
every view has at least 2 other players in the frustum (by this rough
projection test) and every camera moves.

A window during freeze time (ticks 96-110) was rejected because the ego eye is
static there and all 8 ego PNGs were bit-identical. In this window, frames
0-3 are still nearly static. Most motion is in frames 4-7, where players start
moving. The window is the same for all four views.

## Exact argv
Run from `~/tardigrade-render` with the shared venv. `<v>` is one of
`ego | gow | sm64 | ac`:
```
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python wt-ref/src/counter_strike_render/gpu_render.py \
  --world content/worlds/de_inferno.pt --irr-npy content/worlds/de_inferno.irradiance.npy \
  --fam-side content/worlds/de_inferno.fam_side.pt --probe-npz content/worlds/de_inferno.probe_field.npz \
  --playermodel-bundles content/pm_bundles \
  --lod-weld derived --lod-per-frame \
  --playermodels inputs/playermodels.json \
  --playermodel-weapon-map inputs/weapon_map.json \
  --batch 2 --preset 3 --preset-accept-gaps \
  --camera-json inputs/p0_<v>.camera.json --tick-begin 530 --tick-end 546 \
  --fps 32 --width 960 --height 540 \
  --png-dir aov/inferno_p0_<v>_prod/png --out aov/inferno_p0_<v>_prod/out.mp4 \
  --aov-dump aov/inferno_p0_<v>_prod --aov-frames 0:8
```
The wrapper is `ws-2:~/tardigrade-render/wt-ref/refrun.sh <v> 530 546 0:8`.
The checker is `wt-ref/verify.py <v>...`.

## Deviations from production
The production command is `_profile_argv()` plus `render()` in
`scripts/cs_match_three_view_videos.py`.

1. **No `--content-root content --map de_inferno`.** ws-2 has no `weapons/`
   or `vm/` families, and `_resolve_content_root` (03_part.py:37) refuses
   when a family is missing.
   - Replaced by explicit `--world/--irr-npy/--fam-side/--probe-npz/--playermodel-bundles`.
     These are the same files content-root would resolve (same paths and stems).
   - The beside-the-pack `auto` families still resolve the same way. The log shows
     `light_environment: auto ->`, `sky cube: auto ->` and `lm occlusion: auto ->`,
     each pointing at `content/worlds/de_inferno.*`.
   - The one real input difference is that `--playermodel-weapons` (`content/weapons`)
     is unset. Players are therefore drawn with empty hands (see below).
2. **Single camera instead of a session.** Production runs
   `--session inputs/session_<v>.json --session-out out/<v>` with 10 agents,
   passing a dummy `--camera-json inputs/p0_<v>.camera.json --tick-begin 0 --tick-end 1`.
   Here only agent p0 is rendered, through `--camera-json` with a tick window.
   - Ego still excludes steamid 0, which is read from the camera JSON. Third-person
     views draw the subject.
   - The per-agent HUD (`stages/89_hud.py`, `hud_json`/`achud.json`) is drawn only by
     the session sink. It is applied to CPU frames after `render_window`, so it is
     outside every AOV, including `post_blur_u8`. It is absent from these PNGs.
3. **`--batch 2` instead of 24**, because of memory. With `--lod-per-frame`,
   `render_window` runs one inner world chunk per frame anyway (`world_rows`
   `[[0,1],[1,2]]`), so the world passes see the same per-frame geometry.
4. **Added:** `--png-dir`, `--out` (in place of the session sink mp4s),
   `--aov-dump`, `--aov-frames 0:8`, and a tick window of 530-546 instead of
   the whole match.
5. **No `--cube-probes`.** This is the same as production. The log says
   `specular IBL: OFF (no --ibl-cube/--cube-probes)` and
   `GAP --cube-probes not given`.
6. `p0_ac.camera.json` carries `map_name: de_mirage`. This is stale metadata
   from the ac adapter. The renderer does not check it, and the poses are
   Inferno poses that pass the frustum solve.

## Verification (all four dumps)
- `post_blur_u8` equals the PNGs byte for byte (8/8 frames, every view).
- Arrays: the same 125 names as the old dump, plus `emis`, plus geometry
  `name@1` entries. `emis` is now present but is all zeros in every chunk.
  Geometry is per frame because of `--lod-per-frame`: 8 `@1` arrays, and
  `world_rows = [[0,1],[1,2]]` in every chunk.
- Coverage: `fg` is about 100% of pixels (sky is almost absent).
  `csm_cascade >= 0` everywhere. The lightmap is chosen over the probe on
  about 94-96% of pixels, so the probe path also gets pixels.
- Mask class: `keep_k` is about 15-20k px per batch. Blend class: `a_b > 0`
  is about 4-7k px per batch.

### Playermodels drew; weapons are absent
`pre_blur_u8 != post_encode_u8` per frame. This counts the pixels that the
playermodel pass changed, because nothing else draws between the two. The
counts equal the sum of the per-entity px in the renderer's own `PLAYERMODELS`
lines.

| view | entities drawn / candidates | px changed per frame (f0..f7) | per-entity px (f0) |
|---|---|---|---|
| ego  | 2/9 (self excluded) | 31402 31402 31404 31404 31348 31986 35081 45228 | t#2 23140, t#5 8262 |
| gow  | 4/10 | 61307 61317 61337 61360 61355 62462 66297 73299 | t#0 26355 (subject), t#2 1472, t#4 29768, t#5 3712 |
| sm64 | 4/10 | 42352 42342 42328 42306 42399 42751 44131 47683 | t#0 29356 (subject), t#2 6434, t#4 2972, t#5 3590 |
| ac   | 3/10 (4/10 at f6-7) | 43473 43473 43473 43473 43634 45806 47534 53004 | t#0 36414 (subject), t#2 5406, t#5 1653 |

- Both team bundles are loaded (`ct.pt` with 9899 verts and `t.pt` with 9337
  verts), through `TEAM FALLBACK`, because there is no agent map.
- Animation is skinned and driven: the idle clip `idles_pistol.vnmclip` plays
  for every entity. CT players are in the frame but off screen (0 px), so only
  the `t` bundle's 4 materials actually reach pixels.
- Weapons are absent, as expected: `weapon 'Glock-18'|'USP-S'|'C4 Explosive' ->
  NOT DRAWN (... no --playermodel-weapons directory given)`, and every entity
  has `wpn=NONE`. `VIEWMODEL ABSENT: --viewmodel not given` (production does not
  pass `--viewmodel` either).

### Shader families / passes that drew (renderer's `CLASSMATRIX`, px over the 10 rendered frames incl. warm-up)
| family | ego | gow | sm64 | ac |
|---|---|---|---|---|
| csgo_environment_blend | 4742488 | 4764545 | 4763666 | 4772206 |
| csgo_environment | 334290 | 300697 | 321512 | 308885 |
| csgo_foliage | 67356 | 56150 | 68802 | 60807 |
| csgo_complex | 9033 | 26759 | 8588 | 16176 |
| csgo_simple | 11943 | 9414 | 10409 | 9751 |
| csgo_simple_3layer_parallax | 10416 | 12222 | 6641 | 8799 |
| csgo_glass | 7203 | 13181 | 3609 | 5942 |
| csgo_static_overlay | 1271 | 1032 | 773 | 1434 |
| csgo_effects (blend only, not in fam_pix) | 20.7% of 134k | 17.7% of 120k | 6.9% of 93k | 17.0% of 121k |

Every view reports 0 px for `csgo_vertexlitgeneric`, `csgo_black_unlit`,
`csgo_water_fancy` and `csgo_lightmappedgeneric` (camera angle). These
families are NOT exercised by any dump. Families with no population in this
pack (`csgo_character`, `csgo_weapon`, ...) never appear in `fam_pix`. The
playermodel pass shades its own pixels after `render_window`'s chunk loop.
`b3filters` reach is 3110400 px. `msaa` is 1-sample (`--supersample 1`).

What these dumps exercise that the old `inferno_p0_ego` dump does not:
- the playermodel pass (`pre_blur_u8 != post_encode_u8`; it was equal before),
  including skinned characters, their textures, and depth against the world;
- per-frame LOD (`--lod-per-frame`): one inner chunk per frame, `name@1`
  geometry, and `world_rows` with 2 entries;
- three third-person cameras, which see more glass, csgo_complex and mask
  pixels than ego.

### Non-fatal error found (production flag combination; not fixed)
All four runs print:
```
gbuffer: RAISED RuntimeError('Sizes of tensors must match except in dimension 3.
Expected size 2 but got size 1 for tensor number 1 in the list.')  <- 80_render_window.py:3417
newly-wired module reach: msaa=518400 gbuffer=0 ...
```
- The G-buffer pack probe (80:3395-3441) concatenates `frame` (B=2) with `depth`.
  Under `--lod-per-frame`, `depth` is only the last inner chunk's (B=1).
- The error is caught (`GBUF_STATE["error"]`) and the pack is a reach diagnostic,
  so frames, PNGs and AOVs are unaffected (`post_blur_u8` == PNG).
- Without `--lod-per-frame` (older `out/*.log`) it reports `gbuffer=13478400`.
- This would also hit production, which uses `--lod-per-frame` with batch 24.
- No refusals and no crashes: every run ended with `RC=0`.

## Production dumps WITH weapons (`*_prodw`)

Made after `content/weapons/` and `content/vm/` were built from the local CS2
install (packtools/WEAPON_CONTENT.md). These supersede the `*_prod` dumps for
anything involving players: production's real `--content-root` resolves all ten
families, so weapons are drawn.

| dump (`ws-2:~/tardigrade-render/aov/`) | size | frames / ticks |
|---|---|---|
| `inferno_p0_ego_prodw/`  | 13 GiB | 8 frames, ticks 530–544 |
| `inferno_p0_gow_prodw/`  | 14 GiB | 8 frames, ticks 530–544 |
| `inferno_p0_sm64_prodw/` | 14 GiB | 8 frames, ticks 530–544 |
| `inferno_p0_ac_prodw/`   | 14 GiB | 8 frames, ticks 530–544 |

Each holds `chunk0000..0003.npz` (2 frames each), `globals.npz`,
`csm_build.npz`, `png/`, `out.mp4`, `run.log`, `argv.txt`. Made with
`src/vk_render/tools/prodw_dump.sh <view>` (torch backend, GPU 1):

```
gpu_render.py --content-root ~/tardigrade-render/content --map de_inferno \
  --lod-weld derived --lod-per-frame --playermodels inputs/playermodels.json \
  --playermodel-weapon-map inputs/weapon_map.json --batch 2 --preset 3 \
  --preset-accept-gaps --camera-json inputs/p0_<v>.camera.json \
  --tick-begin 530 --tick-end 546 --fps 32 --width 960 --height 540 \
  --png-dir <dump>/png --out <dump>/out.mp4 --aov-dump <dump> --aov-frames 0:8
```

Remaining deviations from production: single camera instead of the 10-agent
session (so no HUD in the AOVs), `--batch 2` instead of 24. No explicit-path
substitution any more.

Verified: `post_blur_u8` equals the PNGs on every frame. Weapon arrays use the
team names with `w_<weapon>` (AOVS.md, "Playermodel pass"): `pm_{posw,nrmw,tanw,
tri,clip,rast,zin,nslots,keep,matpix,uvp,wposp,nrmp,tanp,view,acc_rgb,acc_a}_w_<w>`
and `pm_page_w_<w>_<mi>_<slot>`. Weapons drawn in the window: `c4`, `glock18`,
`usp_silencer`. Weapon pixels over the 8 frames: ego 3,047, gow 27,097, sm64
43,569, ac 19,660.

Vulkan parity on these windows (vkr raster cudaraster-exact, da076aa):
- `--backend vulkan --vk-check`, full production argv: 8/8 frames pass per view,
  PSNR 95–103 dB, 0% px > 4/255, max |d| 1 code, lod/culling EQUAL.
- `tests/test_val_weapons.py` (isolated per weapon draw): clip bit-exact, raster
  ids and barycentrics identical, resolve keep/material identical (attributes
  ≤ 1 ulp, as for team draws), vm_gt_shade max |d| ≤ 3.6e-6, alpha exact; whole
  GPU side: weapon pixels 99.97–100% exact, max |d| 1 code, per-slot weapon
  pixel counts equal to torch's per-entity counts.

### Native driver (`vkr_render`) against the `*_prodw` dumps (PRE-fix reference; see `_prodw2` below)
Bundles exported with the exact prodw argv (`--content-root`, weapons; minus
`--png-dir/--out/--aov-*`, plus `--export-bundle`) by the vk-phase6 exporter, rendered
by `vkr_render --aov-dump`, compared by `tools/native_prodw_check.py` (weapon pixels =
pixels whose `pre_blur_u8` differs between the `_prodw` and the no-weapon `_prod` dump):

| view | frames passing | PSNR | px > 4/255 | weapon px | exact | max \|d\| |
|---|---|---|---|---|---|---|
| ego | 8/8 | 98.3–103.1 | 0 % | 3,047 | 100 % | 0 |
| gow | 8/8 | 95.4–97.5 | 0 % | 27,100 | 99.97 % | 1 |
| sm64 | 8/8 | 95.1–100.5 | 0 % | 43,570 | 99.99 % | 1 |
| ac | 8/8 | 96.1–97.5 | 0 % | 19,660 | 99.995 % | 1 |

Identical to the Python-driven Vulkan path's numbers on the same dumps.

## After the renderer fixes (`src/vk_render/FIXES.md`): `_prodw2` and friends

The torch renderer changed output in FIXES.md #1 (RIPPLE float32: lighting tail
float32), #2 (sky uses each frame's own camera), #4 (player colour space,
idle stance, weapon clip tags) and #5 (two-part items drawn). Dumps made
before those fixes are no longer references for parity; use:

| path (ws-2 `~/tardigrade-render/`) | what | argv |
|---|---|---|
| `aov/inferno_p0_<v>_prodw2/` (v = ego, gow, sm64, ac) | 8 frames (ticks 530–546), full `--content-root` incl. weapons; 14–15 GB each | `src/vk_render/tools/prodw_dump.sh <v> prodw2` (`argv.txt` beside each) |
| `aov/players2_<v>/` | links to `chunk0003` + `globals.npz` of `_prodw2` (frames 6–7) for `test_val_players.py` | — |
| `aov/inferno_p0_ego_prod2/png/` | 8 torch PNGs in the `tools/e2e_run.sh ego 530 546` configuration (no weapons dir) for `test_e2e.py` | `e2e_run.sh ego 530 546 … --backend torch --png-dir` |
| `bundles/inferno_p0_ego_prodw2/` | scene bundle exported by the fixed renderer with the `ego_prodw2` argv, for `test_native.py` | `gpu_render.py <argv.txt minus outputs> --export-bundle` |

Each `_prodw2` run: RC=0, no tracebacks; the G-buffer step no longer raises
(FIXES.md #3). The pre-fix dumps (`_prod`, `_prodw`, `players_<v>`) are kept for
history only.

### Native driver (`vkr_render`) against `_prodw2` (post-fix)
Bundles exported with each dump's own `argv.txt` (minus outputs, plus
`--export-bundle`) by the vk-phase6 tree (merged with 7899ea9); weapon mask = union
of the dump's `pm_keep_w_*` (orientation picked by overlap with player pixels: 100 %).

| view | frames passing | PSNR | px > 4/255 | weapon px | exact | max \|d\| |
|---|---|---|---|---|---|---|
| ego | 8/8 | 101.0–110.0 | 0 % | 3,046 | 100 % | 0 |
| gow | 8/8 | 97.3–104.0 | 0 % | 27,072 | 99.985 % | 1 |
| sm64 | 8/8 | 100.5–104.0 | 0 % | 44,846 | 99.993 % | 1 |
| ac | 8/8 | 98.0–102.3 | 0 % | 19,701 | 99.990 % | 1 |

(FIXES.md #3). `_prodw2` is kept until `_prodw3` is merged; the pre-fix
`_prod` and `_prodw` sets were deleted (below).

## After FIXES.md #6 (sun-side cascades, player sun shadow) + decoded Inferno family table: `_prodw3`

`content/worlds/de_inferno.fam_side.pt` is now the DECODED table
(sha256 `87a75cdf…`, 28 family images decoded; the previous one is kept as
`de_inferno.fam_side.nodecode.pt`, `06e09da9…`). Every `_prodw3` reference was
rendered once with BOTH that table and the #6 cascade fix:

| path (ws-2 `~/tardigrade-render/`) | what | argv |
|---|---|---|
| `aov/inferno_p0_<v>_prodw3/` (v = ego, gow, sm64, ac) | 8 frames (ticks 530–546), full `--content-root`; 14–15 GB each; adds `pm_csm_<team>` / `pm_csm_w_<weapon>` | `src/vk_render/tools/prodw_dump.sh <v> prodw3` |
| `aov/players3_<v>/` | links to `chunk0003` + `globals.npz` of `_prodw3` for `test_val_players.py` | — |
| `aov/inferno_p0_ego_prod3/png/` | 8 torch PNGs, `e2e_run.sh ego 530 546 … --backend torch` (no weapons dir), for `test_e2e.py` | — |
| `bundles/inferno_p0_ego_prodw3/` | scene bundle (4.5 GB) for `test_native.py` | `gpu_render.py <argv.txt minus outputs> --export-bundle` |

Parity on `_prodw3` (`--vk-check`, full `--content-root`): ego/gow/sm64/ac 8/8
PASS each, minimum PSNR 92.65 / 97.26 / 100.51 / 98.29 dB, max |d| <= 3,
lod/culling EQUAL in every batch; surf_fam window 4/4 bit-identical (PSNR inf).
First non-identical AOV is now `alb` (max |d| 7.1e-6, mean ~3e-11).

Deleted 2026-12-03 (superseded, 76.2 GB): `aov/inferno_p0_{ac,ego,gow,sm64}_prod/`
(no weapons, 5.3 GB each) and `aov/inferno_p0_{ac,ego,gow,sm64}_prodw/`
(pre-fix, 14/13/14/14 GB).

## After FIXES.md #7 (`--cullmode-12` default `1-front`, decided against GT): `_prodw4`

Same argv as `_prodw3` (the new default needs no flag); rendered from the #7 tree.

| path (ws-2 `~/tardigrade-render/`) | what | argv |
|---|---|---|
| `aov/inferno_p0_<v>_prodw4/` (v = ego, gow, sm64, ac) | 8 frames (ticks 530–546), full `--content-root`; 14–15 GB each | `src/vk_render/tools/prodw_dump.sh <v> prodw4` |
| `aov/players4_<v>/` | links to `chunk0003` + `globals.npz` of `_prodw4` for `test_val_players.py` | — |
| `aov/inferno_p0_ego_prod4/png/` | 8 torch PNGs for `test_e2e.py` (argv in its `argv.txt`) | — |
| `bundles/inferno_p0_ego_prodw4/` | scene bundle (4.5 GB) for `test_native.py` | prodw argv + `--export-bundle` |
| `gt/` | real-CS2 GT used by #7: `poseset48.json` (sha256 `1c348b80…`), `gtq48.camera.json`, `gtq/caps/{base_fsr0,preset3}/pose000NN.png` (48 each); copied read-only from ws-1 | — |

Parity on `_prodw4` (`--vk-check`, full `--content-root`): ego/gow/sm64/ac 8/8
PASS each, PSNR 103.5 / 98.1 / 101.6 / 101.9 dB (whole run), max |d| <= 1,
lod/culling EQUAL in 4/4 batches each.

Deleted 2026-12-03 (superseded by `_prodw4`, ~118 GB): `aov/inferno_p0_{ac,ego,gow,sm64}_prodw2/`
(15/14/15/15 GB), `aov/inferno_p0_{ac,ego,gow,sm64}_prodw3/` (15/14/15/15 GB),
`aov/inferno_p0_ego_prod3/` (4.1 MB), and the link dirs `aov/players2_*`, `aov/players3_*`.

## After FIXES.md #9 (engine-derived material colour deployed): `_prodw5`

`ws-2:content/worlds/de_inferno.pt` is now the colour-content pack (217 materials graded,
176 tint-mask pages; was `de_inferno.ecc.pt`); the previous pack is kept as
`de_inferno.pre_ecc.pt`. ws-1 holds no Inferno content, so nothing changed there.

| dump | what | made by |
|---|---|---|
| `aov/inferno_p0_<v>_prodw5/` (v = ego, gow, sm64, ac) | 8 frames (ticks 530–546), full `--content-root`, weapons; 14–15 GB each; `post_blur_u8` == PNGs 8/8 | `src/vk_render/tools/prodw_dump.sh <v> prodw5` |
| `aov/players5_<v>/` | links to `chunk0003` + `globals.npz` of `_prodw5` for `test_val_players.py` | — |
| `aov/inferno_p0_ego_prod5/png/` | 8 torch PNGs for `test_e2e.py` (argv in its `argv.txt`, = `tools/e2e_run.sh` argv without `--backend vulkan`) | — |
| `bundles/inferno_p0_ego_prodw5/` | scene bundle (4.5 GB) for `test_native.py` / `test_native_video.py` / `test_native_batch.py` | prodw argv + `--export-bundle` |

Parity on `_prodw5` (`--vk-check`, full `--content-root`): ego/gow/sm64/ac 8/8 each, min PSNR
102.3 / 98.3 / 99.3 / 97.5 dB; surf_fam 4/4 (PSNR ∞); lod/culling EQUAL in every batch.
vkr_render vs Python Vulkan (1 batch each of ego and surf_fam, colour-content bundles
`wt-ccontent/out/nat2`): final frames (`post_encode_u8`, `pre_blur_u8`, `post_blur_u8`)
byte-identical; 73/83 AOVs identical — the 10 others (albedo through `encoded`, ~0.1 % of
pixels, ≤ 1.5e-4) are torch-setup nondeterminism (`MAT_UVSCALE` float atomics): two runs of
the same Python path differ the same way (albedo on 3,746 px, max 1.35e-4; torch's own frame
on 6 px by 1).

Deleted 2026-12-03 with user approval (superseded): `aov/inferno_p0_{ac,ego,gow,sm64}_prodw4/`
(15/14/15/15 GB), `aov/inferno_p0_ego_prod4/` (4 MB), link dirs `aov/players4_*`.
