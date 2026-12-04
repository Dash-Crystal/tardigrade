# Renderer fixes (approved 2026-12-03: "fix all 5")

Each fix changes the TORCH renderer (the reference) first, then the Vulkan
passes (`src/vk_render/passes_*.py` + shaders), the native driver
(`src/vk_render/native/`) and the exporter where they reproduced the old
behaviour. One commit per fix.

## 1. RIPPLE float64 promoted the lighting tail to float64

**Wrong.** The procedural weather-ripple stand-in (`stages/45_sky.py`, offset 116)
is built in numpy float64 (`meshgrid` + division) and was uploaded without a
dtype, so `RIPPLE` was a float64 tensor. Through `weather_wet` it made wet
`alb`/`rough` float64, and from there every lighting term, `composed`, `hdr`
and `encoded` was evaluated in double. The AOV dumps cast it back to float32,
which hid it; it was the only residual left between Vulkan and torch
(KERNELS.md "Torch's own float64 promotion").

**Changed.**
- torch: `RIPPLE = torch.tensor(..., dtype=torch.float32)` (both the file and the
  procedural branch).
- `tone_encode`: the exact float64 LUT (built to reproduce the double tail) is
  no longer used; the kernel's float32 path now calls `powf_cuda` (libdevice
  `__nv_powf` port) with the float32 exponent, which is torch's arithmetic for
  `rgb.clamp(0, 1) ** (1 / 2.2)` on a float32 CUDA tensor (Python and native).
- `post_chain_tail.comp`: once torch's tail was float32 the remaining 1-ulp
  `composed` mismatch was isolated by recomputing torch's expression from the
  dumped inputs (exact) and emulating candidate driver rewrites: the NVIDIA
  driver re-associates `f * q * ndl` (vec·scalar·scalar) to `f * (q * ndl)`
  despite `precise`. Fixed with `vmul_t` (the surface agent's helper), and the
  `rgb + spec * SUN_COLOR` product is rounded explicitly before the add.

**Effect.** torch frames change by 1 code on ~0.001% of pixels (ego prod window).
Vulkan world path vs torch: `post_encode_u8` (everything before players) is now
**bit-identical** (was ≤1 code); `composed`, `hdr`, `encoded` exact.

## 2. Sky drew the batch's first camera under `--lod-per-frame`

**Wrong.** `render_window` set `SKY_MVP = mvp` for the whole batch, and
`_post_chain` takes `SKY_MVP[:B_chunk]`. Under `--lod-per-frame` every inner
chunk is one frame, so every frame of a batch drew frame 0's sky (production
batch 24: the sky lagged the camera by up to 23 frames). The Vulkan passes, the
native driver and the exporter all reproduced the quirk for parity.

**Changed.** torch: `SKY_MVP = mvp[c0:c1]` at the top of each chunk
(`80_render_window.py`), so `_post_chain` gets the chunk's own cameras; without
`--lod-per-frame` one chunk is the whole batch, so that path is unchanged.
Vulkan Python (`passes_geom.pass_sky_pass` uses the chunk's `st["mvp"]`, inverse
on the chunk's batch, `gemm` when it is one frame), native
(`passes_geom.cpp`, `tb = st.B`), exporter (`frames/sky_inv` = torch inverse of
`mvp[c0:c1]`; manifest notes updated); `st["sky_mvp"]` removed.

**Effect.** Measured with `--batch 8 --vk-check` (ego prod window): torch's
`sky` for frames 4–7 (camera moving) now differs from frame 0's by up to 1.55
(mean 0.03–0.18 linear) where before all 8 were identical; Vulkan `sky` is
bit-identical to torch. This window shows no sky pixels on screen, so final
frames are unchanged here; any view with visible sky changes on every
non-first frame of a batch.

## 3. G-buffer pack raised on every batch under `--lod-per-frame`

**Wrong.** The `--dgb-gbuffer` step (on by default) packs albedo/normal/depth/
lighting-terms after the chunk loop, but read `depth`, which is chunk-local: the
LAST chunk's. Under `--lod-per-frame` that is one frame against `frame`'s B, so
`torch.cat` raised `Sizes of tensors must match ... Expected size B but got size
1` on every batch; it was caught and logged, so no output was affected but the
G-buffer was never built in production.

**Changed.** `render_window` collects each chunk's `depth` in `douts` (beside
`zouts`), with empty-view chunks recorded by frame count and materialised as
`FAR` (the value an uncovered pixel's depth is initialised to) — the same
convention `zouts`/`zbuf_all` already use. The pack concatenates them.

**Output / Vulkan.** The packed G-buffer is carried, not consumed: its only
reader is the reach counter (`GBUF_STATE["packed"]`). Rendered frames are
byte-identical before/after (8/8, `--batch 8`). The Vulkan backend replaces
`render_window` and has nothing to mirror.

**Effect.** `gbuffer=53913600` packed values for an 8-frame batch (was RAISED).

## 4. Player rendering

Image: `scratchpad/fixes/gow_f4_before_after.png` (gow, frame 4; left = old
torch, right = fixed torch).

### 4a. Colour space — fixed
**Wrong.** `vm_gt_shade` used the sRGB colour page as linear albedo, and the
lit (linear) result was composited straight into the display-encoded world
frame, with no `hdr_store` and no `** (1/2.2)`. Players were lit and encoded
unlike the world around them (darker, over-saturated).
**Changed.** torch: `vm_gt_shade(..., albedo_srgb=True)` linearises the page
(`** 2.2`, the world's `_post_chain:93`) before F0/diffuse; `playermodel_pass`
encodes the layer with the world's own `_tone_encode(_hdr_store(acc_rgb))`
before compositing. Default `albedo_srgb=False` keeps the (off-in-production)
viewmodel unchanged. Vulkan: `vm_gt_shade.comp` (`pow22`), `pm_composite.comp`
(fp16 RNE store + `encode_pow22` per layer sample) — used by both the Python
passes and the native driver (no CPU change needed).
**Effect.** Players now sit in the world's lighting (vest/skin/cloth match the
plaster brightness). `--vk-check` gow with weapons: 8/8 PASS, PSNR 97–104 dB,
max |d| 1.

### 4b. "Idle frozen at t=0" — root cause was the clip choice
**Measured.** Every absolute character idle in `agents.clips.pt` is a HELD pose
(0 source units of travel across its frames) except `idles_pistol.vnmclip`,
whose 5 frames in 0.133 s are pose variants 14 units apart, not motion.
`_PMClipSet.pick` prefers clips that move, so every standing player got that
pose set at t=0. Driving it by time (first attempt) flickered through the
variants (a squat appeared) — wrong.
**Changed.** `anim_script.STATIONARY_EVENTS = ("idle", "crouch")`: their phase is
TIME (`tick / tick_rate`, plus a stated per-entity offset from a crc32 of the
key, so groups do not breathe in lockstep) instead of distance travelled, and
`pick()` prefers the authored STATIC stance for those events (`idle_pistol`,
`idle_rifle`, `idle_knife`, …). Walk/run keep distance phase.
**Effect.** Standing players use the authored idle stance. They do not
visibly "breathe": CS2's idle motion is in ADDITIVE layers, which this renderer
refuses (no read of the base pose they apply to). Genuinely animated stationary
loops (e.g. the 5 s hostage idles) now play instead of freezing.

### 4c. Sun shadow on players — applied in #6 (was NOT applied: the world CSM was built from the wrong side)
Implemented (`vm_gt_shade(..., atten=...)` + `gt_csm_shadow` at player
positions), measured, and backed out. Every player pixel read **0.000**. Probe
at the player positions, offset along the sun direction:

| offset toward sun | -2 m | 0 | +5 m | +15 m | +25 m | +40 m |
|---|---|---|---|---|---|---|
| mean CSM (1 = lit) | 0.992 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

A point 40 m above the rooftops toward the sun cannot be shadowed, and a point
2 m below the floor cannot be lit. Cause: `gt_build_csm`
(`stages/50_lighting_csm.py:38-47`) places the light camera at
`center - sun_dir * radius`, i.e. on the side OPPOSITE the sun, so the shadow
map is captured from below; world receivers sit on their own depth and pass
partially through the bias (world `csm` mean ≈ 0.3, almost never > 0.9).
Fixing it changes WORLD lighting everywhere (the file documents earlier metric
regressions around this sign), so it is outside these five fixes and needs a
decision. The `atten` parameter is kept so players can take the CSM once it is
correct. The screen-space shadow was not added (its target is the world's depth).

### 4d. Weapon-specific clips — fixed where the clip set allows
**Changed.** `_PMClipSet._weapon_tags` returns an ordered tag list: C4 → `c4`,
grenades → `grenade`, molotov/incendiary → `molotov`, `grenade`, dual berettas →
`elite`, Zeus → `taser`, knives/daggers → `knife`, each falling back to the
`pistol` stance; `pick` tries them in order (crouch preference applied to the
fallback too). When a cycle clip is swapped for the weapon's clip, `t` is
rescaled to the new clip's duration (it was computed against the scripter's
clip). The log line says `ITEM CLIP UNAVAILABLE` when the item's own clip is
missing.
**Measured limit.** The C4, grenade, molotov, elite and taser IDLE clips are all
additive (refused, see 4b); their absolute clips are draw/pull/throw/plant (now
selected for those events). Holding the end of `draw_c4` was tried and rejected:
in that clip the bomb is driven by the C4's own skeleton block, so the rigid
`wpn` attachment drew 0 px. Standing C4 carriers therefore use the pistol
stance, stated on the log line; the bomb is drawn in both hands (3,117 px, gow f4).

## 5. Two-part items (Dual Berettas, Shadow Daggers, Molotov) were not drawn

**Wrong.** `elite`, `knife_push` and `molotov` have no `weapon_offset` bone (one
gun per hand; bottle + lighter), so `_pm_wbundle` refused them and the player
held nothing.
**Changed.** torch: `_pm_two_socket` recognises `weapon_l`/`weapon_r` and
`molotov`/`lighter`, assigns every vertex to a side by its DOMINANT palette
bone (`_l`/`_r` suffix, lighter/molotov prefix; any unmapped bone still
refuses), and hangs each part's ROOT bind on the rig's own hand socket
(`wpnHand_L`, `wpnHand_R`, posed by every world clip and now cached in
`PM_WPN_SOCK` beside `PM_WPN_POSE`) with the same `pose o inverse(bind)` the
single-socket path uses (`pm_weapon_geom`, one loop over parts; a normal
weapon is the one-part case with identical arithmetic). Vulkan Python
(`passes_players`) and the exporter/native driver consume `pm_weapon_geom`, so
they need no change.
**Evidence.** Replay 0, CT holding Dual Berettas, close-up test camera
(`scratchpad/fixes/elite_closeup_f4.png`, `elite_hands_zoom.png`): 482 weapon px,
one pistol in each hand (stance is the generic two-hand pistol idle — the
item's own idle is additive-only, #4d). Molotov / Shadow Daggers were tested by
substituting the held item in a copy of the player rows
(`molotov_daggers_zoom.png`): bottle in the right hand + lighter in the left
(883 px); one dagger in each fist (52 px). `--vk-check` on that close-up: 8/8
PASS, 100–110 dB.

## 6. Black walls on de_dust2: undecoded family textures, zero decal sentinel

**Wrong.** `fast_pack_fam.py` had no path that decoded family-texture slots
from `.vtex_c` (only `--glb` PIL images, and `--vtex-root` for `g_tColor3`
alone), so EVERY declared slot shipped as a per-slot sentinel. The decal
slot's sentinel is CLEAR = all zeros. Alpha-over decals are neutral against
it, but `csgo_vertexlitgeneric` with `F_DECAL_BLEND_MODE=1` MULTIPLIES
(`58_vertexlit.py:156-164`): albedo x 0 = black. de_dust2: 10 materials, 9.26%
of faces (mudbrick tower plaster/edges x6, shipping crates x4). de_inferno: 0
such materials, which is why no Inferno render showed it. The B-site white
flag triangles were the same gap (undecoded family textures on a WHITE
sentinel).
**Changed.**
- Builder: `--vtex-root` now decodes EVERY declared slot through
  `ash_to_world.read_vtex` + `bc_decode.decode` (one helper, `_decode_vtex`;
  texels in the file's own encoding, the existing convention). Anything that
  does not decode stays on its sentinel AND is listed: printed, and recorded in
  the output as `fam_tex_undecoded` {counts, images, materials}. The layer-3
  path reuses rows already decoded. `build_all_maps.py` already passes
  `--vtex-root` when the ash tree has textures, so a normal map build gets it.
- `fam_analysis/graft_fam_tex.py` (new): puts the decoded texture side
  (`fam_tex`, every `t_*`, `fam_tex_*`) onto an EXISTING table, everything else
  from the base -- used for de_inferno, whose deployed table is from an older
  builder lineage (21 extra glove columns; 4 secondary-UV columns differ on 11
  materials), so the texel change is isolated from lineage drift.
- Renderer (torch, `stages/05_part.py`): missing-decal guard. A material whose
  decal gate (`sf_vl_has_decal`, `has_decal`) is on while its decal page is an
  all-zero sentinel gets that gate cleared in `MAT_EXT2`, with a WARNING naming
  every material. Done once in `MAT_EXT2`, so the Python Vulkan passes and the
  scene bundle (C++ driver) inherit it with no kernel change.
- Vulkan (`sf_vertexlit_shade.comp`, `passes_surf.py`, `native/passes_surf.cpp`):
  S_DECAL_TEXTURE and S_SELF_ILLUM are now PORTED (they were refused; de_dust2's
  vertexlit combo enables both). 11 more ext2 columns, `T_DECAL` and
  `T_SF_VLSELFILLUM` rows, flag bits 9/10, and `tsec` = torch's per-chunk
  `_sft` in the push block (84 -> 88 B).
**Evidence.**
- de_dust2 table rebuilt: 297/297 declared images decoded, 0 undecoded; ext2
  and every non-texture key byte-identical to the deployed table. Decal pages
  of the 10 materials are near-white grime (rgb ~0.9, alpha ~1.0).
- Torch renders, replay 19 p0 ego (images in the session scratchpad, `decals/`):
  near-black pixels 4.20% -> 0.05% (tower window 25272), 5.98% -> 0.07% (crates,
  38080); B-site (31488) flags now textured and red curb paint appears.
  `cmp_tower.png`, `cmp_w38080.png`, `cmp_w31488.png` = before / guard-only (old
  table, new code) / fixed. Guard alone already removes the black (named
  warning for all 10 materials); the decoded table adds the real grime/stencils.
- de_inferno: only 28 declared images (all decode). Grafted table changes
  0.24-0.40% of pixels, max 27/255, on a few windows/shutters (gow/ego,
  ticks 530-546; `cmp_inferno_gow.png`). It is STAGED, not deployed:
  `content/worlds/de_inferno.fam_side.decoded.pt` (ws-2). **Merge note:** switch
  `de_inferno.fam_side.pt` to it in the same step that regenerates the Inferno
  references after the CSM (sun-shadow) fix, so references move once.
  Asset identity 2000880 vs 2000951 for Inferno's 793 declared texture paths:
  all live in the shared pak01 (none map-local), which ws-2 only has for 2000951,
  so it is UNVERIFIED (needs ws-1's 2000880 pak01).
- First Dust2 parity: `--vk-check` (Python Vulkan vs torch), production flags +
  weapons, windows tower 25272-25288 and crates 38080-38096: **8/8 + 8/8 PASS,
  PSNR inf (final frames bit-identical)**, lod/culling equal in 4/4 batches each;
  `alb` max 1.19e-7 (1 ulp). Families on Dust2 not seen on Inferno's production
  windows: vertexlit decal + self_illum combo axes (now ported).
  `vkr_render` vs Python Vulkan (tower bundle): 70/82 AOVs identical; the 12
  that differ all sit downstream of `dirocc_occ_rt` (every differing `alb` pixel
  is a differing-dirocc pixel), i.e. the exporter's AOPROXY_SET bug the phase-6
  work fixes. Final u8 frames differ by <= 1 code on 0.03% of values.
- References: torch AOV dumps `ws-2:~/tardigrade-render/aov/dust2_tower/`
  (14 GB) and `aov/dust2_crates/` (12 GB), 8 frames each; bundles
  `bundles/dust2_tower`, `bundles/dust2_crates` (re-export the latter after the
  phase-6 exporter fix).

## 6. Cascade shadow camera sat on the side opposite the sun (and 4c, player sun shadow)
**What was wrong.** `gt_build_csm` (`stages/50_lighting_csm.py`) used `+sun_dir`
(the vector TO the sun) as the light view's depth axis and put the camera at
`center - z*radius`, i.e. on the far side. nvdiffrast keeps the SMALLEST z, so
the atlas held the surface FARTHEST from the sun, and `ref <= stored` lit only
what lay beneath it. The reference agrees with the fix: the read cascade
matrices' depth axis lands on the sun direction at dot = -1
(`passes/lighting.py` `cascade_project`).
**Evidence** (torch setup + `gt_csm_shadow` probes, de_inferno, `--content-root`):

| probe | before | after |
|---|---|---|
| 40 m above the world (must be lit) | 60% lit, 39% dark | **100% lit** |
| 2 m below the world (must be dark under geometry) | **100% lit** | 54% lit / 44% dark (rest is outside the map's footprint) |
| upward sun-facing surfaces +5 cm | 1.3% lit, 89% dark | 24% lit, 56% dark |

**Changed.** Depth axis `z = -sun_dir` (one line); every Vulkan / C++ path takes
`GT_CSM` + the depth atlas from torch (or the bundle), so the world follows by
construction (parity below). Players and held weapons now take the world's
`gt_csm_shadow` as `vm_gt_shade`'s sun attenuation (torch `75_playermodel.py`;
`vm_gt_shade.comp` binding 11 + `has_atten`, push 92 -> 96 B; `passes_players`
via `passes_light.k_gt_csm_shadow`; native via the shared `csm_shadow_into`).
The screen-space shadow is not applied to players (its target is world depth).
**Visual effect.** Small in these frames: 0.9–1.3% of pixels change by > 2/255.
Players in the sunlit courtyard read 91–98% lit (ego t 0.911 mean, gow 0.980,
sm64 0.978); held weapons 1.000. Images: `scratchpad/csm/img/cmp3_gow_f00004.png`,
`cmp3_sm64_f00004.png` (before/after), `viz_before_gow.png` / `viz_after_gow.png`
(frame | csm | baked_occ.x | ss_shadow).
**Why the world barely changes — reported, NOT fixed (needs a decision).**
`sun_atten = sun_shadow * (1 - baked_occ.x)` and `baked_occ.x`
(direct_light_shadows) reads ~1 almost everywhere (only 4.2% of gow pixels < 0.01,
sunlit and shaded areas alike), so the world's sun direct term is ~0 on 99.5% of
pixels with either CSM (`sun_atten` mean 0.003 before, 0.004 after); the frames are
lit by the baked lightmap. Either the occlusion channel's meaning is inverted or the
page decode is wrong; settling it changes world lighting everywhere.
**Also open.** (a) Front- vs back-face casting (`--cullmode-12`, "UNDETERMINED by
the shipped data") — the default `2-front` shows shadow acne stripes on the ground
in the CSM term; `1-front` removes them but shadows the whole courtyard. A
brute-force sun raycast against all 8.4 M world triangles disagrees with both on
~30–40% of pixels (it finds geometry 1–2 m above street level along this sun
direction), so the cull choice is not settled here. (b) The CSM term is
invisible in world frames until (above) is resolved.
**Parity after #6 + decoded Inferno table (`_prodw3`).** `--vk-check` with the
full `--content-root`: ego/gow/sm64/ac 8/8 PASS each, minimum PSNR 92.65 / 97.26
/ 100.51 / 98.29 dB, max |d| <= 3, lod/culling equal; surf_fam 4/4 bit-identical.
Suites: core 23, parity 12, geom 9, light 4, surf 6, players 21, weapons 16,
export 6 (+2 skip), native 2 (+1 skip), e2e 4, repo 146 + 1 known failure
(`test_aov_sites_are_gated`, fixed on the phase-6 branch).

## 7. Sun occlusion polarity and shadow-acne culling, settled against real CS2

**Question (from #6).** `atten = csm * (1 - dot(bakedOcc, (1,0,0,0)))`, and the
decoded `direct_light_shadows` channel x is ~1 on most texels, so the dynamic sun
barely reaches world pixels. Inverted / mis-decoded, or correct?

**Ground truth.** The `gt_calib_p0` folder's provenance is stale (its 4 md5s do
not match the files, which are frames of a later capture), so the GT used is the
gtq corpus from `GT_QUALITY_LEVEL_MANIFEST.json`: 48 teleport poses on de_inferno
(`~/poseset48.json` on ws-1, sha256 `1c348b80…` = the manifest's), CS2 build
2000880. Two captures: `base_fsr0` (preset 0, FSR off) and `preset3` (the
production preset). Rendered at 960x540 (`--fsr-detail 0` at preset 0, because
`--fsr-detail 3` currently crashes at `90_selftestsb.py:903`: the frame comes back
at the FSR raster size 566x318 — not investigated). GT resized 1920x1080 →
960x540; luminance metrics; pose 0 excluded from the fitted table (the capture log
marks the first pose unsettled and its framing visibly differs).

| capture | variant | gain/bias-fitted PSNR | NCC | NCC wins |
|---|---|---|---|---|
| base_fsr0 | as-is, 2-front | 22.25 | 0.806 | |
| base_fsr0 | **as-is, 1-front** | **23.12** | **0.841** | 41/47 vs as-is 2-front |
| base_fsr0 | inverted (1 - occ) | 19.83 | 0.620 | |
| preset3 | as-is, 2-front | 22.39 | 0.817 | |
| preset3 | **as-is, 1-front** | **22.88** | **0.836** | 37/47 vs as-is 2-front |
| preset3 | inverted | 19.62 | 0.609 | |

Unfitted, 48 poses, blurred-luminance NCC (lighting structure): preset 0 as-is
0.853, inverted 0.648, occlusion ignored 0.809; inverted wins no pose at either
preset. Every variant is ~17–31 luminance levels brighter than CS2 and greyer
(missing red/orange tints) — a separate exposure / material-tint gap, not
addressed here.

**Decision.** (1) The occlusion reading stays as it is: the real game supports
`1 - occ.x`, so #6's "sun switched off" reading was wrong as a diagnosis — where
the mask is set the sun is carried by the baked lightmap, and the captures agree.
(2) The `--cullmode-12` default changes from `2-front` to `1-front`
(`stages/01_part.py`): better on both presets once the global brightness bias is
removed, and it removes the diamond shadow acne `2-front` leaves on sunlit walls.
Both Vulkan paths take `GT_CSM_DEPTH` from torch / the bundle, so they follow
with no code change. On the two Dust2 windows (tower, crates) the change alters
0.0% of pixels.

Images (scratchpad): `sunocc_acne_cmp.png` (GT | 2-front | 1-front | inverted on
poses 43, 18, 0), `sunocc_dust2_cull.png`.

**Parity after #7 (`_prodw4`).** `--vk-check`: ego/gow/sm64/ac 8/8 PASS, PSNR
98–104 dB, max |d| <= 1, lod/culling EQUAL. Suites: core 23, parity 12, geom 9,
light 4, surf 6, players 21, weapons 16, export 6 (+2 skip), native 2 (+1 skip),
e2e 4, repo 146 + the known `test_aov_sites_are_gated` failure (fixed on the
phase-6 branch).

## 8. Colour and brightness against real CS2 (48-pose GT, preset 3)

Scoring: 47 usable poses of the `preset3` capture (pose 0 unsettled), split
ODD = fit / EVEN = validate for anything with a free number. Metrics: luminance
PSNR, blurred-luminance MAE / bias / NCC, and blurred CIELAB dE76 / dEab /
chroma (GT chroma 13.25). Scripts: `wt-colour/{gtscore,colscore,split,
matpref,units,sbs}.py` on ws-2.

**Production defaults are UNCHANGED** by this entry: every change below is a
flag (default = old behaviour) or a content tool. The measurements are what a
deployment decision needs.

### 8a. Display chain and the unit scale (the 17-31 levels-too-bright)
- Production's display path is `clamp(rgb,0,1)^(1/2.2)`; CS2 always tonemaps.
  The renderer already carries the shader-derived chain
  (`--tonemap filmic --post-order engine --tm-prescale 2.8 --srgb-encode true
  --post-decode`, post/tonemap.py).
- With exposure 1 that chain is +40 levels too bright; auto-exposure pins at
  the map's 1.1 maximum. Inverting the chain on GT pixels (`units.py`, 5 poses):
  **our radiance / engine radiance = 2.18-2.43, median 2.26**, the same on
  sun-lit and baked-only pixels -- one global scale, not the sun or the
  lightmap (the transcribed shader reads `lm0.xyz` directly,
  csgo_environment_ps.glsl:756-758 / :1227; sun = sRGB(255,247,235) x 3.0).
- Calibrated: `--pre-exposure 0.4425` (= 1/2.26, fitted -> NOT a default):
  PSNR odd/even 22.25/21.66, bias 0.0/+3.1, NCC-blur 0.898/0.866, dE76 8.74
  (production: 16.60/16.19, +30.9/+33.5, 0.902/0.875, 15.06).
- **Non-fitted reading that matches it:** the same chain WITHOUT the x2.8 at
  exposure 1.1 (the map's own post_processing_volume maximum, where AE pins):
  PSNR 22.08/**21.76**, bias -5.4/-2.1, NCC 0.898/0.866, dE76 9.08. 2.8/1.1 =
  2.55 ~ the measured 2.26. Leading hypothesis: the per-view exposure
  `_4459._m0` (never captured) cancels the shader's x2.8. Not proven -> recipe,
  not default: `--tonemap filmic --post-order engine --srgb-encode true
  --post-decode --tm-prescale 1.0 --pre-exposure 1.1`.
- Vulkan: tone_encode.comp mode 2 / pm_composite.comp use_lut 2 read an exact
  per-channel table over every float16 built by torch's own `_tone_encode`
  (vk_render/tone_lut.py); the exporter ships it as static/TONE_LUT_F/U8 for
  vkr_render. Bloom / auto-exposure / --post-cc are refused (not per-element).
  `--vk-check`, surf_fam window, calibrated chain: encoded / post_encode_u8 /
  post_blur_u8 max|d| 0, 4/4 frames PSNR inf.

### 8b. Material colour (grey where CS2 is orange / red / green)
Root causes, from the real .vmat_c files (ws-1 build 2000880 = GT build):
1. `ash_to_world.py` ships `face_params` all-ones and never fills vcmode, so
   per-layer colour correction never runs: e.g.
   `inferno_tile_floor_04_blend` declares g_vTextureColorTint1 =
   (0.627, 0.169, 0.118) -- the red floor drawn grey. 98 of 327 materials carry
   non-neutral correction.
2. CS2's MODEL TINT (layer N *= mix(1, COLOR_0, g_flModelTintAmount *
   g_bModelTintN); csgo_glass form at stages/56_alpha_test.py:44) is never
   applied; the painted COLOR_0 holds the colour (facade_01_basic COLOR_0
   mean (0.87, 0.71, 0.51)); `_notint` materials are exactly the ones that set
   both gates 0 (17 layer-1 / 28 layer-2 gates off on Inferno).
Tools/flags: `packtools/fam_analysis/graft_mat_params.py` (writes mat_params
(M,15) + mat_mtint + real vcmode into a COPY of the pack; 04_part.py expands
mat_params per face), `--vc-tint model`, `--tint-space linear` (tints as
linear-light factors on the sRGB-space albedo: the sRGB reading made tinted
surfaces maroon / olive -- too dark).
Measured (grafted pack `wt-colour/graft2/`, not deployed):
- non-fitted, production display (`--vc-tint model --cc-mode tint
  --tint-space linear`): chroma 10.0 -> 12.3, dEab 5.65 -> **4.10**, dE76
  15.1 -> 12.2, PSNR 16.6/16.2 -> 17.6/17.4, NCC 0.902/0.875 -> 0.895/0.847.
- on the calibrated chain: dE76 8.74 -> **7.71**, dEab 6.23 -> 4.61, PSNR
  22.25/21.66 -> 21.83/21.25, NCC 0.898/0.866 -> 0.893/0.841.
- per material (12 poses): facade_01_basic dE 17.9 -> 0.3 (layer-1 tint),
  facade_01_dirty 18.5 -> 4.6, painted wood 15.7 -> 2.2.
- `--cc-mode full` (brightness/contrast too) is worse (the 0.186 brightness on
  tile_floor_04 makes it near-black) -- the operator order of brightness is
  not established; tint-only is what the evidence supports.
Remaining: the tint MASK (S_TINT_MASK from the height page green, tint
gating at glsl:600-604) is not in the pack (mat_tm is AUX_WHITE on 327/327),
so model tint paints whole layers (pose 23's upper wall turns green); the
colour-correction LUT (--post-cc) is not extracted; textures are 64x64 pages.
Vulkan / vkr_render REFUSE --vc-tint / --tint-space (not ported).

### 8c. Rule compliance
No data deleted (two scratch AOV files of my own were reduced before the
no-delete rule; noted). The graft writes new files only; deploying a grafted
pack replaces `content/worlds/de_inferno.pt` and needs user approval.

## 10. Scene exposure derived from the game files (not fitted)

**Question.** FIXES #8 matched the 48-pose GT with the engine post chain only at a
fitted pre-exposure of 0.4425 (or "no x2.8 at 1.1"). Is that the engine's exposure?

**Read out of CS2 build 2000880 (ws-1 `~/cs2/game`, the GT build):**

- `post_process_vulkan_50_ps` (decompiled, all 936 variants): colour =
  `pow(sRGB(Hable(min(scene * (_4459._m0 * _4349._m0) * 2.8, _4349._m7)) * _4349._m8),
  _5618._m3 * 0.4545)`. Every variant has the x2.8; 792 have the exposure multiply +
  Hable. `_4459` is the per-view constant buffer (set 1, binding 1), `_m0` at byte
  offset 288 (`g_flToneMapScalarLinear`); the world shaders do not read offset 288
  (no pre-exposure in the lighting pass; their per-view float at 300 is time).
- `_4349` is `PostProcessingTonemapParameters_t` (libmaterialsystem2): `_m0` is the
  exposure-bias term, 2^ExposureBias = 1 for de_inferno_prefab.vpost.
- `_5618._m3` is `r_fullscreen_gamma`, registered in librendersystem*.so with default
  `0x400ccccd` = 2.2, so the final pow is the identity at default brightness; the GT
  manifest records no gamma change.
- `histogram_cs_vulkan_50_cs`: 256 bins of
  `clamp((log2(max(dot(rgb, (0.2125, 0.7154, 0.0721)), 0.005)) - m1) * m2, 0, 1)`,
  16x16 groups, atomics into a buffer. No GPU pass turns it into an exposure.
- `libscenesystem.so` `CTonemapSystem` (Ghidra, base 0x100000):
  - update `FUN_004958e0`: `target = 0.18 / L` (DAT_00293510 = 0.18);
    10-sample ring averaged with weights 1.0 .8 .6 .4 .2 0 .2 .4 .6 .8 (normalised);
    clamp to [min, max]; times a scale (default 1.0); adapted in log2 space at
    separate up/down rates; faded; written to the per-view `_m0`.
  - band resolution `FUN_004955b0`: `mat_tonemap_force_min/max` if >= 0, else the
    post_processing_volume's min/max if >= 0, else engine defaults 0.25 / 8.0
    (constructor `FUN_004957d0`; gameinfo.gi may override via
    Engine2/RenderingPipeline Tonemapping_DefaultAutoExposureMin/Max — CS2's doesn't).
    `mat_tonemap_uncap_exposure` widens it to (0, 100).
  - the `mat_tonemap_force_percent_target / percent_bright_pixels / average_lum_min /
    rate / log_lum_min / log_lum_max / accelerate_exposure_down` convars are
    registered but have no readers: the Source-1 percentile algorithm is gone.
  - L is set through vtable slot 8 (`0x00495330`, `xchg %eax, 0x4c(%rdi)`), called
    from libclient.so via a virtual call. **How L is reduced from the histogram is not
    recovered** (needs a full libclient analysis).
- de_inferno's `post_processing_volume` sets only enableexposure, min 0.8, max 1.1,
  speeds 1.0/1.0, fade 1.5 (full entity dump); every other field takes the defaults.

**Conclusion.** For any scene, the engine's exposure on de_inferno is in **[0.8, 1.1]**
(the band clamp is unconditional unless `mat_tonemap_uncap_exposure` is set), and the
post chain after it is fully determined (x2.8, Hable W=4, sRGB, gamma identity). So the
0.4425 of #8 cannot be an exposure: with E in [0.8, 1.1] the GT still needs our scene
radiance divided by ~1.8-2.5. **The brightness gap is upstream of the post chain**
(lighting / material units, e.g. the colour-correction and model-tint factors #8 found,
which are mostly < 1), and should be closed there, not with an exposure constant.

**What changed.** `post/tonemap.py` records the derived controller (AE_KEY 0.18, the
history weights, default band 0.25/8.0, band resolution, display gamma 2.2) with
binary citations; `--pre-exposure` help says the factor is not an exposure. No
production default or kernel changed (references and parity unaffected).

**Not done.** The per-frame controller (needs the unrecovered L reduction), its
Vulkan/C++ port, and new GT numbers — there is nothing new to score until the
radiance gap is found.
