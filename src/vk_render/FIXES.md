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

## 9. Engine material colour from the game files (colour matrices, tint masks, model tint)

**Task.** Replace #8b's flag-gated approximations with the colour chain the
transcribed CS2 shaders actually run, built from game data only (build 2000880,
ws-1 `~/cs2/game`). Nothing below is fitted to the GT.

### 9a. What was missing, and where it lives in the files
| data | where in the game files | pack before |
|---|---|---|
| per-layer colour matrices `g_mTextureColorAdjustN` (tint . CC) and `g_mTextureAdjustN` (CC only) | NOT in the .vmat_c: they are `m_sourceType 6` *expressions* in `csgo_environment(_blend)_vulkan_50_ps.vcs` (`shaders_vulkan_dir.vpk`), `m_variableDescriptionArray[*].m_pCompiledExpression`, evaluated by `libmaterialsystem2.so` | `face_params` all-ones (#8b) |
| the expression inputs: `g_vTextureColorTintN`, `g_flTextureColorContrast/Saturation/BrightnessN` | .vmat_c `m_vectorParams` / `m_floatParams` | partly (#8b graft, tint only) |
| `TextureAverageColor(g_tColorN)` (CC pivot) | the compiled colour .vtex_c DATA header `reflectivity` xyz (linear) | absent |
| tint-mask gate `g_bAdjustBaseColorN = (g_nColorCorrectionModeN == 1)` ("Mask only Tint"), `g_bModelTintN`, mask contrast/brightness | .vmat_c int/float params + vcs expressions | absent |
| tint MASK | G channel of the compiled `g_tHeightN` (vcs texture processor: TextureTintMask -> dst channel 1; R = height) | placeholder white pages (327/327 AUX_WHITE) |
| model-tint colour | per-instance `m_vTintColor` (RGBA8 sRGB) -> pack `vcolor` (`ash_to_world.py:844-859`), amount `g_flModelTintAmount` | carried, never applied |
| material occlusion | colour texel ALPHA (vcs texture processor TextureAmbientOcclusion -> channel 3; glsl :566 `_14713`) | renderer reads `mat_ao_pages` instead |
| vertex-colour tint `g_vColorTint x mix(1, COLOR_0.rgb, COLOR_0.a)`, gated by `g_nVertexColorModeN` (0 Masked / 1 Unmasked / 2 Disabled) | COLOR_0 vertex stream of the world meshes | **NOT in the pack -- not implemented** (needs a geometry re-extraction) |

Expression bytecode decoded from the vcs (0x1D GETVAR + MurmurHash2(lower name,
0x31415926), 0x07 FLOAT, 0x06 FUNC id, 0x0D ==, 0x0E !=, 0x00 END); the function
table (24-byte entries) recovered from libmaterialsystem2.so relocations: 0x19
float3, 0x28 TextureAverageColor, 0x2e MatrixMultiply, 0x30 MatrixColorCorrect2,
0x36 MatrixColorTint2. **The matrices are produced by calling CS2's own
`MatrixColorCorrect2` / `MatrixColorTint2` / `MatrixMultiply` out of
`libmaterialsystem2.so`** (ctypes, prologue bytes pinned, sha256 recorded in the
pack as `ecc_src`), so the operator order of brightness/contrast/saturation that
#8b could not establish is the engine's own. Measured convention: column-vector,
translation in m[3]/m[7]/m[11]; a grey tint is the identity (luminance-preserving).

Tool: `packtools/fam_analysis/colour_graft.py --game G --map M --pack IN --out OUT
--libdir DIR [--list-chunks]` -- writes a COPY of the pack with `ecc_*` tables
(fam, amount, mfull/madj (M,2,16), gate, tm, mtgate, tmask) and the real tint-mask
pages. REFUSES (never placeholders) on an undecodable texture, a missing chunk,
an unknown shader expression or a library whose prologue bytes differ.
de_inferno: 148 env + 69 blend materials, 41 "Mask only Tint" layers, 286 masks
-> 176 tint-mask pages.

### 9b. Order and colour space (from the shader code, not from scores)
`csgo_environment_blend_ps.glsl:589-604` (layer 2 :878-885), in LINEAR light
(the colour texture is sampled as sRGB):
```
c1 = gate ? M_adj . c : c                       // g_bAdjustBaseColorN
m  = clamp((tmC (h.g - 0.5) + 0.5) tmB, 0, 1)   // tint mask, height .g
c2 = mix(c1, M_full . c, m)                     // M_full on the ORIGINAL c
c3 = clamp(mix(c2, n min(L/Ln, 3 L max(t)), vColor.w m g_bModelTintN), 0, 1)
```
`t` = sRGB->linear (piecewise, `blend_vs_base.glsl:124-198`) of the instance tint,
`vColor.w = g_flModelTintAmount (1 - min(t))`, `n = normalize(max(t, .001))`,
L / Ln = Rec.709 luminance (0.2125, 0.7154, 0.0721). csgo_environment
(`_ps_shaderquality1.glsl:486-577`, S_MATERIAL_REFERENCE 0): `c2 = mix(c, M_cc . c,
m)` (CC only, no tm contrast/brightness), model tint ungated. Renderer:
`stages/57_simple3lp.py ecc_layer`; it linearises the sRGB-space texel (x^2.2, the
renderer's existing decode), applies the above, and re-encodes (x^(1/2.2)) so the
rest of the pipeline is unchanged. `--material-colour engine` (default) is active
only when the pack carries the tables; `legacy` = the old path.

### 9c. Measured (48-pose GT preset 3, ODD/EVEN split; colour metrics poses 1-47)
Grafted pack `ws-2:wt-ccontent/out/de_inferno.ecc.pt`. EVEN = held out.

| run | EVEN PSNR | MAEb | bias | NCCb | dE | dE76 | dEab | dChroma | chroma (GT 13.25) |
|---|---|---|---|---|---|---|---|---|---|
| production chain, legacy colour | 16.19 | 34.6 | +33.5 | 0.875 | 15.80 | 15.06 | 5.65 | -3.24 | 10.01 |
| production chain, **engine colour** | 17.17 | 30.3 | +29.3 | 0.905 | 12.72 | 12.58 | **3.54** | -1.64 | 11.61 |
| + colour-alpha material AO | 17.35 | 29.5 | +28.4 | 0.905 | 12.42 | 12.29 | 3.58 | -1.68 | 11.57 |
| real chain E=1.0, legacy | 14.70 | 43.0 | +42.3 | 0.867 | 18.76 | 18.01 | 5.37 | -4.19 | 9.06 |
| real chain E=0.8, engine | 17.76 | 28.3 | +27.3 | 0.899 | 12.10 | 11.88 | 3.64 | -3.12 | 10.14 |
| real chain E=1.0, engine | 15.50 | 39.2 | +38.4 | 0.898 | 15.96 | 15.77 | 3.50 | -2.91 | 10.34 |
| real chain E=1.1, engine | 14.64 | 43.9 | +43.3 | 0.896 | 17.70 | 17.52 | 3.48 | -2.86 | 10.39 |
| real chain E=0.8, engine + AO | 17.94 | 27.6 | +26.5 | 0.899 | 11.83 | 11.62 | 3.67 | -3.15 | 10.11 |
| real chain E=1.0, engine + AO | 15.66 | 38.4 | +37.6 | 0.898 | 15.66 | 15.48 | 3.52 | -2.94 | 10.31 |
| real chain E=1.1, engine + AO | 14.79 | 43.1 | +42.4 | 0.897 | 17.39 | 17.21 | 3.49 | -2.89 | 10.37 |

Real chain = `--tonemap filmic --post-order engine --tm-prescale 2.8 --srgb-encode
true --post-decode --pre-exposure E` (#10). Hue error (dEab) drops 5.65 -> 3.5 on
both chains and NCC rises 0.87 -> 0.90; the chroma deficit halves on the
production chain. Images (ws-2 `wt-ccontent/out/f9/{prod,chain}_sbs.png`, poses 4
12 22 36): the red facade, orange plaster, green paint and BLUE door (legacy:
brown wood) now match the GT.

**Brightness (coordinator's ask): NOT closed, and not on the material side.** On
the real chain the image is still +27 (E 0.8) to +43 (E 1.1) levels too bright on
held-out poses. Checked, from the files:
- colour-correction / model-tint factors: now applied exactly; they lower the bias
  by ~4 levels (42.3 -> 38.4 at E 1.0), not by 2x;
- material AO: CS2 reads the colour ALPHA (mean 0.81 over Inferno faces) where we
  read `mat_ao_pages` (mean 0.98, mostly the white sentinel); switching
  (`--material-ao colour-alpha`, torch-only measurement flag) moves the bias by
  < 1 level -- AO multiplies only the indirect term;
- albedo decode x^2.2 vs the sRGB EOTF: differs by < 0.01 linear in the mid-tones,
  cannot be 2x;
- sun colour: sRGB EOTF of the light entity colour x brightness 3.0, from the
  sidecar (`stages/07_part.py:118-145`) -- consistent with the entity;
- composition (`env :1587-1609`): `(direct + irradiance (1 - E) AO) albedo (1 -
  metal) + spec`, no 1/pi, lightmap used raw; directional lightmap only
  redistributes by normal (= L when N = dominant direction), so it is not a
  uniform factor either.
The ~1.8-2.5x therefore sits in the lighting magnitudes (lightmap/irradiance
decode scale or the direct-light units), not in material colour; that is the
next investigation, and nothing here was fitted to hide it.

### 9d. Vulkan / native port and parity
`shaders/shade_albedo.comp` carries the same chain behind push `ecc_on`
(bindings b10 f_mid, b11 instance tint, b12 packed per-material table ECC_TAB
(76 floats: fam, amount, then per layer mfull[16] madj[16] gate tmC tmB mtgate
tmask), b13 tint-mask pages), op-for-op with torch (`precise`, `powf_cuda`,
`div_rn`, `sqrt_rn`, the (x0 + x2) + x1 3-wide sum). The table is packed once in
`stages/04_part.py` and exported as statics (ECC_TAB / ECC_PAGES / ECC_TM / ECC_K,
`81_vk_backend.py`), so `passes_geom.py` and `native/passes_geom.cpp` bind the same
bytes. Packs without the tables: `ecc_on = 0`, output unchanged.
Parity (ws-2 GPU 0, grafted pack, saves only on gate failure -- none saved):
- torch vs Python Vulkan, `--vk-check`, ticks 530-546 on ego / gow / sm64 / ac plus
  surf_fam: **8/8, 8/8, 8/8, 8/8 and 4/4 frames pass the gate**, lod/culling equal in
  every batch; `alb_shade` (this kernel's output) and `alb_b` are **bit-identical**
  (0 differences) with the engine path live. The first non-identical AOV is `alb`
  (max 7.4e-6, mean 3e-11, downstream of shade_albedo in the surface pass); the
  SAME numbers frame for frame on the ungrafted pack (ego baseline run), so it
  predates this change.
- native `vkr_render` vs Python Vulkan (prodw argv with `--content-root` pointing at
  the grafted pack, bundle exported, PNGs byte-compared): ego 8 frames and surf_fam
  4 frames, **0 differing values**. (Exporting with the bare `--world` argv of
  `e2e_run.sh` gives a bundle without `_WATER_NOISE` -- it is created lazily in the
  warm-up only when water is drawn -- and vkr_render refuses it: pre-existing, export
  with the prodw argv.)

### 9e. Other maps
de_dust2 and de_mirage are built on `csgo_lightmappedgeneric` /
`csgo_vertexlitgeneric` (dust2 172 + 78 of 276 materials, mirage 164 + 153 of
339), not csgo_environment: the graft grades 1 material on each (identity) and
changes nothing, correctly -- this chain is not theirs. Their colour data is
mostly neutral (only roughness brightness/contrast; dust2 8 non-neutral
`g_vLayer1Tint`, 47 `g_vLayerBorderTint`), but `g_flModelTintAmount` is 1.0 on
228/229 dust2 materials, so instance model tint is live there. Deriving those two
shaders' chains from their own .vcs (same tooling) is the follow-up; no GT exists
for either map, so it could only be checked visually.

### 9f. Deployment / references
Not deployed. The grafted pack is staged BESIDE production on ws-2 as
`content/worlds/de_inferno.ecc.pt` (sha256 49e97af8...; `de_inferno.pt` untouched).
Deploying = `mv de_inferno.pt de_inferno.pre_ecc.pt && mv de_inferno.ecc.pt
de_inferno.pt` (nothing deleted). Held back because the paired `_prodw5`
reference dumps cannot be written: 4 x 14-15 GB against 45 GB free would cross the
30 GB floor, and swapping the pack without them makes every torch-vs-`_prodw4`
reference check fail. Needs a user decision (free space, e.g. approve retiring
`_prodw4`, or deploy without references). The production default flag is already
`--material-colour engine`, so deployment is the pack swap alone.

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

## 11. The ~2.3x brightness gap is NOT in the lighting magnitudes (evidence; no change)

**Question.** After #9 (engine material colour) and #10 (exposure band 0.8-1.1, fixed
post chain), GT still needed our pre-post radiance divided by ~2.26. Is it the lightmap /
irradiance decode, the probe field, or the sun units? Tools: `vk_render/tools/gt_units/`.
GT = `preset3` capture (48 poses, build 2000880), inverted through the decompiled chain
`pow(sRGB(Hable(min(2.8*e*x, m7))*m8), r_fullscreen_gamma*0.4545)` (r0_m0) at e = 1.

**Measured (no fitted quantity):**
- **BC6H decode is exact.** `sh_check.py`: the solid-angle mean of our BC6H-decoded
  `env_cubemap_array.vtex_c` faces vs the float `CUBEMAP_RADIANCE_SH` stored in the same
  file (mean = Y00*c00): **0.9998** median over 116 probes (IQR 0.9986-1.0006, every
  channel). The lightmap and sky cube use the same decoder and format (19, unsigned).
- **The lightmap is used raw by the engine**: `csgo_environment_ps` composes
  `(direct + lm.xyz * ao) * albedo*(1-metal)` (:1227-1241), no intensity uniform.
- **The factor is common to the SKY.** `regions.py` (poses 18, 43): sky 2.28 / 2.36 (tight
  IQR), sun-lit 2.36 / 2.54, baked-only 2.51 / 2.01. Our sky is `cube * 1.6` with the cube
  BC6H-exact and 1.6 read from the engine's own sky constants (07_part.py, wallA2 capture).
  Neither lightmap, probe, sun nor albedo touches the sky -> a lighting-magnitude error
  cannot explain it.
- **It is a pure scale, not a transfer-curve error.** `curve_test.py`: under the sRGB display
  reading the geometry ratio is flat across display levels 0.15-0.9 (2.2-2.8) and the sky
  2.2-2.4; the alternative "linear display" (an _SRGB->UNORM blit decoding the output) swings
  0.49-1.46 and is rejected. `gamma_scan.py`: no display exponent k (r_fullscreen_gamma
  != 2.2) with or without the real colour-correction LUT gives a flat ratio near 1.
- **It is constant across poses**, not scene-adaptive. `perpose.py` (7 poses, fresh renders):
  2.02-2.44, median 2.24, while GT mean display luminance spans 0.21-0.62 (dark interiors 6,
  22 and bright exteriors 2, 18 agree; corr -0.27). A free `0.18/L` exposure would move it
  strongly; a pinned or fixed scalar does not.
- **Ruled out from the files:** `.vpost` `m_flExposureBias` = 0.0 (`vpost.py`, full KV3 dump)
  -> `_4349._m0` = 1; `post_processing_volume` is `master: true` (map-wide band 0.8-1.1,
  `ppvol.py`); the sky-material scale in libclient (`0xda2e8f-0xda2f2e`:
  `2^g_flBrightnessExposureBias * 2^g_flRenderOnlyExposureBias` via `V_powf(2.0, .)`, read
  from the material that owns `g_tSkyTexture`) is a SKY scale, already inside the captured
  1.6; CTonemapSystem's getter (vtable slot 1, `0x395280`) returns the controller output
  unchanged.

**Conclusion.** Our scene radiance is engine-exact for the sky and its lighting terms use the
data raw as the engine does; the ~2.24x is a **scene-wide scalar between the HDR scene buffer
and the Hable curve** in the GT capture: effective `_4459._m0 * _4349._m0 ~ 0.446` (constant),
where the derived band says the controller alone gives 0.8-1.1. So the per-view
`g_flToneMapScalarLinear` (view constant offset 288) carries more than the controller output,
or the GT capture ran with a non-default value. Not recovered: the libclient code that fills
offset 288 (behind a virtual call; libscenesystem prints it at view +0x9d8). A single RenderDoc
capture of CS2 at one GT pose (RenderDoc 1.40 and `~/cs2-rdcap-inner.sh` exist on ws-1) reading
set 1 / binding 1 offset 288 settles it; no fitted constant is shipped meanwhile.

**Also found:** de_inferno_prefab.vpost has `m_bHasColorCorrection: true` with a 32^3 RGBA8
LUT (`[b][g][r]` layout, mean |LUT - identity| 0.043): a contrast S-curve on neutrals
(0.097->0.020, 0.29->0.235, 0.58->0.58, 0.87->0.91). The #8 inversion assumed an identity LUT;
the LUT variant should be part of the display chain once the post variant that runs is known.

**Changed.** Nothing in the renderer (production, references and parity unaffected); the
analysis tools are added under `src/vk_render/tools/gt_units/`.

## 12. Where the ~0.446 scene scale is not: GT capture settings, and how far the binary trace got

**Question.** #10/#11 leave an effective pre-tonemap scene multiplier of ~0.446 that the derived
exposure band (0.8-1.1), Inferno's vpost and the master post_processing_volume do not produce.
Either the per-view `g_flToneMapScalarLinear` carries another factor, or the GT capture ran with a
non-default setting. Read, not fitted:

**The GT capture used default settings (ws-1, read-only).**
- Launch (`~/gtq/launch.sh`, manifest `cs2_launch_argv`): `-insecure -novid -netconport 29000
  -condebug -conclearlog -w 1280 -h 720 -windowed -vulkan +sv_cheats 1 +sv_lan 1 +map de_inferno`,
  headless Xorg `:50`, frames grabbed with ffmpeg x11grab.
- Convar files actually read by the client (`~/.local/share/GSE Saves/730/local/cfg/`):
  `cs2_machine_convars.vcfg` has `r_fullscreen_gamma 2.2` (the default) and no exposure, tonemap,
  brightness or mat_* override; `cs2_user_convars_0_slot0.vcfg` has none either. `cs2_video.txt` is
  written by `~/gtq/mkcfg.py` with only the eleven shipped video keys (levels from
  `cfg/video_defaults_N.txt`).
- `autoexec.cfg` (`~/gtq/cfgbak/autoexec.cfg.orig`) and the capture prelude (manifest) set HUD,
  viewmodel, bot and round convars only. `gameinfo.gi` has no Tonemapping block, so
  `Tonemapping_DefaultAutoExposureMin/Max` take the engine defaults (#10).
- So no capture setting explains 0.446.

**A RenderDoc capture that would have answered it no longer exists.** `w4main/harness/renderdoc/
out/wallA2_run.json` records `/home/user/rdcap/caps/wallA2_rdc/cs2_2026.08.08_15.59_frame34253.rdc`
(5,486,104,257 bytes, sha256 266c0391...); `~/rdcap` is gone and no `.rdc` exists on ws-1. Its
analysis outputs (`out/wallA2_*`) record per-view texture slots, not the post-process constants.

**Binary trace (libscenesystem.so, build 2000880; Ghidra address = objdump address + 0x100000).**
- The view's constant block is printed by a debug HTML table whose field names are in .rodata
  (`m_viewConstantBufferData.g_vClipPlane0` at view +0x9c8, `.g_flToneMapScalarLinear` at view
  +0x9d8, read at objdump 0x2693f5); +0x9d8 is the shader's per-view offset 288, so the block
  starts at view +0x8b8.
- The block is filled by a straight copy from view +0x2b8.. to +0x8d8.. (objdump 0x427bb1-0x427d5d,
  delta 0x620): `g_flToneMapScalarLinear` = view **+0x3b8**.
- The writer of view +0x3b8 was not identified. The float stores to +0x3b8 found by scanning
  (0x21cf22, 0x222725) are bounding-box min/max updates in other structs, 0x204b9d is a
  constructor, and the 0x71c914 family writes a viewport rect at +0x9d8 of a different struct.
  It is most likely set through the view's virtual interface from libclient (the CTonemapSystem
  luminance setter is vtable slot 8, #10), which needs the libclient caller found.

**Status.** Nothing in the renderer changed; production, references and parity are unaffected.
Settling it needs either the remaining libclient trace (find who calls the view setter that writes
+0x3b8 and what it multiplies in) or a fresh RenderDoc capture at one GT pose (RenderDoc 1.40,
`launch_rdoc.sh`, `drive_capture.py` and `read_capture.py` are still on ws-1; it needs CS2 to run).

## 13. The full static trace of `g_flToneMapScalarLinear`: it is the auto-exposure value, nothing more (no change)

Static only (objdump + RTTI/vtable recovery from `R_X86_64_RELATIVE` relocs; ws-1 install, build
2000880; libs copied read-only; no CS2 run). Addresses are objdump addresses (Ghidra = +0x100000).

**Who writes it (libscenesystem.so).**
- The per-view constant buffer is built by `0x2a2a90` (called from `0x2a310b` with
  `rdi = layer+0x8b8`, `rsi = CSceneView`, `rdx = CSceneLayer`): it zeroes a 0x280-byte block and
  calls the filler `0x2a21f0`, which stores CB `+0x120 = s` and `+0x124 = 1/s` (`0x2a246b-0x2a24c8`).
  CB `+0x120` is the shader's per-view offset 288 = `g_flToneMapScalarLinear` (CB at layer +0x8b8,
  so layer +0x9d8 is what the debug HTML at `0x2693f5` prints). (#12's "+0x3b8" was the source of
  a separate snapshot copy at `0x427bb1`, not the writer.)
- `s = (layer.m_flTonemapScaleOveride != -1.0) ? layer.m_flTonemapScaleOveride
                                                : *CSceneView::vfunc[27]()` (`0x2a2b11-0x2a2b32`;
  -1.0 at .rodata `0x190f90`). `CSceneLayer` vtable slot 10 `0x202d70` writes the override at
  layer +0x8a0; the layer constructor sets it to -1.0 (`0x26517d`). `CSceneView` slot 27
  `0x2d7a00` returns `&view+0x3c64`; slot 28 `0x2d7a10` = `SetToneMapScale(const float*)` writes
  it; the view constructor initialises it to 1.0 (`0x2d946c`, .rodata `0x1915c0`).

**Who feeds the view (libengine2.so).** In the engine's per-view render setup
(`0x3b2059-0x3b2096`): `value = 1.0f; if (m_tonemapSystems[split]) value =
tonemapSystem->vfunc[1](); sceneView->vfunc[28](&value);`. The tonemap systems array (+0x3300) is
filled at `0x3ba770` through `ISceneUtils` (`SceneUtils_001`) vtable slot 19 = `CSceneUtils`
`0x385800` (creates `CTonemapSystem`, gated on the `SceneSystem/Tonemapping` feature). No
multiplier is applied between the getter and the view.

**The tonemap system (libscenesystem.so `CTonemapSystem`, vtable `0xa0c188`).**
| slot | addr | role |
|---|---|---|
| 0 | `0x395e40` | Update(time): target `0.18/L` (`0x193510`/`+0x4c`), 10-sample weighted history, clamp to [`+0x88`, `+0x8c`], × `+0x90` if > 0, log-domain adaptation at the up/down rates → `+0xc`; `+0x10 = +0xc` (or a decaying blend with `+0x18` when slot 7 armed it; ctor leaves it off) |
| 1 | `0x395280` | **Get current exposure = `+0x10`** (what the view receives) |
| 2/3 | `0x395290/0x3952a0` | get min / max |
| 4 | `0x395340` | SetParams(const float[6] or NULL) → `+0x70..0x84`, resolves `+0x88..0x9c` |
| 5 | `0x3952b0` | Reset(x) (x ≤ 0 → (min+max)/2) |
| 8 | `0x395330` | SetLuminance(L) → `+0x4c` |
Engine defaults (ctor `0x3957d0`, .rodata `0x18fbf0`, `0x1925e0`): min 0.25, max 8.0,
multiplier 1.0, rate 1.0, 2.0, 100; overridable by `gameinfo` `Tonemapping_DefaultAutoExposureMin/
Max`. Convars `mat_tonemap_force_min/max/...` override (default unset); `mat_tonemap_force_scale > 0`
or `mat_fullbright 1` pins the value (defaults: 0 / 0).

**What the client passes (libclient.so, `C_PostProcessingVolume` exposure update `0xe6e120`).**
Only when `m_bExposureControl` (`+0x105d`, entity key `enableexposure`) is set:
`params = { m_flMinExposure>0 ? it : 2^m_flMinLogExposure, m_flMaxExposure>0 ? it :
2^m_flMaxLogExposure, 2^m_flExposureCompensation, m_flExposureFadeSpeedUp, ...FadeSpeedDown,
m_flTonemapEVSmoothingRange }` (client schema offsets `0x103c..0x1058`, powf base 2.0 at
`0xafbca0`) → `CTonemapSystem` slot 4. Inferno's master `post_processing_volume` sets
`enableexposure true`, `minexposure 0.8`, `maxexposure 1.1`, speeds 1.0/1.0, and no
`exposurecompensation` key; the server constructor zero-initialises `m_flExposureCompensation`
(libserver `0xe1ac89`, schema offset `0xbec`), so the multiplier is 2^0 = 1.
Inferno's `.vpost` has `m_flExposureBias = 0` and no local-exposure / local-contrast operator.

**Result.** Under the GT capture's conditions (default convars, #12) the per-view
`g_flToneMapScalarLinear` = the settled auto-exposure, clamped to **[0.8, 1.1]** on Inferno, with no
further factor anywhere on the path (engine → view → layer → CB). It **cannot** produce the
measured ≈0.446 effective pre-tonemap multiplier. Not traced: how libclient/engine turns the GPU
histogram into `L` for slot 8 — irrelevant to this question because any `L` ends inside the band.
So the remaining ≈2.2× must sit before the post-process scalar (scene radiance, or a pass between
the scene and `cs2_post_process_ps`), or in how the GT frames were captured/encoded.
Nothing in the renderer changed (no fitted value introduced); references and parity are unaffected.

## 14. Upstream of post-process: capture, vpost, LUT, sky, MSAA, BC6H (evidence; no change)

Question: with #10-#13 proving the post-process scalar is the adapted exposure
s in [0.8, 1.1], where does the flat ~2.2x (ours/GT, sky + baked + sun-lit)
come from? Each candidate below was checked from files only (ws-1 build 2000880,
read/copy only; nothing run there).

1. **GT capture pipeline: no effect.** `~/gtq/capture.py:147` grabs with
   `ffmpeg -f x11grab -video_size 1920x1080 -i :50 -frames:v 1 out.png` (no
   pix_fmt/colour-range/-vf), and `:361` re-saves the RGB array losslessly with
   PIL. No YUV round trip, no filter, no compositor (`capture.py:18-21`); CS2 runs
   `-vulkan -windowed -w 1280 -h 720` under the sniper runtime (`launch.sh:52-56`).
   Brightness effect: 0.
2. **The vpost actually bound** is the one the master `post_processing_volume`
   names: `lighting/postprocessing/de_inferno_prefab/de_inferno_prefab.vpost`
   (map entity lump), read from pak01_394 @ 60137392: `m_flExposureBias 0.0`
   (so `_4349._m0 = 2^0 = 1`), Hable .15/.5/.1/.2/.02/.3 W 4.0, shadow/highlight
   bias 0, vignette and local contrast OFF, bloom `BLOOM_BLEND_ADD` strength 0.12
   (can only brighten), `m_bHasColorCorrection True` with a 32^3 RGBA8 LUT.
3. **The colour-correction LUT is a shadow-crushing S-curve, not a scale.**
   Grey axis (display in -> out): 0.097 -> 0.020, 0.194 -> 0.125,
   0.290 -> 0.235, 0.484 -> 0.463, 0.581 -> 0.580, 0.774 -> 0.804,
   0.968 -> 1.000. Linear-light out/in over display 0.2-0.8: min 0.555,
   median 0.933, max 1.088. It cannot make a flat 0.45; it does explain part of
   the "washed-out shadows" look, and we do not apply it (gap: apply it after the
   sRGB encode, from the post-process LUT combos).
4. **Fade overlay ruled out.** The post shader's
   `mix(c, mix(m1.rgb, m1.rgb*c, m2), m1.w)` after sRGB could only cap display
   values at (1-w)*255; GT per-pose maxima reach 255 (preset3: min 191, median
   254, max 255; up to 2.3% of pixels >= 250), so no fade was active.
5. **MSAA resolve: no scale.** Per `post/msaa_resolve.py` (RenderDoc XML of the
   wallA2 capture) the HDR target resolves by `vkCmdResolveImage` (average); the
   shipped `msaa_resolve` shader is a flat 1/N.
6. **BC6H decode is on the right absolute scale**: decoded probe-cube mean vs
   the stored float radiance SH = 0.9998 (`tools/gt_units/sh_check.py`).
7. **New engine fact: the SKY is written pre-exposed.** `sky_vulkan_50_ps`
   (csgo_core, all 24 variants decompiled) ends
   `out.rgb = max(cube * _5618._m0 * _5618._m1 * _5618._m2.xyz, 0) * _4459._m0`
   with `_4459._m0` = per-view offset 288 = the same s the post shader applies;
   the `csgo_environment` pixel shader's view block does NOT declare offset 288.
   So in the game the sky reaches Hable as `sky * s^2` and the world as
   `world * s`. Our sky pass omits the first s (matters only on the real chain).

**Inconsistency that settles nothing statically:** with s in [0.8, 1.1], the
game can differ from our pre-post radiance by at most 1/s^2 <= 1.56 (sky) and
1/s <= 1.25 (world), yet both measure ~2.2. So one of the premises is false for
the GT frames: either s at capture time was outside the band (~0.66 would fit
the sky via s^2, not the world), or the engine binds scene inputs different from
ours (sky material constants `_5618` 2.0*1.0*0.8 were read from a different
capture; sun colour/brightness and the lightmap as actually bound).

**One RenderDoc capture at a GT pose (e.g. pose 18, preset 3) settles it.**
Read: (a) the post-process draw's per-view CB set 1/binding 1 offsets 288 (s)
and 292 (1/s), its `_4349` block m0-m8 and `_5618` m1 (fade), m3 (gamma);
(b) the resolved HDR scene `R16G16B16A16_SFLOAT` at one sky pixel, one sun-lit
wall pixel and one shadowed (baked-only) pixel, compared with our pre-post
radiance at the same pixels; (c) the sky draw's `_5618` m0/m1/m2;
(d) for the wall draw, the bound lightmap texel and the scene constant block
(sun colour/brightness, `_5538`/`_5037`); (e) the exposure/histogram readback
buffer for that frame. The existing tooling on ws-1 (`~/rdcap/launch_rdoc.sh`,
`drive_capture.py`, `read_capture.py`, RenderDoc 1.40) can take it; running it
needs the user's go-ahead.

## 15. CS2's auto-exposure, derived end to end; the "band not applied" hypothesis fails

**Which band applies at the GT poses (static, cited).** The camera services'
`m_PostProcessingVolumes` list (schema offset 296) is filled by the SERVER:
non-master volumes on StartTouch (libserver `0xe02690`), **master volumes for every
player on Activate (`0xe07850`), on their enable input (`0xe076a0`) and on the game
events `player_activate` / `player_respawned` (listener `0xe07ee0`)**. de_inferno's
only volume is master, StartDisabled 0, enableexposure 1 (entity dump), and has no
`env_tonemap_controller`. The client (`0x173fc10` → `0x173fa50`) makes the last list
entry the active volume and, with exposure control set, calls `0xe6e120`, which passes
{min, max, 2^compensation, fade speed up/down, EV smoothing range} to CTonemapSystem
SetParams (slot 4). Only with NO active volume does it fall back to the engine
defaults (SetParams(NULL) at `0xdf8ae0` → 0.25 / 8.0). So a GT capture (connected
player, `noclip`, `setpos`) runs with **0.8–1.1**: the hypothesis is false.

**Scene luminance L (static, cited).** Two passes of `histogram_cs_vulkan_50_cs`
driven by libclient's `CHistogramRenderer` (vtable `0x4430090`; passes "Resolve +
Build Luminance Histogram" / "Average Luminance Histogram"): build (variant r0_m1)
bins every pixel of the stored HDR scene by
`uint(clamp((log2(max(dot(rgb,(.2125,.7154,.0721)),0.005)) + 8) * (1/13), 0, 1)*255)`;
average (r0_m2) writes `L = exp2(mean(bin)/255 * 13 - 8)` — the cbuffer is filled at
libclient `0x204c2a0..0x204c357` from `0xafd1a8` = (-8, 13) and `0x3d9d89d9` = 1/13,
sample step 1 (only vendor 0x8086 subsamples). `CHistogramReadback` slot 3
(`0x20363f0`) hands the single float to SetLuminance (slot 8). L is therefore the
geometric mean of the (13-stop-clipped, 1/255-quantised) scene luminance.

**Controller (static, cited, libscenesystem `FUN_004958e0`/`FUN_00495340`/
`FUN_004957d0`).** T = 0.18/L; first 9 frames use clamp(T), then a 10-entry ring
weighted 1 .8 .6 .4 .2 0 .2 .4 .6 .8 (oldest→newest) / 5; clamp to [min, max];
× scale (2^0 on Inferno); log2-space approach at rate up/down (EV/s; 1.0/1.0 on
Inferno), slowed to ½·ΔEV inside the smoothing range (0 on Inferno: unset, zeroed by
the server constructor), never overshooting; initial exposure 1.0. Implemented as
`post/tonemap.py` `histogram_luminance` + `EngineExposure` (float32, step for step),
unit-tested (`tests/test_engine_exposure.py`, 6 pass).

**Renderer.** `--engine-exposure on` (off by default): per frame, in frame order, one
state per session agent (warm-up isolated), latency one frame (the readback cannot
reach the frame it measured; deeper latency is not recovered), the sky pre-multiplied
by the exposure before the scene store (sky_vulkan_50_ps), L from the STORED scene,
and the same exposure for the world and the playermodel layer.
`--engine-exposure-settle on` runs each row's camera to convergence (stills; the GT
capture photographs a pose only once consecutive frames stop changing).
`packtools/vpost_extract.py` writes the vpost's 32³ colour-correction volume
(`content/worlds/de_inferno.cc_lut.npy` on ws-2) for `--post-cc`. Flag off: output
unchanged (base vs branch on the gow production window: 1 pixel × 1 code on 1 of 4
frames, the known torch-setup nondeterminism).

**GT result (48 poses, preset 3, nothing fitted; odd / held-out even, pose 0 excluded):**

| run | PSNR | bias (levels) | dE76 | dEab | chroma (GT 13.5/13.8) |
|---|---|---|---|---|---|
| production display | 17.43 / 17.17 | +28.2 / +29.3 | 13.4 / 13.7 | 4.17 / 4.52 | 12.0 / 11.8 |
| engine chain + LUT + derived AE, band 0.8–1.1 | 16.02 / 16.02 | +34.4 / +34.3 | 15.2 / 15.1 | **3.22 / 3.37** | **13.45 / 13.43** |
| same, engine-default band 0.25–8 (the hypothesis) | 17.42 / 17.01 | +20.5 / +26.6 | 13.3 / 15.2 | 3.18 / 3.90 | 13.7 / 14.4 |

Computed exposures at the GT poses (band 0.8–1.1): 0.80 on 30 poses, 1.10 on 11,
in-band on 7 (0.81–1.00). With the default band they would range 0.26–3.83 — so if
the band were not applied the GT frames would vary in brightness far more than
they do, whereas the measured ours/GT gap is nearly constant (2.02–2.44, #11).
Neither band brings the brightness in; the colour is now right (chroma matches GT),
the remaining error is brightness/contrast (GT shadows much darker). Side-by-side:
ws-2 `/dev/shm/ae/sbs.png` (RAM disk; GT | production | derived AE | default band,
poses 4, 18, 22, 36).

**Conclusion.** The exposure chain is now fully derived and it is NOT the cause: the
engine's exposure at these poses is 0.8–1.1 and cannot produce the ~0.45 the frames
imply. The remaining ~1.8× (at e = 0.8) is in the scene radiance the histogram and
the post chain see, i.e. upstream (#11–#14). One finding from the entity dump worth
following: `env_sky` has `brightnessscale 0.5`, while our sky level (1.6) came from a
capture's constants — a sky-only factor of 2 if it is applied separately.

**Not done** (since done: #15b). Vulkan / C++ port: both paths now REFUSE `--engine-exposure on`
(passes_geom `_REQUIRE`, tone_lut, native passes_geom). The derived chain also needs
the 3D colour-correction LUT, which the Vulkan tone path never supported (its table
method is per-channel), so an exact port needs a GLSL engine post chain (Hable /
sRGB via the powf port / trilinear LUT) plus a histogram kernel whose log2 matches
CUDA's log2f, and the controller (CPU, per agent, frame order) in the C++ driver.

## 16. Scene radiance from the files: sky level derived (1.0), q1 direction page in the mesh TBN; world gap localised

All derived from files (ws-1 build 2000880, read/copy only); nothing fitted. Renders: ws-2, 48-pose
preset3 GT, the derived chain of #15 (`--tonemap filmic --post-order engine --tm-prescale 2.8
--srgb-encode true --post-decode --post-cc <cc_lut> --engine-exposure on --engine-exposure-settle on`).

**Sky level (new `--sky-params`, `packtools/sky_params_extract.py`).** The sky radiance scale is
`2^g_flBrightnessExposureBias * 2^g_flRenderOnlyExposureBias * sRGB_EOTF(tint/255) * brightnessscale`:
- libclient `C_EnvSky` schema (`m_vTintColor +0xf49`, `m_flBrightnessScale +0xf54`, relocation table
  at 0x450fa40): `0xdfdd35` converts the 0-255 tint with the sRGB EOTF (`0x230d380`), `0xdfdf70-
  0xdfdf9b` multiplies by brightnessscale when > 0, `0xdfe1e3-0xdfe1fa` stores the vec3 on the sky
  scene object `+0xd8`; libscenesystem `CSceneSkyBoxObject` draw (vtable 0xa0b0f0, `0x335ae0-0x335b76`)
  writes it to the draw's render attributes (token `0x99e6002a`, w = 0).
- the sky material `materials/skybox/test/s2_de_inferno_sky01.vmat_c` (sky.vfx): only
  `g_flBrightnessExposureBias 1.0`, `g_flRenderOnlyExposureBias 0.0` (2^x each, libclient 0xda2efe).
- de_inferno: enabled env_sky `[PR#]13276_MAT_sky` brightnessscale 0.5, tint white (the other,
  `_LIGHT_sky`, is StartDisabled) -> **1.0**, achromatic. The capture-read 1.6 (2.0*1.0*0.8; the 0.8
  member is evidently not this attribute) left the sky 1.57-1.69x too bright on every pose.
- Sky region ours/GT after: **0.983 (pose 18), 1.053 (pose 4)**, IQRs within ~5% (before 1.573 / 1.685).

**q1 directional lightmap (`--gt-lm-direction`), corrected.** csgo_environment_ps_shaderquality1
`:817-831` redistributes the lightmap by a direction page in the **mesh tangent frame**: T = vertex
tangent (location 8, w = sign), B = cross(vertex normal, T)*sign (`:297-299`), N = geometric normal
(`:275`, `:798`); n_tangent = (n.T, n.B, n.N). The renderer passed the WORLD normal, which darkens
every surface that doesn't face the baked direction (bias +34 -> +12 on GT — an artifact). Now the TBN
is built from `fam["tan4"]`/`fam["n_geo"]` (identity if they don't reach the call); measured mean gain
0.996, 74% of luxels exactly identity; GT effect nil (it only responds to normal-map tilt). Also
guarded: zero-length shading normals (uncovered pixels) now keep the flat value instead of NaN
(which crashed the colour-correction LUT gather). Page: `packtools/lightmap_extract.py --entry
lightmaps/directional_irradiance.vtex_c` (de_inferno: 4096^2 BC1). Production never binds it (off).

**GT (48 poses, odd / held-out even, absolute):**

| run | PSNR | bias | dEab | chroma (GT 13.46/13.81) |
|---|---|---|---|---|
| A derived chain (#15) | 16.02 / 16.02 | +34.4 / +34.3 | 3.22 / 3.37 | 13.45 / 13.43 |
| C A + direction page (TBN) | 16.04 / 16.02 | +34.2 / +34.1 | 3.22 / 3.37 | 13.43 / 13.39 |
| D C + derived sky level | 16.05 / 16.07 | +34.0 / +33.5 | 3.23 / 3.41 | 13.48 / 13.50 |

**Where the world gap now sits** (`tools/gt_units/regions_derived.py`: inverts LUT(grey) -> sRGB ->
Hable/F(W) -> x2.8 -> /s, sky /s^2, vs our `scene_rgb`; median ours/GT): sun-lit **1.84-1.87**,
baked-only **1.42-1.60**, consistently across poses 4, 18, 22, 43 (s = 0.8; pose 22 s = 1.1). So it is
NOT one factor: the direct (sun) term carries an extra ~1.2x over the baked term, and the baked term
itself is ~1.5x. Ruled out so far (#11, #9): BC6H decode, lightmap used raw by the shader, sun colour
= capture (3.0, 2.79, 2.49), material colour, sRGB decode, constant ambient (g_vSunAmbient 0).
Next file-only leads: the direct BRDF normalisation in csgo_environment q1 vs our gt_direct, and
whatever multiplies `lm.xyz` before `:1227` (occlusion page channels, AO source) on baked-only pixels.

**To port (Vulkan/C++, for the PORT fork):** (1) `SKY_LEVEL` is a namespace global already read by
`passes_geom` sky_pass and exported in bundles — no code change, just honour `--sky-params`;
(2) `lm_directional_reconstruct` in the TBN (new inputs tan4, n_geo; identity without them; NaN ->
flat), only when `--gt-lm-direction` is given (no Vulkan kernel exists for the q1 page yet).

Images: `/tmp/claude-1000/tardigrade-re/sbs16.png` (GT | #15 | #16, poses 4/18/22/36). Renders in
ws-2 `/dev/shm/rad/png_{A,C,D}`; Inferno sidecars `/dev/shm/rad/de_inferno.{lm_direction.npy,
sky_params.json}` (RAM; not deployed to content/).

## 15b. `--engine-exposure on` ported to Vulkan and C++ (exact)

The derived auto-exposure + engine post chain of #15 now runs in the Python-driven
Vulkan passes and in `vkr_render` instead of being refused. Same flags as torch:
`--tonemap filmic --post-order engine --srgb-encode true --tm-prescale 2.8
[--post-cc <map>.cc_lut.npy] --engine-exposure on`.

**Kernels.**
- `ae_frame.comp` — one frame: sky pre-multiplied by that frame's exposure (sky_vulkan_50_ps,
  #14), the RGBA16F scene store, and the histogram build (`histogram_cs` r0_m1) with an atomic
  bin sum. Its `log2` is CUDA's `log2f` ported op for op from the PTX nvcc 13.3 emits
  (`common/log2f_cuda.glsl`): GLSL `log2` put **341 of 2.07e8** luminances in a different bin.
- `ae_lum.comp` — the average pass: `float(sum * (1.0/npx))` in double (ATen's
  divide-by-scalar is a multiply by the reciprocal), then `exp2(m/255*13-8)`.
- `engine_post.comp` (+ `common/engine_post.glsl`) — exposure → ×2.8 → clamp → Hable/F(W)
  (division correctly rounded, `/ _TM_WHITE` as ATen's float32 reciprocal multiply) → true sRGB
  (libdevice powf, exponent float32(1/2.4)) → the 32³ colour-correction volume (trilinear, the
  shader's half-texel inset, every lerp term rounded separately) → [`--post-decode`] → u8
  truncation. World frame (`tone_encode`) and the playermodel layer (store first; `pm_composite`
  `use_lut 3` reads the encoded layer).
- Controller: torch's own `EngineExposure` stepped on the host in the Python path; a float32
  port in C++ (`native/engine_exposure.hpp`, `-ffp-contract=off`). The torch controller now calls
  **libm `log2f`/`exp2f`** (`post/tonemap.py` `_log2f/_exp2f`, ctypes): numpy 2.5's float32
  `log2` is its own SIMD kernel and differs from glibc on **5.05M of 46.3M** inputs in [0.2, 9]
  (measured on ws-2), so without this no C++ port could match. The engine is a Linux binary calling
  libm, so libm is also the more faithful reading. Production is unaffected (flag off).
- One controller per session agent, advanced in frame order; the Vulkan backend keeps its own
  states so a `--vk-check` run advances each side once per frame. One GPU→host readback per
  frame (L is needed before the next frame's sky pre-multiply). Skip-work never reuses a world
  chunk under the controller. Exporter ships `ENGINE_POST_PARAMS` (the exact push bytes),
  `AE_PARAMS` and `CC_LUT`.
- Refused (torch-only): `--engine-exposure-settle on`, `--bloom`, `--auto-exposure`,
  `--pre-exposure != 1`; also `--gt-lm-direction` (#16: no Vulkan kernel reads the direction
  page). `--sky-params` (#16) needs nothing: `SKY_LEVEL` is a namespace global both backends read,
  and the pre-multiply composes with it exactly as in torch.

**Exactness (ws-2, RTX 5090).**

| check | result |
|---|---|
| histogram bin vs torch, every float32 luminance in [0.0025, 65504] (2.07e8) | 0 differ (`tests/test_engine_post.py`) |
| L vs torch, every bin sum at 960×540 (1.32e8) | 0 differ |
| engine_post on torch's own saved `hdr` + `ae_exposure` vs torch's `encoded`/`post_encode_u8`, 4 batches × both sides | 0 of 2.49e7 differ (`tools/engine_iso.py`) |
| `--vk-check` ego / gow / sm64 / ac (ticks 530–546), engine chain + CC volume | 8/8 each; PSNR 103.1 / 97.5 / 99.6 / 96.8 dB minimum; `ae_exposure` identical every frame; `post_encode_u8` identical every batch |
| `--vk-check` surf_fam | 4/4, bit-identical (PSNR ∞) |
| vkr_render vs Python Vulkan (ego, `--content-root`, weapons) | `ae_exposure` identical; first difference `gt_rgb` (≤1.04e-5, upstream of the chain: the export and the check are separate processes and torch's setup tables are float-atomic, as in #6/phase 6); 5 u8 values differ by 1 |
| vkr_render 2-agent session, `--cams-per-pass` 1/2/4 × skip on/off | all 6 PNG sets byte-identical |

The remaining 1-code differences against torch are the known upstream `alb` / setup residuals,
not the chain (the isolated check above is exact).

**Speed** (vkr_render, ego window ×40, no video, ws-2 GPU 0): 315 fps with the chain on vs
414 fps on the same window with it off — the cost is the per-frame readback the controller
needs. A GPU-side controller would remove it but must reproduce libm `log2f`/`exp2f` bit for bit.

## 17. World lighting vs the q1 environment shader, term by term: every input checks out (evidence; no change)

Files only (ws-1 build 2000880, read/copy; decompiled `csgo_environment` q1 PS `env_q1.glsl` and the
matching lightmapped VS `csgo_environment_vulkan_50_vs.vcs` r0_m10). Nothing fitted; no renderer change.

**Composition matches ours term for term** (`env_q1.glsl:1585-1605`, `:1121-1127`):
`diffuse = (g_vSunAmbient + NdotL*sunColour*atten + lightmap*(1-E_spec)*ao) * albedo*(1-metal)`,
`ao = dirocc * ssao * materialAO`, direct spec `F*DV*NdotL*(1 + F0*0.125*r^2*ndl)`, no 1/pi anywhere —
the structure of our gt_compose/gt_direct (17_part, 50_lighting_csm).

**Absolute checks of every baked input:**
- Lightmap VALUES: our decoded `irradiance.npy` mean (0.6159, 0.5607, 0.5787) = the vtex's own stored
  average `reflectivity` (0.6149, 0.5606, 0.5758) (8192^2 BC6H, 2 mips). Exact decode.
- Lightmap UVs: the 1.14284 is READ from `world.vwrld_c` `m_vLightmapUvScale` (00_imports.py:384),
  matching the shader's per-draw `_4565._m0.xy` scale.
- Albedo: colour-page linear means vs each colour texture's stored `reflectivity` — concrete 1.005,
  wood 1.009, metal gates 1.011, food boxes 1.009 (`tools/gt_units/albedo_reflectivity_check.py`;
  mismatching rows were the heuristic picking a mask/foliage-placeholder texture, refl (0,1,0)/0.495).
- SSAO: `gameinfo.gi` — "SSAO customization for CSGO (this is used on viewmodels)"; r_ssao_* apply to
  viewmodels, not world. videocfg_ao_detail maps to settings r_aoproxy_enable / r_aoproxy_min_dist /
  r_ssao (libclient table 0x457a3d0); its tier values are runtime KV, not in pak01 cfg/.
- AO proxies: lists `ao_proxy_box_list`/`ao_proxy_capsule_list` (libscenesystem) — no map file carries
  any (entities, world, worldnodes, vmdl: 0 hits); r_aoproxy_default_* (gameinfo) are character-proxy
  defaults. So the engine's world dirocc ~1; our synthesised set can only darken (not our direction).
- Soft terminator (`:1104`, gate `_5037._m2.w`, selector still unread): measured with
  `--gt-soft-terminator on` on pose 18 — sky 0.983 / sun-lit 1.837 / baked 1.498, identical to off.
  Not the sun's extra factor.

**Still unimplemented, both darkening albedo (shared by sun and baked):** the masked vertex-colour
tint `albedo *= mix(1, g_vColorTint(@236) * mix(1, COLOR_0.rgb, COLOR_0.a), tintMask)` (PS :582,
gate `_21316` = `_5037._m29 <= 0.99`, i.e. ON by default; VS r0_m10 :172) — needs COLOR_0 re-extracted
from the world meshes (the pack's `vcolor` is the per-instance model tint, not COLOR_0).

**Where that leaves the gap** (pose 18, `tools/gt_units/region_pose.sh`): sun-lit 1.84, baked 1.50,
sky 0.98. Every static input is now verified absolutely, so the remaining factor is runtime state
(something bound/computed differently in the GT frame), which only a frame capture can show; or the
COLOR_0 tint (shared by sun and baked; cannot explain sun-vs-baked difference by itself).

## 18. Texture resolution: 512² pages with the textures' own shipped mips (torch; staged, not deployed)

**What was wrong.** Every page array (`textures`, `aux`, `mat_normal_pages`, `mat_ao_pages`,
`ecc_tmask_pages`) was 64×64, while de_inferno's textures ship at 512–2048 (794 vtex: 198 at 512,
245 at 1024, 250 at 2048; 644 BC7, 78 ATI1N, 67 DXT1; 8–10 mips each). Two builder bugs also made
`ash_to_world.py --tex-edge N` silently produce 8× nearest-UPSCALED 64 pages instead of real detail:
`decode_albedo(path, want=TEX)` / `read_vtex(path, want=TEX)` bound `TEX` at import (64), and
`read_vtex` refused LZ4-compressed levels (needed above 64) unless `allow_lz4`.

**Builder.** `ash_to_world.py`: `want` now defaults to the CURRENT edge; new `--allow-lz4` (off by
default → 64-edge builds unchanged). New `packtools/build_texture_mips.py` runs the builder once per
level edge (E, E/2, …, 1) on the same ASH extraction, so each level is the texture's OWN shipped mip
of that size (Valve-processed, normal maps included) — no re-filtering. It refuses unless every
non-page key is identical across levels and to the base pack, and unless the 64-edge level's pages
AND tint masks are byte-identical to the base pack's (both verified on de_inferno: the deployed pack
was built from ws-1 `~/ashtest/de_inferno.ash` + the deployed `fam_side.pt`; a 64 rebuild equals the
deployed pre-colour pack in every key except `vcolor`, a later builder fix not touched here).
Output: base pack copy + pages at E + `tex_mips` {key: [levels]} + `tex_edge` + `tex_mip_src`.

**Filtering, derived.** `librendersystemvulkan.so` (build 2000880) registers
`r_texturefilteringquality` (code 0x49bee8) with the help string at 0x468460:
`0: Bilinear, 1: Trilinear, 2: Aniso 2x, 3: Aniso 4x, 4: Aniso 8x, 5: Aniso 16x` — preset 3's tier 5
is 16× anisotropic with a linear mip filter, matching `post/texture_filtering.py`'s UI-resource read;
no LOD bias is stated (bias stays 0). The anisotropic footprint model is `mip_taps` (GL-spec
N = clamp(Pmax/Pmin, 1, 16) taps along the major axis, lod = log2(Pmax/N)); NVIDIA's hardware
aniso kernel is not public, so this is the spec model, not a bit-exact hardware emulation.

**Renderer (torch).** `_build_mip_flat` uses the pack's shipped levels verbatim when present (box
filter only for packs without them), any channel count. Under `--mip on`, the reference normal /
AO pages and the tint masks get chains too (`NRM_MIP`, `AO_MIP`, `ECC_MIP`) and per-edge taps
(`tapsN_o`, `tapsAO_o`; tint masks reuse the colour taps, edge equality enforced). Use with
`--mip on --mip-uvconv half` (hardware texel centres; legacy `(S−1)` is only harmless at 64). A
regraded pack loaded with `--mip off` prints a warning. **The pack must sit beside its sidecars**
(direct_light_shadows, sky cube, light_environment, … resolve `auto` beside the pack): an early
512 run without them read the baked sun occlusion as unbound and leaked sun through walls.

**Measured** (48 GT poses, derived chain `--engine-exposure on --engine-exposure-settle on
--sky-params`, odd / held-out even; `tools/gt_units/sharp_eval.py` + `ae_eval.py`):

| run | grad ratio (GT=1) | HF-PSNR | HF-NCC | NCC | PSNR | dE76 | dEab |
|---|---|---|---|---|---|---|---|
| A 64, production (mip off) | 0.69 / 0.73 | 30.07 / 29.21 | 0.389 / 0.380 | 0.874 / 0.841 | 16.07 / 16.09 | 15.15 / 14.96 | 3.19 / 3.38 |
| C 64 + mip/aniso 16 | 0.68 / 0.72 | 30.22 / 29.37 | 0.403 / 0.395 | 0.875 / 0.843 | 16.07 / 16.10 | 15.14 / 14.95 | 3.17 / 3.36 |
| **B3 512 shipped mips** | **0.84 / 0.85** | **30.67 / 29.67** | **0.496 / 0.463** | **0.880 / 0.847** | **16.14 / 16.19** | **15.02 / 14.80** | **3.03 / 3.23** |

Torch, 48 frames, ws-2 GPU 0: A 9 fps render-only, C 5, B3 5 (the cost is the 16-tap aniso, not the
resolution); peak VRAM 15.9 → 19.5 GiB. Pack 1.1 → 2.9 GB (+1.85 GB pages + mips; 512 chosen over
1024 = +7 GB VRAM). Flag off is unchanged: new vs old code differs by 81 px at max 1 code over 48
frames, below same-code run-to-run noise (420 px, max 1; torch setup float atomics, FIXES #10).

**Not done:** Vulkan/C++ still REFUSE `--mip on` (passes_geom `_REQUIRE`), so the regraded pack is
torch-only. The port needs nvdiffrast's `rast_db` (barycentric screen derivatives, exact), interpolate
with derivatives (`uvda`), `mip_taps` + the 16-tap trilinear fetch over flat chains, the page/tint
chains, and the exporter shipping `tex_mips`. Staged on ws-2, NOT deployed:
`~/tardigrade-render/wt-texres/out/stage/de_inferno.pt` (→ `../de_inferno.t512b.pt`, sidecars linked).
