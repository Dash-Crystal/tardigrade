# AOVs dumped by the torch backend (`--aov-dump DIR [--aov-frames A:B]`)

These are the reference arrays the Vulkan kernels are checked against with
`vk_render.parity.compare`. Capture code is `stages/81_vk_backend.py`
(`_aov_begin/_aov/_aov_end/_aov_globals`); every capture site is a
`if AOV_ON: _aov(...)` block, so with the flag off the torch path is
byte-identical (verified, see bottom).

## Files
- `DIR/chunk{c:04d}.npz`: one per `render_window` call that overlaps
  `--aov-frames` (c counts dumped and skipped calls alike, warm-up excluded,
  so `c` = batch index of the batch loop). Load with `np.load(path)`.
- `DIR/globals.npz`: written once, at the first dumped batch.

## Conventions
- **Batch axis.** Per-pixel arrays are `(B, H, W[, C])`, B = frames in this
  batch (`--batch`). `frame0` = absolute row index of `[0]` (the batch loop's
  `VS_FRAME0`). If `B > CHUNK` (32), or `--lod-per-frame`, render_window runs
  several inner chunks; per-pixel arrays are concatenated over them in order
  and `world_rows` (n, 2) lists each inner chunk's `[c0, c1)`. Empty-view
  chunks (no world faces) contribute no world AOVs and no `world_rows` entry.
- **Geometry arrays** (`geo`, per inner chunk, not per pixel): the first chunk
  is stored as `name`, later ones as `name@1`, `name@2`, ...
- **dtype.** float16 stays float16, other floats -> float32, bool -> uint8
  (0/1), uint8 stays, other ints -> int32. Nothing in the production path is
  float16 today, so every float AOV is float32.
- **Orientation.** Everything up to and including `composed` is in RASTER
  orientation: row 0 = NDC y = -1 (bottom of the image; nvdiffrast). The flip
  is `40_post_chain.py:877` (`rgb = rgb.flip(1)`); `sky`, `scene_rgb`, `hdr`,
  `encoded` and all `*_u8` are DISPLAY orientation (row 0 = top).
- **Missing = not computed.** A name is absent when the torch value was
  `None` in that run (e.g. `uvda_o` with mip off, `emis`, `trans`, `skyv`).
- **Scopes.** `world` names are captured only inside render_window's world
  chunk loop; `pc` names only inside `_post_chain`'s `--gt-lighting` block, so
  calls of the same gt_* functions from other families (20_part B2 shading,
  selftests) never land under these names.

Line numbers are those of this commit's `src/counter_strike_render/stages/`.
"80:" = `80_render_window.py`, "40:" = `40_post_chain.py`, "50:" =
`50_lighting_csm.py`, "17:" = `17_part.py`.

## Per-batch inputs
| name | shape | dtype | meaning | captured |
|---|---|---|---|---|
| mvp | (B,4,4) | f32 | per-frame view-projection (row-major, `clip = mvp @ [p,1]`) | 81 `_aov_begin` |
| eye | (B,3) | f32 | camera position (world, metres) | 81 |
| fwd | (B,3) | f32 | camera forward | 81 |
| tsec | (B,) | f32 | frame time, seconds | 81 |
| frame0, chunk | () | i32 | first absolute row, batch index | 81 `_aov_end` |
| world_rows | (n,2) | i32 | inner world chunks `[c0,c1)` (batch-relative) | 81 |

## Geometry (geo, per inner chunk) — 80:173-181
After visibility + LOD selection. `used` = unique vertex ids, `local` = faces
remapped into `used`.
| name | shape | dtype | meaning |
|---|---|---|---|
| lod_idx, lod_lvl | (C_vis,) | i32 | visible cluster ids (`visible.nonzero()`) and their LOD level (`bucketize`), per inner chunk (80:48-70) |
| clip | (B,V,4) | f32 | clip-space vertices, `einsum(mvp, VS_VPOS_H[used])` (80:164) — the raster input |
| uv_attr | (V,2) | f32 | per-vertex UV interpolated by the raster (after secondary-UV select) |
| tri_o / tri_k / tri_b | (T,3) | i32 | local faces of the OPAQUE / MASK / BLEND class (`local[m_op]`...) — the `tri` the raster gets; `rast[...,3]-1` indexes these |
| tri_mat_o | (T_o,) | i32 | texture layer per opaque face (`sub_mat[m_op]`) |
| tri_mid_o | (T_o,) | i32 | material id per opaque face (`sub_mid[m_op]`) |
| tri_cut_k | (T_k,) | f32 | alpha cutoff per mask face (`sub_cut[m_mk]`, the cutoff table) |

## Opaque raster + albedo
| name | shape | dtype | meaning | source |
|---|---|---|---|---|
| rast_o | (B,H,W,4) | f32 | nvdiffrast `(u, v, z/w, tri_id+1)`, 0 = no cover | `_raster` 57_simple3lp.py:1016, cap 80:211 |
| fg_o | (B,H,W) | u8 | `rast_o[...,3] > 0` | 80:211 |
| uv_rast_o | (B,H,W,2) | f32 | UV straight out of `_raster` | 80:212 |
| uvda_o | (B,H,W,4) | f32 | UV derivatives (only with mip on; absent in production) | 80:212 |
| i_o | (B,H,W) | i32 | `clamp(rast_o[...,3]-1, 0)`: opaque face index into tri_o | 80:213 |
| mat_o | (B,H,W) | i32 | texture layer of the pixel's face | 80:213 |
| depth_o | (B,H,W) | f32 | `where(fg_o, z/w, 1e9)` | 80:214 |
| uv_o | (B,H,W,2) | f32 | UV fed to shade_albedo (== uv_rast_o unless gt_uv remaps) | 80:439 |
| uv2_o | (B,H,W,2) | f32 | second UV set, interpolated | 80:439 |
| vc_o | (B,H,W,4) | f32 | vertex colour, interpolated | 80:440 |
| w_eff | (B,H,W) | f32 | layer-2 blend weight shade_albedo uses | 80:440 |
| mid_o | (B,H,W) | i32 | material id per pixel (`sub_mid[m_op][i_o]`) | 80:441 |
| mat2_o, has2_o, params_o | (B,H,W)/(B,H,W)/(B,H,W,15) | i32/f32/f32 | layer-2 texture layer, has-layer-2 flag, per-face material params | 80:442-444 |
| alb_shade | (B,H,W,4) | f32 | `shade_albedo(...)` output (57_simple3lp.py:856, samples via `sample_textures` 30_samplers.py:3), before GTSURF/family/PBR edits | 80:456 |
| alb_opaque, fg_opaque, nrm_opaque, depth_opaque | | f32/u8/f32/f32 | state after the whole opaque block (family shading, simple_dispatch) | 80:1377 |

## Mask class (alpha test) — 80:1290-1590
| name | shape | dtype | meaning |
|---|---|---|---|
| rast_k, uv_k, mat_k, i_k | as opaque | | mask-class raster (faces tri_k) |
| cut_k | (B,H,W) | f32 | cutoff of the pixel's face (`tri_cut_k[i_k]`) |
| a_k | (B,H,W) | f32 | sampled alpha |
| alb_k | (B,H,W,4) | f32 | mask-class albedo (`sample_textures` + GTSURF edits) |
| keep_k | (B,H,W) | u8 | `fg_k & a_k >= cut & z_k < depth` — pixels the mask class wins (80:1544) |
| alb_mask, fg_mask, depth_mask | | | state after the mask merge (80:1580) |

## Blend class — `_shade_blend` 80:1588, merge 80:2170-2300
| name | shape | dtype | meaning |
|---|---|---|---|
| rast_b, uv_b, mat_b, i_b, mid_b | as opaque | | blend-class raster (faces tri_b) |
| rgb_b | (B,H,W,3) | f32 | `_shade_blend` colour |
| a_raw_b | (B,H,W) | f32 | `_shade_blend` alpha before depth test |
| a_b | (B,H,W,1) | f32 | `a_raw * (fg_b & zb < depth)` — the composite weight (80:2175) |
| alb_blend, fg_blend, nrm_blend | | | state after the blend composite (80:2311) |

## Lightmap UV — 80:2480-2565
| name | shape | dtype | meaning |
|---|---|---|---|
| lm_interp | (B,H,W,3) | f32 | `_interp(lmattr[used], rast_o, tri_o)` = (lm_u, lm_v, valid) raw |
| lm_ok | (B,H,W) | f32 | `lm_interp[...,2]`; lightmap used where `> LM_OK_T` (0.999) |
| lm_u, lm_v | (B,H,W) | f32 | clamped atlas UV (after `--lm-flip-v`), = `gt_lm_u/v` |
| indirect | (B,H,W,3) | f32 | `IRRMAP` sampled at (lm_u, lm_v) (80:2554) |
| irr, amb_map | | | only with `--lightmap`/`--irradiance` (absent in production) |

## Screen-space targets — 80:2600-2800
| name | shape | dtype | meaning | source |
|---|---|---|---|---|
| dirocc_occ_rt | (B,H/2,W/2,4) | f32 | aoproxy_splat occlusion RT (85_class_matrix.py:1079) | 80:2628 |
| dirocc_dep_rt | (B,H/2,W/2) | f32 | `dirocc_depth_target(zfc)` (13_part.py:370) | 80:2629 |
| dirocc_n_ref | (B,H,W,3) | f32 | normal fed to dirocc_resolve / weather (`n_geo_o`) | 80:2630 |
| ss_shadow_rt | (B,H,W,4) | f32 | `ss_shadow_target(wpos, zfc, fg, mvp)` (13_part.py:440) | 80:2660 |
| zfc | (B,H,W) | f32 | `_frag_depth(depth, fg)` (13_part.py:221) | 80:2795 |
| wpos | (B,H,W,3) | f32 | world position per pixel | 80:2795 |
| dirocc | (B,H,W) | f32 | `dirocc_resolve` (13_part.py:381), 1 on overlay/glass | 80:2796 |
| ss_shadow | (B,H,W) | f32 | `ss_shadow_read(ss_shadow_rt, fg)` (13_part.py:489), offset-88 `.z` | 80:2796 |
| wet_f0, wet_scatter | (B,H,W) | f32 | `weather_wet` (13_part.py:530) outputs | 80:2797 |
| vol | (B,H,W,3) | f32 | `sample_volume(wpos)` | 80:2798 |
| skyv, ssao, shadow, alights | | | absent in production | 80:2798 |

## Post-chain inputs (final surface) — 80:3194, just before `post_chain`
| name | shape | dtype | meaning |
|---|---|---|---|
| alb | (B,H,W,4) | f32 | **pre-lighting albedo incl. mask + blend + SFAM** — exactly what `_post_chain` gets |
| nrm | (B,H,W,3) | f32 | shading normal (normal-mapped) |
| fg | (B,H,W) | u8 | final coverage (opaque ∪ mask ∪ blend>0.05) |
| depth | (B,H,W) | f32 | z/w, 1e9 uncovered |
| n_geo | (B,H,W,3) | f32 | geometric normal (opaque) |
| tan4 | (B,H,W,4) | f32 | interpolated tangent + sign |
| view | (B,H,W,3) | f32 | unit vector pixel -> eye |
| rough, metal, ao | (B,H,W) | f32 | PBR terms |
| own_o | (B,H,W) | u8 | pixels the opaque class still owns (`pbr_mask`) |
| unlit | (B,H,W) | f32 | unlit weight |
| fam_pix | (B,H,W) | i32 | shader family per pixel (index into `FAM_NAMES`, -1 = none) |

## Lighting (`_post_chain`, 40_post_chain.py:3, and callees)
| name | shape | dtype | meaning | source |
|---|---|---|---|---|
| linear | (B,H,W,3) | f32 | `alb[...,:3].clamp(0) ** 2.2` | 40:128 |
| ndl | (B,H,W) | f32 | `clamp(n·sun_dir,0,1) * min(ss_shadow)`, fitted path | 40:129 |
| baked_lm | (B,H,W,3) | f32 | **baked lighting**: `gt_baked_lightmap` (72_scope.py:1302) + `_gt_lm_directional` | gt_baked, 50:1377 |
| baked_lm_occ | (B,H,W,4) | f32 | lightmap per-light baked occlusion page | 50:1377 |
| baked_probe | (B,H,W,3) | f32 | **probe lighting**: `gt_baked_probe` (72_scope.py:843) irradiance | 50:1378 |
| baked_probe_occ, baked_probe_w | (B,H,W,4)/(B,H,W) | f32 | probe occlusion (0, unbound) and volume weight | 50:1378 |
| baked_sel_lm | (B,H,W,1) | u8 | `lm_ok > LM_OK_T`: lightmap chosen over probe | 50:1379 |
| baked, baked_occ | (B,H,W,3)/(4) | f32 | `gt_baked` result = `where(sel, lm, probe)` | 40:460 |
| gao | (B,H,W) | f32 | AO into gt_compose (dirocc × material AO page) | 40:593 |
| csm_cascade | (B,H,W) | i32 | cascade index per pixel (`found`; -1 = outside every cascade) | gt_csm_shadow 50:441, cap 50:561 |
| csm_uvz | (B,H,W,3) | f32 | atlas uv + depth in that cascade | 50:561 |
| csm_fade | (B,H,W) | f32 | cascade-edge fade | 50:562 |
| csm_pcf | (B,H,W) | f32 | PCF result (`gt_pcf` 72_scope.py:1488) after cascade blend, before distance fade | 50:562 |
| csm_distfade | (B,H,W) | f32 | distance-fade k; `csm = pcf + (1-pcf)*k` | 50:563 |
| csm | (B,H,W) | f32 | **CSM attenuation** = `gt_csm_shadow(...)` | 40:594 |
| sun_shadow | (B,H,W) | f32 | `min(csm, ss_shadow)` — the gsh gt_compose gets | 40:623 |
| sun_atten | (B,H,W) | f32 | `sun_shadow * (1 - baked_occ·gt_sun_occ_mask)` | 17:54 |
| direct | (B,H,W,3) | f32 | **sun direct diffuse** from `gt_direct` (50:593), pre-albedo | 17:55 |
| direct_spec | (B,H,W,3) | f32 | `gt_direct` specular | 17:56 |
| indirect_diffuse | (B,H,W,3) | f32 | `_gt_lm_tint(baked*(1-E)*ao)` (q1) / `baked*ao` (q0) | 17:89 |
| env_spec, env_resp, env_ms | (B,H,W,3) | f32 | `gt_spec_cube`, `gt_env_brdf` (50:889) response / multiscatter | 17:89 |
| gt_rgb | (B,H,W,3) | f32 | `gt_compose` (17:3) output | 40:624 |
| lmg_ndl, lmg_direct | | f32 | lmg path sun wrap + `sun_diffuse` | 40:676 |
| lmg_baked, lmg_rgb, lmg_alpha | | f32 | `lmg_family_shade` (52_lightmap_shading.py:152) baked input, output rgb, alpha | 40:725 |
| sun_spec | (B,H,W,3) | f32 | fitted sun GGX lobe (runs ALSO under gt-lighting; `composed = lmg_rgb + sun_spec*SUN_COLOR`) | 40:836 |
| composed | (B,H,W,3) | f32 | **composed linear rgb** before flip and sky (raster orientation) | 40:876 |
| sky | (B,H,W,3) | f32 | `sky_pass` (45_sky.py:6), display orientation | 40:892 |
| scene_rgb | (B,H,W,3) | f32 | `where(fg_flipped, composed_flipped, sky)` | 40:940 |
| hdr | (B,H,W,3) | f32 | `_hdr_store` (40:974) quantised scene | 40:943 |
| encoded | (B,H,W,3) | f32 | `_tone_encode` (72_scope.py:185) — production: `clamp(hdr,0,1)**(1/2.2)` | 40:946 |
| post_encode_u8 | (B,H,W,3) | u8 | **post-encode** `(encoded*255).to(uint8)` (truncation, not round) | 40:963 |

## Frame level (render_window after the chunk loop)
| name | shape | dtype | meaning | source |
|---|---|---|---|---|
| pre_blur_u8 | (B,H,W,3) | u8 | after playermodels (80:3271), flash, viewmodel; == post_encode_u8 when none draw | 80:3445 |
| post_blur_u8 | (B,H,W,3) | u8 | **post-blur**: `round(b3_blur(pre/255)*255)` (sf_batch3_filters.py:183) = the returned frame = the PNG | 80:3484 |

## Playermodel pass (`75_playermodel.py`, scope None)
Captured inside `playermodel_pass` (all `geo=True`, so one entry per call,
never concatenated). `<team>` is the bundle key (`t`, `ct`, ...), in draw
order (sorted). Raster-orientation arrays are bottom-up like `rast_o`.
Line numbers are 75_playermodel.py of this commit.
| name | shape | dtype | meaning | source |
|---|---|---|---|---|
| pm_world_u8 | (B,Ho,Wo,3) | u8 | world frame the layer composites over (display orientation) | 75:82 |
| pm_world_zfc | (B,H,W) | f32 | world depth `zbuf_all` (gl_FragCoord.z, +inf on empty chunks) | 75:83 |
| pm_posw/nrmw/tanw_<team> | (B,V,3) | f32 | placed + skinned vertices (pm_place_batch / pm_rotate_dirs_batch), V = nslots*nv: **the CPU side's output** | 75:161 |
| pm_tri_<team>, pm_nslots_<team> | (T,3), () | i32 | slot-repeated topology, slot count | 75:161 |
| pm_clip_<team> | (B,V,4) | f32 | `einsum(mvp, [posw,1])`, the raster input | 75:161 |
| pm_rast_<team> | (B,H,W,4) | f32 | nvdiffrast raster | 75:161 |
| pm_zin_<team> | (B,H,W) | f32 | depth buffer before this team (world, then earlier teams) | 75:161 |
| pm_page_<team>_<mi>_<slot> | (Ht,Wt,C) | f32 | page set vm_gt_shade sampled (`pm_pages`), only materials that drew; slot in colour/mask/normal/ao | 75:194 |
| pm_keep/matpix_<team> | (B,H,W) | u8/i32 | depth-test winners, material per pixel | 75:203 |
| pm_uvp/wposp/nrmp/tanp/view_<team> | (B,H,W,4/3) | f32 | interpolated attributes and unit view vector | 75:203 |
| pm_acc_rgb/acc_a_<team> | (B,H,W,3)/(B,H,W) | f32 | shaded layer after this team's materials | 75:203 |
| pm_cnt_<team> | (B,nslots) | i32 | kept px per (frame, slot) (the per-entity px of the PLAYERMODELS line) | 75:222 |
| pm_csm_<team>, pm_csm_w_<weapon> | (B,H,W) | f32 | `gt_csm_shadow(wposp, eye, q)`: the sun attenuation passed to vm_gt_shade (FIXES.md #6) | 75:190, 75:304 |
| pm_acc_rgb, pm_acc_a, pm_zbuf | | f32 | final layer and depth (after weapons) | 75:319 |
| pm_vol, pm_vol_lo, pm_vol_inv | (1,3,D,H,W), (3,), () | f32 | `VOL` irradiance volume sample_volume reads | 75:323 |
| pm_out_u8 | (B,Ho,Wo,3) | u8 | composite output (== pre_blur_u8 without flash) | 75:360 |

Absent when the pass returns early (no entities, nothing covered); a team
whose raster covers nothing has only the per-team geometry entries.
Small dumps with these names: `ws-2:~/tardigrade-render/aov/players_<view>/`
(view = ego, gow, sm64, ac; production argv of REFERENCE_DUMPS.md with
`--aov-frames 6:8`, i.e. frames 6-7 = ticks 542, 544; one 1.6 GB chunk each,
written by `wt-players/pmdump.sh`). Their `pre_blur_u8` equals
`inferno_p0_<view>_prod/chunk0003.npz` byte for byte for ego/sm64/ac; gow
differs in 1 channel of 1 px by 1 code (torch run-to-run nondeterminism),
`post_blur_u8` equal in all four.

### Weapon draws (gated, 75_playermodel.py weapon loop)
Same names as the team draw with the team key replaced by `w_<weapon>` (bundle
basename): before the depth test `pm_posw_w_<w>`, `pm_nrmw_w_<w>`,
`pm_tanw_w_<w>` (B,V,3) f32, `pm_tri_w_<w>` (T,3) i32, `pm_clip_w_<w>` (B,V,4),
`pm_rast_w_<w>` (B,H,W,4), `pm_zin_w_<w>` (B,H,W) = zbuf after every team,
`pm_nslots_w_<w>`; after shading `pm_keep_w_<w>` (wkeep), `pm_matpix_w_<w>`
(over all pixels), `pm_uvp_w_<w>`, `pm_wposp_w_<w>`, `pm_nrmp_w_<w>`,
`pm_tanp_w_<w>`, `pm_view_w_<w>`, `pm_acc_rgb_w_<w>` / `pm_acc_a_w_<w>` (the
accumulators after this weapon), and `pm_page_w_<w>_<mi>_<slot>` per drawn
material (from `pm_weapon_pages`). Consumed by tests/test_val_weapons.py.

## globals.npz
Scalars/arrays read by the passes; arrays over 512 MiB would be stored as
`shape:NAME` only (none are today).
| name | shape | meaning (defined at) |
|---|---|---|
| SUN_COLOR, SUN_AMBIENT, sun_dir | (3,) | sun radiance, ambient, unit direction (07_part.py:107-231) |
| SUN_ANGULAR_W | () | sun roughness floor 0.04 |
| SKY_LEVEL | () | sky cube gain (07_part.py:261) |
| SKY_CUBE | (6,1024,1024,3) | sky cube faces (07_part.py:409) |
| AMBIENT_SKY, AMBIENT_GROUND, VOL_REF | | fitted ambient (zero) and volume reference |
| LM_OK_T | () | 0.999 lightmap validity threshold (85_class_matrix.py:354) |
| IRRMAP | (2048,2048,3) | baked irradiance atlas after `--irr-scale`/downsample (03_part.py:1309-1328) |
| lmattr | (Nv,3) | per-vertex (lm_u, lm_v, valid) for the whole world (03_part.py:1167); `lmattr[used]` is interpolated |
| GT_CSM_MVP{i}, GT_CSM_EXT{i} | (4,4), () | cascade matrices + extents (50_lighting_csm.py:118) |
| GT_CSM_DEPTH | (3,2048,2048) | cascade depth maps, 1e9 = empty (50_lighting_csm.py:354) |
| PROBE_ATLAS, PROBE_T, PROBE_REF, PROBE_BAND | (840,208,160,3), (116,32) | probe volumes (72_scope.py:371-399) |
| MAT_FAM, MAT_EXT2, MAT_PBR, MAT_AO | (327,), (327,715), (327,4), (327,) | per-material family, extended params, PBR factors, AO page id |
| EXT2_NAMES, EXT2_COLS | (715,) | column names of MAT_EXT2 |
| FAM_NAMES, FAM_* | | family names and the ids the passes test |
| DIROCC_*, RTV_*, SS_* | | dirocc / ss-shadow target sizes, basis, view weights (45_sky.py:58-91) |
| WEATHER_TINT, PROJ_NEAR, PROJ_FAR, H, W, CHUNK, S, lod_dist | | misc constants |
| args_json | () str | `json.dumps(vars(args))` — every resolved flag (gt_csm_bias, gt_csm_fade, gt_csm_distance_fade, gt_sun_occ_mask, shader_quality=1, irr_gain, ...) |

Texture arrays (`T`, `TA`, page tables) are NOT dumped: they are the world
pack, loaded by the renderer from `--world` / `--fam-side`.

## Shared dump: `ws-2:~/tardigrade-render/aov/inferno_p0_ego/`
Produced by the known-good command (`--tick-begin 0 --tick-end 64`, batch 2)
plus `--png-dir ... --aov-dump ../aov/inferno_p0_ego --aov-frames 0:8`, i.e.
frames 0-7 = ticks 0-14 (`tick = 2*frame`):

| file | frames | size |
|---|---|---|
| chunk0000.npz | 0-1 | 958 MiB |
| chunk0001.npz | 2-3 | 957 MiB |
| chunk0002.npz | 4-5 | 957 MiB |
| chunk0003.npz | 6-7 | 956 MiB |
| globals.npz | - | 585 MiB |
| total | | 4.4 GiB (uncompressed `np.savez`, for load speed) |

Each chunk holds 125 arrays (every name above except uvda_o, irr, amb_map,
skyv, ssao, shadow, alights, emis, trans, two_sided — all None in this run).
Checked on the dump: `post_blur_u8` == the run's PNGs byte for byte;
`post_encode_u8 == pre_blur_u8` (no playermodels in this command); b3_blur
changes ~30% of pixels, max |d| 145; `scene_rgb == where(fg_flip,
composed_flip, sky)`; `baked == where(baked_sel_lm, baked_lm, baked_probe)`;
`sun_shadow == min(csm, ss_shadow)`; `post_encode_u8 == uint8(encoded*255)`;
`linear == alb**2.2` and `encoded == clamp(hdr,0,1)**(1/2.2)` to 6e-8.

## No-behaviour-change evidence
Same command, before (5ad9582) and after this change: 32/32 PNGs and the
libx264 mp4 byte-identical, both with the new flags absent and with
`--aov-dump` on; session sink (2 agents, `--session-out`) mp4s byte-identical
with the default encoder.

## Lighting validation captures (gated, added by the lighting validation wave)
All of these are gated by `if AOV_ON:` or `--aov-dump`; nothing changes
with the flags off.

Dump: `ws-2:~/tardigrade-render/aov/inferno_p0_ego_light/`. It was made
with the reference dump's command plus `--batch 2 --aov-frames 0:2`. Its
existing AOVs are byte-identical to `inferno_p0_ego/chunk0000.npz`.

| name | shape | where | meaning |
|---|---|---|---|
| wet_in_alb, wet_in_nrm, wet_in_rough, wet_in_ao, wet_in_hgt | (B,H,W,4), (B,H,W,3), then (B,H,W) | 80, before `weather_wet` | the weather block's inputs (`alb`, `nrm`, `_rgh_in`, `_ao_in`, `_hgt`) |
| wet_alb, wet_rough, wet_nrm, wet_ao | | 80, after the `_h116` select | the weather outputs as render_window applies them |
| aoproxy_sph (NS,4), aoproxy_box (NB,8) | geo | 80, dirocc block | the `AOPROXY_SET` the splat used: (centre, radius² in double); (centre, 0, ext, 0) |
| gt_dfg_lut | (64,64,2) | 17, gt_compose | `GT_DFG_LUT` exactly as torch built it |
| `csm_build.npz` (separate file) | | 50, gt_build_csm (when `--aov-dump` is set) | `vertices_h`, the caster faces `f_use`, the per-face bias class, the cascade `mats`, `res` and the bias args |

`GT_LM_OCC` is not dumped. It is
`content/worlds/de_inferno.direct_light_shadows.npy`, a uint8
(8192,8192,4) page. `RIPPLE` is the deterministic procedural map
(`tests/test_val_light.ripple_np`).

## Geometry, wave 2 (vk-val-geom): gated captures for passes_geom
All of these sit inside existing `if AOV_ON:` blocks of 80_render_window.py.

| name | shape | dtype | meaning | site |
|---|---|---|---|---|
| tri_mat2_o, tri_has2_o, tri_params_o, tri_norm_o | (T_o,), (T_o,), (T_o,15), (T_o,3) | i32/f32 | per-face tables, opaque class | geo block |
| tri_mat_k, tri_norm_k, tri_mid_k | (T_k,…) | | mask class | geo |
| tri_mat_b, tri_mat2_b, tri_has2_b, tri_params_b, tri_norm_b, tri_mid_b | (T_b,…) | | blend class | geo |
| uv2_attr, vc_attr, vpaint_attr, vpos_attr | (V,2), (V,4), (V,), (V,3) | f32 | `uvs2`, `vcolor`, `VPAINT`, `VS_VPOS` indexed by `[used]` | geo |
| textures | (M,64,64,4) | u8 | colour array (6.5 MB per chunk) | geo |
| sf_fogcb, FAMTEX, T_SF_FX, sf_fx_flags | (26,), (L,512,512,4), (4,M), (5,) | f32/u8/i32/i32 | sf_effects tables (only with --sf-effects) | geo |
| vp_o | (B,H,W) | f32 | interpolated VPAINT, opaque class | opaque AOV block |
| fam_pix_opaque, own_o_opaque | (B,H,W) | i32/u8 | state after the opaque block | with alb_opaque |
| nrm_mask, fam_pix_mask, own_o_mask | (B,H,W[,3]) | | state after the mask class | with alb_mask |
| alb_b, vp_b | (B,H,W,4), (B,H,W) | f32 | blend shade_albedo scratch (before effects), and vpaint | `_shade_blend` |
| wp_e, zl_e, vcb, e_rgb, e_a | | f32 | sf_effects inputs and outputs | effects call site |
| fam_pix_blend, own_o_blend | (B,H,W) | | state after the blend class | with alb_blend |

Dump: `ws-2:~/tardigrade-render/aov/inferno_p0_ego_geom/`, made by
`wt-vgeom/val/dump_geom.sh` on GPU 0. It holds 2 frames of the ego view
(ticks 530-532), with `--batch 2`, no lod-per-frame and no players. Size:
one 1.1 GB chunk plus globals.

**float64 caveat.** These values are float64 in torch: `alb` (final),
`rough`, `linear`, the lighting terms, `composed`, `scene_rgb`, `hdr` and
`encoded`. `_aov_np` casts them to float32 when it dumps them. See
KERNELS.md "Wave 2 parity: geometry half".

## Surface / family validation captures (gated, added by the surface validation wave)
All gated by `if AOV_ON:` (the extra `_frag_depth` for `wf_scene_z` is
evaluated only inside the gate), so the torch path is unchanged with the
flags off. Line numbers are 80_render_window.py of this commit. Consumer:
`tests/test_val_surf.py`.

| name | shape | where | meaning |
|---|---|---|---|
| n_geo_raw | (B,H,W,3) | after `n_geo_o = nrm` (:627) | raw `dr.interpolate(VS_VNRM)` (not normalised) |
| nmap, ref_rough, nrm_nm | (B,H,W,4), (B,H,W), (B,H,W,3) | after `_normal_map_effect_check` (:699) | re-encoded reference normal page, blended ref roughness, the normal-mapped shading normal |
| wpos_o | (B,H,W,3) | after its interpolate (:706) | opaque world position |
| view_o | (B,H,W,3) | :910 | `_nrm(eye - wpos_o)` |
| ao_page | (B,H,W) | :1042 | `sample_pages(AO_PAGES)` .x |
| sd_fam_pix, sd_alb_in, sd_rough_in, sd_metal_in, sd_ao_in, tan4_o | | just before `simple_dispatch` | its inputs |
| sd_alb, sd_rough, sd_metal, sd_ao, sd_emis | | just after `simple_dispatch` | its outputs (`sd_emis` only when torch's emis is not None) |
| fx_wpos, fx_zl, fx_alb_b, blend_nrm_b, blend_vcb | | `_shade_blend`, after the effects block | effects inputs (`wp_e`, `_zl`, shade_albedo `alb_b`, raw face normal `nrm_b`, `vcb`) |
| fx_rgb, fx_a, fx_rgb_b, fx_a_raw | | same | `sf_effects_shade` output, and `rgb_b`/`a_raw` after its composite |
| wf_wpos, wf_scene, wf_scene_z | | `_shade_blend`, after the water block | water inputs (`wp_w`, `alb[..., :3]` after the mask class, `_frag_depth(depth, fg)`) |
| wf_rgb, wf_a, wf_rgb_b, wf_a_raw | | same | `water_fancy_shade` full-frame output; `rgb_b`/`a_raw` after its composite |
| sfam_wpos, sfam_alb_in, sfam_unlit_in, sfam_nrm, sfam_nmap, sfam_tan4, sfam_ngeo, sfam_view, sfam_indirect, sfam_dirocc, sfam_ss88, sfam_vc, sfam_uv2 | | SFAM block entry (after weather) | inputs of `sf_black_unlit_shade` / `sf_vertexlit_shade` |
| sfam_alb, sfam_unlit | | SFAM block exit | `alb`, `unlit_o` after both families |

`globals.npz` gained the surface/family tables (81_vk_backend.py
`_aov_globals`): MAT_NRM1/2, NRM_PAGES, AO_PAGES, NRM_EDGE, AO_EDGE,
FAMTEX, MAT_UVSCALE, MAT_L1EM, MAT_L2EM, every T_* slot table the kernels
read, WEFFECT, `_WATER_NOISE`, FOG_COLOR, SKY_TOP, FAM_SIMPLE(_3LP),
SIMPLE_ON, S3LP_ON, `proj`, and `SF_COMBO_json`.

Dumps (`tests/data/surfdump.sh`, production flags of REFERENCE_DUMPS.md
without playermodels, ws-2 GPU 1):

| dump | camera | frames | families on screen (px, renderer CLASS COVERAGE incl. warm-up) |
|---|---|---|---|
| `aov/surf_ego/` | `inputs/p0_ego.camera.json`, ticks 542-544 | 2 (1 chunk) | csgo_simple, s3lp, csgo_effects (blend) |
| `aov/surf_fam/` | `src/vk_render/tests/data/surf_fam.camera.json` | 4 (2 chunks) | f0 csgo_water_fancy, f1 csgo_vertexlitgeneric, f2 csgo_black_unlit, f3 csgo_lightmappedgeneric + csgo_simple. Run total: water_fancy 128264, vertexlitgeneric 488518, black_unlit 25824, lightmappedgeneric 74601, effects 24 |

`surf_fam.camera.json` (Source units, eye = (y, eye_z, x)·0.0254): f0
eye (600, 2800, 280) yaw 150 pitch 25; f1 (160, -80, 120) yaw 60 pitch 0;
f2 (1881, 230.1, 162.1) yaw -80 pitch 5; f3 (-488.4, 254.2, 300.7)
yaw -100 pitch -10. Found by rasterising the whole pack (nvdiffrast) from
candidate eyes around each family's face clusters (fam_side `fam_id` per
material, pack `face_matid`) and from the p*_ego trajectories.

**csgo_water_fancy is OPAQUE-class on de_inferno.** Its 34 faces (material
85) have `sub_mode == 0`, so they are drawn by the opaque pass as plain
albedo and counted as "DREW" through `fam_pix`; the transcribed
`water_fancy_shade` runs on the BLEND raster, where no water pixel ever
appears, and its composite is a no-op on this map (`wf_alb_b[water]` is
empty in every dump). The kernel is still validated on real water through
torch's own function (see KERNELS.md).
