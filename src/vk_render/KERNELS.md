# vk_render kernels — torch → GLSL port map (wave 1)

Every `shaders/*.comp` file here ports one torch function (or one call-site
block of `render_window`) of the production world path. Status this wave:
**all kernels compile** with glslangValidator 16.7.0,
`-V --target-env vulkan1.3 -I src/vk_render/shaders`. None has been run yet;
numerical parity against AOV dumps is the next wave. The header comment of each
`.comp` file is the full spec: torch source `file:line`, buffer layouts, push
constants, and dispatch shape. This document is the index, plus every place a
port may not be bit-exact.

## Conventions every kernel follows
- GLSL 460, `local_size_x = 256`, 1-D over pixels (or over elements, where
  noted). Index = `gl_GlobalInvocationID.x`. Dispatch is `ceil(n/256) x 1 x 1`
  unless a row below says otherwise.
- std430 SSBOs on `set = 0, binding = i`, in the order given in the header.
  Each buffer is the contiguous torch tensor as-is:
  - float32 → `float` / `vec2` / `vec4`. A 3-channel tensor (e.g. `(B,H,W,3)`)
    is bound as a flat `float[]`, never as `vec3[]`, because std430 pads
    vec3 arrays.
  - torch int64 index tensors (material ids, `MAT_FAM`, `sub_mat`, ...) must
    be **cast to int32** by Python before upload.
  - torch bool → `uint8` (1 byte).
  - uint8 RGBA texture arrays `(M,T,T,4)` are bound as `uint[]`, one
    little-endian RGBA word per texel.
- Push constants ≤ 128 B, std430 layout, field order as declared in each
  kernel's `PC` block.
- Shaders use `#extension GL_GOOGLE_include_directive` with
  `#include "common/..."`. **The CMake glslang step must pass
  `-I src/vk_render/shaders`.**
- Kernels with `uint8_t` buffers need `storageBuffer8BitAccess`, a Vulkan 1.2
  core feature that NVIDIA supports; the device must enable it. These are
  mask_class, shade_blend, sky_pass, tone_encode, b3_blur, and the
  screen-space kernels that take `fg`.
- `precise` is used wherever torch evaluates `a*b + c*d` as separate eager
  kernels: no FMA contraction, same operation order. Explicit `fma()` is used
  only where the torch op is a *single* CUDA kernel that nvcc contracts
  (grid_sample, linspace, cuBLAS, norm reductions). Those spots are
  assumptions and are listed below.
- Row order: the torch shading buffers are **bottom-up** (nvdiffrast) until
  `rgb.flip(1)` at `stages/40_post_chain.py:851`. Every kernel before the flip
  indexes bottom-up; `sky_pass`, `hdr_store`, `tone_encode` and `b3_blur` run
  top-down. Either keep that split or make the flip a copy kernel. Do not
  silently change it.

## Production configuration these ports assume
Resolved by executing the real argparse + `_apply_preset` for
`--preset 3 --lod-weld derived --fam-side … --probe-npz … --irr-npy …`, and
cross-checked against the reference logs `~/tardigrade-render/out/*.log` on
ws-2 (the reference `run.sh` also passes `--preset-accept-gaps`, which preset 3
needs to run at all):
- `--fam-side` ⇒ GTSURF=FAMILY=PBR=on. It also turns on `--specular`,
  `--normal-map` and `--vertex-normals` (04_part.py:761-779). VMAT=off
  (05_part.py:1038), so the `vc_o` colour multiply at 80_render_window.py:470
  does **not** run.
- `--mip off` (no mip chain, `taps` ignored), `msaa_samples 8` (inert per task
  scope), `--tonemap off`, `--bloom off`, `--post-cc` unset,
  `--srgb-encode pow22`, `--hdr-scene-format R16G16B16A16_SFLOAT`,
  `--cc-mode tint`, `--model-tint always`, `--blend-weight vpaint` with
  `--vpaint-remap 1`, `--secondary-uv off`, `--mboit off`, `--fog off`,
  `--b3-filters 1`.
- **Census-enabled classes** (04_part.py:860-947; reference log lines
  "class …: ON because the pack contains N faces"):
  - `--sf-vertexlit` (22656 faces)
  - `--sf-effects` (160 faces, all blend class)
  - `--sf-black-unlit` (198 faces)
  - `--water-fancy` (34 faces)

  Their family shading paths are **not ported this wave**. In the reference
  run (`p0_ego`, ticks 0–64) none of them drew a single pixel ("5 class(es)
  with population drew NO pixels"), so they cannot show up in that fixture's
  parity, but they will on other cameras.

## Kernel table

### Albedo, alpha classes, sky, output (parent agent)

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `interpolate` | nvdiffrast `dr.interpolate`; call sites 57_simple3lp.py:1062 (`_raster`), :1069 (`_interp`), 80_render_window.py:216/230/234/531/… | rast f32 (B,H,W,4), attr f32 (V,C), tri i32 (T,3) → out f32 (B,H,W,C) | ceil(BHW/256) | push `npix`, `C` |
| `sample_textures` | 30_samplers.py:1-18 (also covers `sample_aux` :20-41 and `sample_fam` :51-84, by binding AUX/TA or FAMTEX/TF) | uv f32 (N,2), layer i32 (N), tex u32 (M,T,T) → f32 (N,4) | ceil(N/256) | `textures` (or AUX / FAMTEX), `T` |
| `shade_albedo` | 57_simple3lp.py:856-898, with call-site prologue 80_render_window.py:197-198, 250-262 (opaque) and 1550-1571 (blend); `color_correct` 52_lightmap_shading.py:414 ('tint' branch) | rast, uv, wsrc (= vp_o), per-face f_mat/f_mat2 (i32), f_has2 (f32), f_params (F,15) f32, tex → alb f32 (B,H,W,4), w_eff f32 (B,H,W) | ceil(BHW/256) | `textures`, `T`, `vpaint_remap`; the per-class face tables `sub_mat/sub_mat2/sub_has2/sub_params[m_cls]`; `VPAINT[used]` for interpolate |
| `mask_class` | 80_render_window.py:1329-1500 (MASK class block) | rast_k, uv_k, f_mat, f_cut, f_norm, f_fam, tex; IN/OUT alb, nrm, depth, fg(u8), fam_pix(i32), own_o(u8) | ceil(BHW/256) | `sub_cut[m_mk]` (final `face_cut0` after the 05_part.py:774-805 rewrites), `MAT_FAM[sub_mid[m_mk]]`, `sub_norm[m_mk]` |
| `shade_blend` | 80_render_window.py:1542-1912 `_shade_blend` + composite :2105-2161 | rast_b, alb_b (from shade_albedo on rast_b), f_norm, f_fam; IN/OUT alb, nrm, fg, fam_pix, own_o; IN depth | ceil(BHW/256) | `sub_norm[m_bl]`, `MAT_FAM[sub_mid[m_bl]]` |
| `sky_pass` | 45_sky.py:6-48 + passes/lighting.py:277 `sky_zrot`, :297 `cube_face_uv` + 07_part.py:427 `sky_cube_sample`; composite 40_post_chain.py:853-866 | inv f32 (B,4,4), SKY_CUBE f32 (6,N,N,3), fg_f u8 (B,H,W) → IN/OUT rgb f32 (B,H,W,3) (flipped) | ceil(BHW/256) | `torch.linalg.inv(SKY_MVP[:B].float())`; `SKY_CUBE`; `SKY_LEVEL` (07_part.py:261, 1.6); `float32(cos/sin(radians(args.sky_cube_zrot=115)))` |
| `hdr_store` | 40_post_chain.py:936-953 → post/scene_format.py:142 `quantize_to_format` → msaa_resolve.py:212 `store_to_attachment` + `quantize_channel` | rgb f32 in place | ceil(3BHW/256) | none (RGBA16F is fixed by preset 3) |
| `tone_encode` | 72_scope.py:185-202 (early return) fused with 40_post_chain.py:913-920 `(rgb*255).to(uint8)` | rgb f32 → out u8 (B,H,W,3) [+ optional float copy] | ceil(3BHW/256) | none |
| `b3_blur` | sf_batch3_filters.py:183-204 + `b3_tex2d` :80-103; call site 80_render_window.py:3359-3394 | frame u8 (B,H,W,3) → frame u8 (new buffer) | ceil(BHW/256) | push `taps_key=5`, `axis=0`, `step_x=float32(1/W)`, `step_y=float32(1/H)` |

Order inside one chunk:
1. Opaque class: `interpolate` (uv, vpaint, …) → `shade_albedo` (writes
   `alb`). Python initialises `depth = where(fg_o, z, 1e9)`, `fg`, `nrm`,
   `fam_pix` and `own_o` from the raster.
2. Mask class: `interpolate` (uv) → `mask_class`.
3. Blend class: `interpolate` (uv, vpaint) → `shade_albedo` into a scratch
   `alb_b` → `shade_blend`.
4. Surface, lighting, screen-space and compose kernels (tables below).
5. Flip, then `sky_pass` → `hdr_store` → `tone_encode`.
6. After the player-model and viewmodel passes: `b3_blur` on the final frame.

#### Uncertainties: albedo / classes / output
- **nvdiffrast interpolate pairing and FMA (interpolate.comp).** The kernel
  assumes `out = b0*a[tri.x] + b1*a[tri.y] + (1-b0-b1)*a[tri.z]` with
  `b0 = rast.x`, `b1 = rast.y`, and nvcc contracting the sum as
  `fma(b2,a2,fma(b1,a1,b0*a0))`, with `b2 = (1-b0)-b1`. I could not read the
  nvdiffrast CUDA source locally. Check both against `dr.interpolate` on one
  frame first; every other kernel's input depends on it. The likely failure
  is 1-ulp UV differences that flip `floor()` in the texture fetch.
- **Texture wrap at the seam (common/tex.glsl `bilin_wrap_setup`).** torch
  `uv % 1.0` is `x - floor(x)` here. For tiny negative x, torch's remainder
  can return exactly 1.0, giving u0 = T-1 and u1 = 0. GLSL gives the same
  only if `x - floor(x)` rounds identically, which it should, since both are
  a single float32 subtract.
- **`face_params` dtype.** The kernel reads float32 (F,15). If the pack ships
  float16 `face_params`, torch promotes on multiply and values are identical;
  Python must just `.float()` before upload.
- **shade_albedo applies `has2` twice**: `w_raw = clamp(w_src*has2)` at the
  call site and again inside shade_albedo. Ported literally. Harmless for
  has2 ∈ {0,1}, but do not "simplify" it.
- **Background pixels.** torch shades face 0 for uncovered pixels
  (`clamp(min=0)` on the id), and later kernels mask by `fg`. shade_albedo
  reproduces this so that a full-buffer `alb` AOV compares equal. Compare
  parity under `fg` anyway.
- **mask_class assumes no mask-class family hooks.** With FAMILY on, the
  mask block has no census-class branches, but `class_px_won` and the stats
  counters are skipped (they do not affect pixels). `mid_o` and `rough` are
  *not* updated for mask pixels, which matches torch with `--mask-normals`
  off. Downstream kernels that read `mid_o` see the opaque material under a
  mask pixel, exactly as torch does.
- **shade_blend omits the census-enabled `--sf-effects` and `--water-fancy`
  branches** (80_render_window.py:1613-1650, 1727-1742). These replace
  rgb/alpha on csgo_effects (160 faces) and csgo_water_fancy (34 faces)
  blend pixels. On frames where those families are visible, the blend
  composite will differ until `sf_effects_shade` and `water_fancy_shade`
  are ported.
- **sky_pass.**
  - The `torch.linspace` value formula (two halves, nvcc FMA) is from
    memory of ATen RangeFactories.cu.
  - `einsum('bij,hwj->bhwi')` goes through cuBLAS; the sequential-FMA order
    for K=4 is assumed.
  - `F.normalize`'s norm reduction is assumed to be `fma(z,z,fma(y,y,x*x))`.
  - The bilinear weights then amplify any 1-ulp change in `d`. Expect sky
    differences of ~1e-6 relative, which is far below one uint8 step after
    tone mapping. Treat larger diffs as face-selection bugs and check the
    `>=` tie rules in `cube_face_uv`.
  - The rotation cos/sin must be the **float32 cast of Python's double**
    `math.cos/sin(115°)`, not GLSL `cos()`.
- **hdr_store.** torch emulates fp16 with `floor(log2(a))+1` and `pow(2,-e)`.
  The kernel takes the exponent from the float bits. These are identical
  unless CUDA `log2f` rounds a value just below 2^k up to exactly k. In that
  case torch's mantissa rounds to 0 and its output is still 2^k, which equals
  the correct fp16 RNE result, so no difference is expected. Verify on a
  sweep of all float16 boundaries.
- **tone_encode.**
  - `pow(x, 0.45454547)` in GLSL is `exp2(y*log2(x))` at reduced precision.
    torch uses CUDA `powf` (≤ 2 ulp).
  - The output is **truncated** (`.to(uint8)`), so any value within ~1e-6 of
    k/255 can land one code apart. Expect a tiny fraction of ±1 codes. If
    the parity gate needs bit-exact output, add a refinement step: compare
    `x` against `pow((k+1)/255, 2.2)` with a higher-precision pow.
- **b3_blur.**
  - The fma placement inside `grid_sample` (unnormalize
    `fma(g+1, W, -1)/2`, and the accumulate `out += v*w`) is assumed from
    ATen GridSampler.cu with nvcc's default `--fmad=true`.
  - The output is `round()` half-to-even (`roundEven`).
  - It runs on the uint8 frame **after** the player-model, viewmodel and
    flash passes, so its input AOV is the final pre-b3 frame, not the
    world-only frame.
  - `taps` and `axis` are the defaults (5, 'x'): one horizontal 5-tap pass,
    with no vertical pass in production.

### Baked lighting / lightmap

Production state: `--gt-lighting 1`, `--baked-lighting auto`, q = 1,
`--gt-lm-bicubic on`, `--irr-mip 2`, `--irr-mode replace`,
`--lm-uv-scale 1.14284`, `--lm-flip-v 0`, `--probe-npz` set,
`--gt-probe-blend 1`, `--probe-filter trilinear`, no `--gt-lm-direction`.
Under these:
- `gt_select_baked` returns `"auto"`.
- `_gt_lm_directional` is the identity (`GT_LM_DIR` is None).
- `GT_LM_OCC` is auto-resolved from `<world>.direct_light_shadows.npy`
  (72_scope.py:1187-1244), stored uint8 and divided by 255 at load. It is
  B-spline bicubic at q1. The irradiance page is always bilinear.

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `irr_mip_downsample` | 03_part.py:1327-1329 (IRRMAP load loop) | src f32 (H,W,C) → dst f32 (H/2,W/2,C) = `0.25*(((a+b)+c)+d)`, with a=[2y,2x], b=[2y+1,2x], c=[2y,2x+1], d=[2y+1,2x+1] | ceil(H/2·W/2·C/256); run `irr_mip`=2 times, ping-pong | push H,W,C. One-time setup; Python may keep it in torch. `irr_scale` (=1) is applied before it and is not ported. |
| `gt_baked_probe` | 72_scope.py:843-1066 (PROBE_ATLAS branch) with `probe_volume_t` :424-470 and `gt_ambient_sh` :788-803 inlined | wpos (N,3), normal (N,3), PROBE_T (NV,32), probe_rot (NV,2), PROBE_ATLAS f32 (6·band,Hh,Ww,3), GT_AMB_SH (3,4) → irr (N,3), W (N). occ ≡ 0 in torch and is not written. | ceil(N/256) | PROBE_T (sorted on col 14 as at load); probe_rot (float32 of Python-double cos/sin); PROBE_ATLAS (npz fp16 → f32); PROBE_BAND; GT_AMB_SH (zeros in production). Push N, NV, D, Hh, Ww, band, inv_S = float32(1/float32(0.0254)), nearest=0. |
| `gt_baked` | 50_lighting_csm.py:1189-1212 (`gt_select_baked`, evaluated on host), :1312-1371 (`gt_baked`); 72_scope.py:1302-1394 (`gt_baked_lightmap`); LM_OK_T 85_class_matrix.py:354; prep 80_render_window.py:2435-2441, 2481; caller 40_post_chain.py:450-453 | lm f32 (N,3) = interpolated lmattr (u·s, v·s, lm_valid), IRRMAP f32 (Hi,Wi,3) after mips, GT_LM_OCC f32 (Ho,Wo,4) /255, probe irr (N,3) → b_irr (N,3), b_occ (N,4), (gt_lm_u, gt_lm_v) (N,2) clamped to [0,1] | ceil(N/256), all pixels (no fg mask, as in torch) | push (48 B): N, mode (0 auto / 1 lightmap / 2 probe), Hi, Wi, Ho, Wo, has_occ, occ_bicubic (= q≠0 and gt_lm_bicubic=='on'), texel_occ = float32(1.0/Wo), float32(1.0/Ho), lm_ok_t = float32(0.999), flip_v |
| `gt_bicubic4` | 72_scope.py:1110-1163 (`_gt_bicubic4`) → shading/environment.py:196-302; `_gt_tex2d` 72_scope.py:1074-1107 + environment.py:131 | page f32 (H,W,C≤4), uv (N,2) → out (N,C) | ceil(N/256) | push N,H,W,C, bicubic flag, texel. Standalone filter, for unit parity only. |
| `lm_atlas` | 80_render_window.py:2443-2479 (nested `_atlas`, nearest branch) + environment.py:155 | lm (N,3), IRRMAP → `indirect` (N,C) | ceil(N/256) | push N,H,W,C,flip_v. Feeds the pre-GT ambient. The gt path uses b_irr (40_post_chain.py:668), so this is probably dead in production and ported only for AOV parity. |

Helpers: `common/lm_tex2d.glsl` (texel-centre, edge-clamped bilinear; the
including kernel defines `vec4 lm_fetch(int page, int x, int y)`) and
`common/lm_bicubic.glsl` (B-spline 4-tap; includes lm_tex2d).
**Stays in Python** (per-vertex or one-time): the lightmap-UV density band
and `lm_valid` (03_part.py:1094-1163, including the per-map recenter),
`lmuv *= lm_uv_scale` (:1164), and `lmattr = cat[lmuv, lm_valid]` (:1167).
lmattr reaches pixels through `interpolate.comp`.

#### Uncertainties: lightmap
- **Divisions.** `uv/texel`, `w1/g0`, `w3/g1` (environment.py:224, 235-236),
  `1.0/fade` and `(local-bmin)/(bmax-bmin)` (72_scope.py:465, :1013) use
  plain GLSL `/` (2.5 ulp). Switch them to `div_rn` (common/fmath.glsl) if
  parity shows `floor()` flips at texel boundaries.
- **`p/S` (72_scope.py:974).** Implemented as `p * float32(1/float32(S))`,
  matching ATen's CPU-scalar path. Confirm this first.
- **Probe yaw rotation.** cos/sin come from Python doubles (`probe_rot`).
  The `|yaw| > 1e-6` test is float32 here and float64 in torch.
- **`gt_ambient_sh`.** The 4-term sum is left to right. Moot while
  GT_AMB_SH = 0 (production).
- **Skipped volumes.** Probe volumes that are not live are skipped. torch
  adds `acc*0`, which differs only if the atlas holds inf/NaN.
- **Channel counts.** C=3 for IRRMAP and C=4 for GT_LM_OCC are assumed.
  The docstring calls de_inferno's occlusion page ATI2N (2 channels).
  **Check `GT_LM_OCC.shape` on ws-2** before wiring.
- **Not ported:**
  - `_gt_lm_directional` with `--gt-lm-direction`;
  - modes 'none' and 'vertex-stream';
  - the probe-less fallbacks (`sample_volume`, 72_scope.py:896-950).

  None of these is on the production path.
- **Thresholds.** `lm_ok > 0.999` and `W <= 0.99` are compared against
  float32 constants.

### Sun / CSM / compose

All kernels are 1-D over pixels with N = B·H·W. vec3 fields are bound as
flat `float[3N]`. Helpers:
- `common/ggx.glsl`: `dot3_t`, `nrm_t` (= torch `_nrm`), `pow4_t`/`pow5_t`,
  and `gt_direct_t` (q0/q1).
- `common/sun_csm.glsl`: `clip01_t`, the shadow tap, `gt_pcf_t`, and the
  cascade helpers. The including kernel defines `csm_depth_fetch(c,y,x)`.
- `common/sun_envbrdf.glsl`: texel-centre DFG fetch and
  `gt_env_brdf_q1_t`. The including kernel defines `dfg_lut_fetch(y,x)`.

| kernel | torch source | inputs → outputs | push | globals / constants from Python |
|---|---|---|---|---|
| `gt_csm_shadow` | 50_lighting_csm.py:441-583 + `gt_pcf` 72_scope.py:1488 + `_gt_shadow_tap` :1480 + passes/lighting.py:92,112,144,352,387 | wpos (B,H,W,3), eye (B,3), mats (C,4,4) row-major = `GT_CSM[i][0]`, depth (C,res,res) = `GT_CSM_DEPTH` → shadow (B,H,W) | 92 B: extent (`GT_CSM[i][1]`), pcf_w = `args.gt_pcf_weights`, m17/m18 = `args.gt_csm_fade`, `args.gt_csm_bias`, sx = float32(1/max(res-1,1)), dist = `args.gt_csm_distance_fade` (set in `gt_build_csm` to (-19, 0.008219/S)), n, hw, C=3, res=2048, quality, early_out, has_eye | `GT_CSM`, `GT_CSM_DEPTH`, eye[c0:c1]. If GT_CSM is None, Python writes ones. |
| `gt_direct` | 50_lighting_csm.py:588-731 + `sun_diffuse` passes/lighting.py:165 (soft terminator off) | normal, view (toward the eye), f0 (N,3), rough, atten (N) → diff (N,3), spec (N,3) (× SUN_COLOR·atten) | 56 B: sun_dir, sun_color, sun_ambient, n, quality | `sun_dir` (07_part.py:107), `SUN_COLOR` (:125-231, incl. `sun_scale`), `SUN_AMBIENT` (:133-150). Standalone for parity; inlined in `gt_compose`. |
| `gt_compose` | 17_part.py:3-84 **q1 only** + `gt_env_brdf` q1 50_lighting_csm.py:884 + `_gt_tex2d` + `_gt_lm_tint` 72_scope.py:1374; prologue 40_post_chain.py:93 (`linear = clamp(alb,0)**2.2`), :491/:538 (gao), :583-600 (gsh = min of csm / ss / shadow) | albedo (N,alb_c), normal, view (`view_o` or `_nrm(normal)`), rough, metal, b_irr, b_occ, dirocc_o, ao_o (flag bit 0), csm, ss88_o (bit 1), shadow/vis (bit 2), **env = `gt_spec_cube(...)` (N,3), NOT PORTED, supplied by Python**, DFG LUT (64,64,2) → rgb (N,3) | 84 B: sun_dir, sun_color, sun_ambient, occ_mask = `args.gt_sun_occ_mask`, n, alb_c, lut 64×64, flags (bit 3 lm tint = off) | `GT_DFG_LUT` (force `_gt_build_dfg_lut` and dump it; do not rebuild it), `sun_dir`, `SUN_COLOR`, `SUN_AMBIENT` |
| `lmg_family_shade` | 52_lightmap_shading.py:152-240 + `lmg_albedo` :36, `lmg_compose` :51, `generic_normal` :75, `generic_directional_lightmap` :97, `generic_compose` :134, `gen_lm_direction` 72_scope.py:1281 (const (0.5,0.5,0)), `sample_fam`; prologue 40_post_chain.py:626-707 | rgb in/out (after gt_compose), albedo, mid_op i32, MAT_FAM i32 (M), MAT_CTINT2 (M,3), per-material MAT_EXT2 cols (M,4) = [lmg_metalness, lmg_vcol_opacity_scale, has_l1ao, lmg_normalmap_strength], T_L1AO/T_L1NR i32, FAMTEX u32, uv_o, vc_o (bit 0), ndl (N), b_irr, ssao (bit 1), ao_o (bit 2), fg → rgb in place (only the three families' fg pixels), alpha (N) | 60 B: sun_color, sun_ambient, n, alb_c, TF, `FAM_LIGHTMAPPEDGENERIC`, `FAM_IMPORTED`, `FAM_GENERIC`, flags | `LMG_LIVE` and PBR gate the dispatch. MAT_FAM, MAT_EXT2 + `EXT2` indices, MAT_CTINT2, T_L1AO, T_L1NR, FAMTEX, TF. |

**`ndl` input to `lmg_family_shade`.** This is `_post_chain`'s `ndl` as it
stands at :626, so Python must compute it:
1. clamp(n·sun_dir, 0, 1) (:42);
2. the two_sided mix (:49);
3. the wet-scatter rewrite (:94-104; weather=1, so likely live);
4. × sunvis (:110-126).

`sun_wrap_scatter` (:643) is an exact identity because t = 0. Under
`--lmg-baked auto` on the gt path, the baked input is `b_irr`.

**CSM depth raster (`gt_build_csm`, 50_lighting_csm.py:3-354; stays on the
CPU side of the port).** Built **once** at load (`animated_shadows=0`, so
`GT_SHADOW_CASTERS=None`). Phase 1 can keep the torch/nvdiffrast build and
upload `GT_CSM_DEPTH` (3,2048,2048) f32. A Vulkan depth-only raster, if one
is written, must reproduce the following.
- **Geometry.** Full-resolution `faces0` / `vertices_h`: no LOD and no
  visibility culling. Every alpha class casts, including BLEND, with no
  alpha test.
- **Face culling** against cross(v1-v0, v2-v0)·sun_dir:
  - CullMode 1 for all faces (`front_face_cull=0`);
  - CullMode 0 (both sides kept) for `MAT_EXT[...,'f_render_backfaces'] > 0.5`;
  - `cullmode_12='2-front'`: CullMode 1 keeps facing > 0, CullMode 2 keeps
    facing < 0.
- **View.** Rows (x, y, z = sun_dir/|sun_dir|), with up = (0,1,0), or
  (1,0,0) if |z·up| > 0.95. The eye is at bbox_centre − z·radius, with
  radius = |hi−lo|/2 + 1.
- **Cascades** i < 3: ortho diag(1/r_i, 1/r_i, 1/(2.5·radius), 1) @ view,
  with r_i = 0.7·near·(radius/near)^f + 0.3·(near + (radius−near)·f),
  f = (i+1)/3, near = radius/64.
- **Depth.** 2048², nvdiffrast semantics (nearest z/w, row 0 = NDC y = −1).
  Store rast z + dz on covered texels and 1e9 where uncovered.
- **Bias.** slope = max(|z[y,x]−z[y,x−1]|, |z[y,x]−z[y−1,x]|), taken on the
  raw z buffer including uncovered neighbours (z = 0). Then:
  - depth-pass families (environment / foliage / glass): dz = 5·slope;
  - material-bias families (complex / env-blend / static-overlay) with
    F_DEPTH_BIAS: dz = clamp_min(−64·2^−24 − 2·slope, −0.0005);
  - all other families: dz = 0;
  - if there is no `GT_FAM_OF_FACE`, every face gets 5·slope.
- **Lookup.** ref = clip01(pz − 2^−16); uv = p.xy·0.5 + 0.5; nearest tap at
  round(u·2047), rounding half to even.

#### Uncertainties: sun / CSM / compose
- **Reduction order.**
  - 3- and 4-element sums and norms are written as ((x0+x1)+x2), assuming
    a sequential CUDA reduce. A tree or vectorized reduce gives about
    1 ulp of difference.
  - The next-cascade blend projection (50_lighting_csm.py:550) is a torch
    einsum whose order may differ from `cascade_project`'s
    x·c0+y·c1+z·c2+c3. p.z feeds a hard compare, so single shadow texels
    can flip in the fade band.
- **Division.** gt_direct t/dv, `_nrm`, `ms` in gt_env_brdf, and
  `(irr−A)/L.z` use plain GLSL `/`. Candidates for `div_rn`.
- **pow.**
  - `x**5`, `x**4` (50_lighting_csm.py:631, 17_part.py:71) are powf in
    torch and multiply chains here.
  - **`alb**2.2` (40_post_chain.py:93) is GLSL pow on every pixel.** This
    is the single most likely source of a broad low-level diff.
- **PCF.**
  - Ties: `roundEven(u·2047)` matches torch.round, but a texel can still
    flip within an ulp of .5.
  - Corner weight: computed as `w.x·4.0` in float32, while torch rounds
    the Python double. These are equal for the default 0.0625.
- **`lmg_family_shade` material.** Feed it `mid_op` (the opaque class's
  material) together with the union `fg`. torch shades mask- and
  blend-owned pixels with the opaque material behind them.
- **Unchecked dtypes and flags.**
  - Confirm the MAT_EXT2 dtype is float32 in the shipped side table.
  - Check the presence of ssao / ao_o / AO_PAGES / shadow (the flag bits)
    in the first AOV dump.
- **q0 not covered.** `gt_compose` is q1 only.

### Screen-space targets (dirocc 76, ss-shadow 88, weather 116)
**Bool and uint8 inputs** are bound as `uint` words and read with
`VKR_U8_AT` (common/ss_common.glsl), so Python pads the byte count to a
multiple of 4. The albedo kernels use `uint8_t` storage instead. Both
conventions read a torch bool buffer correctly, so **always pad bool
buffers to 4 bytes**. `fam_pix` is cast to int32.

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `frag_depth` | `_frag_depth` 13_part.py:221 (call 80_render_window.py:2524) | ndc_z (B,H,W) = composited `depth`, fg → zfc (B,H,W) | B·H·W | none |
| `ss_shadow_target` | 13_part.py:440 (call 80_render_window.py:2595) | wpos (B,H,W,3), zfc, fg, mvp (B,4,4) row-major, steps (N) → rt (B,SS_H,SS_W,4) | B·SS_H·SS_W | `sun_dir`; SS_S/SS_H/SS_W (45_sky.py:63-65); N = max(1, ss_shadow_steps) = 12; steps[k−1] = float32(ss_shadow_len·k/N) in double; sc = float32(2/p23), bi = float32((p22−1)/p23) with PROJ_NEAR = 0.05, PROJ_FAR = 800 (45_sky.py:53); bias 0.02; thickness 0.5 |
| `ss_shadow_read` | 13_part.py:489 | rt → ss88 (B,H,W) | B·H·W | `RTV_INVVP` = float32(1/W), float32(1/H) (45_sky.py:68). The min with the CSM is the consumer's job. |
| `dirocc_depth_target` | 13_part.py:370 (call :2567) | zfc → dep (B,DH,DW) | B·DH·DW | DIROCC_S = 2, DIROCC_H, DIROCC_W (45_sky.py:58-60) |
| `aoproxy_splat` | 85_class_matrix.py:1079 (call 80_render_window.py:2553-2561; aoproxy_splat = 1, reverse_depth = 0). **A per-pixel gather over the proxy list: no atomics, no ordering.** | zfc, wpos (ray_is_wpos = 1), eye (B,3), fwd (B,3), spheres (NS,4) = (c, rad²), boxes (NB,8) = (c,0,ext,0), basis (4,3) → occ (B,DH,DW,4) | B·DH·DW | `AOPROXY_SET` from `_aoproxy_set_for` (85_class_matrix.py:605): built once from the FIRST chunk's wpos min/max and cached for the run. rad² is squared in double. basis = proxies["basis"] or `DIROCC_B` (45_sky.py:84); hb = float32((p22−1)/2); pi_f = float32(π); stride S = DIROCC_S |
| `dirocc_resolve` | 13_part.py:381 (call :2568) + the `_no76` select at 80_render_window.py:2571-2590 | occ, dep, zfc, n_ref (B,H,W,3), fg, consts (28) = [DIROCC_VW(4), DIROCC_BT(12), DIROCC_B(12)], fam_pix → dirocc (B,H,W) | B·H·W | RTV_M15 = float32(1/DIROCC_S); dirocc_eps = 0.05; FAM_OVERLAY; FAM_NAMES.index("csgo_glass.vfx") or −1; fam_on |
| `weather_wet` (pass 1) | 13_part.py:530 + the `_h116` select at 80_render_window.py:2611-2632 + `dirocc_o *= _ao` at :2673 | wpos, n_ref, vc_o (B,H,W,C), height (hgt_o or 0.5), ao (ao_o or 1), rough (or 0.6), alb (B,H,W,4), fg, RIPPLE (n,n,4), fam_pix, nrm_shade → out_alb (B,H,W,4) (alpha copied), out_nrm, out_ao, wet_f0_o, wet_sc_o, scratch n_wet (…,3) and wscr (…,2); dirocc updated in place | B·H·W | WEATHER_TINT; RIPPLE (45_sky.py:109); invS = float32(1/float32(0.0254)); base_max = min(clamp(wetness,0,1), 1 − clamp(snow−0.5,0,1)·2); edge = max(0.001, weather_edge); edge2 = float32(edge·2); weather strengths and offsets; f0_w = weather_f0; f0_delta = float32(0.0350000001490116 − f0_w); flags gate_on / fam_on / dirocc_mul; env-blend family ids |
| `weather_wet_fwidth` (pass 2) | `r_wet` 13_part.py:742 + `_fwidth_len` :779 + the `_r` select at 80_render_window.py:2622 | n_wet, wscr, rough, fam_pix → out_rough (B,H,W) | B·H·W | weather_rough_wet = 0.08; family ids. Assign `rough = out_rough` only if rough is not None. |

Wiring order: `frag_depth` → `dirocc_depth_target` + `aoproxy_splat` →
`dirocc_resolve` → `ss_shadow_target` → `ss_shadow_read` → `weather_wet`
→ `weather_wet_fwidth`.

#### Uncertainties: screen-space
- **Divisions.** These use GLSL `/` (2.5 ulp):
  - `ss_lin_depth` 1/k (13_part.py:274);
  - iw = 1/max(wclip, 1e−6) (:471);
  - aoproxy t, 1/L, d/L, 1/(1+…), ad/s (85_class_matrix.py:1124-1170);
  - dirocc_resolve normalisations and 1/(Σw+eps) (13_part.py:431-435).

  The ss_shadow compares `d_scene < d_ray − bias` and `gap < thickness`
  can flip on exact ties, giving isolated 0/1 pixels in ss88. Candidates
  for `div_rn`.
- **pow in weather_wet.** `pow(x,2.2)`, `pow(lin,1.3)`, `pow(lin,0.25)` and
  `pow(a,1/2.2)` (13_part.py:732-741) use GLSL pow. `up**32` (:576) is done
  as five exact squarings (powf in torch).
- **Reduction order.** Size-3/4 sums, norms and the einsum (13_part.py:425-433)
  are assumed left to right with no FMA. torch's einsum may go through cuBLAS.
- **NaN index.** `ss_shadow_target` clamps the float and then truncates.
  torch does `.long().clamp`. Identical except for NaN wpos or mvp.
- **ss_shadow_read sampling.** At `--ss-shadow-scale 1` the bilinear sample
  sits at u = ((x+0.5)·fl(1/W))·SS_W − 0.5. This is reproduced op for op.
- **weather_wet scope.** Only the production branches are ported. The
  wind/flow branch (13_part.py:612-665; needs weather_wind > 0) and the
  rain-ring loop (:668-720; needs ripple_strength·rain² > 0) are hard-wired
  off (wet_n = (0,0,1,0), ripple_z = 0, flow_rough = 0), so `tsec` is
  unused. **Python must refuse to dispatch if either would be taken.** The
  `fam_pix is None` path (80_render_window.py:2661) is not ported.
- **Output comparison.** weather_wet's first output is (…,4) with alpha
  copied in. Compare `[..., :3]` against the bare torch function.
- **Double-precision scalars.** These are precomputed on the CPU in double
  and then cast: edge·2, 0.035 − f0, rad², ss_len·k/N, (p22−1)/2, 2/p23,
  (p22−1)/p23, 1/S.
- **Proxy-set input.** The aoproxy synthesis reads wpos over the whole first
  frame, including uncovered pixels (wpos = 0) (85_class_matrix.py:614-618).
  Python must build it from the same torch tensor.
- **Reciprocal form.** `k = π / clamp(ext·ext, 1e−6)` is ported as
  `(1/clamp)·float32(π)` (`Tensor.__rtruediv__`).
- **Gather tie rule.** `dirocc_resolve` uses the one-sided `|d_z| < d_w`
  tie rule (13_part.py:409), as in torch.

## Cross-cutting findings (apply to every kernel)
1. **`tensor / python_scalar` is a multiply on CUDA.** ATen's
   `div_true_kernel_cuda` takes a CPU-scalar fast path:
   `a * (opmath(1)/scalar)`. The texture fetches (`/255`), b3_blur
   (`/255`, `(x+0.5)/w`) and the `p/S` sites are ported this way
   (`INV255` in common/fmath.glsl, or reciprocals pushed from Python).
   `python_scalar / tensor` is `reciprocal(t) * scalar`. Confirm both on
   the first parity run; they decide 1-ulp agreement everywhere.
2. **`tensor / tensor` is IEEE division; GLSL `/` is not.**
   `common/fmath.glsl::div_rn` (rcp + one FMA correction) is used in
   `sky_pass`. The other groups still use plain `/` in the places listed
   above. Switch them if parity shows `floor()` or compare flips.
3. **`pow`.** Every `**` with a non-integer exponent becomes GLSL pow
   (exp2·log2, a few ulp). The hot ones are `alb**2.2` (gt_compose
   prologue), `**(1/2.2)` (tone_encode, where truncation to uint8 makes
   ulps visible as ±1 codes) and weather_wet.
4. **Eager torch never fuses across ops.** Every multi-op expression is
   `precise`. Explicit `fma` appears only inside single ATen/cuBLAS/nvcc
   kernels (grid_sample, linspace, einsum/bmm, norm reductions,
   nvdiffrast interpolate), and each of those is an assumption to verify.

## Not ported this wave, and still on the production path
These must come from torch, through AOV inputs, until they are ported. A
full-frame parity run will show them.
- `gt_spec_cube` (50_lighting_csm.py:951-1186): environment specular, the
  `env` input of `gt_compose`. Non-zero in production with `--probe-npz`.
- `_post_chain` terms after the compose:
  - the legacy sun GGX spec (40_post_chain.py:765-786, `spec * SUN_COLOR`,
    which uses `sun_specular_ggx`, `sun_roughness_floor` and `wet_f0`);
  - emissive (:787);
  - the unlit mix (:792).

  Fog is off.
- The opaque PBR surface block (80_render_window.py:525-1280): normal map,
  roughness/metal/AO pages, `simple3lp` / `simple_dispatch`
  (csgo_simple*, implied on by `--fam-side`), `view_o`, `wpos_o`. These
  produce the `normal`/`rough`/`metal`/`ao_o` inputs of gt_compose.
- Census-enabled family paths: `--sf-vertexlit`, `--sf-effects`
  (`sf_effects_shade` inside `_shade_blend`), `--sf-black-unlit`,
  `--water-fancy` (`water_fancy_shade`). Each is listed with its line
  range above.
- CPU and setup steps: `gt_build_csm`, the lmuv band, IRRMAP load (or
  `irr_mip_downsample`), `AOPROXY_SET`, and the DFG LUT build.
- Player models, viewmodel, flash, decals and sprites (`_nw.composite_layers`
  at 40_post_chain.py:869): out of scope this wave. `b3_blur` must run after
  them.

## Python-side globals and constants (union)
- **Textures and pages:** `textures` (T), `AUX` (TA), `FAMTEX` (TF),
  `SKY_CUBE`, `IRRMAP` (post-mip), `GT_LM_OCC`, `PROBE_ATLAS`, `PROBE_T`,
  probe_rot, `PROBE_BAND`, `GT_AMB_SH`, `GT_CSM` + `GT_CSM_DEPTH`,
  `GT_DFG_LUT`, `RIPPLE`.
- **Per-face tables** (per class, after LOD/visibility gather):
  `sub_mat`, `sub_mat2`, `sub_has2`, `sub_params`, `sub_cut`, `sub_norm`,
  `MAT_FAM[sub_mid]`.
- **Per-vertex attributes for `interpolate`:** `uv_attr`, `uvs2[used]`,
  `vcolor[used]`, `VPAINT[used]`, `VS_VNRM[used]`, `VS_VPOS[used]`, lmattr.
- **Per-material tables:** `MAT_FAM`, `MAT_EXT2` (+ `EXT2` column map),
  `MAT_CTINT2`, `T_L1AO`, `T_L1NR`.
- **Scalars:** `sun_dir`, `SUN_COLOR`, `SUN_AMBIENT`, `SKY_LEVEL` (1.6),
  cos/sin(sky_cube_zrot = 115°), `WEATHER_TINT`, `DIROCC_B/BT/VW`, `RTV_*`,
  `DIROCC_S/H/W`, `SS_S/H/W`, `PROJ_NEAR/FAR`, the `FAM_*` ids, and the
  `args.*` values listed in each row.
- **Per frame:** `mvp`, `torch.linalg.inv(mvp)` (sky), `eye`, `fwd`.

## Playermodel pass (`passes_players.py`, VK_PASSES["playermodels"])

Ports `playermodel_pass` (stages/75_playermodel.py:3-390) + the flashbang
whiteout (80_render_window.py:3280-3299); output = render_window's frame at
`pre_blur_u8`. The CPU side (entities, `pm_script` clip choice, skinning and
the pose cache, placement, weapon socket, page sets) is the torch code itself,
called from the shared namespace. Per mesh (team bundle, then weapon
bundle) the GPU runs pm_clip → `ctx.rasterize` → pm_resolve → vm_gt_shade;
pm_composite runs once per batch. State keys: in `post_encode_u8` (or
`frame`) and `zfc`; out `pre_blur_u8` (vkr.Buffer). Weapons use the same
mesh path and are **UNVALIDATED** (no weapon bundles on ws-2). `--viewmodel`
and `--supersample > 1` are refused; the FSR bilinear layer resize is
implemented but unvalidated (production renders at 960x540 = output size).

| kernel | torch source | notes |
|---|---|---|
| `pm_clip` | 75:150-151 `einsum("bij,bnj->bni", mvp, [posw,1])` | sequential FMA over j; **bit-exact** vs cuBLAS on all dumps |
| `pm_resolve` | 75:153-175, 184-197 (+ weapon 248-280); `_frag_depth` 13_part.py:221 | depth test vs world/previous zbuf (in place), interpolate (uv from `uv[v % nv]`, per-frame pos/nrm/tan), view, material, per-slot px counts (atomics) |
| `vm_gt_shade` | 65_weapon.py:337-460 + vm_sample 68_legs.py:523, octa decode passes/weapon.py:149, tangent frame :188, gt_direct 50_lighting_csm.py:593 (atten 1), sample_volume 04_part.py:30 | all materials of a mesh in one dispatch through a page table; pages are torch's own float pages |
| `pm_composite` | 75:78, 304-328, 390; whiteout 80:3280-3290 | flip, `world*INV255*(1-a) + clamp(img)*a`, truncate; bit-exact |

Helpers: `common/pm_vec.glsl` (norm/normalize/cross in torch op order),
reuses `common/ggx.glsl` (`gt_direct_t`, `dot3_t`) and `common/fmath.glsl`.

**Measured (ws-2 GPU 1, `tests/test_val_players.py` on
`aov/players_<view>/`, `tools/pm_check.py` in-process on the production
window, 8 frames per view).** Isolated, on torch inputs: pm_clip 0 diff;
raster id mismatch 5-31 px of 80-140k covered px (t), 1-8 px of ~130 (ct,
far sub-pixel), coverage diff 0-1 px; pm_resolve keep/material/px counts
identical, attributes max 3.8e-6 (wpos, metres); vm_gt_shade max |d| 9.5e-6
(linear rgb), 75-87 % bit-exact; pm_composite 0 px differ. Whole pass
against the production dumps' `pre_blur_u8`:

| view | player px (torch) | coverage IoU | player-px PSNR | px \|d\|>4 (of player px) | frame gate |
|---|---|---|---|---|---|
| ego | 269,255 | 1.000000 | 68.3 dB | 0.0056 % | PASS |
| gow | 508,734 | 0.999988 | 56.3 dB | 0.0031 % | PASS |
| sm64 | 346,292 | 0.999997 | 55.8 dB | 0.0038 % | PASS |
| ac | 363,870 | 0.999997 | 55.7 dB | 0.0016 % | PASS |

The >4 pixels (a handful per frame, up to 235 codes) are raster id flips on
z-ties / frustum-crossing edges (BUILD.md residual); off those, pixels are
±1 code. GPU time 0.10-0.11 ms per frame (B = 2; pm_clip 0.006, raster
0.05+0.013, pm_resolve 0.014, vm_gt_shade 0.012, pm_composite 0.003 ms
per frame); wall 3.3 ms/frame including the unchanged CPU side, uploads and
the readback of the px counts.
