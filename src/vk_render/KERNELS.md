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

---

# Wave 2 — surface set, census families, post-chain tail

Status: **all 36 kernels compile** (the 26 from wave 1 plus 10 new), with
the same glslangValidator invocation as wave 1. None has been run.

New shared helpers:
- `common/tmath.glsl`: torch semantics for pow, lerp, the family blend,
  reductions, cross and sign.
- `common/sample_u8.glsl`: the `VKR_DEFINE_SAMPLE_U8` macro, which
  generates a uint8-page bilinear-wrap fetch, and `VKR_E2`, which reads
  a side-table column.
- `common/sf_fog.glsl`: the small families' gradient and cube fog blocks.

No wave-1 kernel and no wave-1 common file was modified. Where this
section contradicts the wave-1 text above, this section wins.

## Production configuration, re-verified (corrects wave 1 twice)

These findings were re-derived from the source and checked against the
reference logs on ws-2.

**Which log is the reference.** `~/tardigrade-render/out/headfix.log` is
the working production run. `out/head.log` used the same command line,
but it crashed in `water_fancy_shade` with "expected dtype float for
`weight` but got dtype c10::Half". That tree loaded
`MAT_EXT2 = ....half()`. This repo's stage files are byte-identical to
the headfix tree (`MAT_EXT2` float32, 05_part.py:19). Every kernel
therefore assumes float32 `MAT_EXT2` values.

**Normal map and specular: both ON.** The earlier survey said "flat
face normals, no specular". It read the flags at the wrong point.
- `_apply_preset` (03_part.py) leaves `specular = normal_map =
  vertex_normals = False`. An argparse/preset dump taken there reads
  "no specular, flat normals". The scratchpad `args_dump.py` stops at
  this point too.
- 04_part.py:749-789 (`_IMPLIES`) runs after it. With `--fam-side` and
  the default `--simple-shading 1` / `--s3lp-shading 1`, it turns on
  `--specular --normal-map --vertex-normals`.

Evidence from headfix.log:
- It prints "csgo_simple's roughness is the normal map's BLUE channel …;
  turned on --specular, --normal-map, --vertex-normals".
- It prints "--normal-map: shaded normal departs the geometric one by
  mean 3.0783 deg, p95 8.8636, max 51.7637 over 1,036,739 covered px".
- The term table shows the specular and roughness terms live:
  - `surface.roughness_ref_z` has mean 0.614, so the reference .z
    roughness is in use.
  - `compose.direct_specular` is non-zero.
  - `sun.specular_ggx` has mean 0.00305, with only 26.35% of pixels at 0.

**Where flat face normals remain.** The MASK and BLEND classes write
the per-face `sub_norm` into `nrm` on the pixels they win (mask_class,
shade_blend). Only OPAQUE pixels carry the normal-mapped vertex normal.
So the survey's claim is correct for mask and blend pixels and wrong for
opaque ones.

**`gt_spec_cube` returns zeros in production.** Wave 1 said it was
non-zero with `--probe-npz`; that is wrong.
- 50_lighting_csm.py:1011-1014 returns `zeros_like(baked_irr)` when
  `CUBE is None and SH is None`.
- `CUBE` needs `--ibl-cube` (03_part.py:1515). `SH` needs `--cube-probes`
  together with `--ibl-sh`, `--ibl-spec` or `--cubemap-refraction`
  (03_part.py:1448). Production passes none of these.
- `--probe-npz` only feeds the q1 box projection, which comes after the
  early return.
- headfix.log prints "GAP spec-cube: neither --ibl-cube nor --cube-probes
  given; the environment specular has no radiance to fetch".

**The legacy sun GGX lobe is live, on top of gt_compose.**
- 40_post_chain.py:765 is `if view is not None:`. It is not gated on
  `gt_on`. The comment at :769-773 says this block is skipped under
  `--gt-lighting`, but the code does not skip it.
- `view_o` exists because `--specular` is on. So production adds a
  second sun highlight after gt_compose and lmg_family_shade. It uses
  `sun_specular_ggx`, the `wet_f0` term, the sun-angular roughness floor,
  and `pbr_mask = own_o`.
- The live `sun.specular_ggx` row in headfix.log confirms this.

**Other post-chain tail terms:**
- **Emissive (:828)** exists only when `simple_dispatch` found a
  csgo_simple_3layer_parallax pixel in the chunk. It is that family's
  layer emissive plus the transmissive sun term. `--emissive` and
  `--self-illum` are off.
- **Unlit mix (:833)** is live in every production chunk. The SFAM block
  always runs and sets `unlit_o` to the max over the black_unlit and
  vertexlit masks.
- **Absent terms:** `sh_spec` (no `--ibl-spec`), `transmissive` (no
  `--transmissive`) and fog (`--fog` off).

**`lm_atlas` is live; wave 1 said "probably dead".** Its output
`indirect` is the baked-irradiance input of csgo_vertexlitgeneric
(80_render_window.py:3016-3020, `--sf-vertexlit-baked lightmap`).

**Static combos actually selected** (headfix.log, "small families" line):
- csgo_effects is static 10 = additive + depth_feather.
- csgo_vertexlitgeneric is static 531 = spec_direct + spec_indirect +
  detail + tint_mask, with fog always on and dyn 4 = lightmap.

**Census data** (de_inferno fam_side.pt, read on ws-2):

| family | materials | notable values |
|---|---|---|
| csgo_simple | 2-5, 82, 98, 131, 132, 139, 163, 202 | |
| s3lp | 112, 124, 125 | layer-1 offsets −90.4 / −120 / −120; layer-2 offsets −358.9 / 0 / 0; layer-1 emissive 0 / 4.5 / 8 |
| vertexlit | 86-91, 95 | |
| effects | 81 | |
| black_unlit | 80 | fog on |
| water | 85 | reflection_type 2; refraction, caustics, interaction on; wave_iter 3; ssr_steps 32; **wf_rain_strength 0** |

In headfix's fixture none of vertexlit, black_unlit or water drew a
pixel, and effects drew none either. csgo_simple drew 2961 pixels.

## Kernel table (wave 2)

### Opaque PBR surface set (80_render_window.py:595-1216)

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `gt_ref_normal_rough` | 80_render_window.py:608-640 (NRM_PAGES branch), :886-894 (rough = ref_rough), :1006-1015 (AO page); `sample_pages` 30_samplers.py:270; `gt_ref_normal_rough` :134; `octa_normal_decode` passes/weapon.py:149 | rast_o, uv_o, w_eff, f_mid i32 = sub_mid[m_op], MAT_NRM1/MAT_NRM2/MAT_AO i32, NRM_PAGES u32, AO_PAGES u32 → nmap (B,H,W,4), ref_rough (= `rough`), ao_o, mid_o i32 | ceil(BHW/256) | push npix, NRM_EDGE (64), AO_EDGE (64). Both page arrays are uint8 (294,64,64,4). Python fills `metal = 0` (`--metal-mode zero`). |
| `apply_normal_map` | 80_render_window.py:597-600, :645-648, :673-678, :882-883; `apply_normal_map` 30_samplers.py:293 | n_geo (raw interpolated VS_VNRM), tan4 (VS_VTAN), nmap, wpos_o (VS_VPOS), eye (B,3) → n_geo_o = _nrm(n_geo), nrm, view_o | ceil(BHW/256) | push npix, hw, normal_strength = float32(args.normal_strength) (1.0). Must run BEFORE mask_class / shade_blend, which overwrite `nrm` on the pixels they win. |
| `simple_dispatch` | 80_render_window.py:1201-1216; `simple_dispatch` 57_simple3lp.py:262; `simple_surface` 56_alpha_test.py:521; `simple3lp` 57_simple3lp.py:3; `gt_decode_normal` :506; `_axis3` 56_alpha_test.py:502 | rast_o, f_mid, fam_pix (opaque class only, as at :1201), MAT_EXT2 + cols(20), uv_o, uv2_o, vc_o, nmap, raw n_geo (for the neighbour finite differences), tan4, wpos_o, eye, MAT_UVSCALE, t_slots (6,M) = [T_SIMPAO, T_L1COL, T_L2COL, T_L0MASK, T_S3TINT, T_L2CUBE], MAT_L1EM, MAT_L2EM, FAMTEX → IN/OUT alb.rgb, rough, metal, ao; OUT emis (B,H,W,3), written only if s3lp_any | ceil(BHW/256) | push (88 B): sun_dir, SUN_COLOR, npix, W, H, TF (512), ncol, nmat, FAM_SIMPLE (5), FAM_SIMPLE_3LP (6), flags (SIMPLE_ON, S3LP_ON, **simple_any / s3lp_any = per-chunk `bool((fam_pix == id).any())`**, `simple_ao_texture == '0'`), the six string axes (2 bits each, all 'auto'), float32 of s3lp_refract1 (0), s3lp_refract2 (0), s3lp_layer2_fresnel (1.0), s3lp_depth_scale (0.0254). MAT_UVSCALE is computed on the CPU at load (05_part.py:745-762). |

Order inside the opaque class:
1. `interpolate` (uv, uv2, vc, vp, VNRM, VTAN, VPOS)
2. `shade_albedo`
3. `gt_ref_normal_rough`
4. `apply_normal_map`
5. Python sets `fam_pix = where(fg_o, MAT_FAM[mid_o], FAM_UNATTRIBUTED)` and `metal = 0`.
6. `simple_dispatch`
7. The mask class (`mask_class`) runs next.

### Census families

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `sf_effects_shade` | 55_water.py:1217-1390; call site `_shade_blend` 80_render_window.py:1629-1651 | rast_b, sub_norm[m_bl], sub_mid[m_bl], MAT_FAM, MAT_EXT2 + cols(28), ttab (4,M) = [T_SF_FXM1, T_SF_FXM2, T_SF_FXM3, T_SF_FXTINT], FAMTEX, uv_b, wp_e (VS_VPOS on rast_b), vcb, zl = frag_depth(**depth_o, fg_o**) (opaque class only), eye, fwd, tsec (B), fogcb → IN/OUT alb_b (blend scratch, rgb and alpha) | ceil(BHW/256) | push (40 B): npix, hw, ncol, nmat, TF, FAM_EFFECTS (11), flags (SC backfaces, depth_feather, tint_mask, fog, additive), invS = f32(1)/f32(0.0254), lin_sc = f32(2/p23), lin_bi = f32((p22−1)/p23), with PROJ_NEAR 0.05 / PROJ_FAR 800 evaluated in double |
| `water_fancy_shade` | 55_water.py:3-791 (amb = lm = None → 0.5, shadow = None → 1, no MOIT); 20_part.py:1056-1142 (`_water_blue_noise`, `_water_defaults`, `_water_effects`, `_water_slot`, `water_axis`); 13_part.py:255 `_lin_depth`, :779 / :790 `_fwidth_len` / `_fwidth_scalar`; 60_character.py:1210-1255 (`_water_reflect`, `_water_project`, `_water_tap`, `_WPROJ_SX/SY`); composite 80_render_window.py:1743-1770 | rast_b, f_mid i32 (Fb), f_norm (Fb,3), MAT_FAM, MAT_EXT2 + cols (97 keys, K_* order in the header), slots i32 (M,5) = [T_WWAVES, T_WFOAM, T_WDEBRIS, T_WDEBRISN, T_WEFFECT], FAMTEX, WEFFECT f32 (256,256,4), noise f32 (128,128,4), wpos (VS_VPOS on rast_b), vcb, scene = `alb` after the MASK class, scene_z = frag_depth(depth, fg after the MASK class), frame f32 (B,7) = [eye, raw fwd, tsec], cx_buf scratch (B,H,W) → IN/OUT alb_b on water pixels | ceil(BHW/256), **dispatched twice**: pass_id 0 writes `cx` (the caustic `cau[...,0]`, needed by its neighbours' `_fwidth_scalar`), then a barrier on cx_buf, then pass_id 1 shades and composites. `lodk` and the floor-normal cross product are recomputed from the neighbours' inputs. Requires H, W ≥ 2. | push (104 B): npix, H, W, ncol, TF, weff_n = 256, fam_water = FAM_WATER_FANCY (12), n_iter, ssr_n, pass_id, inv_W = f32(1)/f32(W), inv_H, inv_ssr_n, lin_sc, lin_bi, proj_sx = f32(proj[0,0]·0.5), proj_sy = f32(proj[1,1]·0.5), sun_dir, SUN_COLOR, SKY_TOP. Upload the `_WATER_NOISE` tile as torch builds it, because its sin hash is not reproducible in GLSL. Python computes `n_iter = clamp(int(max(wf_wave_iter over mid_b).clamp(min=1)), 1, 16)` and `ssr_n` the same way with the range [1, 64]; production gives 3 and 32. Python must REFUSE if `max(wf_rain_strength over mid_b) * args.water_rain > 0` (the rain loop is not ported) or if any WATER_OV override is set. |
| `sf_black_unlit_shade` | 55_water.py:1092-1126 (+ `_sf_fog_cb` :996, `_sf_grad_fog_gated` :1023, `_sf_cube_fog_gated` :1045 with CUBE None); composite 80_render_window.py:2963-2988 | wpos, eye (B,3), mid_op, MAT_FAM, MAT_EXT2 + cols[sf_bu_fog_enabled], fogcb (26 floats) → IN/OUT alb (rgb; alpha = 1 on family pixels), IN/OUT unlit = max(unlit, on) | ceil(BHW/256) | push: npix, hw, ncol, FAM_BLACK_UNLIT (9), invS. Python zero-fills `unlit` first, because torch's `unlit_o` is None before this block. |
| `sf_vertexlit_shade` | 58_vertexlit.py:32-281 + `_sf_normal_aa` :284 + `_sf_lazarov_dfg` :300; call site 80_render_window.py:2989-3053 | uv_o, uv2_o, mid_op, MAT_FAM, MAT_EXT2 + cols(17), ttab (5,M) = [T_SF_VLTINT, T_SF_VLAO, T_SF_VLMETAL, T_DETAIL, T_SF_VLDETMASK], FAMTEX, alb_src (a snapshot of alb taken before sf_black_unlit_shade), nmap, wpos_o, eye, n_geo_o, tan4, vc_o, **indirect** (lm_atlas output), dirocc_o, ss88_o, nrm, view_o, fogcb → IN/OUT alb, IN/OUT unlit | ceil(BHW/256) | push (84 B): npix, hw, W, ncol, nmat, TF, FAM_VERTEXLIT (7), flags (has_indirect, has_dirocc, has_ss88, SC detail / tint_mask / spec_indirect / spec_direct / translucent / alpha_test), invS, sun_dir, SUN_COLOR, AMBIENT_GROUND, AMBIENT_SKY (both 0 on de_inferno). Python must REFUSE if SF_COMBO["vertexlit"] enables decal, self_illum, additive or opaque_fade, or if `--sf-tools-vis` ≠ 0. |

Call-site order for the blend class (`_shade_blend`, single layer, MBOIT off):
1. After the MASK class, snapshot `alb` and run `frag_depth` on the
   current `depth` / `fg`. This gives water's `scene` and `scene_z`.
   It must happen before `shade_blend`, because `shade_blend` changes
   `fg`.
2. `frag_depth` on `depth_o` / `fg_o` gives effects' `zl`.
3. `shade_albedo` (rast_b → alb_b).
4. `sf_effects_shade`.
5. `water_fancy_shade`, pass 0 then pass 1.
6. `shade_blend`.

Rewriting alb_b in place is exact because `--glass` is off. In torch,
the glass branch runs before effects.

The SFAM block runs after the mask and blend classes and weather_wet,
and before `_post_chain`:
1. Snapshot `alb`.
2. `sf_black_unlit_shade`.
3. `sf_vertexlit_shade`, with the snapshot bound as alb_src.

The resulting `unlit` buffer is the `unlit` input of `post_chain_tail`.

### Environment specular and post-chain tail

| kernel | torch source | inputs → outputs | dispatch | globals / constants from Python |
|---|---|---|---|---|
| `gt_spec_cube` | 50_lighting_csm.py:951-1014 (the `CUBE is None and SH is None` early return); caller 17_part.py:81-83 | → env (N,3) = 0 | ceil(3N/256) | push n3. Bind the output as gt_compose.comp's `env`. Python must REFUSE if CUBE or SH is not None; the cube branches are not ported. |
| `post_chain_ndl` | 40_post_chain.py:41-42, :94-104 (wet scatter), :110-126 (sunvis = ss88), :641-645 (the LMG `sun_wrap_scatter` at t = 0, which is the identity) | normal (final nrm), wet_sc_o, ss88_o → ndl (B,H,W) | ceil(BHW/256) | push sun_dir, npix, flags (has_wet_scatter, has_ss_shadow). Feeds `lmg_family_shade` (this replaces wave 1's "Python must compute ndl") and `post_chain_tail`. Python must REFUSE if `vis`, `irr` or `two_sided` is not None. |
| `post_chain_tail` | 40_post_chain.py:93 (`linear`), :765-812 (legacy sun GGX via passes/lighting.py:413 `sun_roughness_floor` and :458 `sun_specular_ggx`), :828-832 (emissive), :833-839 (unlit mix) | IN/OUT rgb (after gt_compose and lmg_family_shade), albedo (final alb), normal, view_o, rough, metal, ndl, wet_f0_o, own_o (pbr_mask), emis, unlit | ceil(BHW/256) | push (52 B): sun_dir, SUN_COLOR, npix, alb_c, flags (has_wet_f0, has_pbr_mask, has_emis, has_unlit, has_view), sun_angular_w = float32(SUN_ANGULAR_W) (0.04), spec_gain (1.0), emissive_gain (1.0). Runs before the :851 flip. Python must REFUSE if `transmissive`, `sh_spec` or `fogin` is not None. |

Order of the `_post_chain` work on the gt path, after the SFAM block:
1. `post_chain_ndl`
2. `gt_baked_probe`, then `gt_baked`
3. `gt_csm_shadow`
4. `gt_spec_cube` (zeros)
5. `gt_compose`
6. `lmg_family_shade` (uses the ndl from step 1)
7. `post_chain_tail`
8. flip
9. `sky_pass`, then `hdr_store`, then `tone_encode`

## Globals Python must supply (wave-2 additions)

**Pages and textures**
- `NRM_PAGES` and `AO_PAGES`: the pack's `mat_normal_pages` and `mat_ao_pages`, uint8 (294,64,64,4), bound as one RGBA word per texel.
- `FAMTEX`: (6,512,512,4) uint8, bound as words; TF = 512.
- `WEFFECT`: from 45_sky.py, a procedural stand-in, float32 (256,256,4).
- `_WATER_NOISE`: the 128² tile, float32.

**Per-material tables, int64 cast to int32**
- `MAT_NRM1`, `MAT_NRM2`, `MAT_AO`
- `T_SIMPAO`, `T_L1COL`, `T_L2COL`, `T_L0MASK`, `T_S3TINT`, `T_L2CUBE`
- `T_SF_FXM1`, `T_SF_FXM2`, `T_SF_FXM3`, `T_SF_FXTINT`
- `T_SF_VLTINT`, `T_SF_VLAO`, `T_SF_VLMETAL`, `T_SF_VLDETMASK`, `T_DETAIL`
- `T_WWAVES`, `T_WFOAM`, `T_WDEBRIS`, `T_WDEBRISN`, `T_WEFFECT`

**Other per-material tables**
- `MAT_EXT2`, float32 in this tree. Bind it together with each kernel's
  own `cols` list of `EXT2[key]` indices, in the order given in that
  kernel's header.
- `MAT_FAM` (int32), `MAT_UVSCALE`, `MAT_L1EM`, `MAT_L2EM`.

**Per-face tables:** `sub_mid[m_op]`, `sub_mid[m_bl]`, `sub_norm[m_bl]`.

**Per-vertex attributes, via `interpolate`:** `VS_VNRM[used]`,
`VS_VTAN[used]`, `VS_VPOS[used]` (on rast_o and on rast_b),
`uvs2[used]`, `vcolor[used]`.

**Family ids**
- FAM_SIMPLE 5, FAM_SIMPLE_3LP 6, FAM_VERTEXLIT 7, FAM_BLACK_UNLIT 9, FAM_EFFECTS 11, FAM_WATER_FANCY 12.
- FAM_UNATTRIBUTED, for the `fam_pix` init.

**Scalars**
- `SUN_ANGULAR_W` (0.04).
- `AMBIENT_SKY` and `AMBIENT_GROUND` (both 0).
- `FOG_COLOR` = float32((c/255)**2.2) for c in [128, 172, 212].
- `SKY_TOP`.
- S = 0.0254, passed as f32(1)/f32(S).
- PROJ_NEAR / PROJ_FAR and the `proj` diagonal.
- The `_sf_fog_cb()` values: a 26-float SSBO, layout in common/sf_fog.glsl.
- `args.normal_strength`, `args.spec_gain`, `args.emissive_gain`.
- The `args.s3lp_*` values and the simple axis strings.
- The SF_COMBO static flags.

**Host reductions per chunk.** These decide control flow in torch:
- simple_any and s3lp_any.
- Water's n_iter and ssr_n.
- The water rain gate.

**Per frame:** tsec and fwd (effects, water).

## Uncertainties (wave 2, specific)

- **Norm / normalize reduction order (affects nearly everything).**
  - The two wave-1 conventions disagree. `nrm_t` (ggx.glsl) is
    sequential and unfused. wave-1 sky_pass assumes
    `fma(z,z,fma(y,y,x*x))` for the same ATen norm kernel.
  - ATen's NormTwoOps `acc + x*x`, compiled with `--fmad=true`, suggests
    the fma form is the real one.
  - Every `_nrm` here uses `nrm_t`. Settle it on the first parity run
    and switch globally. That one change affects the octahedral decode,
    the shading normal, `view_o`, the derivative floors, the s3lp frame
    and the water normals.
- **`torch.lerp`** (water) is ported as ATen's two-sided formula with one
  fma per arm (`lerp_t`). `a + (b-a)*t` written out in Python
  (`_SFCost.mix`, glsl_mix) is `mix_t`, unfused.
- **`torch.cross`** is assumed uncontracted (`cross_t`). If nvcc emits
  `fma(a1,b2,-a2*b1)`, the s3lp, apply_normal_map, vertexlit and water
  frames change by 1 ulp.
- **`normal @ sun_dir`** (post_chain_ndl) is a cuBLAS sgemv. The kernel
  assumes the accumulation `fma(z,sz,fma(y,sy,x*sx))`.
- **pow.** Non-special scalar exponents and all tensor exponents use
  GLSL pow (exp2·log2), not CUDA powf. This applies to:
  - the dfloor `**0.333`;
  - the s3lp `ndv**0.7` and its layer-2 Fresnel `ndv**e`;
  - the effects feather, fresnel and fade exponents;
  - the vertexlit `_sf_normal_aa`;
  - the water exponents 0.1, 3.5, 1.5, 1.1, 2.5 and 4.0, `lam*5`, and the
    spec powers 300 and 3000 (these amplify the error);
  - `linear = alb**2.2` in post_chain_tail.

  Exponents 0, 1, 2, 3 and ±0.5 follow ATen's special cases
  (`pow_scalar_t`), so the fog ramps, whose exponents are all 1.0, are
  exact. `**4` and `**5` are multiply chains, as in wave 1.
- **Transcendentals.** GLSL `atan`, `acos`, `exp2`, `sin`, `cos` and
  `exp` are less precise than CUDA's on NVIDIA.
  - These are used by: the s3lp layer-2 cube UV, `_sf_lazarov_dfg`, the
    water wave phases and the water wobble.
  - The wobble's arguments are world coordinates × 0.07, so they are
    large; `t*65` and `t*3` are large too.
  - This is the most likely broad source of difference on water pixels.
    Expect sub-LSB noise there.
- **Family blends are evaluated only on member pixels.**
  - simple_dispatch, the SFAM composites, and the effects and water
    composites keep torch's `x*(1-f) + y*f` form (`blend01_t`).
  - simple_dispatch and water_fancy_shade evaluate the family function
    only where f = 1. torch evaluates it on every pixel.
  - A non-finite `y` on a non-member pixel gives NaN in torch (`y*0`)
    but not here. Any such parity diff is a torch NaN artefact.
- **Chunk-level `any()` gates.** When a chunk contains no s3lp pixel,
  torch's `emis` stays None, so Python must pass `has_emis = 0` to
  post_chain_tail. Numerically the extra term is +0 either way.
- **Derivative floors.** The simple/s3lp dfloor, vertexlit
  `_sf_normal_aa` and water `lodk` / floor-normal re-normalise or
  recompute each neighbour's input in-kernel. This is the same
  arithmetic as torch's full-frame tensors, but it depends on
  interpolate.comp writing nvdiffrast's zeros at uncovered neighbours.
- **Divisions.**
  - tensor/tensor and reciprocal sites use `div_rn`: the s3lp `1/inv_ndv`
    and `1/uvscale`, the effects and vertexlit divides, and all water
    divides.
  - Plain `/` remains in the octahedral `n/|n|` and the post_chain_tail
    `a2/denom`.
  - tensor/python-scalar divisions use float32 reciprocals.
- **Water's Python-double terms.** The loop weight `k = i/max(n_iter-1,1)*2`
  and the phase increment `3.5/(i+1)` are Python doubles in torch and
  float32 here. They are exact for n_iter = 3; double rounding can differ
  by 1 ulp in rare cases.
- **Water's SSR march stops at the first hit.** torch keeps iterating
  with frozen outputs, so this should be exact.
- **The legacy sun lobe uses the OPAQUE `view_o` on mask and blend
  pixels.** torch does the same, and `own_o` as `pbr_mask` zeroes the
  lobe there.
- **`simple_surface` takes its roughness from `nmap.z`.** That channel is
  the re-encoded tangent normal's `_nts.z*0.5+0.5`, not a roughness. The
  port keeps it literally, because torch builds `nmap` that way
  (80_render_window.py:639).
- **effects and water read different depth.** Effects' `_zl` uses the
  opaque-only `depth_o` / `fg_o`. Water's `scene_z` uses the depth/fg
  composited after the mask class. That takes two different `frag_depth`
  dispatches.

## Production path coverage checklist (world path, `--preset 3 … --fam-side …`)

Every pass that executes in `render_window` and `_post_chain` under the
production flags, in torch order, with what implements it.

"Python" means a trivial host or torch op or a reduction, with no
per-pixel shading.

"dead" means the pass is computed, but its result cannot reach the
frame under these flags.

**Setup (once per run)**
- [x] CPU/Python:
  - pack and side-table load
  - the `_IMPLIES` / census flag resolution
  - `MAT_UVSCALE`
  - lmuv band / `lm_valid`
  - IRRMAP load + mips (or `irr_mip_downsample`)
  - `GT_LM_OCC`, `PROBE_*`
  - DFG LUT (dumped from torch)
  - `gt_build_csm` (depth raster in torch / nvdiffrast)
  - `AOPROXY_SET` (built on the first chunk)
  - `_WATER_NOISE`, `WEFFECT`, `RIPPLE`, `SKY_CUBE`
  - the fog CB

**Per chunk: geometry**
- [x] LOD, visibility, `used`, `sub_*` face tables and `clip = mvp @ VS_VPOS_H` → Python.
- [x] Opaque, mask and blend rasters → core `Context.rasterize`.

**Opaque class**
- [x] `interpolate` for uv, uv2, vc, vp, VNRM, VTAN, VPOS and lmattr.
- [x] `shade_albedo`.
- [x] GTSURF albedo axes (texture animation, secondary UV, layer3, detail, decal, material reference) → all off, so identity.
- [x] VMAT block → off.
- [x] `depth_o`, `fg`, `own_o`, `fam_pix` init and `metal = 0` → Python.
- [x] Reference normal / roughness / AO pages → `gt_ref_normal_rough`.
- [x] Shading normal and `view_o` → `apply_normal_map`.
- [x] FAMILY opaque hooks (parallax3, paint_vertex_colors, complex_tint, NONWORLD, `--unlit`, B2) → off.
- [x] csgo_simple / s3lp → `simple_dispatch`.
- [x] `--opaque-fade`, `--transmissive`, `--backfaces` → off.

**Mask class**
- [x] `interpolate` + `mask_class`.

**Blend class**
- [x] `interpolate`, then `shade_albedo`, then `sf_effects_shade`, then `water_fancy_shade` (2 passes), then `shade_blend`.
- [x] The two `frag_depth` dispatches as described above.
- [x] MBOIT → off.

**Lightmap**
- [x] lmattr `interpolate`.
- [x] `lm_atlas` (`indirect`, live via vertexlit).
- [x] `gt_lm_u` / `gt_lm_v` → inside `gt_baked`.

**Screen-space targets**
- [x] `frag_depth`, then `dirocc_depth_target`, then `aoproxy_splat`, then `dirocc_resolve`, then `ss_shadow_target`, then `ss_shadow_read`, then `weather_wet`, then `weather_wet_fwidth`.

**Dead, so not ported**
- [x] `sample_volume` (VOL) and `_bounce_chroma` feed only `ambient`, which the gt path overwrites with `b_irr`.
- [x] The `probe` / `indirect` ambient stages (40_post_chain.py:148-235).
- [x] The msaa depth attachment (diagnostic).
- [x] `dgb_gbuffer` pack (diagnostic).
- [x] All `_gt_value` / reach statistics.

**SFAM block**
- [x] `sf_black_unlit_shade`, then `sf_vertexlit_shade`.

**`_post_chain`**
- [x] `post_chain_ndl`.
- [x] `gt_baked_probe` and `gt_baked`.
- [x] gao (`dirocc` × AO page) → inside `gt_compose`.
- [x] `gt_csm_shadow`, then min with ss88 → inside `gt_compose`.
- [x] `gt_spec_cube` (zeros), then `gt_compose`.
- [x] `lmg_family_shade`.
- [x] `post_chain_tail` (legacy sun lobe, emissive, unlit).

**Output**
- [ ] **Flip (40_post_chain.py:851) → missing.**
  - It needs a trivial copy kernel, or the top-down kernels must index
    flipped.
  - `sky_pass`, `hdr_store` and `tone_encode` all expect flipped input.
- [x] `sky_pass`, then `hdr_store`, then `tone_encode`.
- [x] CMAA → off.
- [x] FSR → tier 0, so nothing runs.

**After the world**
- [ ] **`playermodel_pass` → out of scope.** It is called on every chunk;
  with 0 players in the frustum it is a no-op.
- [x] Flashbang alpha → Python, only on frames with flash data (none in p0_ego).
- [x] Viewmodel → off.
- [x] `b3_blur`.

### Still missing (for the next wave)

1. **The vertex stage and raster.** These belong to `vk_render/core`,
   not to the kernels. This includes the per-chunk LOD/visibility face
   selection, which stays in Python.
2. **The row flip** at 40_post_chain.py:851, as a copy kernel.
3. **Trivial per-pixel inits.** Any of these may stay in torch:
   - `depth = where(fg_o, z, 1e9)`
   - `fam_pix = where(fg_o, MAT_FAM[mid_o], FAM_UNATTRIBUTED)`
   - `own_o = fg_o`
   - `nrm` / `alb` init
   - `metal = 0`
   - `unlit = 0`
   - the alb snapshots for water and vertexlit
4. **Host reductions.** Python must compute these and pass them as push
   constants:
   - simple_any and s3lp_any
   - water n_iter and ssr_n
   - the rain refusal
   - the `AOPROXY_SET` synthesis
5. **Paths that are not ported, all off in production.** Python must
   refuse each one rather than silently diverge:
   - the cube and SH branches of `gt_spec_cube`
   - water rain
   - the vertexlit decal, self_illum and additive arms, and opaque_fade
   - `--sf-tools-vis`
   - the q0 `gt_compose`
   - `--glass`
   - the MBOIT blend path
   - the aux-array normal fallback (a pack without `mat_normal_pages`)
6. **Player models, viewmodel, decals and sprites.** These are out of
   scope.
7. **Numerical parity.** No kernel has been executed. The uncertainty
   lists in wave 1 and wave 2 give the order to check:
   1. interpolate pairing and FMA
   2. norm reduction order
   3. `alb**2.2` pow
   4. the tensor/scalar division fast path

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

## Lighting parity (measured): validation wave, lighting half

Every lighting kernel was fed the torch inputs of
`ws-2:~/tardigrade-render/aov/inferno_p0_ego/` (4 chunks, frames 0-7,
960x540) and the 2-frame capture dump `.../inferno_p0_ego_light/`
(AOVS.md "Lighting validation captures"). The inputs go through the
`passes_light.k_*` wrappers, and each output is compared with
`parity.compare` against the matching AOV. Harness and gates:
`tests/test_val_light.py`. To print the table, run
`python src/vk_render/tests/test_val_light.py --global --passes`.

### Torch semantics, measured (torch 2.14 / CUDA 13, RTX 5090, 1-8M samples, 100% unless noted)
These results replace the wave-1 assumptions in "Cross-cutting findings".
The helpers now implement them.

| torch op | what CUDA actually computes | helper |
|---|---|---|
| `x.sum(-1)`, 3-wide | `(x0 + x2) + x1`. Left to right matches only 77%. | `dot3_t`, `ss_dot3`, `sum3_t` |
| `x.sum(-1)`, 4-wide | `(x0 + x2) + (x1 + x3)` | gt_compose occ sum, dirocc_resolve |
| `x.sum(-1)`, 2-wide | `x0 + x1` | |
| `.norm(dim=-1)` (3 / 4 / 2) | the same orders on the squares, then IEEE sqrt | `nrm_t`, `ss_norm3`, `len3_t`, `norm4` |
| `F.normalize`, `_nrm` | `x / norm.clamp(eps)` with IEEE division | `div_rn` |
| `v @ w` (cuBLAS gemv, 3) | `fma(y, wy, x*wx) + z*wz` | `matvec3_t` (tmath) |
| `einsum("ij,...j->...i")`, `einsum("bhwc,kc->bhwk")` | one fma chain from `x0*m0` | gt_csm_shadow next cascade, `einsum3_t` |
| `t / t`, `1.0 / t`, `t.sqrt()` | IEEE-rounded | `div_rn`, `rcp_rn`, `sqrt_rn` (new, fmath.glsl) |
| `s / t` (Python scalar / tensor) | `reciprocal(t) * float32(s)` | lmg `K / max(K, ln)` |
| `t / s` (tensor / Python scalar) | `t * float32(1/s)` (CPU-scalar fast path) | as in wave 1 |
| `x ** e`, e not in {0, ±.5, 1, 2, 3, -1, -2} (includes `**4`, `**5`, `**32`, `**2.2`) | libdevice `__nv_powf` | `powf_cuda` (new) |

The plain GLSL forms on NVIDIA match torch less often:

| GLSL form | bit-exact vs torch |
|---|---|
| `/` | 71.6% |
| `1/x` | 86% |
| `sqrt` | 83% |
| `pow(x, 2.2)` | 17.8% (max 43 ulp) |
| multiply chains for `**4`, `**5` | about 50% |

`div_rn`, `rcp_rn` and `sqrt_rn` match 100%. `powf_cuda` matches 100% on
[1e-6, 1000], with two exceptions:
- About 1e-7 of samples differ by 1 ulp. The cause is the `rcp.approx`
  seed: GLSL `1.0/x` is not guaranteed to compile to the bare MUFU.RCP.
- Results in the denormal range differ, because Vulkan flushes them
  (|Δ| < 1.2e-38). Example: `up**32` for up < 0.065.

`powf_cuda` (fmath.glsl) is a line-by-line port of `__nv_powf` from
libdevice.10.bc (non-ftz path), disassembled with `llvm-dis` (LLVM 21).
The algorithm:
1. A double-float log2: one `rcp.approx` seed, an FMA correction and two
   polynomials.
2. Multiply by y.
3. A degree-6 polynomial exp2, then exponent scaling.

Apart from the rcp seed, every op is an IEEE fma, mul or add, so the port
is exact. These helpers now use it:
- `pow22` and `encode_pow22` (color.glsl);
- `pow4_t` and `pow5_t` (ggx.glsl);
- `ss_pow32`;
- `powf_t` and `pow_scalar_t` (tmath.glsl);
- the weather pows.

This also changes the non-lighting kernels that include those helpers:
tone_encode, sky, and the surface and family kernels. Their owners should
re-measure. The change can only move them toward torch.

### Torch's own float64 promotion (the only residual left in the lighting chain)
1. `RIPPLE` (45_sky.py:144) is `torch.tensor(<numpy float64>)`, so it is
   float64.
2. `weather_wet` reads it, so `cover`, `m9038`, `a_wet`, `r_wet` and
   `f0_wet` become float64.
3. render_window's `rough = _r` (and alb, via `_a`) are therefore float64
   tensors.
4. Torch evaluates everything downstream that reads `rough` in double:
   the gt_direct specular, the gt_env_brdf LUT coordinate, the q1 `rb`
   boost and the legacy sun lobe.

Proof: torch's own gt_direct, run on the dumped float32 inputs, reproduces
`direct_spec` on 86.28% of values with float32 rough and on 94.72% with
float64 rough. The Vulkan kernel equals the float32 torch evaluation bit
for bit (86.28%).

The AOVs are float32 roundings of those double values, so a float32 port
cannot be bit-exact there. The residual is at most 4e-6 relative:
`direct_spec` 1.0e-6 abs, `gt_rgb` 1.0e-6, `composed` 2.4e-7. A one-line
`.float()` on RIPPLE in torch would remove it. That was not done, because
it changes the production frames.

### Results (all 8 frames; max |Δ| / p99.9 |Δ|)
| kernel : output | wave 1 (as merged) | after fixes |
|---|---|---|
| irr_mip_downsample : IRRMAP (from the 8192² f16 npy, 2 mips) | – | 0 / 0 |
| lm_atlas : indirect | 0 / 0 | 0 / 0 |
| gt_baked_probe : baked_probe | 3.5e-6 / 1.0e-6 (47.6% exact) | 0 / 0 |
| gt_baked_probe : baked_probe_w | 0 / 0 | 0 / 0 |
| gt_baked : baked, lm_u, lm_v | 0 / 0 | 0 / 0 |
| gt_baked : baked_occ (bicubic GT_LM_OCC) | 7.5e-5 / 0 (4 px) | 0 / 0 |
| gt_baked[mode lightmap] : baked_lm, baked_lm_occ | 0 ; 7.5e-5 | 0 / 0 |
| gt_bicubic4 (standalone) | not run on its own: same `lm_bicubic`/`lm_tex2d` helpers as gt_baked, which are exact | – |
| gt_csm_shadow (PCF, cascade fade blend, distance fade) : csm | 0 / 0 | 0 / 0 |
| CSM depth raster (vkr rasterize + csm_bias.comp) : GT_CSM_DEPTH | – | 0.151 / 3.9e-7; 2.9e-4 of covered texels > 1e-6; 2 coverage diffs in 12.6M |
| CSM raster → gt_csm_shadow : csm (end to end) | – | 0.5 / 0; 1.3e-4 of px > 1e-3 |
| gt_direct : direct | 2.4e-7 (99.87% exact) | 0 / 0 |
| gt_direct : direct_spec | 5.4e-6 / 3.7e-9 (84.7% exact) | 1.0e-6 / 1.9e-9 (= torch float32; see the float64 note) |
| post_chain_ndl : ndl, lmg_ndl | wave-1 equivalent: 6e-8, 96.9% exact | 0 / 0 |
| gt_spec_cube : env_spec (zeros in production) | – | 0 / 0 |
| gt_compose : gt_rgb | 5.4e-6 / 1.2e-7 (22.5% exact) | 1.0e-6 / 6e-8 (62% exact, 98% ≤ 1 ulp; float64 note) |
| post_chain_tail : composed | 9.2e-7 (79% exact) | 2.4e-7 / 6e-8 (float64 note) |
| post_chain_tail : sun_spec·SUN_COLOR | 3.1e-7 | 1.6e-7 / 1.1e-8 (float64 note) |
| frag_depth, dirocc_depth_target | 0 / 0 | 0 / 0 |
| aoproxy_splat : dirocc_occ_rt | 1.2e-7 (99.57% exact) | 0 / 0 |
| dirocc_resolve : dirocc | 3.0e-7 (91% exact) | 0 / 0 |
| ss_shadow_target : rt | 9 texels flipped 0↔1 | 0 / 0 |
| ss_shadow_read : ss_shadow | 0 / 0 | 0 / 0 |
| weather_wet : alb | 1.8e-7 | 6e-8 / 6e-8 (91% exact, ≤ 2 ulp; float64 note) |
| weather_wet : nrm, ao, f0, scatter; weather_wet_fwidth : rough | ≤ 1.2e-7 | 0 / 0 |
| lmg_family_shade on the dump (no LMG pixel on any production camera, also in the `*_prod` dumps) | 0 / 0 | 0 / 0 |
| lmg_family_shade vs the real torch function (ast-extracted), synthetic: 3 families, T_L1AO/T_L1NR/FAMTEX, 14.5k shaded px | – | 0 / 0 |
| VK_PASSES lighting chain end to end (pre-lighting state in) : composed | – | 1.0e-6 / 8.9e-8; every intermediate (dirocc, ss_shadow, wet_*, baked*, csm, ndl) is 0 |

### Bugs and precision fixes in this wave
1. Reduction order of every 3- and 4-wide `.sum`/`.norm`. Wave 1 assumed
   left to right. Fixed in ggx, ss_common, tmath, dirocc_resolve,
   aoproxy_splat, gt_compose and the gt_csm_shadow distance.
2. `matvec3_t` (post_chain_ndl, `normal @ sun_dir`) and the einsums
   (gt_csm_shadow next-cascade projection, dirocc_resolve) now use the
   measured fma placement.
3. IEEE `div_rn`, `rcp_rn` and `sqrt_rn` at every torch tensor division,
   reciprocal and sqrt in the lighting kernels and shared helpers:
   - lm_bicubic `uv/texel` and `w1/g0`;
   - probe `1/fade` and the box normalisation;
   - the gt_direct D/V terms;
   - env-BRDF `ms`;
   - aoproxy;
   - dirocc_resolve;
   - the ss lin depth and `1/w`;
   - smoothstep;
   - lmg generic;
   - post_chain_tail `a2/denom`.
4. `powf_cuda` for every non-special `**` (see above).
5. ss_shadow_target: `nz*0.5+0.5` was not `precise`, so it could be
   fma-contracted.
6. Host side: p22/p23 must come from the Python doubles 0.05 and 800. The
   dump stores PROJ_NEAR as float32 (0.05000000074505806), which flipped
   ss-shadow texels through the cancelling lin-depth remap.
   `passes_light._pyfloat` recovers the double.
7. gt_baked: a new push field `occ_u8`, so the push block is now 52 B.
   GT_LM_OCC can be bound as the raw (8192,8192,4) uint8 page: 256 MiB
   instead of 1 GiB. The `/255` is done in-kernel as `* float32(1/255)`,
   which equals torch's `/ 255.0`.
8. Dropped the duplicate kernels `pc_ndl` and `sun_specular`, which
   repeated wave 2's `post_chain_ndl` and `post_chain_tail`; the passes
   use wave 2's. The `sun_spec` AOV is checked by running post_chain_tail
   with rgb = 0 and no emissive or unlit, which gives sun_spec·SUN_COLOR.

### CSM depth-only raster (new: `csm_bias.comp` + `passes_light.build_csm_depth`)
No core change was needed. Per cascade:
1. clip = `(mats[i] @ vertices_h.T).T`. This is computed with
   torch/cuBLAS when available, so the bits are torch's.
2. `Context.rasterize(clip, f_use, 2048, 2048)`, with nvdiffrast
   semantics.
3. `csm_bias.comp`:
   - coverage;
   - `slope = max(|Δz| left, |Δz| up)` on the raw z (0 where uncovered);
   - per-face bias class: 0 = none; 1 = depth-pass families,
     `pass*slope`; 2 = material-bias families,
     `clamp(db·2^-24 + ss·slope, cl)`;
   - `1e9` where uncovered.

The caster set, culling and per-face class are the torch build's. They
are computed host side and captured in `csm_build.npz`.

The residual is vkr's raster residual (BUILD.md):
- 2.9e-4 of covered texels differ by more than 1e-6. At z-fight ties and
  frustum-clipped edges the raster picks another caster, and the slope
  bias at those texels follows.
- 2 coverage flips.
- After PCF, this moves the final csm on 1.3e-4 of pixels (max 0.5, one
  PCF tap group).

GPU time: 1.78 ms raster + 0.1 ms resolve/bias for all 3 cascades, once
per run.

### GPU time (RTX 5090, B = 2 frames at 960x540; per frame is about half)
| kernel | ms per 2 frames |
|---|---|
| gt_baked_probe (116-volume loop) | 0.36 |
| weather_wet | 0.08 |
| ss_shadow_target | 0.07 |
| gt_compose | 0.045 |
| gt_baked | 0.042 |
| post_chain_tail | 0.029 |
| lm_atlas | 0.017 |
| post_chain_ndl | 0.017 |
| dirocc_resolve | 0.011 |
| gt_csm_shadow | 0.011 |
| weather_wet_fwidth | 0.011 |
| gt_spec_cube | 0.009 |
| ss_shadow_read | 0.008 |
| lmg_family_shade | 0.008-0.015 |
| frag_depth | 0.005 |
| aoproxy_splat | 0.005 |
| dirocc_depth_target | 0.003 |

The whole lighting chain through VK_PASSES takes 0.77 ms per 2 frames,
about 0.39 ms per frame. One-time costs: irr_mip_downsample 0.8 ms, CSM
raster 1.9 ms.

## Wave 2 parity: geometry half (raster → albedo → classes, sky → b3)

Branch `vk-val-geom`. Harness: `tests/test_val_geom.py` (GPU tests that
skip without a dump or vkr); pass wiring: `passes_geom.py`. Fixtures:
`aov/inferno_p0_ego_geom/` (2 frames, ticks 530-532, made with the capture
sites of AOVS.md "Geometry, wave 2") and the four `aov/inferno_p0_*_prod/`
dumps (lod-per-frame + players). The prod dumps lack the per-face tables,
so on them only raster, interpolate and the output tail are checked.
Each kernel is fed the torch tensors it receives in torch.

| kernel | before (wave 1) | after | fix |
|---|---|---|---|
| raster_resolve (u,v,z/w on equal id) | 25% elems ≠, max 2.6e-4 | **0** (prod: 4 of 50M, blend slivers) | IEEE `div_rn` for `1/x` and `z/w`; the 3-term fma order of interpolate |
| raster triangle id | 0.024-0.05% opaque, 0.1-0.24% mask/blend px | unchanged | core residual (BUILD.md: clipped-triangle depth ties); excluded from the per-kernel checks below |
| interpolate | 16% elems 1 ulp | **0** | nvcc contracts `b0*a0+b1*a1+b2*a2` as `fma(b2,a2,fma(b0,a0,b1*a1))` (read in nvdiffrast interpolate.cu, then measured) |
| sample_textures / shade_albedo (opaque, blend) | 0 | 0 | — |
| opaque_init (new glue) | — | 0 (fg, depth, i_o, mid_o, fam_pix, own_o) | — |
| mask_class (alb, nrm, depth, fg, fam_pix, own_o) | 0 | 0 | — |
| sf_effects_shade rgb / alpha | 0 / 44% px, up to 20 ulp | **0 / 0** | `powf_t` = transcribed CUDA powf; correctly rounded sqrt and normalize; size-3 reduce order (x0+x2)+x1 |
| shade_blend | 0 | 0 | — |
| frag_depth → zfc | — | 0 | — |
| sky_pass | 4.6% elems ≠ (rel 7.7e-5); prod frame 1: every px | **0** (geom dump + all 16 prod chunks) | einsum order, norm order, CR sqrt; the batch-of-one GEMM path; the lod-per-frame camera (below) |
| flip_rows (new) | — | exact copy | — |
| hdr_store | 180 of 3.1M elems | 188 of 3.1M (prod: 2947 of 49.8M = 0.006%), all at exact float32 ties, ±1 fp16 ulp | not fixable in float32: torch quantises a FLOAT64 value (below) |
| tone_encode `encoded` / u8 | 41% elems 1-9 ulp / 0 | **0 / 0** | an exact table over the 15361 halves in [0,1], built in float64 |
| b3_blur | 0 | 0 | — |

With the Vulkan raster instead of the torch one, every per-pixel output of
raster → albedo → mask → blend is still bit-exact on the pixels whose
triangle ids agree in all three classes (800 px = 0.077% excluded).

**Findings that matter outside this half.**
1. **torch's tail is float64.** From weather (`wet_f0`) on, `alb`,
   `rough`, `linear`, every lighting term, `composed`, `scene_rgb`, `hdr`
   and `encoded` are torch.float64 in the reference run (found with an
   instrumented run; the AOV dump silently casts them to float32). So
   `encoded = f32(pow64(hdr, 1/2.2))` and the u8 frame is
   `trunc(pow64 * 255)` in double. tone_encode reproduces this with the
   LUT (`passes_geom.tone_lut()`, checked by
   `test_tone_lut_matches_torch_float64`). hdr_store cannot: at an exact
   float32 tie between two halves, the float64 value picks the side.
2. **Size-3 reductions depend on layout.** A contiguous (…,3) `.sum(-1)`
   or `.norm(-1)` accumulates (x0 + x2) + x1. A channels-planar input (the
   B ≥ 2 einsum output in sky_pass) accumulates (x0 + x1) + x2.
3. **einsum("bij,hwj->bhwi") in sky_pass.** Batch 1 goes to cuBLAS: a
   sequential fma chain with a contiguous output. Batch ≥ 2 gives plain
   products summed left to right, with a planar output. `push.gemm`
   selects between them.
4. **lod-per-frame sky camera (a torch bug, reproduced).** render_window
   sets `SKY_MVP = mvp` for the whole batch (80:17), and `_post_chain`
   takes `SKY_MVP[:B]` with B = 1 per inner chunk. Every frame of a batch
   therefore draws frame 0's sky. This only stays invisible while the
   camera barely moves. pass_sky_pass reproduces it when
   `args.lod_per_frame` is set.
5. **CUDA powf is not correctly rounded** (6% of results are 1 ulp off),
   so a correctly rounded pow does not match torch. The libdevice sequence
   transcribed from the nvcc PTX does: 0 of 16M differ (`test_powf.comp`).
   It was merged with the lighting wave's identical `powf_cuda`.
6. csgo_simple (`simple_dispatch`) edits `alb` on 0.015% of opaque px,
   ulp-level, between `alb_shade` and `alb_opaque`. That is the surface
   pass, not shade_albedo.

**Unvalidated:**
- water_fancy_shade: draws in no dump.
- sf_black_unlit and sf_vertexlit (the SFAM block): draw in no dump, and
  passes_geom does not wire them.
- The hdr_store tie residual will only go away if the composite is float64.

### GPU time, RTX 5090, 960x540, ms per frame (B = 2, divided by 2)
| kernel | ms |
|---|---|
| raster (3 classes: 590k + 212k + 2k tris) | 0.42 |
| raster_resolve (3 calls) | 0.021 |
| interpolate (9 calls: uv×3, uv2, vc, vpaint×2, vc_b, vpos_b) | 0.09 |
| shade_albedo (opaque + blend) | 0.031 |
| sf_effects_shade | 0.021 |
| opaque_init | 0.016 |
| mask_class | 0.014 |
| shade_blend | 0.011 |
| frag_depth (zl_o, zfc) | 0.010 |
| sky_pass (includes one bare-sky call that runs only for parity) | 0.016 |
| flip_rows (rgb + fg) | 0.009 |
| hdr_store / tone_encode / b3_blur | 0.004 / 0.005 / 0.010 |

The geometry half takes about 0.64 ms per frame, most of it raster. The
output tail takes about 0.04 ms.

## Surface / family parity (measured): validation wave, surface half

Kernels: `gt_ref_normal_rough`, `apply_normal_map`, `simple_dispatch`,
`sf_effects_shade`, `water_fancy_shade`, `sf_black_unlit_shade`,
`sf_vertexlit_shade` and their helpers (`tmath.glsl`, `sample_u8.glsl`,
`sf_fog.glsl`). Each kernel gets the torch inputs of its step from the
capture sites of AOVS.md "Surface / family validation captures"
(`aov/surf_ego/`, `aov/surf_fam/`), through the `passes_surf.k_*`
wrappers, and is compared with `parity.compare` against the torch output
of that step. The VK pass functions (`surface_pbr`, `sfam`,
`blend_families`) are then run on a state dict built from the same dumps.
Harness: `tests/test_val_surf.py` (GPU-gated; `python
tests/test_val_surf.py` prints the tables and GPU ms). Diagnostics in
`tests/data/`: `torch_ref.py` runs a torch stage function outside the
renderer (extracts it and its dependencies from the stage files; used to
read torch intermediates at a pixel), `probe_*.{comp,py}` measure GLSL vs
torch on 1M random inputs, `diag_*.py` locate differing pixels.

### Results (all frames of both dumps; bit-exact = 0 ulp)

| kernel / output | before this wave | after |
|---|---|---|
| gt_ref_normal_rough: nmap | max 1.2e-7 (1 ulp) | **bit-exact** |
| ref_rough, ao_page, mid_o | bit-exact | bit-exact |
| apply_normal_map: nrm | max 1.2e-7 | **bit-exact** (±0 sign on 0.03% of one frame's components, value equal) |
| n_geo_o, view_o | bit-exact | bit-exact |
| simple_dispatch: alb, rough, metal, ao, emis (csgo_simple 2-25k px, s3lp 0.1-3.8k px per frame) | bit-exact | bit-exact |
| sf_effects_shade (12-28k effects px / chunk) | bit-exact | bit-exact |
| water_fancy_shade, blend-class composite | no-op (no water pixel in the blend class, AOVS.md) | no-op |
| water_fancy_shade, full frame on non-water materials (vs torch `wf_rgb/wf_a`) | max **0.23** (1 px), plus 1-ulp noise | **bit-exact** |
| water_fancy_shade on REAL water (material 85, 64k px; torch's own function via torch_ref on the opaque-class inputs) | 99.91% exact, max 9 ulp (1.1e-6) | 99.9988% exact, max **1 ulp** (3 of 256k values) |
| sf_black_unlit_shade (25.8k px) | bit-exact | bit-exact |
| sf_vertexlit_shade (244k px) | 99.82% exact, max 7 ulp (8.9e-8) | same vs the dump; **bit-exact vs torch's float32 evaluation** (residual = torch float64, below) |
| VK passes (surface_pbr / sfam / blend_families) vs the step outputs | | identical to the per-kernel rows |

### Bugs and precision fixes

1. **water_fancy_shade debris threshold (bug).** torch
   `thr = 1 - debris_k * (1.4 - dz/lrp).clamp(0, 1)`: the `.clamp` binds to
   the parenthesised difference. The port clamped the whole product. Gave
   0.23 abs on a pixel of the full-frame check; any material with
   debris_k > 0 was affected.
2. **torch.cross is contracted** (`tmath.glsl cross_t`). Measured
   (`probe_cross`, 1M pairs): `fma(a1, b2, -(a2*b1))` per component is 100%
   bit-exact; the uncontracted form was 75.3%. Fixes apply_normal_map,
   s3lp, vertexlit and water frames. (`common/pm_vec.glsl` has its own
   `cross_t` for vm_gt_shade, not changed here; the players owner may want
   the same form.)
3. **CUDA sinf / cosf / expf / atan2f / acosf ported** (`tmath.glsl`,
   from libdevice.10.bc via llvm-dis, non-ftz path; sinf/cosf include the
   Payne-Hanek slow path for |x| >= 105615 using float64). Probe vs torch,
   1M samples per range:

   | op | GLSL builtin exact / max abs | port |
   |---|---|---|
   | sin, [-4,4] / [-300,300] / [-3e4,3e4] | 16% / 0.6% / 0.01%; 6.5e-7 / 3.6e-5 / **4.3e-3** | 100% on all ranges up to ±1e30 |
   | cos, same | 19% / 0.6%; 4.2e-7 / 3.6e-5 | 100% |
   | exp, [-87,88] | 24.5%, 14 ulp | 100% |
   | atan2, acos | 64% / 65%, 2-3 ulp | 100% |
   | exp2 | 100% (MUFU.EX2 == torch) | (builtin kept) |

   water now uses `sinf_cuda`/`cosf_cuda`/`expf_cuda` (wave phases, the
   wobble at world·0.07 and t·3, `sin(disturb·50)`, absorption, opacity);
   simple_dispatch's s3lp layer-2 cube UV uses `atan2f_cuda`/`acosf_cuda`.
   `_WATER_NOISE` is still uploaded (it would now be reproducible).
4. **IEEE sqrt / division** where torch is IEEE: the octahedral decode
   `n / n.norm()` (`sqrt_rn`, `div_rn`, measured norm order; this was the
   nmap 1-ulp), apply_normal_map's `have` test, and every water `.sqrt()`
   (`sqrt_rn`, new vec2 overload).
5. **NVIDIA reassociates vector·scalar·scalar products despite
   NoContraction.** water's `(direct*spec)*k_refl*sun_col` was computed as
   `direct*(spec*k_refl)*sun_col` (2-ulp product, 1-ulp output on 0.03% of
   values); glslang had decorated every op NoContraction (checked in the
   SPIR-V). `vmul_t(v, s)` (`fma(v, s, -0)`, exactly v·s, opaque to the
   rewrite) keeps torch's order. Debug-output builds changed the result
   (the rewrite depends on what else is live), so the site was found with a
   debug kernel that writes an extra binding while keeping every original
   store. Other agents' kernels with `(v*s1)*s2` chains may have the same
   latent 1-ulp issue.
6. `lerp_t` / `expf_cuda`: every explicit `fma` now lands in a `precise`
   variable (GLSL only guarantees fusion then). `lerp_t` itself was
   re-measured: fma on both arms is 100% vs torch.lerp for tensor and
   scalar weights (unfused 76-79%).

Wave-2 uncertainties answered: norm order and pow (by the lighting wave's
helpers, which these kernels now use: nmap/view/n_geo exact); cross = fma
form; lerp = fma both arms; transcendentals ported; `normal @ sun_dir` is
not used by these kernels.

### Residuals and causes
- **sf_vertexlit_shade vs the dump: 0.18% of values, ≤ 7 ulp (8.9e-8).**
  torch's `alb` is float64 after weather_wet (RIPPLE, see "Torch's own
  float64 promotion"), so torch evaluates the vertexlit albedo terms in
  double. Proof: torch's own sf_vertexlit_shade on the dumped float32
  inputs reproduces the kernel bit for bit; with the albedo cast to
  float64 it reproduces the dump bit for bit (`tests/data/diag_vl.py`).
- **water_fancy_shade on real water: 3 values of 256k, 1 ulp.** Not
  located; most likely another driver reassociation site (fix 5). No
  frame impact on de_inferno (water never reaches the blend composite).
- **apply_normal_map ±0**: on 0.03% of one frame's components the sign of
  a zero differs (value equal).

### GPU time (RTX 5090, 960x540, per dispatch of one frame unless noted)
| kernel | ms |
|---|---|
| gt_ref_normal_rough | 0.015 |
| apply_normal_map | 0.012 |
| simple_dispatch | 0.018 |
| sf_effects_shade | 0.019 (+ frag_depth 0.004) |
| water_fancy_shade | 0.008 per dispatch with no water in the blend raster (production on de_inferno); 0.11 (pass 0) + 0.18 (pass 1) = 0.29 per frame when every pixel is water |
| sf_black_unlit_shade | 0.020 for B = 2 |
| sf_vertexlit_shade | 0.11 for B = 2 |

### Pass wiring (`passes_surf.py`)
`register(VK_PASSES, G)` (hooked in 81_vk_backend.py after passes_light)
fills `surface_pbr` and inserts `sfam` right after `weather` (torch runs
the SFAM block after weather_wet). `blend_families(st)` (effects then
water on `st["alb_b"]`) is not a registry entry: torch runs it inside
`_shade_blend`, between the blend class's shade_albedo and its composite,
so the blend_class pass calls `st["blend_families"](st)`. State keys are
in the module docstring; outputs for the lighting passes are `nrm`,
`rough`, `metal`, `ao`, `view`, `emis` (only when the batch has an s3lp
pixel, as torch's emis is None otherwise), `n_geo` (= n_geo_o), plus
`alb`, `unlit`, `fam_pix`. Refusals: `--metal-mode` other than zero,
`--sf-tools-vis`, vertexlit decal/self_illum/additive/opaque_fade or a
baked mode other than lightmap, water rain or WATER_OV overrides.

## End-to-end (measured): vk_render_window, per-frame geometry, speed

Driver: `stages/81_vk_backend.py` `vk_render_window`. It follows the same
control flow as `render_window`:
1. `cluster_visibility` runs once per call on the batch mvp (VK_BATCH_PRE).
2. Every other registry pass runs once per inner chunk: `_ck = 1` under
   `--lod-per-frame`, else CHUNK. An empty view emits torch's zero
   background and +inf depth.
3. The chunk `post_encode_u8` and `zfc` are concatenated on the device
   (`copy_words.comp`).
4. `playermodels` and `b3_blur` run on the batch (VK_BATCH_POST).

Everything is recorded inside one `ctx.batch()`. The only per-frame host
transfers are:
- the LOD selection (one packed pinned D2H, plus its uploads);
- per-material readbacks of `face_seen.comp` (simple_any / s3lp_any, the
  water counts);
- the playermodel CPU side;
- the final frame download.

Sky uses the batch mvp (`st["sky_mvp"]`), matching torch's SKY_MVP
semantics.

Per-frame geometry is in `passes_frame.py` (VK_PASSES `cluster_visibility`
and `lod_select`):
- The decisions are the renderer's own torch calls.
- The tables are resident on the device: all LOD levels concatenated, then
  gathered per class by `gather_rows.comp`.
- Triangles keep global vertex ids.
- clip is `world_clip.comp` over the world vertex array. It is a
  sequential fma chain and is **bit-identical** to torch's
  `einsum("bij,nj->bni")` on every checked frame.
- `80_render_window.py` captures `lod_idx` / `lod_lvl` (gated), so
  `--vk-check` compares the visible cluster set and the LOD level per
  chunk.

Blend class: `passes_geom.blend_class` calls `st["blend_families"]`
(passes_surf: effects, then water) between shade_albedo and the composite.
This is the only effects call. Under check, `alb_b` is torch's
pre-families value, and `rgb_b`/`a_raw_b` are post-families.

**--vk-check with production flags** (REFERENCE_DUMPS.md argv, ticks
530-546, 8 frames per view). All passes run on Vulkan, with no torch
fallback.
- lod_idx, lod_lvl, clip, every tri_* table and the gathered attributes
  are identical at tolerance 0. This holds in 16/16 batches of the four
  views and 2/2 batches of surf_fam.
- The first non-identical AOV is always `rast_o`. This is the core raster
  residual: 0.015-0.03% of pixels change triangle id at z ties.
- Off the raster-id-mismatch pixels (dilated 2 px), every intermediate is
  exact, with two exceptions:
  - 1-ulp `alb` (torch's float64 weather tail);
  - a handful of `ss_shadow` taps that march into mismatched pixels.
- The frame has 0 px > 4/255 off the mismatch pixels in ego, and 1 px in
  surf_fam.

| window | frames | gate | PSNR (min..max) | worst % px > 4/255 | max region > 16 |
|---|---|---|---|---|---|
| p0_ego_prod | 8 | 8/8 PASS | 62.8..69.4 | 0.015 % | 4 |
| p0_gow_prod | 8 | 8/8 PASS | 62.5..71.0 | 0.011 % | 4 |
| p0_sm64_prod | 8 | 8/8 PASS | 61.2..70.0 | 0.008 % | 8 |
| p0_ac_prod | 8 | 8/8 PASS | 63.0..66.9 | 0.015 % | 3 |
| surf_fam (tests/data) | 4 | 3/4 | 45.5..61.0 | 0.057 % | **76** (f0) |

**Why surf_fam f0 fails.** It fails only the region test, on 76 px.
- Those pixels lie on a coplanar, reversed-winding duplicate surface:
  material 297, two copies of a double-sided mesh, fully in the frustum,
  with depth equal to 2e-7.
- cudaraster resolves the exact depth tie to the later triangle. The
  Vulkan raster's depth for the reversed copy rounds differently (BUILD.md:
  "Coplanar duplicates with reversed winding match only about 68 %").
- So the opposite-normal copy wins, and the normal, the baked lighting and
  the frame flip on those pixels.
- The fix belongs in the core raster: either evaluate depth from a
  winding-canonical plane, or emulate cudaraster's u32 depth planes.

**Update (vk-raster-ties): fixed.** The raster now emulates cudaraster's u32
depth planes, tie rule and clipper (BUILD.md "How Context.rasterize reproduces
it"). rast_o/k/b are identical to torch's in every window. Results:

| window | gate | PSNR (min..max) | worst % px > 4/255 | max \|d\| |
|---|---|---|---|---|
| p0_ego_prod | 8/8 | 98.3..103.1 | 0 % | 1 |
| p0_gow_prod | 8/8 | 95.6..98.0 | 0 % | 1 |
| p0_sm64_prod | 8/8 | 95.1..100.5 | 0 % | 1 |
| p0_ac_prod | 8/8 | 95.7..97.5 | 0 % | 1 |
| surf_fam | **4/4** | 98.3..110.0 | 0 % | 1 |

The remaining 1-code differences are torch's float64 weather path (RIPPLE).
The raster triangle-id row above (0.024-0.24 %) is now 0 %.

**Speed.** p0_ego full path (ticks 0-886, 444 frames, batch 24,
--lod-per-frame, video only), RTX 5090:
- The torch backend runs at 9 fps.
- The Vulkan backend runs at **72 fps pure-render** (68 end to end).
- vk_render_window wall time is 14.1 ms/frame. GPU time (ctx.timings) is
  2.0 ms/frame.

Wall time per pass, with `VKR_PASS_SYNC=1`:

| pass | ms/frame | breakdown |
|---|---|---|
| lod_select | 5.1 | D2H of the selection 1.5, uploads + gathers 1.5, torch LOD decisions 0.6, GPU gathers + world clip 0.7 |
| playermodels | 4.1 | the torch CPU side (skinning, pose cache); same cost in the torch backend |
| every other pass | 0.05-0.8 each, about 4.5 total | Python and dispatch overhead |

Top GPU kernels, in ms/frame: gather_rows 0.51, raster 0.42,
gt_baked_probe 0.19, world_clip 0.17, interpolate 0.13.

## Quirks removed by the renderer fixes (FIXES.md)

The torch renderer is the reference, so these were reproduced for parity
and are now gone from both sides:
- **float64 tail** (FIXES.md #1): `tone_encode` no longer uses the float64 LUT
  (`passes_geom.tone_lut`, kept but unused); its float32 path calls
  `powf_cuda` with the float32 exponent, which is torch's arithmetic.
  `post_chain_tail` rounds `(f * q) * ndl` in torch order with `vmul_t` (the
  NVIDIA driver re-associated it to `f * (q * ndl)`). World path vs torch is now
  bit-identical up to `post_encode_u8` (surf_fam window: whole frames identical).
- **frame-0 sky camera** (FIXES.md #2): `sky_pass` inverts the CHUNK's own
  `mvp` (gemm for a batch of one); `st["sky_mvp"]` removed; the exporter's
  `frames/sky_inv` is the inverse of `mvp[c0:c1]`.
- **players** (FIXES.md #4a): `vm_gt_shade.comp` linearises the colour page
  (`pow22`), and `pm_composite.comp` applies the world's fp16 store + encode to
  each layer sample before compositing.
- Two-part items (FIXES.md #5) need no kernel change (CPU placement in
  `pm_weapon_geom`).

## GPU culling / LOD decision (`cull_lod.comp`, `cull_expand.comp`)

The last per-frame CPU decision of the world path -- which clusters are
visible, at which LOD, and the exact face order of `sub_faces` -- runs on the
GPU. A bundle then needs camera rows (`frames/mvp`, `sched/chunk_eye`), not
per-camera face lists (`sched/vis_ranges` is verification-only,
`--export-vis-ranges`).

Torch arithmetic, measured on CUDA (torch 2.14, RTX 5090) and reproduced bit
for bit:

| step | torch | port |
|---|---|---|
| planes | `mvp[:,3] ± mvp[:,k]` | elementwise, `precise` |
| plane norm | `.norm(-1)` over 3 | `sqrt_rn((x0²+x2²)+x1²)`, no contraction |
| `einsum("bpk,ck->bpc")` | cuBLAS, K=4; **order depends on the CALL's batch B** (probed C = 7..20000, B = 1..512): B ≤ 2 plain `((p0c0+p1c1)+p2c2)+p3c3`, B ≥ 3 fma chain `fma(p3,c3,fma(p2,c2,fma(p1,c1,p0c0)))` | `chunks[k].z` = (call B ≥ 3) |
| `/ norm` | correctly rounded | `div_rn` |
| visible | `~(d < -r).any(planes)`, `.any(frames of chunk)` | same comparisons |
| LOD dist | `(centers - eye.mean(0)).norm(1)` | `norm3`; the mean is an INPUT (`sched/chunk_eye`, torch's own value: exact for 1-frame chunks, but a 32-row CUDA mean is a tree reduction) |
| level | `bucketize(dist, lod_dist[1:], right=True)` | `#{k: lod_dist[1+k] <= dist}` |
| face order | levels asc, clusters asc, segment order, stable split by alpha class | static per-class row lists per slot `s = lv*C + c` + exclusive prefix over s |

`cull_lod.comp`: one workgroup per inner chunk; writes `tot = [n_o, n_k, n_b,
n_visible]` and the per-class exclusive slot prefix. `cull_expand.comp`: binary
search of the prefix -> global face row (into the level-concatenated `LOD_*`),
then the existing `face_gather.comp`/`gather_rows.comp` fill the per-class
tables. The tables are built once (`passes_frame.build_cull_tables`, C++
`build_tables`): 15.55 M class rows for de_inferno, ~0.3 s.

Exactness (tests/test_gpu_cull.py, 17 tests, ws-2 GPU 1; reference = the
renderer's torch code on CUDA): every exported call of inferno_p0_ego_prodw4,
surf_fam, dust2_tower, geom_check (multi-frame chunk) -- 48.8 M face rows,
0 mismatches; synthetic batches B = 1, 2, 3, 5, 24 × chunk sizes 1, 2, B;
adversarial clusters with radius exactly torch's `-d` on a plane and one
float32 ulp either side, and LOD distances exactly on `lod_dist[k]` ± 1 ulp,
for B = 1, 2, 3, 8. vkr_render: `VKR_CULL_VERIFY=1` reads back every chunk's
three face lists and compares them with `sched/vis_ranges`.
