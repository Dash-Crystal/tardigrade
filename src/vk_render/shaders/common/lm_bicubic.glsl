// common/lm_bicubic.glsl -- the q=1 4-tap cubic B-spline lightmap filter.
//
// Port of `_gt_bicubic4` (src/counter_strike_render/stages/72_scope.py:1110-1163)
// -> `env_shading.bicubic4` (shading/environment.py:288-302), with
// bspline4_weights (:196-238), bspline4_tap_uvs (:241-253) and
// bspline4_combine (:280-285) inlined in torch's operation order.
// Each of the four taps is `_gt_tex2d` (common/lm_tex2d.glsl).
//
//   texel = float32(1/W), float32(1/H)        (torch.tensor([1.0/wt, 1.0/ht]))
//   p  = uv / texel - 0.5 ;  i = floor(p) ; f = p - i
//   w1 = ((f3*3 - f2*6) + 4) * SIXTH
//   w3 = f3 * SIXTH
//   g0 = (((-f3) + (f2 - f)*3) + 1) * SIXTH + w1
//   g1 = ((((f2 - f3) + f)*3) + 1) * SIXTH + w3
//   h0 = w1/g0 - 1 ; h1 = w3/g1 + 1
//   tap(hx, hy) = (((i.x + hx) - 0.5) * texel.x, ((i.y + hy) - 0.5) * texel.y)
//   out = t(h0x,h0y)*(g0x*g0y) + t(h1x,h0y)*(g1x*g0y)
//       + t(h0x,h1y)*(g0x*g1y) + t(h1x,h1y)*(g1x*g1y)
//
// `texel` MUST be supplied by the host as the float32 value of the
// Python double 1.0/W (do not compute 1.0/float(W) in GLSL: Vulkan's
// division is not correctly rounded; for power-of-two W both agree).
// `uv / texel` is a tensor/tensor true division in torch (IEEE div.rn);
// GLSL `/` is only required to be 2.5 ulp -- exact for power-of-two W.
#ifndef VKR_COMMON_LM_BICUBIC_GLSL
#define VKR_COMMON_LM_BICUBIC_GLSL

#include "common/fmath.glsl"
#include "common/lm_tex2d.glsl"

// environment.py:193 -- the shipped constant, NOT exact 1/6.
const float BSPLINE_SIXTH = 0.16666667163372039794921875;

vec4 lm_bicubic4(int page, vec2 uv, vec2 texel, int W, int H) {
    precise vec2 p = vec2(div_rn(uv.x, texel.x), div_rn(uv.y, texel.y)) - 0.5;
    vec2 i = floor(p);
    precise vec2 f = p - i;
    precise vec2 f2 = f * f;
    precise vec2 f3 = f2 * f;
    precise vec2 w1 = ((f3 * 3.0) - (f2 * 6.0) + 4.0) * BSPLINE_SIXTH;
    precise vec2 w3 = f3 * BSPLINE_SIXTH;
    precise vec2 g0 = ((-f3) + (f2 - f) * 3.0 + 1.0) * BSPLINE_SIXTH + w1;
    precise vec2 g1 = (((f2 - f3 + f) * 3.0 + 1.0) * BSPLINE_SIXTH) + w3;
    precise vec2 h0 = vec2(div_rn(w1.x, g0.x), div_rn(w1.y, g0.y)) - 1.0;
    precise vec2 h1 = vec2(div_rn(w3.x, g1.x), div_rn(w3.y, g1.y)) + 1.0;
    precise float ax = ((i.x + h0.x) - 0.5) * texel.x;   // "x"
    precise float bx = ((i.x + h1.x) - 0.5) * texel.x;   // "z"
    precise float ay = ((i.y + h0.y) - 0.5) * texel.y;   // "y"
    precise float by = ((i.y + h1.y) - 0.5) * texel.y;   // "w"
    vec4 t_xy = lm_tex2d(page, ax, ay, W, H);
    vec4 t_zy = lm_tex2d(page, bx, ay, W, H);
    vec4 t_xw = lm_tex2d(page, ax, by, W, H);
    vec4 t_zw = lm_tex2d(page, bx, by, W, H);
    precise vec4 r = t_xy * (g0.x * g0.y) + t_zy * (g1.x * g0.y)
                   + t_xw * (g0.x * g1.y) + t_zw * (g1.x * g1.y);
    return r;
}

#endif
