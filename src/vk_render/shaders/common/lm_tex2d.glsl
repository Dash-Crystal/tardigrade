// common/lm_tex2d.glsl -- texel-centre, edge-CLAMPED bilinear tap on a
// float32 2-D page (H, W, C) contiguous.
//
// Port of `_gt_tex2d` (src/counter_strike_render/stages/72_scope.py:1074-1107)
// with `env_shading.texel_coord` (shading/environment.py:131-152) inlined:
//     x = u*W - 0.5 ; y = v*H - 0.5                     (texel centres)
//     x, y = clamp(x, 0, W-1), clamp(y, 0, H-1)
//     x0, y0 = floor(x), floor(y);  fx, fy = x - x0, y - y0
//     x0 = clamp(long(x0), 0, W-1); x1 = min(x0+1, W-1)   (likewise y)
//     ((g00*(1-fx) + g01*fx)*(1-fy) + (g10*(1-fx) + g11*fx)*fy)
//
// GLSL cannot pass an SSBO into a function, so the including kernel MUST
// define, before or after this include (a prototype is declared here):
//     vec4 lm_fetch(int page, int x, int y);   // tex[y, x, :] (pad to vec4)
// `page` lets one kernel read several pages through one fetch function.
#ifndef VKR_COMMON_LM_TEX2D_GLSL
#define VKR_COMMON_LM_TEX2D_GLSL

vec4 lm_fetch(int page, int x, int y);

// u, v: normalised coordinates (float32).  W, H: page width/height.
vec4 lm_tex2d(int page, float u, float v, int W, int H) {
    // torch: `u * wt - 0.5` -- wt is a Python int, promoted to float32.
    precise float x = u * float(W) - 0.5;
    precise float y = v * float(H) - 0.5;
    x = clamp(x, 0.0, float(W - 1));
    y = clamp(y, 0.0, float(H - 1));
    float x0f = floor(x), y0f = floor(y);
    precise float fx = x - x0f;
    precise float fy = y - y0f;
    int x0 = clamp(int(x0f), 0, W - 1);
    int y0 = clamp(int(y0f), 0, H - 1);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    vec4 g00 = lm_fetch(page, x0, y0);
    vec4 g01 = lm_fetch(page, x1, y0);
    vec4 g10 = lm_fetch(page, x0, y1);
    vec4 g11 = lm_fetch(page, x1, y1);
    precise vec4 top = g00 * (1.0 - fx) + g01 * fx;
    precise vec4 bot = g10 * (1.0 - fx) + g11 * fx;
    precise vec4 r = top * (1.0 - fy) + bot * fy;
    return r;
}

#endif
