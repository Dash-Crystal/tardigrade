// common/sun_envbrdf.glsl -- gt_env_brdf q1 (DFG LUT + multiscatter).
//
// The including shader MUST define, before #include:
//     vec2 dfg_lut_fetch(int y, int x);   // GT_DFG_LUT[y, x, 0:2]
//
// Ports:
//   _gt_tex2d    stages/72_scope.py:1074-1104   texel-centre bilinear, clamped
//                (x = u*W - 0.5 from shading/environment.py:131 texel_coord)
//   gt_env_brdf  stages/50_lighting_csm.py:884-930 (quality 1 branch)
// The LUT itself (_gt_build_dfg_lut, :736) is built by torch at first use
// and uploaded as float32 (64, 64, 2) = [t=sqrt(1-NdotV), roughness, (B, A+B)].
#ifndef VKR_COMMON_SUN_ENVBRDF_GLSL
#define VKR_COMMON_SUN_ENVBRDF_GLSL
#include "common/fmath.glsl"

vec2 gt_tex2d_lut_t(float u, float v, int wt, int ht) {
    precise float x = u * float(wt) - 0.5;
    precise float y = v * float(ht) - 0.5;
    x = clamp(x, 0.0, float(wt - 1));
    y = clamp(y, 0.0, float(ht - 1));
    float x0f = floor(x), y0f = floor(y);
    precise float fx = x - x0f;
    precise float fy = y - y0f;
    int x0 = clamp(int(x0f), 0, wt - 1);
    int y0 = clamp(int(y0f), 0, ht - 1);
    int x1 = min(x0 + 1, wt - 1);
    int y1 = min(y0 + 1, ht - 1);
    vec2 g00 = dfg_lut_fetch(y0, x0), g01 = dfg_lut_fetch(y0, x1);
    vec2 g10 = dfg_lut_fetch(y1, x0), g11 = dfg_lut_fetch(y1, x1);
    precise vec2 r = (g00 * (1.0 - fx) + g01 * fx) * (1.0 - fy)
                   + (g10 * (1.0 - fx) + g11 * fx) * fy;
    return r;
}

// returns resp (rgb) and ms (rgb); f0 is per-channel.
void gt_env_brdf_q1_t(float rough, float ndv, vec3 f0, int wt, int ht,
                      out vec3 resp_out, out vec3 ms_out) {
    precise float u = clamp(rough, 0.0, 1.0) * 0.984375 + 0.0078125;
    precise float v = sqrt_rn(max(1.0 - clamp(ndv, 0.0, 1.0), 0.0)) * 0.984375 + 0.0078125;
    vec2 lut = gt_tex2d_lut_t(u, v, wt, ht);
    float lx = lut.x, ly = lut.y;
    precise vec3 resp = lx + (ly - lx) * f0;             // mix(lut.xxx, lut.yyy, f0)
    precise float e = 1.0 - ly;
    precise vec3 fss = f0 + (1.0 - f0) * 0.0476190485060215;
    precise vec3 rf = resp * fss;
    vec3 dd = max(1.0 - fss * e, vec3(1e-4));
    precise vec3 ms = vec3(div_rn(rf.x, dd.x), div_rn(rf.y, dd.y), div_rn(rf.z, dd.z)) * e;
    resp_out = resp;
    ms_out = ms;
}

#endif
