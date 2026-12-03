// common/ggx.glsl -- sun BRDF pieces shared by gt_direct.comp / gt_compose.comp.
//
// Ports (operation order preserved, results `precise`):
//   _nrm                 stages/30_samplers.py:97   v / max(|v|, 1e-9)
//   gt_direct q0 + q1    stages/50_lighting_csm.py:588-731
//   sun_diffuse          passes/lighting.py:165     amb + ndl * (col * atten)
//
// REDUCTION ORDER: torch `(a * b).sum(-1)` and `.norm(dim=-1)` over a
// 3-wide last dim are written here as ((x0 + x1) + x2).  That is what the
// CUDA reduce kernel does for an inner dim of 3 (one thread, sequential
// accumulate from 0), but it is an assumption -- see KERNELS.md.
#ifndef VKR_COMMON_GGX_GLSL
#define VKR_COMMON_GGX_GLSL
#extension GL_GOOGLE_include_directive : enable
#include "common/fmath.glsl"

// MEASURED (wave 2, vk-val-geom): torch's CUDA reduce over a CONTIGUOUS
// size-3 last dim accumulates (x0 + x2) + x1 (sum and norm alike; 0 of
// 27,812 px differ, vs 7,088 for (x0+x1)+x2). A channels-planar input
// (e.g. an einsum output, sky_pass) reduces (x0 + x1) + x2 instead.
float dot3_t(vec3 a, vec3 b) {
    precise float p0 = a.x * b.x;
    precise float p1 = a.y * b.y;
    precise float p2 = a.z * b.z;
    precise float s = (p0 + p2) + p1;     // contiguous-reduce order
    return s;
}

// torch _nrm(v, eps=1e-9): v / v.norm(dim=-1, keepdim=True).clamp(min=eps)
vec3 nrm_t(vec3 v) {
    // CUDA sqrtf and tensor/tensor are correctly rounded (wave 2 fix)
    float n = sqrt_rn(dot3_t(v, v));
    return div_rn(v, max(n, 1e-9));
}

// torch `x ** 5` / `x ** 4` with a Python int exponent goes to powf()
// (only 2, 3, +-0.5, -1, -2 are special-cased).  powf on CUDA is <= 2 ulp;
// Vulkan pow() is exp2(y*log2(x)) and much looser, so the products below
// are used instead (each multiply is correctly rounded; ~2-3 ulp total).
float pow5_t(float x) { precise float x2 = x * x; precise float r = x2 * x2 * x; return r; }
float pow4_t(float x) { precise float x2 = x * x; precise float r = x2 * x2; return r; }

// gt_direct(quality, n, l, v, f0, rough, light_rgb, atten, mat_ao=None)
// with --gt-soft-terminator off (production; the soft branch is dead).
// Returns diff (sun_diffuse) and spec * lc, exactly as the torch returns.
void gt_direct_t(int quality, vec3 n, vec3 l, vec3 v, vec3 f0, float rough,
                 vec3 light_rgb, float atten, vec3 sun_ambient,
                 out vec3 diff_out, out vec3 spec_out) {
    precise float ndl = max(dot3_t(n, l), 0.0);              // .clamp(min=0)
    precise float a = max(rough, 1e-3);
    precise vec3 h = nrm_t(l + v);
    precise float nh = dot3_t(h, n);                          // (h * n).sum
    precise float lh = max(dot3_t(l, h), 0.0);
    precise float a2 = a * a;
    precise vec3 spec;
    if (quality == 0) {
        precise float a4 = a2 * a2;
        precise float den = nh * nh * (a4 - 1.0) + 1.0;
        precise float dv = a4 / max((den * den) * (lh * lh) * (a * 4.0 + 2.0), 1e-8);
        spec = f0 * (dv * ndl);
    } else {
        precise float t = a2 / max(nh * nh * (a2 * a2 - 1.0) + 1.0, 1e-8);
        precise float k = (a + 1.0) * (a + 1.0) * 0.125;
        precise float ik = 1.0 - k;
        precise float nv = max(dot3_t(n, v), 0.0);
        precise float dv = (t * t) / (4.0 * max(ndl * ik + k, 1e-4)
                                      * max(nv * ik + k, 1e-4));
        precise float p5 = pow5_t(max(1.0 - lh, 1e-6));
        precise vec3 fr = f0 + (1.0 - f0) * p5;
        spec = fr * (dv * ndl);
    }
    precise vec3 lc = light_rgb * atten;
    // passes/lighting.py:sun_diffuse: amb + ndl[...,None] * (colour * atten)
    precise vec3 diff = sun_ambient + ndl * (light_rgb * atten);
    diff_out = diff;
    spec_out = spec * lc;
}

#endif
