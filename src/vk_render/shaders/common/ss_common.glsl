// common/ss_common.glsl -- helpers for the screen-space kernels
// (ss_shadow_*, dirocc_*, aoproxy_splat, weather_wet*, frag_depth).
//
// DIVISION NOTE: torch on CUDA does IEEE-correct float32 division, and
// `tensor / python_scalar` is executed as `tensor * (1.0f / float(scalar))`
// (div_true_kernel_cuda's CPU-scalar fast path), while `python_scalar /
// tensor` is `reciprocal(tensor) * scalar` (Tensor.__rtruediv__).  GLSL
// `/` on Vulkan is only required to be within 2.5 ulp, so every divide
// below is a potential 1-2 ulp parity difference; the kernels keep the
// torch FORM (multiply-by-reciprocal where torch does that) so only the
// division rounding itself can differ.
#ifndef VKR_COMMON_SS_GLSL
#define VKR_COMMON_SS_GLSL
#include "common/fmath.glsl"

// torch.bool / uint8 tensors are bound as `uint words[]` (4 bytes per
// word, little-endian).  The Python side must pad the byte count to a
// multiple of 4 (B*H*W is already a multiple of 4 at 960x540).
#define VKR_U8_AT(buf, i) ((buf[uint(i) >> 2] >> ((uint(i) & 3u) * 8u)) & 0xffu)

// _lin_depth (stages/13_part.py:255-274):
//   k = clamp((zfc - 0) / (1 - 0), 0, 1) * sc + bi        (linear_depth_remap)
//   return 1 / where(|k| < 1e-9, -1e-9, k)
// sc = 2/p23 and bi = (p22-1)/p23 are Python doubles; torch casts them to
// float32 at the multiply/add, so the caller passes the float32 values.
float ss_lin_depth(float zfc, float sc, float bi) {
    precise float k = clamp(zfc, 0.0, 1.0) * sc + bi;
    k = (abs(k) < 1e-9) ? -1e-9 : k;
    return rcp_rn(k);                 // `1 / t` = reciprocal, IEEE
}

// _smoothstep_ab (stages/13_part.py:759-776), tensor branch:
//   d = b - a; d = where(|d| < 1e-9, 1e-9, d)
//   t = clamp((x - a) / d, 0, 1); return t*t*(3 - 2t)
float ss_smoothstep_ab(float a, float b, float x) {
    precise float d = b - a;
    d = (abs(d) < 1e-9) ? 1e-9 : d;
    precise float xa = x - a;
    float t = clamp(div_rn(xa, d), 0.0, 1.0);
    precise float r = (t * t) * (3.0 - 2.0 * t);
    return r;
}

// x ** 32.0 (torch pow with a non-special scalar exponent -> powf).
// Five exact-order squarings (<= ~2.5 ulp total) track powf (<= 2 ulp)
// far better than Vulkan pow = exp2(32*log2(x)), whose relative error
// is multiplied by 32.  Parity item: not bit-exact with powf.
float ss_pow32(float x) { return powf_cuda(x, 32.0); }   // powf, not squarings

// torch.nn.functional.normalize(v, dim=-1, eps): v / max(||v||, eps)
// ||v|| = sqrt((v0*v0 + v1*v1) + v2*v2) -- torch's vector_norm reduction
// order over a size-3 innermost dim is assumed sequential.
float ss_norm3(vec3 v) {
    precise float s = (v.x * v.x + v.z * v.z) + v.y * v.y;   // measured order
    return sqrt_rn(s);
}
vec3 ss_normalize_eps(vec3 v, float eps) {
    return div_rn(v, max(ss_norm3(v), eps));
}
// (a * b).sum(-1) over a size-3 dim, sequential order.
float ss_dot3(vec3 a, vec3 b) {
    precise float s = (a.x * b.x + a.z * b.z) + a.y * b.y;   // measured order
    return s;
}

#endif
