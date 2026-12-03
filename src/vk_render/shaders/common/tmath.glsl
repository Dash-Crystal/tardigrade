// common/tmath.glsl -- torch-on-CUDA elementwise semantics that wave 2
// (surface / family / post-chain-tail kernels) needs and wave 1 did not
// provide.  Every function here names the ATen kernel whose behaviour it
// reproduces; deviations are listed in KERNELS.md ("wave 2 uncertainties").
#ifndef VKR_COMMON_TMATH_GLSL
#define VKR_COMMON_TMATH_GLSL
#include "common/fmath.glsl"

// ---------------------------------------------------------------------
// pow
// ---------------------------------------------------------------------
// `tensor ** python_scalar` / `tensor.pow(python_scalar)`
// (ATen Pow.cpp pow_Tensor_Scalar_out + cuda/PowKernel.cu):
//   e == 0    -> fill 1            (no kernel)
//   e == 1    -> copy              (no kernel)
//   e == 0.5  -> sqrt               e == -0.5 -> rsqrt
//   e == -1   -> reciprocal         e == 2 -> x*x   e == 3 -> x*x*x
//   e == -2   -> 1/(x*x)
//   otherwise -> powf(x, float(e))  (the exponent is cast to float32)
// The caller passes `e` already rounded to float32 (Python double ->
// float32), which is what ATen does before the comparisons above only
// for the generic branch; the special values are all exactly
// representable, so comparing the float32 is equivalent.
float powf_t(float x, float y);
float pow_scalar_t(float x, float e) {
    if (e == 0.0) return 1.0;
    if (e == 1.0) return x;
    if (e == 0.5) return sqrt_rn(x);
    if (e == -0.5) return inversesqrt(x);
    if (e == -1.0) return 1.0 / x;
    if (e == 2.0) { precise float r = x * x; return r; }
    if (e == 3.0) { precise float r = x * x * x; return r; }
    if (e == -2.0) { precise float r = 1.0 / (x * x); return r; }
    return powf_t(x, e);
}

// `tensor ** tensor` (pow_tensor_tensor -> powf).  GLSL pow() is
// undefined for x < 0 and for x == 0 with y <= 0, so the C99 powf
// special cases that the torch code can reach are spelled out; the
// generic case is powf_cuda (common/fmath.glsl), a transcription of
// CUDA's powf, bit-exact with torch (wave 2; was GLSL pow, 1-130 ulp).
float powf_t(float x, float y) {
    if (y == 0.0) return 1.0;
    if (x == 1.0) return 1.0;
    if (isnan(x) || isnan(y)) return x + y;
    if (x == 0.0) return (y > 0.0) ? 0.0 : uintBitsToFloat(0x7f800000u);
    if (x < 0.0) {
        // integral y: sign by parity; otherwise NaN (powf semantics)
        if (floor(y) != y) return uintBitsToFloat(0x7fc00000u);
        return powf_cuda(x, y);
    }
    // wave 2 (vk-val-geom): the transcribed CUDA powf, bit-exact with
    // torch (fmath.glsl). `#define VKR_POWF_GLSL` restores GLSL pow.
#ifdef VKR_POWF_GLSL
    return pow(x, y);
#else
    return powf_cuda(x, y);
#endif
}

// ---------------------------------------------------------------------
// torch.lerp(start, end, weight)  (ATen native/Lerp.h `lerp`):
//   |w| < 0.5 ? start + w*(end - start) : end - (end - start)*(1 - w)
// Single CUDA kernel compiled with nvcc --fmad=true: both arms are
// contracted to one fma.  ASSUMPTION (KERNELS.md): fma(w, d, s) and
// fma(-d, 1-w, e).
// NOTE: `a + (b - a) * t` written OUT in Python (glsl_mix, _SFCost.mix,
// the family `torch.where` blends) is NOT torch.lerp -- it is three
// eager kernels with no contraction; use mix_t for those.
// ---------------------------------------------------------------------
float lerp_t(float s, float e, float w) {
    precise float d = e - s;
    if (abs(w) < 0.5) return fma(w, d, s);
    precise float omw = 1.0 - w;
    return fma(-d, omw, e);
}
vec2 lerp_t(vec2 s, vec2 e, vec2 w) {
    return vec2(lerp_t(s.x, e.x, w.x), lerp_t(s.y, e.y, w.y));
}
vec3 lerp_t(vec3 s, vec3 e, vec3 w) {
    return vec3(lerp_t(s.x, e.x, w.x), lerp_t(s.y, e.y, w.y),
                lerp_t(s.z, e.z, w.z));
}
vec2 lerp_t(vec2 s, vec2 e, float w) { return lerp_t(s, e, vec2(w)); }
vec3 lerp_t(vec3 s, vec3 e, float w) { return lerp_t(s, e, vec3(w)); }

// a + (b - a) * t as separate eager ops (no fma).
float mix_t(float a, float b, float t) { precise float r = a + (b - a) * t; return r; }
vec2  mix_t(vec2 a, vec2 b, float t)   { precise vec2 r = a + (b - a) * t; return r; }
vec3  mix_t(vec3 a, vec3 b, float t)   { precise vec3 r = a + (b - a) * t; return r; }
vec3  mix_t(vec3 a, vec3 b, vec3 t)    { precise vec3 r = a + (b - a) * t; return r; }

// The family "select" idiom `x*(1-f) + y*f` (simple_dispatch, the
// SFAM/blend family composites).  For f in {0,1} this is NOT a select:
// x*1 + y*0 propagates a NaN/Inf in y.  Ported literally.
float blend01_t(float x, float y, float f) { precise float r = x * (1.0 - f) + y * f; return r; }
vec3  blend01_t(vec3 x, vec3 y, float f)   { precise vec3 r = x * (1.0 - f) + y * f; return r; }

// ---------------------------------------------------------------------
// Reductions over a size-3 last dim -- same convention as
// common/ggx.glsl: `.sum(-1)` / `.norm(-1)` sequential, no fma.
// `@` (matmul against a 3-vector: normal @ sun_dir) goes to cuBLAS gemv;
// ASSUMED to accumulate as fma(z, bz, fma(y, by, x*bx)).
// ---------------------------------------------------------------------
// MEASURED (wave 2, vk-val-geom): torch's CUDA reduce over a CONTIGUOUS
// size-3 last dim accumulates (x0 + x2) + x1 (sum and norm alike; 0 of
// 27,812 px differ, vs 7,088 for (x0+x1)+x2). A channels-planar input
// (e.g. an einsum output, sky_pass) reduces (x0 + x1) + x2 instead.
float sum3_t(vec3 v) { precise float s = (v.x + v.z) + v.y; return s; }
float matvec3_t(vec3 a, vec3 b) {
    precise float p = a.x * b.x;
    return fma(a.z, b.z, fma(a.y, b.y, p));
}
float len3_t(vec3 v) {
    precise float s = (v.x * v.x + v.z * v.z) + v.y * v.y;   // contiguous order
    return sqrt_rn(s);                    // CUDA sqrtf: correctly rounded
}
float len2_t(vec2 v) {
    precise float s = v.x * v.x + v.y * v.y;
    return sqrt_rn(s);
}

// torch.cross(a, b, dim=-1): (a1*b2 - a2*b1, a2*b0 - a0*b2, a0*b1 - a1*b0)
// one CUDA kernel; nvcc may contract each component to fma(a1,b2,-(a2*b1)).
// ASSUMED uncontracted here (parity item).
vec3 cross_t(vec3 a, vec3 b) {
    precise vec3 r = vec3(a.y * b.z - a.z * b.y,
                          a.z * b.x - a.x * b.z,
                          a.x * b.y - a.y * b.x);
    return r;
}

// torch.sign
float sign_t(float x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

#endif
