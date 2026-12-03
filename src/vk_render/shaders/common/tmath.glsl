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
    if (e == -1.0) return rcp_rn(x);
    if (e == 2.0) { precise float r = x * x; return r; }
    if (e == 3.0) { precise float r = x * x * x; return r; }
    if (e == -2.0) { precise float xx = x * x; return rcp_rn(xx); }
    return powf_t(x, e);
}

// `tensor ** tensor` (pow_tensor_tensor -> powf).  GLSL pow() is
// undefined for x < 0 and for x == 0 with y <= 0, so the C99 powf
// special cases that the torch code can reach are spelled out; the
// generic case is GLSL pow (exp2(y*log2 x) on NVIDIA -- a few ulp, NOT
// powf's <= 2 ulp; see KERNELS.md).
float powf_t(float x, float y) {
    if (y == 0.0) return 1.0;
    if (x == 1.0) return 1.0;
    if (isnan(x) || isnan(y)) return x + y;
    if (x == 0.0) return (y > 0.0) ? 0.0 : uintBitsToFloat(0x7f800000u);
    if (x < 0.0) {
        // integral y: sign by parity; otherwise NaN (powf semantics)
        if (floor(y) != y) return uintBitsToFloat(0x7fc00000u);
        float r = powf_cuda(-x, y);
        return (mod(y, 2.0) == 1.0) ? -r : r;
    }
    return powf_cuda(x, y);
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
// GLSL fma() is only GUARANTEED fused when its result is consumed by a
// `precise` variable; returned bare, NVIDIA split it into mul+add in some
// kernels (water_fancy_shade: 1-ulp outputs that changed with what else the
// shader wrote).  Every fma below therefore lands in a precise variable.
float lerp_t(float s, float e, float w) {
    precise float d = e - s;
    precise float omw = 1.0 - w;
    precise float lo = fma(w, d, s);
    precise float hi = fma(-d, omw, e);
    return (abs(w) < 0.5) ? lo : hi;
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
// Reductions over a size-3 last dim -- MEASURED (KERNELS.md "Lighting
// parity"): `.sum(-1)` / `.norm(-1)` = (x0 + x2) + x1, no fma, IEEE sqrt;
// size-2 = x0 + x1.  `@` against a 3-vector (cuBLAS gemv) =
// fma(y, by, x*bx) + z*bz.
// ---------------------------------------------------------------------
float sum3_t(vec3 v) { precise float s = (v.x + v.z) + v.y; return s; }   // measured
float matvec3_t(vec3 a, vec3 b) {
    // MEASURED (cuBLAS gemv, 1M rows, 100%): fma(y,by,x*bx) + z*bz
    precise float p = a.x * b.x;
    precise float q = fma(a.y, b.y, p);
    precise float r = a.z * b.z;
    precise float s = q + r;
    return s;
}
float len3_t(vec3 v) {
    precise float s = (v.x * v.x + v.z * v.z) + v.y * v.y;   // measured
    return sqrt_rn(s);
}
float len2_t(vec2 v) {
    precise float s = v.x * v.x + v.y * v.y;
    return sqrt_rn(s);
}

// torch.cross(a, b, dim=-1): (a1*b2 - a2*b1, a2*b0 - a0*b2, a0*b1 - a1*b0)
// MEASURED (tests/data/probe_cross.py, 1M random pairs): nvcc contracts
// each component to fma(a1, b2, -(a2*b1)) -- 100% bit-exact; the
// uncontracted form (wave-2 assumption) matched 75.3%.
vec3 cross_t(vec3 a, vec3 b) {
    precise float p0 = a.z * b.y, p1 = a.x * b.z, p2 = a.y * b.x;
    precise vec3 r = vec3(fma(a.y, b.z, -p0), fma(a.z, b.x, -p1), fma(a.x, b.y, -p2));
    return r;
}

// Ordered vector * scalar.  The NVIDIA driver was MEASURED to rewrite
// ((v * s1) * s2) as v * (s1 * s2) (water_fancy_shade rgb3: 2-ulp product,
// 1-ulp output) even though glslang decorated every op NoContraction.  An
// fma with a -0 addend is exactly v*s (one rounding) and is opaque to that
// reassociation.
vec3 vmul_t(vec3 v, float s) { precise vec3 r = fma(v, vec3(s), vec3(-0.0)); return r; }

vec2 sqrt_rn(vec2 v) { return vec2(sqrt_rn(v.x), sqrt_rn(v.y)); }

// torch.sign
float sign_t(float x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

// ---------------------------------------------------------------------
// CUDA sinf / cosf / expf, op for op (libdevice.10.bc __nv_sinf, __nv_cosf,
// __nv_expf, non-ftz path, disassembled with llvm-dis; KERNELS.md "Surface
// / family parity").  torch.sin/cos/exp call these.  GLSL sin/cos on
// NVIDIA are MUFU approximations: measured vs torch 16% bit-exact on
// [-4,4], 0.6% on [-300,300] (abs err 3.6e-5) and 0.01% on [-3e4,3e4]
// (abs err 4e-3); GLSL exp 24.5% (max 14 ulp).  These ports: see the
// probe numbers in KERNELS.md.
// ---------------------------------------------------------------------
// Payne-Hanek slow path (__internal_trig_reduction_slowpath), |a| >= 105615
float trig_slowpath_t(float a, out int q_out) {
    const uint I2OPI[6] = uint[6](0x3c439041u, 0xdb629599u, 0xf534ddc0u,
                                  0xfc2757d1u, 0x4e441529u, 0xa2f9836eu);
    uint ib = floatBitsToUint(a);
    uint sgn = ib & 0x80000000u;
    int e = int((ib >> 23) & 255u) - 128;
    uint m = (ib << 8) | 0x80000000u;
    int idx = 4 - int(uint(e) >> 5);
    uint res[7];
    uint hi = 0u;
    for (int i = 0; i < 6; ++i) {
        uint pm, pl, carry;
        umulExtended(I2OPI[i], m, pm, pl);
        pl = uaddCarry(pl, hi, carry);
        res[i] = pl;
        hi = pm + carry;
    }
    res[6] = hi;
    uint sh = uint(e) & 31u;
    uint h = res[idx + 2], l = res[idx + 1];
    if (sh != 0u) {
        uint h2 = (h << sh) + (l >> (32u - sh));
        uint l2 = (l << sh) + (res[idx] >> (32u - sh));
        h = h2; l = l2;
    }
    uint q = h >> 30;
    uint h3 = (h << 2) + (l >> 30);
    uint l3 = l << 2;
    uint b = h3 >> 31;
    q += b;
    int qi = (sgn != 0u) ? -int(q) : int(q);
    if (b != 0u) { h3 = ~h3; l3 = ~l3; sgn ^= 0x80000000u; }
    double x = double(int(h3)) * 4294967296.0LF + double(l3);   // == sitofp i64
    float r = float(x * 8.5153039502163873e-20LF);              // 0x3BF921FB54442D19
    q_out = qi;
    return (sgn != 0u) ? -r : r;
}

float sincosf_core_t(float a, int quad_add) {
    precise float j0 = a * uintBitsToFloat(0x3f22f983u);        // * 2/pi
    float j = roundEven(j0);                                    // f2i.rn
    int q = int(j);
    precise float t = fma(j, uintBitsToFloat(0xbfc90fdau), a);
    t = fma(j, uintBitsToFloat(0xb3a22168u), t);
    t = fma(j, uintBitsToFloat(0xa7c234c5u), t);
    if (abs(a) >= 105615.0) {
        if (isinf(a)) { precise float z = a * 0.0; t = z; q = 0; }
        else t = trig_slowpath_t(a, q);
    }
    q += quad_add;
    precise float t2 = t * t;
    bool odd = (q & 1) != 0;
    float p = odd ? 1.0 : t;
    precise float u = fma(t2, p, 0.0);
    precise float c = odd ? fma(uintBitsToFloat(0x37cbac00u), t2, uintBitsToFloat(0xbab607edu))
                          : uintBitsToFloat(0xb94d4153u);
    c = fma(c, t2, odd ? uintBitsToFloat(0x3d2aaabbu) : uintBitsToFloat(0x3c0885e4u));
    c = fma(c, t2, odd ? uintBitsToFloat(0xbeffffffu) : uintBitsToFloat(0xbe2aaaa8u));
    precise float r = fma(c, u, p);
    if ((q & 2) != 0) { precise float n = fma(r, -1.0, 0.0); r = n; }
    return r;
}
float sinf_cuda(float a) { return sincosf_core_t(a, 0); }
float cosf_cuda(float a) { return sincosf_core_t(a, 1); }
vec2 sinf_cuda(vec2 a) { return vec2(sinf_cuda(a.x), sinf_cuda(a.y)); }
vec2 cosf_cuda(vec2 a) { return vec2(cosf_cuda(a.x), cosf_cuda(a.y)); }

// __nv_expf (__internal_accurate_expf): ex2.approx of a two-constant
// reduction, scaled by 2^n; n from an fma rounded toward -inf, emulated
// exactly (s*252 + K is an integer-grid value).
float expf_cuda(float a) {
    const float C1 = uintBitsToFloat(0x3fb8aa3bu);      // log2(e)
    const float C2 = uintBitsToFloat(0x32a57060u);
    const float C1D = uintBitsToFloat(0x3bbb989du);     // float(C1 / 252)
    precise float s0 = fma(a, C1D, 0.5);
    float s = clamp(s0, 0.0, 1.0);                       // saturate
    precise float pr = s * 252.0;
    precise float er = fma(s, 252.0, -pr);
    float fl = floor(pr);
    if (pr == fl && er < 0.0) fl -= 1.0;                 // floor of the exact product
    precise float r = 12582913.0 + fl;                   // fma.rm(s, 252, K + 1)
    precise float t26 = r - 12583039.0;
    precise float x0 = fma(a, C1, -t26);
    precise float x1 = fma(a, C2, x0);
    float sc = uintBitsToFloat(floatBitsToUint(r) << 23);
    precise float o = exp2(x1) * sc;
    return o;
}
vec3 expf_cuda(vec3 a) { return vec3(expf_cuda(a.x), expf_cuda(a.y), expf_cuda(a.z)); }

// __nv_atan2f(a, b) == torch.atan2(a, b)
float atan2f_cuda(float a, float b) {
    float ab = abs(b), aa = abs(a);
    bool swp = aa > ab;
    float t3 = swp ? aa : ab, t4 = swp ? ab : aa;
    float q = div_rn(t4, t3);
    precise float s = q * q;
    precise float p = fma(uintBitsToFloat(0x3b33710bu), s, uintBitsToFloat(0xbc807748u));
    p = fma(p, s, uintBitsToFloat(0x3d2cdab2u));
    p = fma(p, s, uintBitsToFloat(0xbd992d10u));
    p = fma(p, s, uintBitsToFloat(0x3dd9ea6cu));
    p = fma(p, s, uintBitsToFloat(0xbe117cb1u));
    p = fma(p, s, uintBitsToFloat(0x3e4cbce0u));
    p = fma(p, s, uintBitsToFloat(0xbeaaaa7du));
    precise float ps = p * s;
    precise float r = fma(ps, q, q);
    const float K1 = uintBitsToFloat(0x3f6ee581u), K2 = uintBitsToFloat(0x3fd774ebu);
    const float K3 = uintBitsToFloat(0x3feee581u);
    bool bneg = floatBitsToInt(b) < 0;
    float t;
    if (swp) { precise float u = bneg ? fma(K1, K2, r) : fma(K1, K2, -r); t = u; }
    else     { precise float u = bneg ? fma(K3, K2, -r) : r; t = u; }
    if (t3 == 0.0) t = bneg ? uintBitsToFloat(0x40490fdbu) : 0.0;
    else if (ab == aa) t = bneg ? uintBitsToFloat(0x4016cbe4u) : uintBitsToFloat(0x3f490fdbu);
    precise float sum = ab + aa;
    if (isnan(sum)) return sum;
    return uintBitsToFloat((floatBitsToUint(t) & 0x7fffffffu) | (floatBitsToUint(a) & 0x80000000u));
}

// __nv_acosf == torch.acos (rsqrt.approx seed == GLSL inversesqrt / MUFU.RSQ)
float acosf_cuda(float a) {
    float x = abs(a);
    precise float h = fma(0.5, -x, 0.5);
    float rs = inversesqrt(h);
    precise float s15 = rs * h;
    precise float s16 = 0.5 * rs;
    precise float e = fma(-s15, s16, 0.5);
    precise float sq = fma(s15, e, s15);
    if (x == 1.0) sq = 0.0;
    const float T = uintBitsToFloat(0x3f0f5c29u);           // 0.56
    float y0 = (x > T) ? sq : x;
    float y = uintBitsToFloat((floatBitsToUint(y0) & 0x7fffffffu) | (floatBitsToUint(a) & 0x80000000u));
    precise float s = y * y;
    precise float p = fma(uintBitsToFloat(0x3d10ecefu), s, uintBitsToFloat(0x3c8b1abbu));
    p = fma(p, s, uintBitsToFloat(0x3cfc028cu));
    p = fma(p, s, uintBitsToFloat(0x3d372139u));
    p = fma(p, s, uintBitsToFloat(0x3d9993dbu));
    p = fma(p, s, uintBitsToFloat(0x3e2aaac6u));
    precise float p72 = p * s;
    precise float k = fma(p72, y, y);
    float v = (x > T) ? k : -k;
    precise float t03 = fma(uintBitsToFloat(0x3f6ee581u), uintBitsToFloat(0x3fd774ebu), v);
    float res = (a > T) ? k : t03;
    if (x > T) { precise float d = 2.0 * res; res = d; }
    return res;
}

#endif
