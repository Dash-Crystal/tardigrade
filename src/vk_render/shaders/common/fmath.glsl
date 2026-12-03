// common/fmath.glsl -- float32 arithmetic that matches torch-on-CUDA rounding.
#ifndef VKR_COMMON_FMATH_GLSL
#define VKR_COMMON_FMATH_GLSL

// IEEE round-to-nearest division.  torch `tensor / tensor` on CUDA is a
// correctly rounded '/', while Vulkan only requires 2.5 ulp for GLSL '/'
// (NVIDIA lowers it to rcp + mul).  One Newton/FMA correction step on the
// quotient gives the correctly rounded result except in pathological
// (denormal / overflow-adjacent) cases.
float div_rn(float a, float b) {
    float r = 1.0 / b;
    precise float q = a * r;
    precise float e = fma(-b, q, a);
    precise float o = fma(e, r, q);
    // Special operands: the correction step turns IEEE results into NaN
    // (x/0: e = fma(-0, inf, x) = NaN; x/inf and inf/x likewise), while CUDA's
    // div.rn gives +-inf / +-0. The plain quotient q carries the IEEE value there
    // (and is NaN exactly when the true result is: 0/0, inf/inf, NaN operands).
    // Seen in raster_resolve on a zero-area pixel: torch saturated inf to 1.
    if (isnan(o) && !isnan(q)) return q;
    return o;
}
vec3 div_rn(vec3 a, float b) {
    return vec3(div_rn(a.x, b), div_rn(a.y, b), div_rn(a.z, b));
}

// Correctly rounded float32 sqrt (CUDA sqrtf; GLSL sqrt is an rsqrt-based
// approximation on NVIDIA). sqrt in double then one rounding to float is
// exact-rounded (53 >= 2*24+2 bits, no double-rounding hazard). Needs
// shaderFloat64, which vkr enables when the device has it (all NVIDIA).
float sqrt_rn(float x) { return float(sqrt(double(x))); }
vec3 div_rn(vec3 a, vec3 b) {
    return vec3(div_rn(a.x, b.x), div_rn(a.y, b.y), div_rn(a.z, b.z));
}

// powf_cuda: CUDA's powf (libdevice __nv_powf, what torch `**` runs for
// float32), transcribed instruction for instruction from the PTX nvcc 13.3
// emits for `powf(a, b)` (-arch sm_90, default flags; nvcc -ptx on a
// one-line kernel). log2|a| in double-float (hi + lo), times b with an
// fma-split product, then a degree-6 exp2 polynomial and a two-step
// scale. Every op is a plain IEEE float op except one rcp.approx.ftz,
// which is GLSL `1.0 / x` (NVIDIA lowers it to the same MUFU.RCP).
// Measured bit-exact against torch.pow on CUDA (KERNELS.md "Wave 2
// parity: geometry half"); GLSL pow() was 1-130 ulp off.
float vkr_hex(uint u) { return uintBitsToFloat(u); }
float powf_cuda(float a, float b) {
    // |b| parity: f2 = |b - 2*trunc(b/2)|
    precise float hb = b * 0.5;
    precise float tb = trunc(hb);
    precise float tb2 = tb + tb;
    precise float rb = b - tb2;
    float f2 = abs(rb);
    float f4 = abs(a);
    bool sub = f4 < vkr_hex(0x00800000u);
    precise float f16 = f4 * vkr_hex(0x4B800000u);
    float f17 = sub ? f16 : f4;
    float f18 = sub ? vkr_hex(0xC1C00000u) : 0.0;
    int r2 = floatBitsToInt(f17);
    int r3 = r2 - 1060439283;
    int r4 = r3 & -8388608;
    int r5 = r2 - r4;
    float f19 = intBitsToFloat(r5);
    float f20 = float(r4);
    precise float f22 = fma(f20, vkr_hex(0x34000000u), f18);
    precise float f23 = f19 - 1.0;
    precise float f24 = f19 + 1.0;
    float f25 = 1.0 / f24;                              // rcp.approx.ftz
    precise float f26 = f23 + f23;
    precise float f27 = f26 * f25;
    precise float f28 = f27 * f27;
    precise float f29 = f23 - f27;
    precise float f30 = f29 + f29;
    precise float f32 = fma(-f27, f23, f30);
    precise float f33 = f25 * f32;
    precise float f36 = fma(vkr_hex(0x3A2C32E4u), f28, vkr_hex(0x3B52E7DBu));
    precise float f38 = fma(f36, f28, vkr_hex(0x3C93BB73u));
    precise float f40 = fma(f38, f28, vkr_hex(0x3DF6384Fu));
    precise float f41 = f40 * f28;
    precise float f43 = fma(f27, vkr_hex(0x3FB8AA3Bu), f22);
    precise float f44 = f22 - f43;
    precise float f45 = fma(f27, vkr_hex(0x3FB8AA3Bu), f44);
    precise float f46 = fma(f33, vkr_hex(0x3FB8AA3Bu), f45);
    precise float f48 = fma(f27, vkr_hex(0x32A55E34u), f46);
    precise float f49 = f41 * 3.0;
    precise float f50 = fma(f49, f33, f48);
    precise float f51 = fma(f41, f27, f50);
    precise float f52 = f43 + f51;
    precise float f54 = f52 + (-f43);
    precise float f56 = f51 + (-f54);
    precise float f57 = f52 * b;
    precise float f59 = fma(f52, b, -f57);
    precise float f60 = fma(f56, b, f59);
    float f61 = roundEven(f57);
    precise float f62 = f57 - f61;
    precise float f63 = f60 + f62;
    precise float f66 = fma(vkr_hex(0x391FCB8Eu), f63, vkr_hex(0x3AAF85EDu));
    precise float f68 = fma(f66, f63, vkr_hex(0x3C1D9856u));
    precise float f70 = fma(f68, f63, vkr_hex(0x3D6357BBu));
    precise float f72 = fma(f70, f63, vkr_hex(0x3E75FDECu));
    precise float f74 = fma(f72, f63, vkr_hex(0x3F317218u));
    precise float f75 = fma(f74, f63, 1.0);
    int r6 = int(f61);                                  // cvt.rzi
    int r7 = (f61 > 0.0) ? 0 : -2097152000;
    int r8 = r7 + 2130706432;
    precise float f77 = f75 * intBitsToFloat(r8);
    int r10 = (r6 << 23) - r7;
    precise float f79 = f77 * intBitsToFloat(r10);
    float f5 = (abs(f57) > vkr_hex(0x43180000u))
             ? ((f57 < 0.0) ? 0.0 : vkr_hex(0x7F800000u)) : f79;
    // special cases, in the PTX's branch order
    if (a == 1.0 || b == 0.0) return 1.0;
    if (isnan(a) || isnan(b)) return a + b;
    if (a == 0.0 || isinf(a)) {
        precise float aa = a + a;
        uint r11 = floatBitsToUint(aa);
        uint r13 = (b < 0.0) ? (r11 ^ 0x7F800000u) : r11;
        return uintBitsToFloat((f2 == 1.0) ? r13 : (r13 & 0x7FFFFFFFu));
    }
    if (a == -1.0 && isinf(b)) return 1.0;
    if (a >= 0.0) return f5;
    float f84 = (f2 == 1.0) ? -f5 : f5;
    return (floor(b) != b) ? uintBitsToFloat(0x7FFFFFFFu) : f84;
}

// torch `tensor / python_scalar` on CUDA does NOT divide: ATen's
// div_true_kernel_cuda takes the CPU-scalar fast path and multiplies by
// opmath_t(1) / scalar (a float32 reciprocal, itself correctly rounded on
// the host).  Kernels therefore multiply by these constants, or by a
// reciprocal supplied from Python as numpy.float32(1)/numpy.float32(s).
const float INV255 = 0.0039215688593685627;   // float32(1/255)


// ---- correctly rounded sqrt / reciprocal (torch CUDA sqrt / reciprocal
// and `1.0 / t` are IEEE-rounded; NVIDIA's GLSL sqrt and 1/x are not:
// measured 83% / 86% bit-exact vs torch).  rsqrt seed + one Newton/FMA
// step, the same construction CUDA's sqrt.rn uses: 100% on 4M randoms.
float sqrt_rn(float x) {
    if (!(x > 0.0) || isinf(x)) return sqrt(x);         // 0, inf, NaN, <0
    float rs = inversesqrt(x);
    precise float s = x * rs;
    precise float e = fma(-s, s, x);
    precise float r = fma(e, 0.5 * rs, s);
    return r;
}
float rcp_rn(float x) { return div_rn(1.0, x); }

// round half away from zero (llvm.nvvm.round.f / C roundf)
float round_away(float x) {
    float t = trunc(x);
    return (abs(x - t) >= 0.5) ? t + sign(x) : t;
}

// ---- CUDA powf, op for op -------------------------------------------------
// torch `x ** s` (s not in {0,.5,1,2,3,-.5,-1,-2}) and `x ** t` call libdevice
// __nv_powf (libdevice.10.bc, non-ftz path; disassembled with llvm-dis,
// see KERNELS.md).  It is a double-float log2 (one rcp.approx seed, then an
// FMA correction) times y, followed by a polynomial exp2 -- every other op
// is an IEEE-rounded mul/add/fma, so it ports exactly.  GLSL pow() is
// exp2(y*log2(x)) on MUFU and was 17.8% bit-exact vs torch for x**2.2
// (max 43 ulp); a correctly rounded pow only reaches 93.7% because powf
// itself is not correctly rounded.
float powf_cuda_abs(float ax, float y) {        // ax > 0, finite
    float expo = 0.0;
    float t = ax;
    if (t < 1.17549435e-38) { t = t * 16777216.0; expo = -24.0; }
    int ib = floatBitsToInt(t);
    int ei = (ib - 1060439283) & int(0xff800000u);
    float m = intBitsToFloat(ib - ei);
    precise float fe = fma(float(ei), 1.1920928955078125e-07, expo);
    precise float m1 = m - 1.0;
    precise float p1 = m + 1.0;
    float rc = 1.0 / p1;                         // rcp.approx.ftz.f32 seed
    precise float tm = 2.0 * m1;
    precise float q = tm * rc;
    precise float q2 = q * q;
    precise float d47 = m1 - q;
    precise float d48 = 2.0 * d47;
    precise float e53 = fma(-q, m1, d48);
    precise float c = rc * e53;
    precise float pp = fma(uintBitsToFloat(0x3a2c32e4u), q2, uintBitsToFloat(0x3b52e7dbu));
    pp = fma(pp, q2, uintBitsToFloat(0x3c93bb73u));
    pp = fma(pp, q2, uintBitsToFloat(0x3df6384fu));
    pp = pp * q2;
    const float L2E = uintBitsToFloat(0x3fb8aa3bu);
    precise float hi = fma(q, L2E, fe);
    precise float d92 = fe - hi;
    precise float lo = fma(q, L2E, d92);
    lo = fma(c, L2E, lo);
    lo = fma(q, uintBitsToFloat(0x32a55e34u), lo);
    precise float p3 = 3.0 * pp;
    precise float r0 = fma(p3, c, lo);
    precise float sm = fma(pp, q, r0);
    precise float H = hi + sm;
    precise float t1 = H + (-hi);
    precise float L = sm + (-t1);
    precise float ph = H * y;
    precise float pl = fma(H, y, -ph);
    pl = fma(L, y, pl);
    float rr = round_away(ph);
    precise float f = (ph - rr) + pl;
    precise float ex = fma(uintBitsToFloat(0x391fcb8eu), f, uintBitsToFloat(0x3aaf85edu));
    ex = fma(ex, f, uintBitsToFloat(0x3c1d9856u));
    ex = fma(ex, f, uintBitsToFloat(0x3d6357bbu));
    ex = fma(ex, f, uintBitsToFloat(0x3e75fdecu));
    ex = fma(ex, f, uintBitsToFloat(0x3f317218u));
    ex = fma(ex, f, 1.0);
    int ii = int(rr);
    int sel = (rr > 0.0) ? 0 : -2097152000;
    precise float v = ex * intBitsToFloat(2130706432 + sel);
    precise float v2 = v * intBitsToFloat((ii << 23) - sel);
    if (abs(ph) > 152.0) v2 = (ph < 0.0) ? 0.0 : uintBitsToFloat(0x7f800000u);
    return v2;
}
float powf_cuda(float x, float y) {
    if (x == 1.0 || y == 0.0) return 1.0;
    if (isnan(x) || isnan(y)) return x + y;
    float ax = abs(x);
    bool yint = (trunc(y) == y);
    bool yodd = yint && (abs(y - 2.0 * trunc(0.5 * y)) == 1.0);
    if (x == 0.0 || isinf(x) || isinf(y)) {
        if (isinf(y)) {
            if (ax == 1.0) return 1.0;
            return ((ax > 1.0) == (y > 0.0)) ? uintBitsToFloat(0x7f800000u) : 0.0;
        }
        float r = (x == 0.0) == (y > 0.0) ? 0.0 : uintBitsToFloat(0x7f800000u);
        return (x < 0.0 && yodd) ? -r : r;
    }
    if (x < 0.0 && !yint) return uintBitsToFloat(0x7fc00000u);
    float r = powf_cuda_abs(ax, y);
    return (x < 0.0 && yodd) ? -r : r;
}
vec3 powf_cuda(vec3 x, float y) {
    return vec3(powf_cuda(x.x, y), powf_cuda(x.y, y), powf_cuda(x.z, y));
}
vec3 powf_cuda(vec3 x, vec3 y) {
    return vec3(powf_cuda(x.x, y.x), powf_cuda(x.y, y.y), powf_cuda(x.z, y.z));
}

#endif
