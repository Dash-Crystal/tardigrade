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

#endif
