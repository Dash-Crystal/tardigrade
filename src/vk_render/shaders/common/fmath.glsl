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
// shaderFloat64, which vkr enables when the device has it (all NVIDIA), so
// it is opt-in: `#define VKR_SQRT_RN` before the include. Other kernels'
// SPIR-V then carries no Float64 capability.
#ifdef VKR_SQRT_RN
float sqrt_rn(float x) { return float(sqrt(double(x))); }
#endif

// torch `tensor / python_scalar` on CUDA does NOT divide: ATen's
// div_true_kernel_cuda takes the CPU-scalar fast path and multiplies by
// opmath_t(1) / scalar (a float32 reciprocal, itself correctly rounded on
// the host).  Kernels therefore multiply by these constants, or by a
// reciprocal supplied from Python as numpy.float32(1)/numpy.float32(s).
const float INV255 = 0.0039215688593685627;   // float32(1/255)

#endif
