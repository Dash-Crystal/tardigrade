// common/color.glsl -- sRGB / power helpers shared by the vk_render kernels.
//
// PRECISION NOTE (applies to every pow below): torch evaluates
// `x ** p` with CUDA powf (<= 2 ulp in float32).  Vulkan's pow() is only
// required to be as precise as exp2(y * log2(x)), which on NVIDIA is a
// few ulp *relative* and worse near 0.  For values that end in uint8 or
// fp16 this is far below one code value; parity must still be measured.
#ifndef VKR_COMMON_COLOR_GLSL
#define VKR_COMMON_COLOR_GLSL
#include "common/fmath.glsl"
// pow22 / encode_pow22 now use powf_cuda (libdevice powf, bit-exact vs
// torch on 8M samples); see fmath.glsl.

// torch: `x.clamp(min=0) ** 2.2` -- the renderer's sRGB->linear stand-in
// (stages/40_post_chain.py: albedo_lin = alb ** 2.2).  The Python float
// 2.2 becomes float32 2.2f (0x400CCCCD) inside the CUDA kernel.
float pow22(float x) { return powf_cuda(x, 2.2); }
vec3  pow22(vec3 x)  { return powf_cuda(x, 2.2); }

// torch: `x.clamp(0, 1) ** (1 / 2.2)`  (stages/72_scope.py `_encode`,
// srgb_encode == "pow22").  1/2.2 is computed in float64 by Python and
// then rounded to float32 = 0.45454546f.
const float INV_GAMMA22 = 0.45454545454545453;
vec3 encode_pow22(vec3 x) { return powf_cuda(clamp(x, 0.0, 1.0), INV_GAMMA22); }

// TRUE sRGB encode (72_scope.py `_srgb_encode`) -- not on the production
// path (srgb_encode = 'pow22'), kept for the post chain's 'true' arm.
vec3 srgb_encode_true(vec3 x) {
    x = max(x, vec3(0.0));
    vec3 lo = x * 12.92;
    vec3 hi = pow(max(x, vec3(1e-8)), vec3(1.0 / 2.4)) * 1.055 - 0.055;
    return mix(hi, lo, lessThanEqual(x, vec3(0.0031308)));
}

// fp16 round trip (torch `.half().float()`): round-to-nearest-even, which
// is what packHalf2x16 does on NVIDIA (the spec leaves rounding mode
// implementation-defined -- parity must confirm RNE on the device).
float f16_round(float x) { return unpackHalf2x16(packHalf2x16(vec2(x, 0.0))).x; }
vec3  f16_round(vec3 v)  {
    return vec3(unpackHalf2x16(packHalf2x16(v.xy)), f16_round(v.z));
}

#endif
