// common/tex.glsl -- texture-fetch arithmetic shared by the vk_render kernels.
//
// GLSL cannot pass an SSBO to a function, so these helpers split every
// fetch into (1) an address/weight SETUP that is pure arithmetic and
// (2) a COMBINE over the texel values the calling kernel loaded from its
// own buffer.  The arithmetic reproduces the torch expressions operation
// for operation; results are marked `precise` so the compiler may not
// fuse multiplies/adds into FMAs or reorder them (torch eager float32 on
// CUDA does not contract `a*b + c*d` across separate tensor ops).
#ifndef VKR_COMMON_TEX_GLSL
#define VKR_COMMON_TEX_GLSL
#include "common/fmath.glsl"

// --- RGBA8 pages ------------------------------------------------------
// A torch uint8 tensor (..., 4) contiguous is, viewed as uint32 words,
// one word per texel with R in the LOW byte (little-endian).  The kernels
// bind such tensors as `uint data[]` and decode with this:
vec4 rgba8_to_float255(uint w) {
    // float(byte), NOT /255: torch does `.float()` on the uint8 texel and
    // divides by 255 only after the bilinear lerp.
    return vec4(float(w & 0xffu), float((w >> 8) & 0xffu),
                float((w >> 16) & 0xffu), float(w >> 24));
}

// --- bilinear, WRAP, texel corners at 0 and T-1 ------------------------
// Port of stages/30_samplers.py:6-18 (sample_textures, no-mip branch) and
// the identical sample_aux / sample_fam bodies (:31-41, :74-84):
//   u = (uv.x % 1.0) * (T - 1);  v = (uv.y % 1.0) * (T - 1)
//   u0 = floor(u); u1 = (u0 + 1) % T  (likewise v)
//   fu = u - u0;  fv = v - v0
// NOTE the (T-1) scale: texel 0 and texel T-1 sit at uv 0 and ~1, and the
// wrap neighbour of the last texel is texel 0 -- this is NOT the GL
// texel-centre convention, and it must not be "fixed" here.
struct BilinWrap {
    int u0, u1, v0, v1;
    float fu, fv;
};

BilinWrap bilin_wrap_setup(vec2 uv, int T) {
    BilinWrap b;
    // torch.remainder(x, 1.0) == x - floor(x) (Python floor-mod) for
    // finite float32; GLSL mod(x, y) is defined as x - y*floor(x/y),
    // identical for y == 1.0.
    precise float u = (uv.x - floor(uv.x)) * float(T - 1);
    precise float v = (uv.y - floor(uv.y)) * float(T - 1);
    float uf = floor(u), vf = floor(v);
    b.u0 = int(uf);
    b.v0 = int(vf);
    b.u1 = (b.u0 + 1) % T;
    b.v1 = (b.v0 + 1) % T;
    b.fu = u - uf;
    b.fv = v - vf;
    return b;
}

// ((c00*(1-fu) + c01*fu) * (1-fv) + (c10*(1-fu) + c11*fu) * fv) / 255
// c00 = tex[v0,u0], c01 = tex[v0,u1], c10 = tex[v1,u0], c11 = tex[v1,u1]
// The `/ 255.0` is a tensor / python-scalar division, which ATen's CUDA
// kernel executes as a multiply by float32(1/255) (see common/fmath.glsl).
vec4 bilin_combine255(vec4 c00, vec4 c01, vec4 c10, vec4 c11,
                      float fu, float fv) {
    precise vec4 top = c00 * (1.0 - fu) + c01 * fu;
    precise vec4 bot = c10 * (1.0 - fu) + c11 * fu;
    precise vec4 r = (top * (1.0 - fv) + bot * fv) * INV255;
    return r;
}

// Flat texel index of tex[layer, y, x] in a contiguous (L, T, T, C)
// tensor, in units of C-element texels.
uint tex_index(int layer, int y, int x, int T) {
    return (uint(layer) * uint(T) + uint(y)) * uint(T) + uint(x);
}

#endif
