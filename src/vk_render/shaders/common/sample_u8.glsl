// common/sample_u8.glsl -- generate a sample_textures-style bilinear-wrap
// fetch over a uint8 (L,E,E,4) page array bound as one RGBA word per texel.
//
// GLSL cannot pass an SSBO to a function, so the including kernel
// instantiates a fetch per array with
//     VKR_DEFINE_SAMPLE_U8(sample_fam, famtex, pc.TF)
// which defines `vec4 sample_fam(vec2 uv, int layer)` reading
// `famtex[]`.  The body is stages/30_samplers.py:sample_fam (no-mip
// branch, :74-84) == sample_aux (:31-41) == sample_pages for a uint8
// page array (:270-290): u = (uv%1)*(E-1), wrap neighbour, lerp, /255.
// Production has --mip off, so FAM_MIP/AUX_MIP are None and these
// single-tap fetches are the executed path.
#ifndef VKR_COMMON_SAMPLE_U8_GLSL
#define VKR_COMMON_SAMPLE_U8_GLSL
#include "common/tex.glsl"

#define VKR_DEFINE_SAMPLE_U8(NAME, BUF, EDGE)                                \
vec4 NAME(vec2 uvp, int layer) {                                             \
    int E_ = int(EDGE);                                                      \
    BilinWrap b_ = bilin_wrap_setup(uvp, E_);                                \
    vec4 c00 = rgba8_to_float255(BUF[tex_index(layer, b_.v0, b_.u0, E_)]);   \
    vec4 c01 = rgba8_to_float255(BUF[tex_index(layer, b_.v0, b_.u1, E_)]);   \
    vec4 c10 = rgba8_to_float255(BUF[tex_index(layer, b_.v1, b_.u0, E_)]);   \
    vec4 c11 = rgba8_to_float255(BUF[tex_index(layer, b_.v1, b_.u1, E_)]);   \
    return bilin_combine255(c00, c01, c10, c11, b_.fu, b_.fv);               \
}

// Per-material side-table columns.  Kernels bind MAT_EXT2 (M, NC) float32
// as `float ext2[]` and a small int32 buffer `cols[]` holding
// EXT2[key] for the keys listed in the kernel header, in that order;
// push constant `ncol` = MAT_EXT2.shape[1].  E2(m, j) is _e2(x, key_j)
// for the pixel's material m (stages/30_samplers.py:92).
#define VKR_E2(EXT, COLS, NCOL, m, j) (EXT[uint(m) * uint(NCOL) + uint(COLS[j])])

#endif
