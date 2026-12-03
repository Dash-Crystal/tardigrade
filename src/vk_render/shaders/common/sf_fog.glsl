// common/sf_fog.glsl -- the small-family fog blocks shared by
// sf_black_unlit_shade.comp, sf_vertexlit_shade.comp and
// sf_effects_shade.comp.
//
// Ports stages/55_water.py:
//   _sf_fog_cb           :996-1020   (evaluated by PYTHON, in double, then
//                                     float32 -- the kernels receive the
//                                     values in a 26-float SSBO, below)
//   _sf_grad_fog_gated   :1023-1042
//   _sf_cube_fog_gated   :1045-1089  with CUBE None (production: no
//                                    --ibl-cube) -> cube = FOG_COLOR; the
//                                    direction / LOD it computes then feed
//                                    nothing and are not evaluated.
// The `L` ledger is _SF_NULL (off=True, :976): every L.op is the bare
// torch op (:843-975):  L.mix(a,b,t) = a + (b - a)*t  (NOT torch.lerp),
// L.pow(a,b) = a.clamp(min=0) ** b,  L.length = .norm(-1),
// L.dot = (a*b).sum(-1),  L.fmax(a, 0.0) = a.clamp(min=0.0).
//
// FOG CB SSBO (float32[26], Python: np.float32 of each double):
//   0 m0x  1 m0y  2 m0z  3 m0w  4 m1x  5 m1y  6 m2w  7 m3x  8 m3y  9 m3z
//  10 m4x 11 m4y 12 m4z 13 m4w 14 m5x 15 m5y 16 m5z 17 m5w 18 m7x 19 m7y
//  20 m7z 21 m7w 22 m8x 23 FOG_COLOR.r 24 FOG_COLOR.g 25 FOG_COLOR.b
// (m* exactly as the dict _sf_fog_cb() returns; FOG_COLOR is the module
//  global of 07_part.py:366, float32((c/255)**2.2), fog_color
//  [128,172,212], --fog-color-space srgb.)
#ifndef VKR_COMMON_SF_FOG_GLSL
#define VKR_COMMON_SF_FOG_GLSL
#include "common/tmath.glsl"
#include "common/ggx.glsl"

struct SfFogCB {
    float m0x, m0y, m0z, m0w, m1x, m1y, m2w, m3x, m3y, m3z;
    float m4x, m4y, m4z, m4w, m5x, m5y, m5z, m5w, m7x, m7y, m7z, m7w, m8x;
    vec3 fog;
};

#define VKR_SF_FOG_LOAD(BUF, cb)                                              \
    cb.m0x = BUF[0];  cb.m0y = BUF[1];  cb.m0z = BUF[2];  cb.m0w = BUF[3];    \
    cb.m1x = BUF[4];  cb.m1y = BUF[5];  cb.m2w = BUF[6];  cb.m3x = BUF[7];    \
    cb.m3y = BUF[8];  cb.m3z = BUF[9];  cb.m4x = BUF[10]; cb.m4y = BUF[11];   \
    cb.m4z = BUF[12]; cb.m4w = BUF[13]; cb.m5x = BUF[14]; cb.m5y = BUF[15];   \
    cb.m5z = BUF[16]; cb.m5w = BUF[17]; cb.m7x = BUF[18]; cb.m7y = BUF[19];   \
    cb.m7z = BUF[20]; cb.m7w = BUF[21]; cb.m8x = BUF[22];                     \
    cb.fog = vec3(BUF[23], BUF[24], BUF[25]);

// L.pow(a, b) with a Python-scalar b: a.clamp(min=0) ** b
float sf_pow_s(float a, float b) { return pow_scalar_t(max(a, 0.0), b); }

// The distance/height ramp of the gradient fog (:70-71) without the gate;
// shared with csgo_effects (:119-121), which has no dot(d,d) gate.
// v*sc + of are two eager ops; px*py*m2w left to right.
float sf_grad_ramp(vec3 wsrc, float hz, SfFogCB cb) {
    float dist = len3_t(wsrc);                                    // :70
    precise float g0 = clamp(dist * cb.m0z + cb.m0x, 0.0, 1.0);
    precise float g1 = clamp(hz * cb.m0w + cb.m0y, 0.0, 1.0);
    float px = sf_pow_s(g0, cb.m1x);                              // :71
    float py = sf_pow_s(g1, cb.m1y);
    precise float f = (px * py) * cb.m2w;
    return f;
}

// The cube-fog opacity (:96-97) without the gate; shared with csgo_effects
// (:130), which has no gate either.
float sf_cube_ramp(vec3 wsrc, float hz, SfFogCB cb) {
    float dist = len3_t(wsrc);                                    // :96
    precise float a0 = dist * cb.m4y + cb.m4x;
    float a = clamp(sf_pow_s(max(a0, 0.0), cb.m4w), 0.0, 1.0);
    precise float b0 = hz * cb.m5y + cb.m5x;
    float b = clamp(sf_pow_s(max(b0, 0.0), cb.m5z), 0.0, 1.0);
    precise float occ = a * b;
    precise float f = clamp(occ, 0.0, 1.0) * cb.m7w;              // :97
    return f;
}

// _sf_grad_fog_gated -> (rgb, f)
vec3 sf_grad_fog_gated(vec3 wsrc, float hz, SfFogCB cb, vec3 base,
                       out float f_out) {
    float d2 = dot3_t(wsrc, wsrc);                                // :59
    precise float hgate = hz * cb.m3z;                            // :61
    float gate = ((d2 > cb.m3x) && (hgate < cb.m3y)) ? 1.0 : 0.0;
    precise float f = sf_grad_ramp(wsrc, hz, cb) * gate;
    f_out = f;
    return mix_t(base, cb.fog, f);                                // :72
}

// _sf_cube_fog_gated -> (rgb, f), CUBE None: cube = FOG_COLOR * m8x
// (L.vscale(cat[cube,1], m8x)[..., :3]).
vec3 sf_cube_fog_gated(vec3 wsrc, float hz, SfFogCB cb, vec3 base,
                       out float f_out) {
    float d2 = dot3_t(wsrc, wsrc);                                // :86
    precise float hgate = cb.m7z * hz;                            // :88
    float gate = ((d2 > cb.m7x) && (hgate < cb.m7y)) ? 1.0 : 0.0;
    precise float f = sf_cube_ramp(wsrc, hz, cb) * gate;
    precise vec3 cube = cb.fog * cb.m8x;                          // :98
    f_out = f;
    return mix_t(base, cube, f);
}

#endif
