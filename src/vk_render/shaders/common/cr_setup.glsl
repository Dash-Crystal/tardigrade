// cudaraster triangle setup, as used by nvdiffrast.torch.rasterize (nvdiffrast 0.4.0,
// csrc/common/cudaraster/impl/TriangleSetup.inl, Util.inl, FineRaster.inl).
// Shared by the vkr raster stages (raster_cr*.vert, core/shaders/raster_clip.comp).
//
// cudaraster decides visibility with a per-triangle u32 depth PLANE evaluated at the
// integer pixel, not with interpolated float depth:
//   depth = zx * pixelX + zy * pixelY + zb      (u32, wrapping; FineRaster.inl:348)
// a fragment is killed when depth > stored (FineRaster.inl:353), and among equal
// depths the later triangle wins (executeROP, FineRaster.inl:152). The buffer is
// cleared to CR_DEPTH_MAX (RasterImpl.cpp:307).
//
// Float contraction follows nvcc -fmad=true as read from PTX of RasterImpl_kernel.cu
// built with CUDA 13.3 (the toolkit that built ws-2's nvdiffrast):
//   snap      rcp.rn(w); mul(rcpW, x); mul(.., scale)           TriangleSetup.inl:18-21
//   zvert     fma(z * zcoef, rcpW, zbias)                         TriangleSetup.inl:148-150
//   areaRcp   rcp.rn(cvt.rn.f32.u32(area))                        TriangleSetup.inl:156
//   clip vtx  fma(od2, b1, fma(od1, b0, ov0))                     TriangleSetup.inl:364+
#ifndef CR_SETUP_GLSL
#define CR_SETUP_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "common/fmath.glsl"

const uint CR_DEPTH_MIN = 2200u << 3;                 // CR_LERP_ERROR(3)
const uint CR_DEPTH_MAX = 0xFFFFFFFFu - (2200u << 3);
const uint CR_KEY_EMPTY = 0xFFFFFFFFu;                // low word of an uncovered key

// f32_to_s32_sat: cvt.rni.sat.s32.f32 (round to nearest even, saturate, NaN -> 0)
int cr_f32_to_s32_sat(float a) {
    if (isnan(a)) return 0;
    if (a >= 2147483648.0) return 2147483647;
    if (a <= -2147483648.0) return -2147483647 - 1;
    return int(roundEven(a));
}

// C (U32) of a float on CUDA = cvt.rzi.u32.f32, which clamps to [0, 2^32-1] (NaN -> 0).
uint cr_f32_to_u32_rz(float a) {
    if (!(a > 0.0)) return 0u;
    if (a >= 4294967296.0) return 0xFFFFFFFFu;
    return uint(a);
}

// snapTriangle, one vertex: p = sat_rni((x * rcpW) * viewScale)
ivec2 cr_snap(vec4 v, float rcpW, float sx, float sy) {
    precise float x = (v.x * rcpW) * sx;
    precise float y = (v.y * rcpW) * sy;
    return ivec2(cr_f32_to_s32_sat(x), cr_f32_to_s32_sat(y));
}

// Strict in-frustum test of triangleSetupImpl (TriangleSetup.inl:232).
bool cr_inside(vec4 v) {
    return v.w >= max(max(abs(v.x), abs(v.y)), abs(v.z));
}

// setupPleq (Util.inl:184), int64 exactly as the CUDA source.
uvec3 cr_setup_pleq(vec3 values, ivec2 v0, ivec2 d1, ivec2 d2, float areaRcp) {
    float mx = max(max(values.x, values.y), values.z);
    int sh = min(max((floatBitsToInt(mx) >> 23) - (127 + 22), 0), 8);
    int t0 = int(cr_f32_to_u32_rz(values.x) >> uint(sh));
    int t1 = int(cr_f32_to_u32_rz(values.y) >> uint(sh)) - t0;
    int t2 = int(cr_f32_to_u32_rz(values.z) >> uint(sh)) - t0;

    uint rcpMant = (uint(floatBitsToInt(areaRcp)) & 0x007FFFFFu) | 0x00800000u;
    int rcpShift = (23 + 127) - (floatBitsToInt(areaRcp) >> 23);

    int64_t xc = (int64_t(t1) * int64_t(d2.y) - int64_t(t2) * int64_t(d1.y)) * int64_t(rcpMant);
    int64_t yc = (int64_t(t2) * int64_t(d1.x) - int64_t(t1) * int64_t(d2.x)) * int64_t(rcpMant);
    uvec3 pleq;
    pleq.x = uint(xc >> (rcpShift - (sh + 4)));
    pleq.y = uint(yc >> (rcpShift - (sh + 4)));

    int centerX = (v0.x * 2 + min(min(d1.x, d2.x), 0) + max(max(d1.x, d2.x), 0)) >> 5;
    int centerY = (v0.y * 2 + min(min(d1.y, d2.y), 0) + max(max(d1.y, d2.y), 0)) >> 5;
    int vcx = v0.x - (centerX << 4);
    int vcy = v0.y - (centerY << 4);

    pleq.z = uint(t0) << uint(sh);
    pleq.z -= uint(((xc >> 13) * int64_t(vcx) + (yc >> 13) * int64_t(vcy)) >> (rcpShift - (sh + 13)));
    pleq.z -= pleq.x * uint(centerX) + pleq.y * uint(centerY);
    return pleq;
}

// setupTriangle's depth plane (TriangleSetup.inl:126-158) from the SNAPPED vertices,
// their clip z and rcp(w). Returns false for zero area (cudaraster culls those).
// W8, H8 = viewport size << (CR_SUBPIXEL_LOG2 - 1).
bool cr_plane(ivec2 p0, ivec2 p1, ivec2 p2, vec3 vz, vec3 rcpW, int W8, int H8, out uvec3 pleq) {
    ivec2 d1 = p1 - p0;
    ivec2 d2 = p2 - p0;
    int area = d1.x * d2.y - d1.y * d2.x;
    if (area == 0) { pleq = uvec3(0u); return false; }
    if (area < 0) {                       // swap vertices 1 and 2 (culling is off)
        ivec2 td = d1; d1 = d2; d2 = td;
        float tz = vz.y; vz.y = vz.z; vz.z = tz;
        float tw = rcpW.y; rcpW.y = rcpW.z; rcpW.z = tw;
        area = -area;
    }
    ivec2 zv0 = ivec2(p0.x + W8 - 8, p0.y + H8 - 8);
    const float zcoef = uintBitsToFloat(0x4EFFFF76u);   // (F32)(MAX - MIN) * 0.5f
    const float zbias = uintBitsToFloat(0x4F000000u);   // (F32)(MAX + MIN) * 0.5f
    precise float m0 = vz.x * zcoef;
    precise float m1 = vz.y * zcoef;
    precise float m2 = vz.z * zcoef;
    precise vec3 zvert = vec3(fma(m0, rcpW.x, zbias), fma(m1, rcpW.y, zbias), fma(m2, rcpW.z, zbias));
    float areaRcp = rcp_rn(float(uint(area)));
    pleq = cr_setup_pleq(zvert, zv0, d1, d2, areaRcp);
    return true;
}

// Key ordering for the 64-bit atomicMin depth buffer: smaller depth wins; on equal depth
// the larger (later) triangle index wins, as in cudaraster.
uint cr_key_low(uint triIdx) { return 0xFFFFFFFEu - triIdx; }

#endif
