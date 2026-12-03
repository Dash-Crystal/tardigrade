#version 460
// vkr raster, cudaraster-exact path: evaluate the triangle's u32 depth plane at the
// integer pixel (FineRaster.inl:348) and keep the winner in a 64-bit key buffer:
//   key = depth << 32 | (0xFFFFFFFE - triIdx)
// atomicMin => nearest depth wins, and on equal depth the LATER triangle wins
// (executeROP, FineRaster.inl:152). depth > CR_DEPTH_MAX never passes the cleared
// buffer (FineRaster.inl:353, clearDepth = CR_DEPTH_MAX), and an untouched key keeps
// low word 0xFFFFFFFF = uncovered.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_atomic_int64 : require
#include "common/cr_setup.glsl"

layout(std430, set = 0, binding = 2) buffer Keys { uint64_t keys[]; };
layout(push_constant) uniform PC {
    uint V, T, W, H;
    uint cap;
} pc;

layout(location = 0) flat in uvec4 v_plane;
layout(location = 1) flat in uint v_layer;

void main() {
    uint px = uint(gl_FragCoord.x);
    uint py = uint(gl_FragCoord.y);
    uint depth = v_plane.x * px + v_plane.y * py + v_plane.z;
    if (depth > CR_DEPTH_MAX) return;
    uint64_t key = (uint64_t(depth) << 32) | uint64_t(v_plane.w);
    atomicMin(keys[(v_layer * pc.H + py) * pc.W + px], key);   // host bounds B*H*W < 2^31
}
