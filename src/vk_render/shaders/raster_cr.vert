#version 460
// vkr raster, cudaraster-exact path (snap=1), main draw: triangles fully inside the view
// frustum (cudaraster's fast path, TriangleSetup.inl:232). Non-indexed draw of T*3
// vertices x B instances; each invocation pulls its whole triangle so it can run
// cudaraster's setup: snap to the 1/16-px lattice, compute the u32 depth plane
// (common/cr_setup.glsl) and pass it flat to raster_cr.frag, which resolves visibility
// with a 64-bit atomicMin. Triangles that are not fully inside go to
// core/shaders/raster_clip.comp (clipped + re-snapped sub-triangles) and are emitted
// degenerate here. Hardware coverage is taken on the snapped positions (w = 1), which lie
// exactly on the 1/16-px lattice that cudaraster's coverage test uses.
#extension GL_GOOGLE_include_directive : require
#include "common/cr_setup.glsl"

layout(std430, set = 0, binding = 0) readonly buffer Pos { vec4 pos[]; };
layout(std430, set = 0, binding = 1) readonly buffer Tri { int tri[]; };
layout(push_constant) uniform PC {
    uint V, T, W, H;   // vertices per frame, triangles, viewport size
    uint cap;          // (sub draw only)
} pc;

layout(location = 0) flat out uvec4 v_plane;   // zx, zy, zb, key low word
layout(location = 1) flat out uint v_layer;

void degenerate() {
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
    v_plane = uvec4(0u);
    v_layer = 0u;
}

void main() {
    uint t = uint(gl_VertexIndex) / 3u;
    uint k = uint(gl_VertexIndex) - t * 3u;
    uint b = uint(gl_InstanceIndex);
    int i0 = tri[t * 3u + 0u], i1 = tri[t * 3u + 1u], i2 = tri[t * 3u + 2u];
    if (uint(i0) >= pc.V || uint(i1) >= pc.V || uint(i2) >= pc.V) { degenerate(); return; }
    uint base = b * pc.V;
    vec4 v0 = pos[base + uint(i0)], v1 = pos[base + uint(i1)], v2 = pos[base + uint(i2)];
    if (!(cr_inside(v0) && cr_inside(v1) && cr_inside(v2))) { degenerate(); return; }

    float sx = float(pc.W * 8u), sy = float(pc.H * 8u);
    vec3 rw = vec3(rcp_rn(v0.w), rcp_rn(v1.w), rcp_rn(v2.w));
    ivec2 p0 = cr_snap(v0, rw.x, sx, sy);
    ivec2 p1 = cr_snap(v1, rw.y, sx, sy);
    ivec2 p2 = cr_snap(v2, rw.z, sx, sy);
    uvec3 pleq;
    if (!cr_plane(p0, p1, p2, vec3(v0.z, v1.z, v2.z), rw, int(pc.W * 8u), int(pc.H * 8u), pleq)) {
        degenerate(); return;
    }
    ivec2 pk = k == 0u ? p0 : (k == 1u ? p1 : p2);
    gl_Position = vec4(float(pk.x) / sx, float(pk.y) / sy, 0.5, 1.0);
    v_plane = uvec4(pleq, cr_key_low(t));
    v_layer = b;
}
