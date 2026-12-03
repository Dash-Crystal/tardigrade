#version 460
// vkr raster, cudaraster-exact path, second draw: the sub-triangles that
// core/shaders/raster_clip.comp produced for frustum-crossing triangles (cudaraster's
// clip path, TriangleSetup.inl:262-412). Each record already holds the snapped integer
// vertices, the u32 depth plane, the key low word of the PARENT triangle and the frame.
// Drawn with vkCmdDrawIndirect (vertexCount = 3 * records written); slots at or beyond
// the buffer capacity are emitted degenerate (overflow is counted in the args buffer).
#extension GL_GOOGLE_include_directive : require

layout(std430, set = 0, binding = 3) readonly buffer Sub { uint sub[]; };  // 12 words/record
layout(push_constant) uniform PC {
    uint V, T, W, H;
    uint cap;
} pc;

layout(location = 0) flat out uvec4 v_plane;
layout(location = 1) flat out uint v_layer;

void main() {
    uint s = uint(gl_VertexIndex) / 3u;
    uint k = uint(gl_VertexIndex) - s * 3u;
    if (s >= pc.cap) {
        gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
        v_plane = uvec4(0u); v_layer = 0u;
        return;
    }
    uint o = s * 12u;
    int px = int(sub[o + 2u * k + 0u]);
    int py = int(sub[o + 2u * k + 1u]);
    float sx = float(pc.W * 8u), sy = float(pc.H * 8u);
    gl_Position = vec4(float(px) / sx, float(py) / sy, 0.5, 1.0);
    v_plane = uvec4(sub[o + 6u], sub[o + 7u], sub[o + 8u], sub[o + 9u]);
    v_layer = sub[o + 10u];
}
