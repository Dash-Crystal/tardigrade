#version 460
// vkr raster pass, vertex stage. Reproduces the visibility of
// nvdiffrast.torch.rasterize (cudaraster, csrc/common/cudaraster/impl/TriangleSetup.inl):
//  * vertex pulling from the (B,V,4) clip-space SSBO, frame = instance = layer;
//  * vertices inside the view frustum are snapped to cudaraster's 1/16-pixel grid
//    (snapTriangle: round-to-nearest-even of x * (1/w) * (W*8)), so edge coverage
//    is decided on the same integer lattice (the hardware lattice is 1/256 px and
//    contains it exactly);
//  * OpenGL clip z in [-w, w] -> reversed Vulkan depth z' = (w - z)/2 in [0, w],
//    so the clip volume is identical and near = 1, far = 0 (finer float precision
//    where z/w -> 1, i.e. for distant geometry).
#extension GL_ARB_shader_viewport_layer_array : require

layout(std430, set = 0, binding = 0) readonly buffer Pos { vec4 pos[]; };
layout(push_constant) uniform PC {
    uint V;          // vertices per frame
    float scale_x;   // W * 8  (cudaraster viewScaleX = W << (SUBPIXEL_LOG2 - 1))
    float scale_y;   // H * 8
    uint snap;       // 1 = snap to the 1/16 px lattice
} pc;

void main() {
    vec4 p = pos[uint(gl_InstanceIndex) * pc.V + uint(gl_VertexIndex)];
    gl_Layer = gl_InstanceIndex;
    // Same test as cudaraster's fast path (TriangleSetup.inl): vertex inside the frustum.
    // Vertices outside are left to the hardware clipper (cudaraster clips + snaps the
    // clipped polygon instead; see BUILD.md for the residual this leaves).
    if (pc.snap != 0u && p.w > 0.0 && p.w >= max(max(abs(p.x), abs(p.y)), abs(p.z))) {
        precise float rw = 1.0 / p.w;
        precise float sx = roundEven((p.x * rw) * pc.scale_x);
        precise float sy = roundEven((p.y * rw) * pc.scale_y);
        // x'/w' must land on the lattice point after the hardware divide; any
        // rounding error here is << 1/512 px and removed by the 8-bit HW snap.
        p.x = (sx / pc.scale_x) * p.w;
        p.y = (sy / pc.scale_y) * p.w;
    }
    gl_Position = vec4(p.x, p.y, (p.w - p.z) * 0.5, p.w);
}
