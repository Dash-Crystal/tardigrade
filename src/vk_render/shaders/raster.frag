#version 460
// vkr raster pass, fragment stage: write triangle id + 1 (0 = uncovered).
// gl_PrimitiveID restarts at 0 for every instance (= frame), so it indexes the
// triangle buffer of the call exactly like nvdiffrast's output channel 3.
// Barycentrics / depth are computed afterwards by core/shaders/raster_resolve.comp
// with nvdiffrast's own formula, only for the surviving triangle.
layout(early_fragment_tests) in;
layout(location = 0) out uint tri_id;

void main() {
    tri_id = uint(gl_PrimitiveID) + 1u;
}
