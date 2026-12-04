#ifndef VKR_TID_GLSL
#define VKR_TID_GLSL
// Triangle id + 1 from a raster's 4th channel, inverting nvdiffrast's encoding
// (common.h triidx_to_float; core/shaders/raster_resolve.comp): ids up to 2^24
// are stored as exact floats, larger ones bit-cast as 0x4a800000 + id. For
// ids <= 2^24 -- every torch chunk -- this equals int(w) exactly; above it it
// stays exact, which vkr_render's multi-frame passes (concatenated per-layer
// face lists, several million faces per layer) need.
int vkr_tid(float w) {
    if (w <= 16777216.0) return int(w);
    return int(floatBitsToUint(w) - 0x4a800000u);
}
#endif
