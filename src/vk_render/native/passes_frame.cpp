// passes_frame (cluster_visibility + lod_select): STUB until the C++ port of
// the culling / LOD decision lands. The per-inner-chunk geometry that
// passes_frame.py builds (clip, tri_* per alpha class, per-face tables,
// gathered per-vertex attributes) is read from the bundle's chunk entries
// (manifest "chunks"[i].arrays) and uploaded into persistent device buffers.
// That is exact (the exporter writes torch's own tensors) but moves
// ~O(visible faces) bytes per chunk over PCIe; the native port will instead
// keep the LOD tables resident and take only the visible-cluster ranges.
#include "renderer.hpp"

namespace vkrn {

static const char* GEO_DEVICE[] = {
    "clip", "uv_attr", "uv2_attr", "vc_attr", "vpaint_attr", "vpos_attr", "vnrm_used",
    "vtan_used", "lm_attr_used", "tri_o", "tri_k", "tri_b", "tri_mat_o", "tri_mid_o",
    "tri_cut_k", "tri_mat2_o", "tri_has2_o", "tri_params_o", "tri_norm_o", "tri_mat_k",
    "tri_norm_k", "tri_mid_k", "tri_mat_b", "tri_mat2_b", "tri_has2_b", "tri_params_b",
    "tri_norm_b", "tri_mid_b"};

static void pass_cluster_visibility(Renderer&, St&) {
    // decision exported with the chunk geometry (stub, see file comment)
}

static void pass_lod_select(Renderer& R, St& st) {
    if (!st.chunk) throw std::runtime_error("lod_select: no chunk entry for frames " +
                                            std::to_string(st.c0) + ".." + std::to_string(st.c1));
    const ChunkInfo& c = *st.chunk;
    if (c.empty) { st.empty_view = true; return; }
    st.empty_view = false;
    for (const char* n : GEO_DEVICE) {
        if (!R.B.chunk_has(c, n)) { st.t.erase(n); continue; }
        NpyArray a = R.B.chunk_arr(c, n);
        std::string sn(n);
        if (a.numel() == 0) { st.t.erase(n); if (sn.rfind("tri_mid_", 0) == 0) st.h[n] = host_from(a); continue; }
        st.t[n] = R.upload_arr("geo." + sn, a);
        if (sn.rfind("tri_mid_", 0) == 0) st.h[n] = host_from(a);   // MAT_FAM gathers on the host
    }
    if (st.has("vpaint_attr")) {
        Tensor v = st.t["vpaint_attr"];
        st.t["vpaint_attr"] = v.view({(int64_t)v.numel()});
    }
}

void register_frame(PassReg& r) {
    r.fns["cluster_visibility"] = pass_cluster_visibility;
    r.fns["lod_select"] = pass_lod_select;
    r.stub_reason["cluster_visibility"] = "decision exported per chunk (bundle chunks[])";
    r.stub_reason["lod_select"] = "chunk geometry read from bundle chunks[] (no C++ LOD/culling yet)";
}

}  // namespace vkrn
