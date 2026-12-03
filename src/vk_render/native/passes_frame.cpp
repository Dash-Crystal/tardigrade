// passes_frame (cluster_visibility + lod_select), native.
//
// The culling / LOD DECISION is not re-made here: the bundle records it per
// inner chunk as sched/vis_ranges ([face_begin, count] runs into the
// level-concatenated static/LOD_* face tables, CONTRACT.md "Bundle v1 as
// implemented"), whose concatenation IS render_window's `sub_faces`. From
// that, this pass builds exactly what passes_frame.py hands the geometry
// passes, on the device:
//   * per alpha class (LOD_MODE 0/1/2) the face list, then tri_* and every
//     per-face table with face_gather.comp from the resident LOD_* tables;
//   * clip = einsum(mvp, VS_VPOS_H) over ALL vertices (world_clip.comp,
//     bit-exact with cuBLAS); faces keep GLOBAL vertex ids, so the per-vertex
//     attributes are the resident whole-world arrays (no gather). torch's
//     unique() compaction changes no raster or interpolation value.
// Host work per chunk: expand the ranges and split them by LOD_MODE (mmapped)
// -> three int32 id lists uploaded (O(visible faces)); tri_mid_* also stay on
// the host (MAT_FAM gathers, passes_geom._mat_fam).
#include "renderer.hpp"

namespace vkrn {

static void pass_cluster_visibility(Renderer&, St&) {
    // the visibility decision is in sched/vis_ranges (exported per chunk)
}

struct FaceTab { const char* lod; const char* sfx; int words; };

static void pass_lod_select(Renderer& R, St& st) {
    auto& B = R.B;
    if (st.chunk_index < 0) throw std::runtime_error("lod_select: no chunk record");
    const ChunkRec& c = B.chunks.at(st.chunk_index);
    if (c.empty) { st.empty_view = true; return; }
    st.empty_view = false;
    if (json_truthy(B.g("VS_ON")))
        throw std::runtime_error("REFUSED: vkr_render: the vertex stage (VS_ON) is not ported");
    // face ids per class
    const NpyArray& vr = B.sched("vis_ranges");
    const int32_t* mode = B.stat("LOD_MODE").as<int32_t>();
    const int32_t* matid = B.stat("LOD_MATID").as<int32_t>();
    std::vector<int32_t> ids[3];
    for (int r = 0; r < c.range_count; r++) {
        const int32_t* rr = vr.as<int32_t>() + 2 * size_t(c.range_begin + r);
        for (int32_t f = rr[0]; f < rr[0] + rr[1]; f++) ids[mode[f]].push_back(f);
    }
    const char* cls = "okb";
    static const std::vector<std::pair<std::string, std::string>> tabs[3] = {
        {{"tri_mat_o", "LOD_MAT"}, {"tri_mat2_o", "LOD_MAT2"}, {"tri_has2_o", "LOD_HAS2"},
         {"tri_params_o", "LOD_PARAMS"}, {"tri_norm_o", "LOD_NORM"}, {"tri_mid_o", "LOD_MATID"}},
        {{"tri_mat_k", "LOD_MAT"}, {"tri_cut_k", "LOD_CUT"}, {"tri_norm_k", "LOD_NORM"},
         {"tri_mid_k", "LOD_MATID"}},
        {{"tri_mat_b", "LOD_MAT"}, {"tri_mat2_b", "LOD_MAT2"}, {"tri_has2_b", "LOD_HAS2"},
         {"tri_params_b", "LOD_PARAMS"}, {"tri_norm_b", "LOD_NORM"}, {"tri_mid_b", "LOD_MATID"}}};
    auto gather = [&](const std::string& key, const std::string& lod, const Tensor& idb, int64_t n) {
        Tensor src = R.stat(lod);
        int64_t C = src.shape.size() > 1 ? src.dim(1) : 1;
        std::vector<int64_t> sh = {n};
        if (src.shape.size() > 1) sh.push_back(C);
        Tensor dst = R.scratch("geo." + key, sh, src.dt);
        R.run("face_gather", groups(uint64_t(n) * C), {src.as(DType::U32, {src.dim(0), C}), idb,
              dst.as(DType::U32, {n, C})}, Push().u(n).u(C));
        return dst;
    };
    for (int k = 0; k < 3; k++) {
        std::string s(1, cls[k]);
        int64_t n = (int64_t)ids[k].size();
        // host matid (MAT_FAM gather on the host, like passes_frame)
        HostArr hm;
        hm.dt = DType::I32;
        hm.shape = {n};
        hm.bytes.resize(size_t(n) * 4);
        for (int64_t i = 0; i < n; i++) ((int32_t*)hm.bytes.data())[i] = matid[ids[k][i]];
        st.h["tri_mid_" + s] = hm;
        if (!n) {
            st.t.erase("tri_" + s);
            for (auto& [key, lod] : tabs[k]) st.t.erase(key);
            continue;
        }
        Tensor idb = R.upload_vec("geo.ids_" + s, {n}, DType::I32, ids[k]);
        st.t["tri_" + s] = gather("tri_" + s, "LOD_FACES", idb, n);
        for (auto& [key, lod] : tabs[k]) st.t[key] = gather(key, lod, idb, n);
    }
    // clip over all vertices
    Tensor vph = R.stat("VS_VPOS_H");
    int64_t N = vph.dim(0);
    Tensor clip = R.scratch("geo.clip", {st.B, N, 4});
    R.run("world_clip", groups(uint64_t(st.B) * N), {vph, st.need("mvp", "lod_select"), clip},
          Push().u(N).u(st.B));
    st.t["clip"] = clip;
    bool uvstage = json_truthy(B.g("UVSTAGE_ON"));
    st.t["uv_attr"] = R.stat(uvstage ? "UV_ATTR_ALL" : "uvs");
    st.t["uv2_attr"] = R.stat("uvs2");
    st.t["vc_attr"] = R.stat("vcolor");
    Tensor vp = R.stat("VPAINT");
    st.t["vpaint_attr"] = vp.view({vp.dim(0)});
    st.t["vpos_attr"] = R.stat("VS_VPOS");
    st.t["vnrm_used"] = R.stat("VS_VNRM");
    st.t["vtan_used"] = R.stat("VS_VTAN");
    st.t["lm_attr_used"] = R.stat("lmattr");
}

void register_frame(PassReg& r) {
    r.fns["cluster_visibility"] = pass_cluster_visibility;
    r.fns["lod_select"] = pass_lod_select;
    r.stub_reason["cluster_visibility"] = "visibility + LOD decision read from sched/vis_ranges";
}

}  // namespace vkrn
