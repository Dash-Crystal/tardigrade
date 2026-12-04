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
#include <algorithm>

#include "renderer.hpp"

namespace vkrn {

static void pass_cluster_visibility(Renderer&, St&) {
    // the visibility decision is in sched/vis_ranges (exported per chunk)
}

struct FaceTab { const char* lod; const char* sfx; int words; };

static void pass_lod_select(Renderer& R, St& st) {
    auto& B = R.B;
    std::vector<int> cids = st.multi ? st.chunk_ids : std::vector<int>{st.chunk_index};
    if (cids.empty() || cids[0] < 0) throw std::runtime_error("lod_select: no chunk record");
    if (!st.multi && B.chunks.at(cids[0]).empty) { st.empty_view = true; return; }
    for (int ci : cids)
        if (B.chunks.at(ci).empty)   // the driver renders empty chunks alone (black)
            throw std::runtime_error("lod_select: empty chunk inside a multi-frame pass");
    st.empty_view = false;
    if (json_truthy(B.g("VS_ON")))
        throw std::runtime_error("REFUSED: vkr_render: the vertex stage (VS_ON) is not ported");
    // Face ids per class WITHOUT a per-face host loop: a run-length index of
    // LOD_MODE (built once) splits each visible run into per-class sub-runs;
    // range_ids.comp expands them on the device.
    static std::vector<int32_t> run_start, run_mode;
    if (run_start.empty()) {
        const NpyArray& ma = B.stat("LOD_MODE");
        const int32_t* mode = ma.as<int32_t>();
        size_t n = ma.numel();
        for (size_t f = 0; f < n; f++)
            if (f == 0 || mode[f] != mode[f - 1]) { run_start.push_back((int32_t)f); run_mode.push_back(mode[f]); }
        run_start.push_back((int32_t)n);
    }
    const NpyArray& vr = B.sched("vis_ranges");
    std::vector<int32_t> runs[3], offs[3];
    int64_t cnt[3] = {0, 0, 0};
    // per-layer triangle offsets per class (multi-frame pass): layer b's faces
    // are [lay[b], lay[b+1]) of the concatenation, in that chunk's own order
    std::vector<uint32_t> lay[3];
    for (int ci : cids) {
    const ChunkRec& c = B.chunks.at(ci);
    for (int k = 0; k < 3; k++) lay[k].push_back((uint32_t)cnt[k]);
    for (int r = 0; r < c.range_count; r++) {
        const int32_t* rr = vr.as<int32_t>() + 2 * size_t(c.range_begin + r);
        int32_t f = rr[0], end = rr[0] + rr[1];
        size_t k = std::upper_bound(run_start.begin(), run_start.end(), f) - run_start.begin() - 1;
        while (f < end) {
            int32_t e = std::min(end, run_start[k + 1]);
            int m = run_mode[k];
            if (m < 0 || m > 2) throw std::runtime_error("lod_select: LOD_MODE out of range");
            auto& rv = runs[m];
            if (!rv.empty() && rv[rv.size() - 2] + rv.back() == f) rv.back() += e - f;   // merge
            else { offs[m].push_back((int32_t)cnt[m]); rv.push_back(f); rv.push_back(e - f); }
            cnt[m] += e - f;
            f = e;
            k++;
        }
    }
    }
    for (int k = 0; k < 3; k++) {
        if (cnt[k] >= (int64_t(1) << 30))
            // kernels decode ids with vkr_tid (exact past 2^24); tri indices are
            // int32 x 3 (the driver sizes multi-frame passes to stay below)
            throw std::runtime_error("lod_select: >= 2^30 faces in one class of one pass");
        lay[k].push_back((uint32_t)cnt[k]);
    }
    if (B.has_static("MAT_FAM") && !R.has_stat("LOD_FAM")) {
        // per-face MAT_FAM[LOD_MATID] (passes_geom._mat_fam over the face table), once
        const NpyArray& mi = B.stat("LOD_MATID");
        const NpyArray& mf = B.stat("MAT_FAM");
        std::vector<int32_t> lf = gather_i32(mf.as<int32_t>(), mf.numel(), mi.as<int32_t>(), mi.numel());
        R.stat_host("LOD_FAM", {(int64_t)lf.size()}, DType::I32, lf.data(), lf.size() * 4);
    }
    const char* cls = "okb";
    static const std::vector<std::pair<std::string, std::string>> tabs[3] = {
        {{"tri_mat_o", "LOD_MAT"}, {"tri_mat2_o", "LOD_MAT2"}, {"tri_has2_o", "LOD_HAS2"},
         {"tri_params_o", "LOD_PARAMS"}, {"tri_norm_o", "LOD_NORM"}, {"tri_mid_o", "LOD_MATID"},
         {"tri_fam_o", "LOD_FAM"}},
        {{"tri_mat_k", "LOD_MAT"}, {"tri_cut_k", "LOD_CUT"}, {"tri_norm_k", "LOD_NORM"},
         {"tri_mid_k", "LOD_MATID"}, {"tri_fam_k", "LOD_FAM"}},
        {{"tri_mat_b", "LOD_MAT"}, {"tri_mat2_b", "LOD_MAT2"}, {"tri_has2_b", "LOD_HAS2"},
         {"tri_params_b", "LOD_PARAMS"}, {"tri_norm_b", "LOD_NORM"}, {"tri_mid_b", "LOD_MATID"},
         {"tri_fam_b", "LOD_FAM"}}};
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
        int64_t n = cnt[k];
        if (st.multi) st.lay[s] = lay[k];
        if (!n) {
            st.t.erase("tri_" + s);
            for (auto& [key, lod] : tabs[k]) st.t.erase(key);
            continue;
        }
        int64_t Rn = (int64_t)offs[k].size();
        Tensor rb = R.upload_vec("geo.runs_" + s, {Rn, 2}, DType::I32, runs[k]);
        Tensor ob = R.upload_vec("geo.offs_" + s, {Rn}, DType::I32, offs[k]);
        Tensor idb = R.scratch("geo.ids_" + s, {n}, DType::I32);
        R.run("range_ids", groups(n), {rb, ob, idb}, Push().u(n).u(Rn));
        st.t["tri_" + s] = gather("tri_" + s, "LOD_FACES", idb, n);
        for (auto& [key, lod] : tabs[k])
            if (R.has_stat(lod)) st.t[key] = gather(key, lod, idb, n);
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
