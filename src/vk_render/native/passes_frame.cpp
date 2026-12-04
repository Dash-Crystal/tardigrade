// passes_frame (cluster_visibility + lod_select), native.
//
// Two ways to obtain each inner chunk's world faces (render_window's
// `sub_faces`, split by alpha class):
//
// GPU (default; VKR_CULL=gpu|auto): the DECISION is made here, on the device,
// from the camera rows -- cull_lod.comp (exact cluster_visibility, LOD
// bucketize and the ordered per-class face-count prefix; see its header and
// tests/test_gpu_cull.py) and cull_expand.comp (prefix + static per-class
// row lists -> the face list, in torch's order). The bundle needs only
// frames/mvp + sched/chunk_eye (torch's chunk eye mean; with --lod-per-frame
// the frame's eye). The per-class face COUNTS the host needs to size the
// dispatches come from ONE pre-pass over every chunk of the bundle at the
// first call (no per-chunk host decision work, no mid-batch sync).
//
// RANGES (VKR_CULL=ranges, or bundles without chunk_eye and multi-frame
// chunks): the decision recorded by the exporter in sched/vis_ranges
// (--export-vis-ranges), expanded on the host.
// VKR_CULL_VERIFY=1 with a bundle that has vis_ranges: every chunk's GPU face
// lists are read back and compared with the ranges (synchronous; testing).
//
// Either way the per-class tables are gathered on the device from the resident
// static/LOD_* tables (face_gather.comp), clip = world_clip.comp over ALL
// vertices, and faces keep GLOBAL vertex ids.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <map>

#include "renderer.hpp"

namespace vkrn {

namespace {

struct Cull {
    bool init = false, gpu = false, verify = false;
    int C = 0, L = 0, S = 0;
    uint32_t base[3] = {0, 0, 0};
    std::vector<std::array<int32_t, 4>> tot;          // per bundle chunk: n_o n_k n_b nvis
    std::shared_ptr<vkr::Kernel> k_lod;
    // the call being recorded: its chunk-local prefix scratch
    Tensor pfx;
    int call_chunk0 = -1;
    // multi-frame passes (vkr_render --cams-per-pass): one prefix scratch per
    // call of the group being recorded (call -> prefix, first chunk)
    std::map<int, std::pair<Tensor, int>> group_pfx;
    // verification counters
    long long ver_chunks = 0, ver_bad = 0, ver_faces = 0;
};
Cull& cull() { static Cull c; return c; }

std::string env(const char* k, const char* d) {
    const char* v = std::getenv(k);
    return v ? std::string(v) : std::string(d);
}

bool has_ranges(Bundle& B) { return B.has_array("sched/vis_ranges.npy"); }

// static tables of the GPU face ordering (passes_frame.build_cull_tables)
void build_tables(Renderer& R, Cull& cu) {
    Bundle& B = R.B;
    const NpyArray& lb = B.stat("level_begin");
    const NpyArray& lc = B.stat("level_counts");
    const NpyArray& md = B.stat("LOD_MODE");
    cu.L = (int)lb.shape.at(0);
    cu.C = (int)lb.shape.at(1);
    cu.S = cu.L * cu.C;
    std::vector<int64_t> face0;
    for (auto& v : B.m["world"]["LOD_FACE0"]) face0.push_back(v.get<int64_t>());
    if ((int)face0.size() < cu.L) throw std::runtime_error("cull: manifest world.LOD_FACE0 too short");
    auto I = [](const NpyArray& a, size_t i) -> int64_t {
        return a.dtype == DType::I32 ? (int64_t)a.as<int32_t>()[i] : (int64_t)a.as<int64_t>()[i];
    };
    const int32_t* mode = md.as<int32_t>();
    std::vector<int32_t> cnt(3 * size_t(cu.S), 0), off(3 * size_t(cu.S), 0);
    std::vector<int32_t> rows[3];
    for (int s = 0; s < cu.S; s++) {
        int lv = s / cu.C, c = s % cu.C;
        int64_t st = face0[lv] + I(lb, size_t(lv) * cu.C + c), n = I(lc, size_t(lv) * cu.C + c);
        for (int64_t j = 0; j < n; j++) {
            int64_t r = st + j;
            int m = mode[r];
            if (m < 0 || m > 2) throw std::runtime_error("cull: LOD_MODE out of range");
            rows[m].push_back((int32_t)r);
            cnt[size_t(m) * cu.S + s]++;
        }
    }
    std::vector<int32_t> allrows;
    for (int m = 0; m < 3; m++) {
        int32_t a = 0;
        for (int s = 0; s < cu.S; s++) { off[size_t(m) * cu.S + s] = a; a += cnt[size_t(m) * cu.S + s]; }
        cu.base[m] = (uint32_t)allrows.size();
        allrows.insert(allrows.end(), rows[m].begin(), rows[m].end());
    }
    if (allrows.empty()) allrows.push_back(0);
    R.stat_host("cull.slot_cnt", {3, cu.S}, DType::I32, cnt.data(), cnt.size() * 4);
    R.stat_host("cull.slot_off", {3, cu.S}, DType::I32, off.data(), off.size() * 4);
    R.stat_host("cull.rows", {(int64_t)allrows.size()}, DType::I32, allrows.data(), allrows.size() * 4);
    std::vector<double> ld = B.gv("lod_dist");
    if ((int)ld.size() != cu.L) throw std::runtime_error("cull: lod_dist / level count mismatch");
    std::vector<float> bnd;
    for (size_t k = 1; k < ld.size(); k++) bnd.push_back((float)ld[k]);
    if (bnd.empty()) bnd.push_back(0.f);
    R.stat_host("cull.bounds", {(int64_t)bnd.size()}, DType::F32, bnd.data(), bnd.size() * 4);
}

// chunk table [f0, f1, fma, 0] + torch eye means for EVERY bundle chunk
bool chunk_tables(Renderer& R) {
    Bundle& B = R.B;
    size_t n = B.chunks.size();
    std::vector<int32_t> ct(4 * n);
    std::vector<float> em(3 * n);
    bool have_eye = B.has_array("sched/chunk_eye.npy");
    for (size_t i = 0; i < n; i++) {
        const ChunkRec& c = B.chunks[i];
        ct[4 * i] = c.f0; ct[4 * i + 1] = c.f1;
        ct[4 * i + 2] = B.calls.at(c.call).n >= 3 ? 1 : 0;   // cuBLAS order of the CALL's B
        ct[4 * i + 3] = 0;
        if (have_eye) {
            memcpy(&em[3 * i], B.sched("chunk_eye").as<float>() + 3 * i, 12);
        } else if (c.f1 - c.f0 == 1) {
            memcpy(&em[3 * i], B.frame_row("eye", c.f0), 12);     // mean of one row = the row
        } else {
            return false;                     // multi-frame chunk: torch's mean not exported
        }
    }
    R.stat_host("cull.chunks", {(int64_t)n, 4}, DType::I32, ct.data(), ct.size() * 4);
    R.stat_host("cull.eyem", {(int64_t)n, 3}, DType::F32, em.data(), em.size() * 4);
    const NpyArray& mv = B.frames("mvp");
    R.stat_host("cull.mvp", {(int64_t)B.F, 4, 4}, DType::F32, mv.data, size_t(B.F) * 64);
    return true;
}

std::string push_str(const Push& p) { return std::string((const char*)p.b, p.n); }

Push lod_push(const Cull& cu, uint32_t nch, bool no_lod, uint32_t ck0) {
    return Push().u(cu.C).u(cu.L).u(nch).u(no_lod ? 1 : 0).u(0).u(ck0);
}

void init(Renderer& R) {
    Cull& cu = cull();
    if (cu.init) return;
    cu.init = true;
    Bundle& B = R.B;
    std::string mode = env("VKR_CULL", "auto");
    cu.verify = env("VKR_CULL_VERIFY", "0") == "1";
    bool need = B.has_static("centers_h") && B.has_static("radii") && B.has_static("level_begin") &&
                B.has_static("level_counts") && B.has_static("LOD_MODE") && B.has_g("lod_dist");
    if (mode == "ranges" || !need) {
        if (mode == "gpu") throw std::runtime_error("REFUSED: VKR_CULL=gpu but the bundle lacks the cluster tables");
        cu.gpu = false;
    } else {
        auto t0 = std::chrono::steady_clock::now();
        build_tables(R, cu);
        if (!chunk_tables(R)) {
            if (mode == "gpu")
                throw std::runtime_error("REFUSED: VKR_CULL=gpu needs sched/chunk_eye for multi-frame chunks "
                                         "(re-export the bundle)");
            cu.gpu = false;
        } else {
            cu.gpu = true;
        }
        if (cu.gpu) {
            // pre-pass: every chunk's totals, in groups, immediately (one wait)
            cu.k_lod = R.ctx.load_kernel("cull_lod");
            size_t n = B.chunks.size();
            auto tot = R.ctx.create_buffer(std::max<size_t>(n * 16, 16));
            const uint32_t G = 512;
            auto pfx = R.ctx.create_buffer(size_t(G) * 3 * cu.S * 4);
            auto vl = R.ctx.create_buffer(16);
            bool no_lod = B.truthy("no_lod");
            for (size_t g0 = 0; g0 < n; g0 += G) {
                uint32_t nch = (uint32_t)std::min<size_t>(G, n - g0);
                R.ctx.dispatch(cu.k_lod, nch, 1, 1,
                               {R.stat("cull.mvp").buf, R.stat("centers_h").buf, R.stat("radii").buf,
                                R.stat("cull.chunks").buf, R.stat("cull.eyem").buf, R.stat("cull.bounds").buf,
                                R.stat("cull.slot_cnt").buf, pfx, tot, vl},
                               push_str(lod_push(cu, nch, no_lod, (uint32_t)g0)));
            }
            cu.tot.resize(n);
            if (n) R.ctx.download(*tot, cu.tot.data(), n * 16);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            long long faces = 0;
            for (auto& t : cu.tot) faces += (long long)t[0] + t[1] + t[2];
            fprintf(stderr, "vkr_render: GPU cull: %d clusters x %d levels, %zu chunks decided "
                            "(%lld faces) in %.1f ms (tables + pre-pass)\n",
                    cu.C, cu.L, n, faces, ms);
            {
                // cheap cross-check against the exporter's recorded counts
                // (sched/chunks n_visible / n_faces / empty: always exported)
                long long bad = 0;
                for (size_t i = 0; i < n; i++) {
                    const ChunkRec& c = B.chunks[i];
                    int nf = cu.tot[i][0] + cu.tot[i][1] + cu.tot[i][2];
                    if (cu.tot[i][3] != c.n_vis || nf != c.n_faces || ((cu.tot[i][3] == 0) != (c.empty != 0)))
                        bad++;
                }
                fprintf(stderr, "vkr_render: GPU cull vs exported decision: %lld of %zu chunks differ "
                                "(n_visible, n_faces, empty)\n", bad, n);
                if (bad && cu.verify) throw std::runtime_error("GPU cull disagrees with sched/chunks");
            }
        }
    }
    if (!cu.gpu && !has_ranges(B))
        throw std::runtime_error("REFUSED: bundle has no sched/vis_ranges and the GPU decision is unavailable");
    fprintf(stderr, "vkr_render: culling/LOD decision: %s%s\n", cu.gpu ? "GPU (cull_lod.comp)" : "sched/vis_ranges",
            cu.verify ? " [verify]" : "");
}

}  // namespace

static void pass_cluster_visibility(Renderer& R, St& st) {
    init(R);
    Cull& cu = cull();
    if (!cu.gpu) return;                       // decision read from sched/vis_ranges
    const CallInfo& call = R.B.calls.at(st.call);
    uint32_t nch = (uint32_t)call.chunk_count;
    cu.call_chunk0 = call.chunk_begin;
    cu.pfx = R.scratch("cull.pfx", {(int64_t)std::max<uint32_t>(nch, 1), 3, cu.S}, DType::I32);
    Tensor tot = R.scratch("cull.tot_call", {(int64_t)R.B.chunks.size(), 4}, DType::I32);
    if (nch)
        R.run("cull_lod", nch,
              {R.stat("cull.mvp"), R.stat("centers_h"), R.stat("radii"), R.stat("cull.chunks"),
               R.stat("cull.eyem"), R.stat("cull.bounds"), R.stat("cull.slot_cnt"), cu.pfx, tot, R.dummy()},
              lod_push(cu, nch, R.B.truthy("no_lod"), (uint32_t)call.chunk_begin));
}

// The GPU decision for every call of a multi-frame group: cull_lod per call,
// exactly as pass_cluster_visibility records it for that call alone (one
// workgroup per chunk; each chunk's cuBLAS order comes from ITS call's size,
// cull.chunks), into one prefix scratch per call. No-op on the ranges path.
void cull_calls(Renderer& R, const std::vector<int>& calls) {
    init(R);
    Cull& cu = cull();
    cu.group_pfx.clear();
    if (!cu.gpu) return;
    for (size_t g = 0; g < calls.size(); g++) {
        const CallInfo& call = R.B.calls.at(calls[g]);
        uint32_t nch = (uint32_t)call.chunk_count;
        Tensor pfx = R.scratch("cull.pfx." + std::to_string(g),
                               {(int64_t)std::max<uint32_t>(nch, 1), 3, cu.S}, DType::I32);
        Tensor tot = R.scratch("cull.tot_call", {(int64_t)R.B.chunks.size(), 4}, DType::I32);
        if (nch)
            R.run("cull_lod", nch,
                  {R.stat("cull.mvp"), R.stat("centers_h"), R.stat("radii"), R.stat("cull.chunks"),
                   R.stat("cull.eyem"), R.stat("cull.bounds"), R.stat("cull.slot_cnt"), pfx, tot, R.dummy()},
                  lod_push(cu, nch, R.B.truthy("no_lod"), (uint32_t)call.chunk_begin));
        cu.group_pfx[calls[g]] = {pfx, call.chunk_begin};
    }
}

static const std::vector<std::pair<std::string, std::string>> kTabs[3] = {
    {{"tri_mat_o", "LOD_MAT"}, {"tri_mat2_o", "LOD_MAT2"}, {"tri_has2_o", "LOD_HAS2"},
     {"tri_params_o", "LOD_PARAMS"}, {"tri_norm_o", "LOD_NORM"}, {"tri_mid_o", "LOD_MATID"},
     {"tri_fam_o", "LOD_FAM"}},
    {{"tri_mat_k", "LOD_MAT"}, {"tri_cut_k", "LOD_CUT"}, {"tri_norm_k", "LOD_NORM"},
     {"tri_mid_k", "LOD_MATID"}, {"tri_fam_k", "LOD_FAM"}},
    {{"tri_mat_b", "LOD_MAT"}, {"tri_mat2_b", "LOD_MAT2"}, {"tri_has2_b", "LOD_HAS2"},
     {"tri_params_b", "LOD_PARAMS"}, {"tri_norm_b", "LOD_NORM"}, {"tri_mid_b", "LOD_MATID"},
     {"tri_fam_b", "LOD_FAM"}}};

// the exporter's decision: visible runs split by LOD_MODE (host)
static void ranges_runs(Bundle& B, const ChunkRec& c, std::vector<int32_t> runs[3],
                        std::vector<int32_t> offs[3], int64_t cnt[3]) {
    // Face ids per class WITHOUT a per-face host loop: a run-length index of
    // LOD_MODE (built once) splits each visible run into per-class sub-runs.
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

static void ensure_lod_fam(Renderer& R) {
    auto& B = R.B;
    if (B.has_static("MAT_FAM") && !R.has_stat("LOD_FAM")) {
        const NpyArray& mi = B.stat("LOD_MATID");
        const NpyArray& mf = B.stat("MAT_FAM");
        std::vector<int32_t> lf = gather_i32(mf.as<int32_t>(), mf.numel(), mi.as<int32_t>(), mi.numel());
        R.stat_host("LOD_FAM", {(int64_t)lf.size()}, DType::I32, lf.data(), lf.size() * 4);
    }
}

static Tensor gather_tab(Renderer& R, const std::string& key, const std::string& lod, const Tensor& idb,
                         int64_t n) {
    Tensor src = R.stat(lod);
    int64_t C = src.shape.size() > 1 ? src.dim(1) : 1;
    std::vector<int64_t> sh = {n};
    if (src.shape.size() > 1) sh.push_back(C);
    Tensor dst = R.scratch("geo." + key, sh, src.dt);
    R.run("face_gather", groups(uint64_t(n) * C), {src.as(DType::U32, {src.dim(0), C}), idb,
          dst.as(DType::U32, {n, C})}, Push().u(n).u(C));
    return dst;
}

static void set_world_attrs(Renderer& R, St& st) {
    auto& B = R.B;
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

// Multi-frame pass: each layer b is its own torch chunk (st.chunk_ids[b]). Its
// per-class face list is decided exactly as for that chunk alone (GPU cull of
// its own call, or the exported ranges) and the B lists are concatenated per
// class; st.lay[class] holds the B+1 layer offsets the ranged raster and the
// per-layer kernels use.
static void lod_select_multi(Renderer& R, St& st) {
    auto& B = R.B;
    Cull& cu = cull();
    int nl = (int)st.chunk_ids.size();
    if (nl != st.B) throw std::runtime_error("lod_select: multi pass layer count mismatch");
    std::vector<int64_t> lc[3];                         // per class, per layer counts
    std::vector<std::vector<int32_t>> runs[3], offs[3];
    for (int m = 0; m < 3; m++) { lc[m].assign(nl, 0); runs[m].resize(nl); offs[m].resize(nl); }
    for (int b = 0; b < nl; b++) {
        int ci = st.chunk_ids[b];
        const ChunkRec& c = B.chunks.at(ci);
        int64_t cnt[3] = {0, 0, 0};
        if (cu.gpu) {
            const auto& t = cu.tot.at(ci);
            if (t[3] == 0) throw std::runtime_error("lod_select: empty chunk inside a multi-frame pass");
            for (int m = 0; m < 3; m++) cnt[m] = t[m];
        } else {
            if (c.empty) throw std::runtime_error("lod_select: empty chunk inside a multi-frame pass");
            std::vector<int32_t> r3[3], o3[3];
            ranges_runs(B, c, r3, o3, cnt);
            for (int m = 0; m < 3; m++) { runs[m][b] = r3[m]; offs[m][b] = o3[m]; }
        }
        for (int m = 0; m < 3; m++) lc[m][b] = cnt[m];
    }
    st.empty_view = false;
    ensure_lod_fam(R);
    const char* cls = "okb";
    for (int k = 0; k < 3; k++) {
        std::string s(1, cls[k]);
        std::vector<uint32_t> lay(1, 0);
        int64_t n = 0;
        for (int b = 0; b < nl; b++) { n += lc[k][b]; lay.push_back((uint32_t)n); }
        if (n >= (int64_t(1) << 30))
            // kernels decode ids with vkr_tid (exact past 2^24); tri indices are int32 x 3
            throw std::runtime_error("lod_select: >= 2^30 faces in one class of one pass");
        st.lay[s] = lay;
        if (!n) {
            st.t.erase("tri_" + s);
            for (auto& [key, lod] : kTabs[k]) st.t.erase(key);
            continue;
        }
        Tensor idb = R.scratch("geo.ids_" + s, {n}, DType::I32);
        for (int b = 0; b < nl; b++) {
            int64_t nb = lc[k][b];
            if (!nb) continue;
            int ci = st.chunk_ids[b];
            Tensor tmp = R.scratch("geo.ids_layer_" + s, {nb}, DType::I32);
            if (cu.gpu) {
                const CallInfo& call = B.calls.at(B.chunks.at(ci).call);
                auto it = cu.group_pfx.find(B.chunks.at(ci).call);
                if (it == cu.group_pfx.end())
                    throw std::runtime_error("lod_select: multi pass chunk of a call without a group cull");
                int kc = ci - it->second.second;
                (void)call;
                R.run("cull_expand", groups(nb), {it->second.first, R.stat("cull.slot_off"), R.stat("cull.rows"), tmp},
                      Push().u(nb).u(cu.S).u(uint64_t(kc * 3 + k) * cu.S).u(uint64_t(k) * cu.S).u(cu.base[k]));
            } else {
                int64_t Rn = (int64_t)offs[k][b].size();
                Tensor rb = R.upload_vec("geo.runs_" + s, {Rn, 2}, DType::I32, runs[k][b]);
                Tensor ob = R.upload_vec("geo.offs_" + s, {Rn}, DType::I32, offs[k][b]);
                R.run("range_ids", groups(nb), {rb, ob, tmp}, Push().u(nb).u(Rn));
            }
            R.cl->hold(tmp.buf);
            R.cl->copy(*tmp.buf, 0, *idb.buf, size_t(lay[b]) * 4, size_t(nb) * 4);
        }
        st.t["tri_" + s] = gather_tab(R, "tri_" + s, "LOD_FACES", idb, n);
        for (auto& [key, lod] : kTabs[k])
            if (R.has_stat(lod)) st.t[key] = gather_tab(R, key, lod, idb, n);
    }
    set_world_attrs(R, st);
}

static void pass_lod_select(Renderer& R, St& st) {
    auto& B = R.B;
    Cull& cu = cull();
    init(R);
    if (json_truthy(B.g("VS_ON")))
        throw std::runtime_error("REFUSED: vkr_render: the vertex stage (VS_ON) is not ported");
    if (st.multi) { lod_select_multi(R, st); return; }
    if (st.chunk_index < 0) throw std::runtime_error("lod_select: no chunk record");
    const ChunkRec& c = B.chunks.at(st.chunk_index);
    int64_t cnt[3] = {0, 0, 0};
    std::vector<int32_t> runs[3], offs[3];
    if (cu.gpu) {
        const auto& t = cu.tot.at(st.chunk_index);
        if (t[3] == 0) { st.empty_view = true; return; }     // torch: no visible cluster
        for (int m = 0; m < 3; m++) cnt[m] = t[m];
    } else {
        if (c.empty) { st.empty_view = true; return; }
        ranges_runs(B, c, runs, offs, cnt);
    }
    st.empty_view = false;
    if (B.has_static("MAT_FAM") && !R.has_stat("LOD_FAM")) {
        // per-face MAT_FAM[LOD_MATID] (passes_geom._mat_fam over the face table), once
        const NpyArray& mi = B.stat("LOD_MATID");
        const NpyArray& mf = B.stat("MAT_FAM");
        std::vector<int32_t> lf = gather_i32(mf.as<int32_t>(), mf.numel(), mi.as<int32_t>(), mi.numel());
        R.stat_host("LOD_FAM", {(int64_t)lf.size()}, DType::I32, lf.data(), lf.size() * 4);
    }
    const char* cls = "okb";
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
        if (!n) {
            st.t.erase("tri_" + s);
            for (auto& [key, lod] : kTabs[k]) st.t.erase(key);
            continue;
        }
        Tensor idb = R.scratch("geo.ids_" + s, {n}, DType::I32);
        if (cu.gpu) {
            int kc = st.chunk_index - cu.call_chunk0;   // chunk within the call's prefix scratch
            R.run("cull_expand", groups(n), {cu.pfx, R.stat("cull.slot_off"), R.stat("cull.rows"), idb},
                  Push().u(n).u(cu.S).u(uint64_t(kc * 3 + k) * cu.S).u(uint64_t(k) * cu.S).u(cu.base[k]));
            if (cu.verify && has_ranges(B)) {
                // read back and compare with the exporter's ranges (synchronous)
                std::vector<int32_t> rr[3], oo[3];
                int64_t cc[3] = {0, 0, 0};
                ranges_runs(B, c, rr, oo, cc);
                std::vector<uint8_t> got = R.read_now(idb);
                const int32_t* g = (const int32_t*)got.data();
                bool ok = cc[k] == n;
                for (size_t r = 0; ok && r < oo[k].size(); r++)
                    for (int32_t j = 0; j < rr[k][2 * r + 1]; j++)
                        if (g[oo[k][r] + j] != rr[k][2 * r] + j) { ok = false; break; }
                cu.ver_chunks++;
                cu.ver_faces += n;
                if (!ok) {
                    cu.ver_bad++;
                    fprintf(stderr, "vkr_render: GPU cull VERIFY MISMATCH chunk %d class %c (%lld vs %lld faces)\n",
                            st.chunk_index, cls[k], (long long)n, (long long)cc[k]);
                }
                if (st.chunk_index + 1 == (int)B.chunks.size() && k == 2)
                    fprintf(stderr, "vkr_render: GPU cull verify: %lld class lists, %lld faces, %lld mismatches\n",
                            cu.ver_chunks, cu.ver_faces, cu.ver_bad);
            }
        } else {
            int64_t Rn = (int64_t)offs[k].size();
            Tensor rb = R.upload_vec("geo.runs_" + s, {Rn, 2}, DType::I32, runs[k]);
            Tensor ob = R.upload_vec("geo.offs_" + s, {Rn}, DType::I32, offs[k]);
            R.run("range_ids", groups(n), {rb, ob, idb}, Push().u(n).u(Rn));
        }
        st.t["tri_" + s] = gather("tri_" + s, "LOD_FACES", idb, n);
        for (auto& [key, lod] : kTabs[k])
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
}

}  // namespace vkrn
