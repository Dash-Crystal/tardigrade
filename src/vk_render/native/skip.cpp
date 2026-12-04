#include "skip.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vkrn {

bool g_skip_pm_cull = false;
long long g_pm_culled = 0;

SkipPlanner::SkipPlanner(Bundle& b) : B(b) {
    if (!B.has_static("LOD_MATID") || !B.has_static("MAT_FAM")) return;   // tprefix_ empty = all time-dep
    const NpyArray& mf = B.stat("MAT_FAM");
    const int32_t* fam = mf.as<int32_t>();
    int M = (int)mf.numel();
    auto fid = [&](const char* glob, const char* fname) {
        return B.has_g(glob) ? (int)B.gi(glob, -1) : B.fam_index(fname);
    };
    int f_water = fid("FAM_WATER_FANCY", "csgo_water_fancy.vfx");
    int f_fx = fid("FAM_EFFECTS", "csgo_effects.vfx");
    int f_vl = fid("FAM_VERTEXLIT", "csgo_vertexlitgeneric.vfx");
    std::vector<int> fx_cols, vl_cols;
    for (int i : {1, 2, 3})
        for (auto s : {"pu", "pv"}) fx_cols.push_back(B.ext2_col("sf_fx_m" + std::to_string(i) + "_" + s));
    for (auto s : {"sf_vl_si_scroll_u", "sf_vl_si_scroll_v"}) vl_cols.push_back(B.ext2_col(s));
    const float* ext = nullptr;
    int ncol = 0;
    if (B.has_static("MAT_EXT2")) {
        const NpyArray& e = B.stat("MAT_EXT2");
        if (e.dtype != DType::F32 || e.shape.size() != 2 || e.shape[0] != M)
            throw std::runtime_error("skip: MAT_EXT2 must be float32 (nmat, ncol)");
        ext = e.as<float>();
        ncol = (int)e.shape[1];
    }
    auto any_nz = [&](int m, const std::vector<int>& cols) {
        for (int c : cols) {
            if (c < 0 || !ext) return true;            // column unknown: assume it moves
            if (ext[size_t(m) * ncol + c] != 0.f) return true;
        }
        return false;
    };
    std::vector<uint8_t> td(M, 0);
    for (int m = 0; m < M; m++) {
        int f = fam[m];
        bool t = (f >= 0 && f == f_water) || (f >= 0 && f == f_fx && any_nz(m, fx_cols)) ||
                 (f >= 0 && f == f_vl && any_nz(m, vl_cols));
        td[m] = t;
        n_timedep_materials += t;
    }
    const NpyArray& mi = B.stat("LOD_MATID");
    const int32_t* mid = mi.as<int32_t>();
    size_t n = mi.numel();
    tprefix_.assign(n + 1, 0);
    for (size_t i = 0; i < n; i++) {
        int m = mid[i];
        bool t = (m < 0 || m >= M) ? true : td[m];
        tprefix_[i + 1] = tprefix_[i] + (t ? 1 : 0);
    }
    has_ranges_ = B.has_array("sched/vis_ranges.npy");
    // GPU-culled bundles (no vis_ranges): per CLUSTER, does any level of it hold
    // a time-dependent face? (slot s = lv*C + c covers global face rows
    // [LOD_FACE0[lv] + level_begin[lv,c], +level_counts[lv,c]))
    if (!has_ranges_ && B.has_static("level_begin") && B.has_static("level_counts") &&
        B.has_static("centers_h") && B.has_static("radii") && B.m.contains("world") &&
        B.m["world"].contains("LOD_FACE0")) {
        const NpyArray& lb = B.stat("level_begin");
        const NpyArray& lc = B.stat("level_counts");
        int L = (int)lb.shape.at(0), C = (int)lb.shape.at(1);
        auto I = [](const NpyArray& a, size_t i) -> int64_t {
            return a.dtype == DType::I32 ? (int64_t)a.as<int32_t>()[i] : (int64_t)a.as<int64_t>()[i];
        };
        std::vector<int64_t> face0;
        for (auto& v : B.m["world"]["LOD_FACE0"]) face0.push_back(v.get<int64_t>());
        const NpyArray& ch = B.stat("centers_h");
        const NpyArray& rd = B.stat("radii");
        for (int c = 0; c < C; c++) {
            bool t = false;
            for (int lv = 0; lv < L && !t; lv++) {
                int64_t a = face0.at(lv) + I(lb, size_t(lv) * C + c), e = a + I(lc, size_t(lv) * C + c);
                if (a < 0 || e > (int64_t)tprefix_.size() - 1) t = true;
                else t = tprefix_[e] - tprefix_[a] > 0;
            }
            if (!t) continue;
            const float* cc = ch.as<float>() + 4 * size_t(c);
            td_clusters_.push_back({cc[0], cc[1], cc[2], cc[3], rd.as<float>()[c]});
        }
        cluster_test_ = true;
    }
}

bool SkipPlanner::chunk_timedep(int ci) {
    if (tprefix_.empty()) return true;
    const ChunkRec& c = B.chunks.at(ci);
    if (!has_ranges_) {
        if (!cluster_test_) return true;
        // conservative superset of cull_lod.comp's visibility: a time-dependent
        // cluster counts unless some plane puts its sphere outside by a margin
        // no float32 ordering difference can close (double, 1e-4 rel + abs)
        for (int f = c.f0; f < c.f1; f++) {
            float mf[16];
            memcpy(mf, B.frame_row("mvp", f), 64);
            double pl[6][4];
            for (int p = 0; p < 6; p++) {
                int k = p >> 1;
                double sg = (p & 1) ? -1.0 : 1.0;
                for (int j = 0; j < 4; j++) pl[p][j] = double(mf[12 + j]) + sg * double(mf[4 * k + j]);
            }
            for (auto& q : td_clusters_) {
                bool out = false;
                for (int p = 0; p < 6 && !out; p++) {
                    double n = std::sqrt(pl[p][0] * pl[p][0] + pl[p][1] * pl[p][1] + pl[p][2] * pl[p][2]);
                    n = std::max(n, 1e-9);
                    double d = (pl[p][0] * q[0] + pl[p][1] * q[1] + pl[p][2] * q[2] + pl[p][3] * q[3]) / n;
                    out = d < -double(q[4]) * (1.0 + 1e-4) - 1e-4;
                }
                if (!out) return true;
            }
        }
        return false;
    }
    const NpyArray& vr = B.sched("vis_ranges");
    for (int r = 0; r < c.range_count; r++) {
        const int32_t* rr = vr.as<int32_t>() + 2 * size_t(c.range_begin + r);
        int64_t a = rr[0], e = int64_t(rr[0]) + rr[1];
        if (a < 0 || e > (int64_t)tprefix_.size() - 1) return true;
        if (tprefix_[e] - tprefix_[a] > 0) return true;
    }
    return false;
}

bool SkipPlanner::rows_eq(const std::string& name, int fa, int fb, size_t bytes) {
    return memcmp(B.frame_row(name, fa), B.frame_row(name, fb), bytes) == 0;
}

bool SkipPlanner::world_dup(int ci, int prev) {
    if (prev < 0) return false;
    // --engine-exposure on (FIXES.md #15b): every world chunk advances its
    // agent's exposure controller (and the exposure enters the frame), so no
    // world chunk is a duplicate of the previous one
    if (B.as("engine_exposure", "off") == "on") return false;
    const ChunkRec& c = B.chunks.at(ci);
    const ChunkRec& p = B.chunks.at(prev);
    if (c.f1 - c.f0 != 1 || p.f1 - p.f0 != 1) return false;    // one-frame chunks only
    if (c.empty || p.empty) return false;
    int fa = c.f0, fb = p.f0;
    if (B.frame_val<int32_t>("agent", fa) != B.frame_val<int32_t>("agent", fb)) return false;
    if (!rows_eq("mvp", fa, fb, 64) || !rows_eq("eye", fa, fb, 12) || !rows_eq("fwd", fa, fb, 12) ||
        !rows_eq("sky_inv", fa, fb, 64))
        return false;
    if (has_ranges_) {
        if (c.range_count != p.range_count) return false;
        const NpyArray& vr = B.sched("vis_ranges");
        if (memcmp(vr.as<int32_t>() + 2 * size_t(c.range_begin), vr.as<int32_t>() + 2 * size_t(p.range_begin),
                   size_t(c.range_count) * 8) != 0)
            return false;
    } else {
        // GPU culling decides from mvp (compared above), the chunk's eye mean
        // and the call's einsum order (B >= 3 -> fma chain, cull_lod.comp)
        if (!B.has_array("sched/chunk_eye.npy")) return false;
        const float* ea = B.sched("chunk_eye").as<float>() + 3 * size_t(ci);
        const float* eb = B.sched("chunk_eye").as<float>() + 3 * size_t(prev);
        if (memcmp(ea, eb, 12) != 0) return false;
        if ((B.calls.at(c.call).n >= 3) != (B.calls.at(p.call).n >= 3)) return false;
        if (c.n_vis != p.n_vis || c.n_faces != p.n_faces) return false;   // exported per chunk
    }
    if (chunk_timedep(ci) && !rows_eq("tsec", fa, fb, 4)) return false;
    return true;
}

bool instance_outside(const float* m, float S, float x, float y, float z, const float* pb) {
    // world box: centre (y, z, x)*S, horizontal half-extent rh*S in both
    // horizontal axes, vertical [z+ymin, z+ymax]*S; inflated 1% + 1 cm
    float rh = pb[0], y0 = pb[1], y1 = pb[2];
    float pad = 0.01f * (rh + (y1 - y0)) + 0.01f / S;
    float lo[3] = {(y - rh - pad) * S, (z + y0 - pad) * S, (x - rh - pad) * S};
    float hi[3] = {(y + rh + pad) * S, (z + y1 + pad) * S, (x + rh + pad) * S};
    int out[6] = {0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 8; k++) {
        float p[3] = {(k & 1) ? hi[0] : lo[0], (k & 2) ? hi[1] : lo[1], (k & 4) ? hi[2] : lo[2]};
        float c[4];
        for (int r = 0; r < 4; r++) c[r] = m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
        out[0] += c[0] < -c[3]; out[1] += c[0] > c[3];
        out[2] += c[1] < -c[3]; out[3] += c[1] > c[3];
        out[4] += c[2] < -c[3]; out[5] += c[2] > c[3];
    }
    for (int i = 0; i < 6; i++) if (out[i] == 8) return true;
    return false;
}

}  // namespace vkrn
