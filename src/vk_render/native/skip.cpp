#include "skip.hpp"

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
}

bool SkipPlanner::chunk_timedep(int ci) {
    if (tprefix_.empty()) return true;
    const ChunkRec& c = B.chunks.at(ci);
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
    const ChunkRec& c = B.chunks.at(ci);
    const ChunkRec& p = B.chunks.at(prev);
    if (c.f1 - c.f0 != 1 || p.f1 - p.f0 != 1) return false;    // one-frame chunks only
    if (c.empty || p.empty) return false;
    int fa = c.f0, fb = p.f0;
    if (B.frame_val<int32_t>("agent", fa) != B.frame_val<int32_t>("agent", fb)) return false;
    if (!rows_eq("mvp", fa, fb, 64) || !rows_eq("eye", fa, fb, 12) || !rows_eq("fwd", fa, fb, 12) ||
        !rows_eq("sky_inv", fa, fb, 64))
        return false;
    if (c.range_count != p.range_count) return false;
    const NpyArray& vr = B.sched("vis_ranges");
    if (memcmp(vr.as<int32_t>() + 2 * size_t(c.range_begin), vr.as<int32_t>() + 2 * size_t(p.range_begin),
               size_t(c.range_count) * 8) != 0)
        return false;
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
