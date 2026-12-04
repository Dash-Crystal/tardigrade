// C++ port of the GPU side of src/vk_render/passes_players.py (gpu_players),
// plus the vertex placement the bundle replaces the CPU side with:
//   placed vertices = pose + instance (export_bundle.player_vertices,
//   29_part.py:455-483 in float32 WITHOUT FMA -- this file is compiled with
//   -ffp-contract=off): r0 = a2*s + a0*c; r2 = a2*c - a0*s;
//   pos = ((r0+y)*S, (a1+z)*S, (r2+x)*S); nrm/tan = (r0, a1, r2); empty slots = 0.
// Draws of a call (sched/pm_draws) are in torch draw order (teams sorted, then
// weapons sorted). The one host decision of gpu_players (any_pm = counts.sum()
// > 0 after the draws) is made on the device: pm_composite is recorded with
// any_pm 0 and 1 and pm_select.comp picks (exact selection).
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

#include "anim_core.hpp"
#include "renderer.hpp"
#include "skip.hpp"

#if defined(__FP_FAST_FMAF) || defined(__FMA__)
// contraction must stay off for player_vertices (see CMakeLists: -ffp-contract=off)
#endif

namespace vkrn {

static const char* SLOTS[4] = {"colour", "mask", "normal", "ao"};
static const int SLOT_CH[4] = {3, 2, 2, 1};

struct MeshDev {
    Tensor uv, mot, pages, ptab;
    std::map<int, Tensor> tri;
    std::vector<int32_t> tri1;
    int nv = 0, ntri1 = 0, uvc = 2;
};

static std::map<int, MeshDev>& meshes() {
    static std::map<int, MeshDev> m;
    return m;
}

static MeshDev& mesh_for(Renderer& R, int bi) {
    auto& m = meshes()[bi];
    if (m.uv) return m;
    json meta = R.B.m["players"]["bundles"][bi];
    std::string key = "pm." + std::to_string(bi) + ".";
    auto up = [&](const std::string& rel, const std::string& k) {
        const NpyArray& a = R.B.array(rel);
        return R.stat_host(key + k, a.shape, a.dtype, a.data, a.nbytes);
    };
    m.uv = up(meta["uv"], "uv");
    m.mot = up(meta["mat_of_tri"], "mot");
    const NpyArray& tri = R.B.array(meta["tri"]);
    m.tri1.assign(tri.as<int32_t>(), tri.as<int32_t>() + tri.numel());
    m.ntri1 = (int)tri.dim(0);
    m.nv = meta.at("nv");
    m.uvc = (int)m.uv.dim(1);
    // Mesh(): flat pages, a[..., :SLOT_CH] per slot, tab [off, H, W, C]
    std::vector<float> flat;
    std::vector<int32_t> tab;
    for (auto& pg : meta["pages"]) {
        for (int s = 0; s < 4; s++) {
            json e = pg["dict"][SLOTS[s]];
            const NpyArray& a = R.B.array(e["array"]);
            int64_t Hh = a.dim(0), Ww = a.dim(1), C0 = a.shape.size() > 2 ? a.dim(2) : 1;
            int64_t C = std::min<int64_t>(SLOT_CH[s], C0);
            tab.insert(tab.end(), {(int32_t)flat.size(), (int32_t)Hh, (int32_t)Ww, (int32_t)C});
            for (int64_t p = 0; p < Hh * Ww; p++)
                for (int64_t c = 0; c < C; c++) flat.push_back(a.as<float>()[p * C0 + c]);
        }
    }
    if (flat.empty()) flat.push_back(0.f);
    if (tab.empty()) tab = {0, 1, 1, 1};
    m.pages = R.stat_host(key + "pages", {(int64_t)flat.size()}, DType::F32, flat.data(), flat.size() * 4);
    m.ptab = R.stat_host(key + "ptab", {(int64_t)tab.size()}, DType::I32, tab.data(), tab.size() * 4);
    return m;
}

static Tensor mesh_tri(Renderer& R, int bi, MeshDev& m, int ns) {
    auto it = m.tri.find(ns);
    if (it != m.tri.end()) return it->second;
    std::vector<int32_t> t(size_t(ns) * m.tri1.size());
    for (int s = 0; s < ns; s++)
        for (size_t i = 0; i < m.tri1.size(); i++) t[s * m.tri1.size() + i] = m.tri1[i] + s * m.nv;
    return m.tri[ns] = R.stat_host("pm." + std::to_string(bi) + ".tri" + std::to_string(ns),
                                   {(int64_t)ns * m.ntri1, 3}, DType::I32, t.data(), t.size() * 4);
}

// perf #5c (skip-work): an instance whose conservative box is outside frame f's
// frustum draws nothing, so it is treated as an absent slot (zero vertices on the
// host path, pid -1 on the device path -- both yield the same empty slot).
// Shared by place() and place_dev() so the cull is identical on both paths.
static bool pm_instance_culled(Renderer& R, const NpyArray& pose_pos, int pid, int nv, float S, int f,
                               float x, float y, float z) {
    if (!g_skip_pm_cull || nv <= 0) return false;
    static std::map<std::pair<const void*, int>, std::array<float, 3>> bounds;
    auto key = std::make_pair((const void*)&pose_pos, pid);
    auto it = bounds.find(key);
    if (it == bounds.end()) {
        const float* src = pose_pos.as<float>() + size_t(pid) * nv * 3;
        float rh2 = 0, y0 = 1e30f, y1 = -1e30f;
        for (int v = 0; v < nv; v++) {
            float a0 = src[v * 3], a1 = src[v * 3 + 1], a2 = src[v * 3 + 2];
            rh2 = std::max(rh2, a0 * a0 + a2 * a2);
            y0 = std::min(y0, a1); y1 = std::max(y1, a1);
        }
        it = bounds.emplace(key, std::array<float, 3>{std::sqrt(rh2), y0, y1}).first;
    }
    float mvp[16];
    memcpy(mvp, R.B.frame_row("mvp", f), 64);
    if (!instance_outside(mvp, S, x, y, z, it->second.data())) return false;
    g_pm_culled++;
    return true;
}

// export_bundle.player_vertices for one draw, frames [f0, f0+Bn)
static void place(Renderer& R, int d, int bi, int ns, int nv, int f0, int Bn, std::vector<float>* out) {
    auto& B = R.B;
    json meta = B.m["players"]["bundles"][bi];
    float S = (float)B.m["players"]["S"].get<double>();
    const char* what[3] = {"pos", "nrm", "tan"};
    const NpyArray* poses[3];
    for (int w = 0; w < 3; w++) poses[w] = &B.array(meta["poses"][what[w]]);
    const NpyArray& ii = B.sched("pm_inst_i");
    const NpyArray& iff = B.sched("pm_inst_f");
    size_t per = size_t(ns) * nv * 3;
    for (int w = 0; w < 3; w++) out[w].assign(per * Bn, 0.f);
    for (int b = 0; b < Bn; b++) {
        int ib = B.frame_val<int32_t>("pm_inst_begin", f0 + b), ic = B.frame_val<int32_t>("pm_inst_count", f0 + b);
        for (int r = ib; r < ib + ic; r++) {
            const int32_t* ri = ii.as<int32_t>() + size_t(r) * 6;
            if (ri[1] != d) continue;
            int slot = ri[2], pid = ri[3];
            const float* rf = iff.as<float>() + size_t(r) * 5;
            float c = rf[0], s = rf[1], x = rf[2], y = rf[3], z = rf[4];
            if (pm_instance_culled(R, *poses[0], pid, nv, S, f0 + b, x, y, z)) continue;
            for (int w = 0; w < 3; w++) {
                const float* src = poses[w]->as<float>() + size_t(pid) * nv * 3;
                float* o = out[w].data() + b * per + size_t(slot) * nv * 3;
                for (int v = 0; v < nv; v++) {
                    float a0 = src[v * 3], a1 = src[v * 3 + 1], a2 = src[v * 3 + 2];
                    float p0 = a2 * s, p1 = a0 * c;
                    float r0 = p0 + p1;
                    float q0 = a2 * c, q1 = a0 * s;
                    float r2 = q0 - q1;
                    if (w == 0) {
                        float t0 = r0 + y, t1 = a1 + z, t2 = r2 + x;
                        o[v * 3] = t0 * S; o[v * 3 + 1] = t1 * S; o[v * 3 + 2] = t2 * S;
                    } else {
                        o[v * 3] = r0; o[v * 3 + 1] = a1; o[v * 3 + 2] = r2;
                    }
                }
            }
        }
    }
}

// Device placement (pm_place.comp): the bundle's pose stacks are uploaded once
// (shared by every camera and tick); per draw only the (frame, slot) instance
// table -- pid, c, s, x, y, z -- goes up. Same float32 expressions, no FMA, as
// place() above, which stays as the reference (VKR_PM_HOST_PLACE=1).
static bool host_place() {
    static int v = -1;
    if (v < 0) { const char* e = getenv("VKR_PM_HOST_PLACE"); v = (e && *e && *e != '0') ? 1 : 0; }
    return v == 1;
}

static void place_dev(Renderer& R, int d, int bi, int ns, int nv, int f0, int Bn, const std::string& k,
                      Tensor out[3]) {
    auto& B = R.B;
    json meta = B.m["players"]["bundles"][bi];
    float S = (float)B.m["players"]["S"].get<double>();
    const char* what[3] = {"pos", "nrm", "tan"};
    Tensor pose[3];
    for (int w = 0; w < 3; w++) {
        const NpyArray& a = B.array(meta["poses"][what[w]]);
        pose[w] = R.stat_host("pm." + std::to_string(bi) + ".pose_" + what[w], {(int64_t)a.numel()},
                              DType::F32, a.data, a.nbytes);
    }
    const NpyArray& ii = B.sched("pm_inst_i");
    const NpyArray& iff = B.sched("pm_inst_f");
    std::vector<float> inst(size_t(Bn) * ns * 6, 0.f);
    const int32_t none = -1;
    for (size_t q = 0; q < size_t(Bn) * ns; q++) memcpy(&inst[q * 6], &none, 4);
    for (int b = 0; b < Bn; b++) {
        int ib = B.frame_val<int32_t>("pm_inst_begin", f0 + b), ic = B.frame_val<int32_t>("pm_inst_count", f0 + b);
        for (int r = ib; r < ib + ic; r++) {
            const int32_t* ri = ii.as<int32_t>() + size_t(r) * 6;
            if (ri[1] != d) continue;
            size_t q = size_t(b) * ns + size_t(ri[2]);
            int32_t pid = ri[3];
            const float* rf = iff.as<float>() + size_t(r) * 5;
            if (pm_instance_culled(R, B.array(meta["poses"]["pos"]), pid, nv, S, f0 + b, rf[2], rf[3], rf[4]))
                continue;                       // stays pid -1 = absent slot, as on the host path
            memcpy(&inst[q * 6], &pid, 4);
            memcpy(&inst[q * 6 + 1], iff.as<float>() + size_t(r) * 5, 20);
        }
    }
    Tensor ib = R.upload_vec(k + ".inst", {(int64_t)Bn * ns, 6}, DType::F32, inst);
    uint64_t n = uint64_t(Bn) * ns * nv;
    const char* key[3] = {".posw", ".nrmw", ".tanw"};
    for (int w = 0; w < 3; w++) {
        out[w] = R.scratch(k + key[w], {Bn, (int64_t)ns * nv, 3});
        R.run("pm_place", groups(n), {pose[w], ib, out[w]},
              Push().u(n).u(nv).u(ns).u(w == 0 ? 0 : 1).f(S));
    }
}

// ---------------------------------------------------------------------------
// GPU skinning (players.mode == "gpu-skin"): the bundle carries, per unique
// (clip, t), the local bones torch sampled; this pass composes them, builds the
// bone palette / socket transforms (anim_core.hpp, float64, numpy's op order)
// and poses every vertex on the device (shaders/pm_skin.comp, float64) into a
// per-draw pose stack whose slot 0 is the bundle's base pose. pm_place.comp
// then places exactly as it places the CPU pose stacks.
// ---------------------------------------------------------------------------
static bool gpu_skin(const Bundle& B) {
    auto it = B.m["players"].find("mode");
    return it != B.m["players"].end() && *it == "gpu-skin";
}

struct SkinDev {
    bool ready = false, team = true;
    int nv = 0, K = 1, npal = 0, nparts = 0;
    Tensor loc, nrm, tan, bone, wgt, dead, base[3];
    const NpyArray *bind_t = nullptr, *bind_q = nullptr, *maps = nullptr, *root_bind = nullptr;
    std::vector<int> part_sock;          // index into players.anims.sockets
    std::vector<double> rmax;            // per palette bone (team) / part (weapon); -1 = unused
    double maxw = 1.0, dead_r = 0.0;
};

static std::map<int, SkinDev>& skins() {
    static std::map<int, SkinDev> m;
    return m;
}

static SkinDev& skin_for(Renderer& R, int bi) {
    SkinDev& d = skins()[bi];
    if (d.ready) return d;
    auto& B = R.B;
    json meta = B.m["players"]["bundles"][bi];
    json A = meta.at("anim");
    std::string key = "pm.skin." + std::to_string(bi) + ".";
    auto up = [&](const std::string& rel, const std::string& k, DType dt) {
        const NpyArray& a = B.array(rel);
        return R.stat_host(key + k, a.shape, dt, a.data, a.nbytes);
    };
    d.team = meta.at("kind") == "team";
    d.nv = meta.at("nv");
    d.loc = up(A["loc"], "loc", DType::F32);
    d.nrm = up(A["nrm_src"], "nrm", DType::F32);
    d.tan = up(A["tan_src"], "tan", DType::F32);
    const char* what[3] = {"pos", "nrm", "tan"};
    for (int w = 0; w < 3; w++) {
        const NpyArray& a = B.array(meta["poses"][what[w]]);
        d.base[w] = R.stat_host(key + "base_" + what[w], {(int64_t)a.numel()}, DType::F32, a.data, a.nbytes);
    }
    const NpyArray& L = B.array(A["loc"]);
    auto vlen = [&](int v) {
        const float* p = L.as<float>() + size_t(v) * 3;
        return std::sqrt(double(p[0]) * p[0] + double(p[1]) * p[1] + double(p[2]) * p[2]);
    };
    if (d.team) {
        d.K = A.at("K");
        d.npal = A.at("npal");
        d.bone = up(A["index"], "bone", DType::I32);
        d.wgt = up(A["weight"], "wgt", DType::F32);
        d.dead = up(A["dead"], "dead", DType::I32);
        d.bind_t = &B.array(A["bind_t"]);
        d.bind_q = &B.array(A["bind_q"]);
        d.maps = &B.array(A["maps"]);
        // conservative pose bound (the off-frustum cull): a posed vertex is
        // sum_k w_k (R_k loc + t_k), so |p| <= sum_k |w_k| * max_k (|loc| + |t_k|)
        const NpyArray& I = B.array(A["index"]);
        const NpyArray& Wt = B.array(A["weight"]);
        const NpyArray& Dd = B.array(A["dead"]);
        d.rmax.assign(d.npal, -1.0);
        for (int v = 0; v < d.nv; v++) {
            double r = vlen(v);
            if (Dd.as<int32_t>()[v]) { d.dead_r = std::max(d.dead_r, r); continue; }
            double sw = 0;
            for (int k = 0; k < d.K; k++) {
                int b = I.as<int32_t>()[size_t(v) * d.K + k];
                float w = Wt.as<float>()[size_t(v) * d.K + k];
                sw += std::fabs(double(w));
                if (b >= 0 && b < d.npal) d.rmax[b] = std::max(d.rmax[b], r);
            }
            d.maxw = std::max(d.maxw, sw);
        }
    } else {
        d.bone = up(A["part"], "part", DType::I32);
        std::vector<float> z(1, 0.f);
        d.wgt = R.stat_host(key + "wgt0", {1}, DType::F32, z.data(), 4);
        d.dead = R.stat_host(key + "dead0", {1}, DType::I32, z.data(), 4);
        d.root_bind = &B.array(A["root_bind"]);
        d.nparts = (int)d.root_bind->dim(0);
        d.npal = d.nparts;
        auto socks = B.m["players"]["anims"]["sockets"];
        for (auto& sn : A["sockets"]) {
            int ix = -1;
            for (size_t j = 0; j < socks.size(); j++) if (socks[j] == sn) ix = (int)j;
            if (ix < 0) throw std::runtime_error("REFUSED: gpu-skin: weapon socket not in players.anims.sockets");
            d.part_sock.push_back(ix);
        }
        const NpyArray& P = B.array(A["part"]);
        d.rmax.assign(d.nparts, -1.0);
        for (int v = 0; v < d.nv; v++) {
            int p = P.as<int32_t>()[v];
            if (p >= 0 && p < d.nparts) d.rmax[p] = std::max(d.rmax[p], vlen(v));
        }
    }
    d.ready = true;
    return d;
}

struct AnimTabs {
    const NpyArray *par, *poff, *csock, *aclip, *aoff, *at, *aq;
};
static AnimTabs anim_tabs(Bundle& B) {
    json A = B.m["players"]["anims"];
    return {&B.array(A["clip_parents"]), &B.array(A["clip_poff"]), &B.array(A["clip_sock"]),
            &B.array(A["anim_clip"]), &B.array(A["anim_off"]), &B.array(A["anim_t"]), &B.array(A["anim_q"])};
}

// model-space bones of one anim (compose of the sampled local bones), cached per call
struct Posed { std::vector<double> mt, mq; int clip = 0; };
static Posed& posed(Bundle& B, std::map<int, Posed>& cache, int aid) {
    auto it = cache.find(aid);
    if (it != cache.end()) return it->second;
    AnimTabs T = anim_tabs(B);
    int ci = T.aclip->as<int32_t>()[aid];
    int p0 = T.poff->as<int32_t>()[ci], p1 = T.poff->as<int32_t>()[ci + 1];
    std::vector<int32_t> parents(T.par->as<int32_t>() + p0, T.par->as<int32_t>() + p1);
    int o = T.aoff->as<int32_t>()[aid];
    Posed& P = cache[aid];
    P.clip = ci;
    anim::compose(parents, T.at->as<float>() + size_t(o) * 3, T.aq->as<float>() + size_t(o) * 4, P.mt, P.mq);
    return P;
}

// the per-draw pose stack: slot 0 = base, slot u + 1 = anim aids[u]
static void place_skin(Renderer& R, int d, int bi, int ns, int nv, int f0, int Bn, const std::string& k,
                       std::map<int, Posed>& cache, Tensor out[3]) {
    auto& B = R.B;
    SkinDev& sk = skin_for(R, bi);
    json meta = B.m["players"]["bundles"][bi];
    float S = (float)B.m["players"]["S"].get<double>();
    const NpyArray& ii = B.sched("pm_inst_i");
    const NpyArray& iff = B.sched("pm_inst_f");
    AnimTabs T = anim_tabs(B);
    // palette + bound of an anim (host, float64)
    std::map<int, std::pair<std::vector<double>, float>> prep;
    auto prepare = [&](int aid) -> std::pair<std::vector<double>, float>& {
        auto it = prep.find(aid);
        if (it != prep.end()) return it->second;
        Posed& P = posed(B, cache, aid);
        std::vector<double> dst(size_t(sk.npal) * 8, 0.0);
        double r = 0;
        if (sk.team) {
            std::vector<int32_t> map(sk.maps->as<int32_t>() + size_t(P.clip) * sk.npal,
                                     sk.maps->as<int32_t>() + size_t(P.clip + 1) * sk.npal);
            std::vector<double> xq(size_t(sk.npal) * 4), xt(size_t(sk.npal) * 3);
            anim::palette(map, sk.bind_t->as<float>(), sk.bind_q->as<float>(), P.mt, P.mq, xq.data(), xt.data());
            for (int b = 0; b < sk.npal; b++) {
                for (int j = 0; j < 4; j++) dst[b * 8 + j] = xq[b * 4 + j];
                for (int j = 0; j < 3; j++) dst[b * 8 + 4 + j] = xt[b * 3 + j];
                if (sk.rmax[b] >= 0) {
                    double tl = std::sqrt(xt[b * 3] * xt[b * 3] + xt[b * 3 + 1] * xt[b * 3 + 1] +
                                          xt[b * 3 + 2] * xt[b * 3 + 2]);
                    r = std::max(r, sk.rmax[b] + tl);
                }
            }
            r = std::max(r * sk.maxw, sk.dead_r);
        } else {
            for (int p = 0; p < sk.nparts; p++) {
                int tr = T.csock->as<int32_t>()[size_t(P.clip) * 3 + sk.part_sock[p]];
                if (tr < 0) throw std::runtime_error("REFUSED: gpu-skin: weapon anim without its socket track");
                const float* rb = sk.root_bind->as<float>() + size_t(p) * 7;
                double xq[4], xt[3];
                anim::socket_xform(&P.mq[size_t(tr) * 4], &P.mt[size_t(tr) * 3], rb, rb + 3, xq, xt);
                for (int j = 0; j < 4; j++) dst[p * 8 + j] = xq[j];
                for (int j = 0; j < 3; j++) dst[p * 8 + 4 + j] = xt[j];
                if (sk.rmax[p] >= 0)
                    r = std::max(r, sk.rmax[p] + std::sqrt(xt[0] * xt[0] + xt[1] * xt[1] + xt[2] * xt[2]));
            }
        }
        // rounded outward, so the cull stays conservative
        float rf = (float)(r * (1.0 + 1e-6) + 1e-3);
        return prep[aid] = {std::move(dst), rf};
    };
    std::map<int, int> local;                      // anim id -> stack slot (>= 1)
    std::vector<int> aids;
    std::vector<double> pal;                       // (U, npal, 8)
    std::vector<float> inst(size_t(Bn) * ns * 6, 0.f);
    const int32_t none = -1;
    for (size_t q = 0; q < size_t(Bn) * ns; q++) memcpy(&inst[q * 6], &none, 4);
    for (int b = 0; b < Bn; b++) {
        int ib = B.frame_val<int32_t>("pm_inst_begin", f0 + b), ic = B.frame_val<int32_t>("pm_inst_count", f0 + b);
        for (int r = ib; r < ib + ic; r++) {
            const int32_t* ri = ii.as<int32_t>() + size_t(r) * 6;
            if (ri[1] != d) continue;
            size_t q = size_t(b) * ns + size_t(ri[2]);
            const float* rf = iff.as<float>() + size_t(r) * 5;
            int32_t sl = 0;
            if (ri[3] == 0) {
                // base pose: the team's bind (its posed bound); a weapon's zeros never draw
                if (sk.team && pm_instance_culled(R, B.array(meta["poses"]["pos"]), 0, nv, S, f0 + b,
                                                  rf[2], rf[3], rf[4]))
                    continue;
            } else {
                int aid = ri[3] - 1;
                auto& pr = prepare(aid);
                if (g_skip_pm_cull && nv > 0) {
                    float mvp[16], pb[3] = {pr.second, -pr.second, pr.second};
                    memcpy(mvp, B.frame_row("mvp", f0 + b), 64);
                    if (instance_outside(mvp, S, rf[2], rf[3], rf[4], pb)) { g_pm_culled++; continue; }
                }
                auto it = local.find(aid);
                if (it == local.end()) {
                    // an anim whose every instance is culled is never skinned
                    sl = (int)aids.size() + 1;
                    local[aid] = sl;
                    aids.push_back(aid);
                    pal.insert(pal.end(), pr.first.begin(), pr.first.end());
                } else {
                    sl = it->second;
                }
            }
            memcpy(&inst[q * 6], &sl, 4);
            memcpy(&inst[q * 6 + 1], rf, 20);
        }
    }
    int U = (int)aids.size();
    const char* key[3] = {".stackP", ".stackN", ".stackT"};
    Tensor stack[3];
    for (int w = 0; w < 3; w++) {
        stack[w] = R.scratch(k + key[w], {(int64_t)(U + 1) * nv * 3});
        R.cl->hold(sk.base[w].buf);
        R.cl->hold(stack[w].buf);
        R.cl->copy(*sk.base[w].buf, 0, *stack[w].buf, 0, size_t(nv) * 3 * 4);
    }
    if (U > 0) {
        Tensor tpal = R.upload_vec(k + ".pal", {(int64_t)pal.size() * 2}, DType::U32, pal);
        R.run("pm_skin", groups(uint64_t(U) * nv),
              {sk.loc, sk.nrm, sk.tan, sk.bone, sk.wgt, sk.dead, tpal, stack[0], stack[1], stack[2]},
              Push().u(nv).u(sk.K).u(sk.npal).u(U).u(sk.team ? 0 : 1));
    }
    Tensor ib = R.upload_vec(k + ".inst", {(int64_t)Bn * ns, 6}, DType::F32, inst);
    uint64_t n = uint64_t(Bn) * ns * nv;
    const char* ok[3] = {".posw", ".nrmw", ".tanw"};
    for (int w = 0; w < 3; w++) {
        out[w] = R.scratch(k + ok[w], {Bn, (int64_t)ns * nv, 3});
        R.run("pm_place", groups(n), {stack[w], ib, out[w]}, Push().u(n).u(nv).u(ns).u(w == 0 ? 0 : 1).f(S));
    }
    if (std::getenv("VKR_SKIN_DUMP") && R.checking()) {
        // verification (tools/skin_check.py): the per-draw stack and the anim id of each slot
        std::vector<int32_t> ids{-1};
        ids.insert(ids.end(), aids.begin(), aids.end());
        std::string tag = "c" + std::to_string(R.chunk_index) + "_d" + std::to_string(d);
        R.rec("pm_skin_aids_" + tag, R.upload_vec(k + ".aids", {(int64_t)ids.size()}, DType::I32, ids), true);
        R.rec("pm_skin_P_" + tag, stack[0], true);
        R.rec("pm_skin_N_" + tag, stack[1], true);
        R.rec("pm_skin_T_" + tag, stack[2], true);
    }
}

static void pass_playermodels(Renderer& R, St& st) {
    auto& a = R.B;
    if (a.truthy("viewmodel"))
        throw std::runtime_error("REFUSED: --backend vulkan: the viewmodel pass is not ported");
    if (a.ai("supersample", 1) > 1)
        throw std::runtime_error("REFUSED: --backend vulkan playermodels: --supersample > 1 is not ported");
    int Bn = st.B, H = a.H, W = a.W;
    uint64_t N = uint64_t(Bn) * H * W;
    Tensor world = st.need("post_encode_u8", "playermodels");
    int Ho = (int)world.dim(1), Wo = (int)world.dim(2);
    Tensor mvp = st.need("mvp", "playermodels"), eye = st.need("eye", "playermodels");
    Tensor zin = st.need("zfc", "playermodels");
    Tensor zbuf = R.scratch("pm.zbuf", {Bn, H, W}), matpix = R.scratch("pm.matpix", {Bn, H, W}, DType::I32);
    Tensor uvp = R.scratch("pm.uvp", {Bn, H, W, 2}), wposp = R.scratch("pm.wposp", {Bn, H, W, 3});
    Tensor nrmp = R.scratch("pm.nrmp", {Bn, H, W, 3}), tanp = R.scratch("pm.tanp", {Bn, H, W, 3});
    Tensor viewp = R.scratch("pm.viewp", {Bn, H, W, 3});
    Tensor acc_rgb = R.zeros("pm.acc_rgb", {Bn, H, W, 3}), acc_a = R.zeros("pm.acc_a", {Bn, H, W});
    bool has_vol = a.has_static("VOL");
    Tensor vol;
    int vd = 0, vh = 0, vw = 0;
    std::vector<float> lo(3, 0.f);
    float vinv = 0.f;
    if (has_vol) {
        vol = R.stat("VOL");
        vd = (int)vol.dim(2); vh = (int)vol.dim(3); vw = (int)vol.dim(4);
        auto l = a.gv("VOL_LO");
        for (int i = 0; i < 3; i++) lo[i] = (float)l.at(i);
        vinv = (float)a.gf("VOL_INV", 0);
    } else {
        std::vector<float> z(1, 0.f);
        vol = R.stat_host("pm.vol0", {1}, DType::F32, z.data(), 4);
    }
    std::vector<float> flash(Bn, 0.f);
    for (int i = 0; i < Bn; i++) flash[i] = a.frame_val<float>("flash", st.c0 + i);
    bool any_flash = false;
    for (float f : flash) any_flash |= f > 0.f;
    Tensor b_flash = R.upload_vec("pm.flash", {Bn}, DType::F32, flash);
    auto sd = a.gv("sun_dir"), sc = a.gv("SUN_COLOR"), sa = a.gv("SUN_AMBIENT");
    Push shade;
    shade.f(sd[0]).f(sd[1]).f(sd[2]).f(0.0).f(sc[0]).f(sc[1]).f(sc[2]).f(0.0)
        .f(sa[0]).f(sa[1]).f(sa[2]).f(0.0).f(lo[0]).f(lo[1]).f(lo[2]).f(vinv)
        .u(N).i(a.ai("shader_quality", 0)).u(has_vol ? 1 : 0).i(vd).i(vh).i(vw)
        .u(1);   // has_atten: the world's sun shadow at each player pixel (FIXES.md #6)
    Tensor atten = R.scratch("pm.atten", {Bn, H, W});
    std::vector<Tensor> counts;
    Tensor zcur = zin;
    const CallInfo& call = a.calls.at(st.call);
    std::map<int, Posed> anim_cache;
    for (int d = call.draw_begin; d < call.draw_begin + call.draw_count; d++) {
        const DrawRec& dr = a.draws.at(d);
        int ns = dr.nslots;
        if (ns == 0) continue;
        MeshDev& m = mesh_for(R, dr.bundle);
        uint32_t V = uint32_t(ns) * m.nv;
        std::string k = "pm.d" + std::to_string(d - call.draw_begin);
        Tensor pos, nrm, tan;
        if (gpu_skin(a)) {
            if (host_place())
                throw std::runtime_error("REFUSED: VKR_PM_HOST_PLACE needs a bundle with CPU pose stacks "
                                         "(export with --export-pose-stacks)");
            Tensor o[3];
            place_skin(R, d, dr.bundle, ns, m.nv, st.c0, Bn, k, anim_cache, o);
            pos = o[0]; nrm = o[1]; tan = o[2];
        } else if (host_place()) {
            std::vector<float> pv[3];
            place(R, d, dr.bundle, ns, m.nv, st.c0, Bn, pv);
            pos = R.upload_vec(k + ".posw", {Bn, (int64_t)V, 3}, DType::F32, pv[0]);
            nrm = R.upload_vec(k + ".nrmw", {Bn, (int64_t)V, 3}, DType::F32, pv[1]);
            tan = R.upload_vec(k + ".tanw", {Bn, (int64_t)V, 3}, DType::F32, pv[2]);
        } else {
            Tensor o[3];
            place_dev(R, d, dr.bundle, ns, m.nv, st.c0, Bn, k, o);
            pos = o[0]; nrm = o[1]; tan = o[2];
        }
        Tensor tri = mesh_tri(R, dr.bundle, m, ns);
        Tensor cnt = R.zeros(k + ".cnt", {Bn, ns}, DType::U32);
        Tensor clip = R.scratch(k + ".clip", {Bn, (int64_t)V, 4});
        R.run("pm_clip", groups(uint64_t(Bn) * V), {pos, mvp, clip}, Push().u(V).u(Bn));
        Tensor rast = R.scratch(k + ".rast", {Bn, H, W, 4});
        R.raster(clip, tri, Bn, V, (uint32_t)tri.dim(0), H, W, rast);
        R.run("pm_resolve", groups(N),
              {rast, pos, nrm, tan, m.uv, tri, m.mot, eye, zcur, zbuf, matpix, uvp, wposp, nrmp, tanp,
               viewp, cnt},
              Push().u(N).u(uint64_t(H) * W).u(V).u(m.nv).u(m.ntri1).u(ns).u(m.uvc));
        zcur = zbuf;
        // same lookup as the world (csm_shadow_into); no cascades -> atten = 1
        csm_shadow_into(R, wposp, eye, H, W, N, atten);
        R.run("vm_gt_shade", groups(N),
              {matpix, uvp, nrmp, tanp, viewp, wposp, m.pages, m.ptab, vol, acc_rgb, acc_a, atten},
              shade);
        R.rec("pm_csm_" + std::string(a.m["players"]["bundles"][dr.bundle]["name"]), atten, true);
        counts.push_back(cnt);
        std::string name = a.m["players"]["bundles"][dr.bundle]["name"];
        R.rec("pm_cnt_" + name, cnt, true);
        R.rec("pm_posw_" + name, pos, true);
    }
    int resize = (H != Ho || W != Wo) ? 1 : 0;
    // FIXES.md #8: players encode through the world's post-chain table when
    // the bundle carries it (pm_composite.comp use_lut 2), else encode_pow22.
    bool has_tone = R.B.has_static("TONE_LUT_F");
    Tensor tlut = has_tone ? R.stat("TONE_LUT_F") : R.dummy();
    uint32_t tmode = has_tone ? 2u : 0u;
    if (engine_exposure_on(R)) {
        // FIXES.md #15b: the layer through engine_post.comp (store first) with
        // each row's world exposure; pm_composite reads it in use_lut 3
        std::vector<float> ev(Bn);
        for (int i = 0; i < Bn; i++) ev[i] = engine_row_exposure(st.frame_at(i));
        Tensor eb = R.upload_vec("pm.ae_e", {Bn}, DType::F32, ev);
        tlut = R.scratch("pm.engine_layer", {Bn, H, W, 3});
        engine_post(R, "pm", acc_rgb, eb, Bn, H, W, true, Tensor{}, tlut);
        tmode = 3u;
    }
    auto comp = [&](const std::string& key, uint32_t any_pm) {
        Tensor out = R.scratch(key, {Bn, Ho, Wo, 3}, DType::U8);
        R.run("pm_composite", groups(uint64_t(Bn) * Ho * Wo), {world, acc_rgb, acc_a, b_flash, out, tlut},
              Push().u(Bn).u(Ho).u(Wo).u(H).u(W).u(any_pm).u(any_flash ? 1 : 0).u(resize)
                  .f((float)H / (float)Ho).f((float)W / (float)Wo).u(tmode));
        return out;
    };
    Tensor out;
    if (counts.empty()) {
        out = comp("pm.out", 0);
    } else {
        Tensor o0 = comp("pm.out0", 0), o1 = comp("pm.out1", 1);
        size_t nc = 0;
        for (auto& c : counts) nc += c.numel();
        Tensor allc = R.scratch("pm.cnt_all", {(int64_t)nc}, DType::U32);
        size_t off = 0;
        for (auto& c : counts) { R.cl->hold(c.buf); R.cl->copy(*c.buf, 0, *allc.buf, off, c.nbytes()); off += c.nbytes(); }
        out = R.scratch("pm.out", {Bn, Ho, Wo, 3}, DType::U8);
        if (out.nbytes() % 4) throw std::runtime_error("pm_select needs the frame byte size % 4 == 0");
        uint64_t nw = out.nbytes() / 4;
        R.run("pm_select", groups(nw), {o0, o1, allc, out}, Push().u(nw).u(nc));
    }
    st.t["pre_blur_u8"] = out;
}

void register_players(PassReg& r) { r.fns["playermodels"] = pass_playermodels; }

}  // namespace vkrn
