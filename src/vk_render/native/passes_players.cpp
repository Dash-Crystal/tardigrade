// C++ port of the GPU side of src/vk_render/passes_players.py (gpu_players).
// The CPU side (entity selection, clip choice, skinning, placement, flash
// alpha) is exported per frame by the bundle exporter:
//   frame_arrays pm_<team>_posw / _nrmw / _tanw  (F, NSmax*nv, 3) f32
//                pm_<team>_nslots                (F,) i32   entities of that team in the frame
//                pm_flash                        (F,) f32   whiteout alpha
// nslots of a batch = max over its frames (torch: max(len(s) for s in sel)).
// The one host decision of gpu_players (any_pm = counts.sum() > 0 after the
// draws) is made on the device: pm_composite is recorded with any_pm 0 and 1
// and pm_select.comp picks (exact selection).
#include "renderer.hpp"

namespace vkrn {

struct MeshDev {
    Tensor uv, mot, pages, ptab;
    std::map<int, Tensor> tri;     // per nslots
    std::vector<int32_t> tri1;
    int nv = 0, ntri1 = 0, uvc = 2;
};

static std::map<std::string, MeshDev>& meshes() {
    static std::map<std::string, MeshDev> m;
    return m;
}

static MeshDev& mesh_for(Renderer& R, const TeamInfo& t) {
    auto& m = meshes()[t.key];
    if (m.uv) return m;
    auto up = [&](const std::string& n) {
        NpyArray a = R.B.team_arr(t, n);
        return R.stat_host("pm." + t.key + "." + n, a.shape, a.dtype, a.data, a.nbytes);
    };
    m.uv = up("uv");
    m.mot = up("mat_of_tri");
    m.pages = up("pages");
    m.ptab = up("ptab");
    NpyArray tri = R.B.team_arr(t, "tri");
    m.tri1.assign(tri.as<int32_t>(), tri.as<int32_t>() + tri.numel());
    m.nv = t.nv; m.ntri1 = (int)tri.dim(0); m.uvc = (int)m.uv.dim(1);
    return m;
}

static Tensor mesh_tri(Renderer& R, const std::string& key, MeshDev& m, int ns) {
    auto it = m.tri.find(ns);
    if (it != m.tri.end()) return it->second;
    std::vector<int32_t> t(size_t(ns) * m.tri1.size());
    for (int s = 0; s < ns; s++)
        for (size_t i = 0; i < m.tri1.size(); i++) t[s * m.tri1.size() + i] = m.tri1[i] + s * m.nv;
    return m.tri[ns] = R.stat_host("pm." + key + ".tri" + std::to_string(ns),
                                   {(int64_t)ns * m.ntri1, 3}, DType::I32, t.data(), t.size() * 4);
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
    bool has_vol = R.has_stat("VOL");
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
    if (a.has_frame("pm_flash"))
        for (int i = 0; i < Bn; i++) memcpy(&flash[i], a.frame_row("pm_flash", st.c0 + i), 4);
    bool any_flash = false;
    for (float f : flash) any_flash |= f > 0.f;
    Tensor b_flash = R.upload_vec("pm.flash", {Bn}, DType::F32, flash);
    auto sd = a.gv("sun_dir"), sc = a.gv("SUN_COLOR"), sa = a.gv("SUN_AMBIENT");
    Push shade;
    shade.f(sd[0]).f(sd[1]).f(sd[2]).f(0.0).f(sc[0]).f(sc[1]).f(sc[2]).f(0.0)
        .f(sa[0]).f(sa[1]).f(sa[2]).f(0.0).f(lo[0]).f(lo[1]).f(lo[2]).f(vinv)
        .u(N).i(a.ai("shader_quality", 0)).u(has_vol ? 1 : 0).i(vd).i(vh).i(vw);
    // draws in torch order: teams sorted (the exporter lists them sorted), only
    // teams with entities in this batch
    std::vector<Tensor> counts;
    Tensor zcur = zin;
    bool any_draw = a.truthy("playermodels");
    for (auto& t : (any_draw ? R.B.teams : std::vector<TeamInfo>{})) {
        int ns = 0;
        for (int i = 0; i < Bn; i++) {
            int32_t v;
            memcpy(&v, a.frame_row("pm_" + t.key + "_nslots", st.c0 + i), 4);
            ns = std::max(ns, (int)v);
        }
        if (ns == 0) continue;
        MeshDev& m = mesh_for(R, t);
        uint32_t V = uint32_t(ns) * m.nv;
        auto rows = [&](const std::string& n) {
            const NpyArray& fa = a.frame_arr("pm_" + t.key + "_" + n);
            size_t vb = size_t(V) * 12;
            if (fa.row_bytes() < vb) throw std::runtime_error("pm frame array too small: " + n);
            std::vector<uint8_t> buf(size_t(Bn) * vb);
            for (int i = 0; i < Bn; i++) memcpy(&buf[i * vb], a.frame_row("pm_" + t.key + "_" + n, st.c0 + i), vb);
            return R.upload("pm." + t.key + "." + n, {Bn, (int64_t)V, 3}, DType::F32, buf.data());
        };
        Tensor pos = rows("posw"), nrm = rows("nrmw"), tan = rows("tanw");
        Tensor tri = mesh_tri(R, t.key, m, ns);
        Tensor cnt = R.zeros("pm." + t.key + ".cnt", {Bn, ns}, DType::U32);
        Tensor clip = R.scratch("pm." + t.key + ".clip", {Bn, (int64_t)V, 4});
        R.run("pm_clip", groups(uint64_t(Bn) * V), {pos, mvp, clip}, Push().u(V).u(Bn));
        Tensor rast = R.scratch("pm." + t.key + ".rast", {Bn, H, W, 4});
        R.raster(clip, tri, Bn, V, (uint32_t)tri.dim(0), H, W, rast);
        R.run("pm_resolve", groups(N),
              {rast, pos, nrm, tan, m.uv, tri, m.mot, eye, zcur, zbuf, matpix, uvp, wposp, nrmp, tanp,
               viewp, cnt},
              Push().u(N).u(uint64_t(H) * W).u(V).u(m.nv).u(m.ntri1).u(ns).u(m.uvc));
        zcur = zbuf;
        R.run("vm_gt_shade", groups(N),
              {matpix, uvp, nrmp, tanp, viewp, wposp, m.pages, m.ptab, vol, acc_rgb, acc_a}, shade);
        counts.push_back(cnt);
        R.rec("pm_cnt_" + t.key, cnt, true);
    }
    int resize = (H != Ho || W != Wo) ? 1 : 0;
    auto comp = [&](const std::string& key, uint32_t any_pm) {
        Tensor out = R.scratch(key, {Bn, Ho, Wo, 3}, DType::U8);
        R.run("pm_composite", groups(uint64_t(Bn) * Ho * Wo), {world, acc_rgb, acc_a, b_flash, out},
              Push().u(Bn).u(Ho).u(Wo).u(H).u(W).u(any_pm).u(any_flash ? 1 : 0).u(resize)
                  .f((float)H / (float)Ho).f((float)W / (float)Wo));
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
        for (auto& c : counts) { R.cl->copy(*c.buf, 0, *allc.buf, off, c.nbytes()); off += c.nbytes(); }
        out = R.scratch("pm.out", {Bn, Ho, Wo, 3}, DType::U8);
        if (out.nbytes() % 4) throw std::runtime_error("pm_select needs the frame byte size % 4 == 0");
        uint64_t nw = out.nbytes() / 4;
        R.run("pm_select", groups(nw), {o0, o1, allc, out}, Push().u(nw).u(nc));
    }
    st.t["pre_blur_u8"] = out;
    R.rec("pre_blur_u8_pm", out);
}

void register_players(PassReg& r) { r.fns["playermodels"] = pass_playermodels; }

}  // namespace vkrn
