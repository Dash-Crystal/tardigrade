// C++ port of src/vk_render/passes_light.py (the `_Passes` methods and the k_*
// wrappers they call), in VK_PASSES order.
#include <cmath>
#include <functional>

#include "renderer.hpp"

namespace vkrn {

static constexpr double PI = 3.141592653589793;

static std::vector<int64_t> d3(const St& st) { return {st.B, st.H, st.W}; }
static std::vector<int64_t> d4(const St& st, int64_t c) { return {st.B, st.H, st.W, c}; }
static uint64_t npx(const St& st) { return uint64_t(st.B) * st.H * st.W; }

// _dims(st): from fg (or fg_o)
static void dims(St& st) {
    Tensor fg = st.has("fg") ? st.t["fg"] : st.need("fg_o", "light");
    st.B = (int)fg.dim(0); st.H = (int)fg.dim(1); st.W = (int)fg.dim(2);
}

static void put(Renderer& R, St& st, const std::string& n, Tensor t, std::vector<int64_t> shape = {}) {
    if (!shape.empty()) t = t.view(shape);
    st.t[n] = t;
    R.rec(n, t);
}

// ------------------------------------------------------------------ lightmap_uv
static void lightmap_uv(Renderer& R, St& st) {
    dims(st);
    uint64_t N = npx(st);
    Tensor lm = st.get("lm_interp");
    if (!lm) {
        Tensor attr = st.need("lm_attr_used", "lightmap_uv");
        Tensor rast = st.need("rast_o", "lightmap_uv"), tri = st.need("tri_o", "lightmap_uv");
        lm = R.scratch("light.lm_interp", d4(st, 3));
        R.run("interpolate", groups(N), {rast, attr, tri, lm}, Push().u(N).u(3));
        put(R, st, "lm_interp", lm);
    }
    Tensor irr = R.stat("IRRMAP");
    int Hi = (int)irr.dim(0), Wi = (int)irr.dim(1), C = (int)irr.dim(2);
    Tensor out = R.scratch("light.indirect", {(int64_t)N, C});
    R.run("lm_atlas", groups(N), {lm, irr, out},
          Push().i(N).i(Hi).i(Wi).i(C).i(R.B.truthy("lm_flip_v") ? 1 : 0));
    put(R, st, "indirect", out, d4(st, 3));
}

// ------------------------------------------------------------------ dirocc
static void p22_p23(Renderer& R, double& p22, double& p23) {
    double n = R.B.gf("PROJ_NEAR", 0.05), f = R.B.gf("PROJ_FAR", 800.0);
    p22 = -(f + n) / (f - n);
    p23 = -2.0 * f * n / (f - n);
}

static void dirocc(Renderer& R, St& st) {
    dims(st);
    int Bn = st.B, H = st.H, W = st.W;
    Tensor fg = st.need("fg", "dirocc");
    Tensor zfc = frag_depth(R, "light.zfc", st.need("depth", "dirocc"), fg);
    put(R, st, "zfc", zfc, d3(st));
    if (!R.B.truthy("dirocc")) return;
    if (!R.B.truthy("aoproxy_splat")) throw std::runtime_error("REFUSED: vk dirocc ports only --aoproxy-splat 1");
    Tensor wpos = st.need("wpos", "dirocc");
    // aoproxy_arrays(AOPROXY_SET): spheres (c, radius^2 in double), boxes (c, 0, ext, 0)
    json ap = R.B.g("AOPROXY_SET");
    if (!ap.is_object())
        throw std::runtime_error("dirocc needs AOPROXY_SET (built by the warm-up's first chunk; exported in globals)");
    std::vector<float> sv, bv;
    std::vector<double> sd, bd;
    for (auto& p : ap.value("spheres", json::array())) {
        for (auto& c : p.at("center")) sd.push_back(c.get<double>());
        double r = p.contains("radius") ? p["radius"].get<double>() : 1.0;
        sd.push_back(r * r);
    }
    for (auto& p : ap.value("boxes", json::array())) {
        for (auto& c : p.at("center")) bd.push_back(c.get<double>());
        bd.push_back(0.0);
        for (auto& c : p.at("ext")) bd.push_back(c.get<double>());
        bd.push_back(0.0);
    }
    for (double x : sd) sv.push_back((float)x);
    for (double x : bd) bv.push_back((float)x);
    int nsph = (int)sv.size() / 4, nbox = (int)bv.size() / 8;
    if (!nsph) sv.assign(4, 0.f);
    if (!nbox) bv.assign(8, 0.f);
    Tensor sphb = R.stat_host("aoproxy_sph", {std::max(nsph, 1), 4}, DType::F32, sv.data(), sv.size() * 4);
    Tensor boxb = R.stat_host("aoproxy_box", {std::max(nbox, 1), 8}, DType::F32, bv.data(), bv.size() * 4);
    Tensor basis;
    if (ap.contains("basis") && !ap["basis"].is_null()) {
        std::vector<float> b;
        std::function<void(const json&)> fl = [&](const json& j) {
            if (j.is_array()) for (auto& x : j) fl(x); else b.push_back((float)j.get<double>()); };
        fl(ap["basis"]);
        basis = R.stat_host("aoproxy_basis", {(int64_t)b.size()}, DType::F32, b.data(), b.size() * 4);
    } else basis = R.stat("DIROCC_B");
    int S = (int)R.B.gi("DIROCC_S", 2);
    int DH = (int)R.B.gi("DIROCC_H", (H + S - 1) / S), DW = (int)R.B.gi("DIROCC_W", (W + S - 1) / S);
    double p22, p23;
    p22_p23(R, p22, p23);
    Tensor occ = R.scratch("light.dirocc_occ_rt", {Bn, DH, DW, 4});
    R.run("aoproxy_splat", groups(uint64_t(Bn) * DH * DW),
          {zfc, wpos, st.need("eye", "dirocc"), st.need("fwd", "dirocc"), sphb, boxb, basis, occ},
          Push().u(Bn).u(H).u(W).u(S).u(DH).u(DW).u(nsph).u(nbox).u(1)
              .f((float)((p22 - 1.0) / 2.0)).f((float)PI));
    Tensor dep = R.scratch("light.dirocc_dep_rt", {Bn, DH, DW});
    R.run("dirocc_depth_target", groups(uint64_t(Bn) * DH * DW), {zfc, dep},
          Push().u(Bn).u(H).u(W).u(S).u(DH).u(DW));
    Tensor n_ref = st.has("n_geo") ? st.t["n_geo"] : st.need("nrm", "dirocc");
    put(R, st, "dirocc_occ_rt", occ);
    put(R, st, "dirocc_dep_rt", dep);
    // consts = concat(DIROCC_VW, DIROCC_BT, DIROCC_B)
    Tensor consts;
    {
        std::vector<float> c;
        for (auto n : {"DIROCC_VW", "DIROCC_BT", "DIROCC_B"}) {
            const NpyArray& a = R.B.stat(n);
            c.insert(c.end(), a.as<float>(), a.as<float>() + a.numel());
        }
        consts = R.stat_host("dirocc_consts", {(int64_t)c.size()}, DType::F32, c.data(), c.size() * 4);
    }
    Tensor fam = st.get("fam_pix");
    float m15 = R.B.has_g("RTV_M15") ? (float)R.B.gf("RTV_M15", 0) : (float)(1.0 / S);
    Tensor out = R.scratch("light.dirocc", d3(st));
    R.run("dirocc_resolve", groups(npx(st)),
          {occ, dep, zfc, n_ref, fg, consts, fam ? fam : R.dummy(), out},
          Push().u(Bn).u(H).u(W).u(DH).u(DW).f(m15).f(R.B.af("dirocc_eps", 0)).u(fam ? 1 : 0)
              .i(R.B.gi("FAM_OVERLAY", -1)).i(R.B.fam_index("csgo_glass.vfx")));
    put(R, st, "dirocc", out);
}

// ------------------------------------------------------------------ ss_shadow
static void ss_shadow(Renderer& R, St& st) {
    if (!R.B.truthy("ss_shadow")) return;
    dims(st);
    int Bn = st.B, H = st.H, W = st.W;
    int S = (int)R.B.gi("SS_S", 1), SH = (int)R.B.gi("SS_H", H), SW = (int)R.B.gi("SS_W", W);
    int nst = std::max<int>(1, (int)R.B.ai("ss_shadow_steps", 1));
    double len = R.B.af("ss_shadow_len", 0);
    std::vector<float> steps;
    for (int k = 1; k <= nst; k++) steps.push_back((float)(len * k / nst));
    Tensor stb = R.upload_vec("light.ss_steps", {nst}, DType::F32, steps);
    double p22, p23;
    p22_p23(R, p22, p23);
    Tensor rt = R.scratch("light.ss_shadow_rt", {Bn, SH, SW, 4});
    Push p;
    p.f4(R.B.v4("sun_dir")).u(Bn).u(H).u(W).u(S).u(SH).u(SW).u(nst)
        .f((float)(2.0 / p23)).f((float)((p22 - 1.0) / p23))
        .f(R.B.af("ss_shadow_bias", 0)).f(R.B.af("ss_shadow_thickness", 0));
    R.run("ss_shadow_target", groups(uint64_t(Bn) * SH * SW),
          {st.need("wpos", "ss_shadow"), st.need("zfc", "ss_shadow"), st.t["fg"],
           st.need("mvp", "ss_shadow"), stb, rt}, p);
    put(R, st, "ss_shadow_rt", rt);
    std::vector<double> inv = R.B.gv("RTV_INVVP");
    if (inv.size() < 2) inv = {(double)(float)(1.0 / W), (double)(float)(1.0 / H)};
    Tensor out = R.scratch("light.ss_shadow", d3(st));
    R.run("ss_shadow_read", groups(npx(st)), {rt, out},
          Push().u(Bn).u(H).u(W).u(SH).u(SW).f(inv[0]).f(inv[1]));
    put(R, st, "ss_shadow", out);
}

// ------------------------------------------------------------------ weather
static double clamp01(double x) { return std::min(std::max(x, 0.0), 1.0); }

static void weather(Renderer& R, St& st) {
    auto& a = R.B;
    if (!a.truthy("weather") || !R.has_stat("RIPPLE")) return;
    dims(st);
    int Bn = st.B, H = st.H, W = st.W;
    uint64_t N = npx(st);
    Tensor fam = st.get("fam_pix");
    if (!fam) return;                     // torch: _weather_needs_famside()
    if (a.af("weather_wind", 0) > 0 && a.af("weather_flow_strength", 0) > 0)
        throw std::runtime_error("REFUSED: vk weather_wet does not port the wind/flow branch");
    if (a.af("weather_ripple_strength", 0) * std::pow(a.af("weather_rain", 0), 2) > 0)
        throw std::runtime_error("REFUSED: vk weather_wet does not port the rain-ring branch");
    Tensor hgt = st.has("hgt") ? st.t["hgt"] : R.full_f("light.wet_hgt", d3(st), 0.5f);
    Tensor ao_in = st.get("ao"), rough = st.get("rough");
    Tensor rgh_in = rough ? rough : R.full_f("light.wet_rough_in", d3(st), (float)a.af("roughness", 0));
    Tensor nrm = st.need("nrm", "weather");
    Tensor n_ref = st.has("n_geo") ? st.t["n_geo"] : nrm;
    Tensor vc = st.need("vc_o", "weather");
    bool dir_mul = !ao_in && a.truthy("dirocc") && st.has("dirocc");
    Tensor ao_b = ao_in ? ao_in : R.full_f("light.wet_ao_in", d3(st), 1.0f);
    int vc_ch = (int)vc.dim(-1);
    double wet = clamp01(a.af("weather_wetness", 0));
    double snowcut = 1.0 - clamp01(a.af("weather_snow", 0) - 0.5) * 2.0;
    double base_max = std::min(wet, snowcut);
    double edge = std::max(0.001, a.af("weather_edge", 0));
    double f0w = a.af("weather_f0", 0);
    bool gate_on = !((a.has_a("weather_enable") ? a.ai("weather_enable", 1) : 1) == 0 ||
                     (a.af("weather_wet_strength", 0) + a.af("weather_cover_strength", 0)) <= 0.0);
    uint32_t flags = (gate_on ? 1 : 0) | 2 | (dir_mul ? 4 : 0);
    float S = (float)R.B.gf("S", 0.0254);
    int fe_b = R.B.fam_index("csgo_environment_blend.vfx"), fe = R.B.fam_index("csgo_environment.vfx");
    auto o = [&](const char* k, std::vector<int64_t> s) { return R.scratch(std::string("light.wet_") + k, s); };
    Tensor o_alb = o("alb", d4(st, 4)), o_nrm = o("nrm", d4(st, 3)), o_ao = o("ao", d3(st)),
           o_f0 = o("f0", d3(st)), o_sc = o("sc", d3(st)), o_nwet = o("nwet", d4(st, 3)),
           o_wscr = o("wscr", d4(st, 2)), o_rough = o("rough", d3(st));
    Tensor rip = R.stat("RIPPLE");
    Push p;
    p.f4(R.B.v4("WEATHER_TINT")).u(N).u(vc_ch).u(rip.dim(0)).u(flags)
        .f((double)(1.0f / S)).f(base_max).f(a.af("weather_height_offset", 0)).f(edge)
        .f((double)(float)(edge * 2.0)).f(a.af("weather_damp_strength", 0))
        .f(a.af("weather_wet_strength", 0)).f(a.af("weather_drip_offset", 0))
        .f(a.af("weather_drip_strength", 0)).f(a.af("weather_cover_strength", 0))
        .f(1.0 - std::min(1.0, std::max(0.0, a.af("weather_snow", 0) * 2.0))).f(f0w)
        .f((double)(float)(0.0350000001490116119384765625 - f0w)).i(fe_b).i(fe);
    R.run("weather_wet", groups(N),
          {st.need("wpos", "weather"), n_ref, vc, hgt, ao_b, rgh_in, st.need("alb", "weather"),
           st.t["fg"], rip, fam, nrm, o_alb, o_nrm, o_ao, o_f0, o_sc, o_nwet,
           dir_mul ? st.t["dirocc"] : R.dummy(), o_wscr},
          p);
    R.run("weather_wet_fwidth", groups(N), {o_nwet, rgh_in, o_wscr, fam, o_rough},
          Push().u(Bn).u(H).u(W).u(flags).f(a.af("weather_rough_wet", 0)).i(fe_b).i(fe));
    put(R, st, "wet_f0", o_f0);
    put(R, st, "wet_scatter", o_sc);
    st.t["alb"] = o_alb;
    st.t["nrm"] = o_nrm;
    if (rough) st.t["rough"] = o_rough;
    if (ao_in) st.t["ao"] = o_ao;
}

// ------------------------------------------------------------------ gt_baked
static int baked_mode(Renderer& R, St& st) {
    std::string m = R.B.has_a("baked_lighting") && R.B.truthy("baked_lighting") ? R.B.as("baked_lighting", "auto") : "auto";
    bool has_lm = R.has_stat("IRRMAP") && st.has("lm_interp");
    bool has_probe = R.has_stat("PROBE_T");
    if (m == "lightmap") return 1;
    if (m == "probe") return 2;
    if (m == "auto") {
        if (has_lm && has_probe) return 0;
        if (has_lm) return 1;
        if (has_probe) return 2;
    }
    throw std::runtime_error("REFUSED: vk gt_baked ports --baked-lighting auto/lightmap/probe, got " + m);
}

static void gt_baked(Renderer& R, St& st) {
    if (!R.B.truthy("gt_lighting")) return;
    dims(st);
    uint64_t N = npx(st);
    int mode = baked_mode(R, st);
    Tensor pirr;
    if (mode != 1) {
        Tensor PT = R.stat("PROBE_T");
        const NpyArray& pta = R.B.stat("PROBE_T");
        int np_ = (int)pta.dim(0), pc = (int)pta.dim(1);
        std::vector<float> rot(size_t(np_) * 2);
        for (int i = 0; i < np_; i++) {
            double yaw = (double)pta.as<float>()[size_t(i) * pc + 28] * PI / 180.0;
            rot[i * 2] = (float)std::cos(yaw);
            rot[i * 2 + 1] = (float)std::sin(yaw);
        }
        Tensor pr = R.stat_host("probe_rot", {np_, 2}, DType::F32, rot.data(), rot.size() * 4);
        Tensor atl = R.stat("PROBE_ATLAS");
        Tensor sh;
        if (R.has_stat("GT_AMB_SH")) sh = R.stat("GT_AMB_SH");
        else { std::vector<float> z(12, 0.f); sh = R.stat_host("GT_AMB_SH0", {3, 4}, DType::F32, z.data(), 48); }
        float S = (float)R.B.gf("S", 0.0254);
        float inv_S = 1.0f / S;
        int nearest = R.B.as("probe_filter", "None") == "nearest" ? 1 : 0;
        pirr = R.scratch("light.baked_probe", {(int64_t)N, 3});
        Tensor pw = R.scratch("light.baked_probe_w", {(int64_t)N});
        R.run("gt_baked_probe", groups(N),
              {st.need("wpos", "gt_baked"), st.need("nrm", "gt_baked"), PT, pr, atl, sh, pirr, pw},
              Push().i(N).i(np_).i(atl.dim(0)).i(atl.dim(1)).i(atl.dim(2)).i(R.B.gi("PROBE_BAND", -1))
                  .f(inv_S).i(nearest));
        put(R, st, "baked_probe", pirr, d4(st, 3));
        put(R, st, "baked_probe_w", pw, d3(st));
    }
    Tensor irr, occ;
    if (mode == 2) {
        irr = pirr;
        occ = R.zeros("light.baked_occ", d4(st, 4));
    } else {
        Tensor irrmap = R.stat("IRRMAP");
        int Hi = (int)irrmap.dim(0), Wi = (int)irrmap.dim(1);
        Tensor occp;
        int Ho = 0, Wo = 0, u8 = 0;
        if (R.has_stat("GT_LM_OCC")) {
            occp = R.stat("GT_LM_OCC");
            Ho = (int)occp.dim(0); Wo = (int)occp.dim(1);
            u8 = occp.dt == DType::U8;
        }
        int q = (int)R.B.ai("shader_quality", 0);
        int bic = (q != 0 && R.B.as("gt_lm_bicubic", "None") == "on") ? 1 : 0;
        irr = R.scratch("light.baked", {(int64_t)N, 3});
        occ = R.scratch("light.baked_occ", {(int64_t)N, 4});
        Tensor uv = R.scratch("light.baked_uv", {(int64_t)N, 2});
        R.run("gt_baked", groups(N),
              {st.need("lm_interp", "gt_baked"), irrmap, occp ? occp : R.dummy(), pirr ? pirr : R.dummy(),
               irr, occ, uv},
              Push().i(N).i(mode).i(Hi).i(Wi).i(Ho).i(Wo).i(occp ? 1 : 0).i(bic)
                  .f((float)(1.0 / std::max(Wo, 1))).f((float)(1.0 / std::max(Ho, 1)))
                  .f((float)R.B.gf("LM_OK_T", 0.999)).i(R.B.truthy("lm_flip_v") ? 1 : 0).i(u8));
    }
    put(R, st, "baked", irr, d4(st, 3));
    put(R, st, "baked_occ", occ, d4(st, 4));
}

static void gt_baked_probe(Renderer&, St&) {}   // no-op marker (gt_baked runs it)

// ------------------------------------------------------------------ gt_csm_shadow
bool csm_shadow_into(Renderer& R, const Tensor& wpos, const Tensor& eye, int H, int W,
                     uint64_t N, const Tensor& out) {
    std::vector<float> mats;
    std::vector<double> ext;
    json gc = R.B.g("GT_CSM");          // [(mat (4,4), ext), ...]
    if (gc.is_array())
        for (auto& e : gc) {
            std::function<void(const json&)> fl = [&](const json& j) {
                if (j.is_array()) for (auto& x : j) fl(x); else mats.push_back((float)j.get<double>()); };
            fl(e.at(0));
            ext.push_back(e.at(1).get<double>());
        }
    if (ext.empty()) {
        R.cl->fill(*out.buf, 0x3F800000u, 0, out.nbytes());
        return false;
    }
    int C = (int)ext.size();
    Tensor depth = R.stat("GT_CSM_DEPTH");
    int res = (int)depth.dim(-1);
    auto& a = R.B;
    std::vector<double> pw = a.has_a("gt_pcf_weights") && a.truthy("gt_pcf_weights")
        ? a.a("gt_pcf_weights").get<std::vector<double>>() : std::vector<double>{0.0625, 0.125, 0.25};
    auto fade = a.a("gt_csm_fade").get<std::vector<double>>();
    std::vector<double> df = a.has_a("gt_csm_distance_fade") && a.truthy("gt_csm_distance_fade")
        ? a.a("gt_csm_distance_fade").get<std::vector<double>>()
        : std::vector<double>{-19.0, 0.008219 / R.B.gf("S", 0.0254)};
    float sx = (float)(1.0 / std::max(res - 1, 1));
    std::vector<double> e4 = ext;
    while (e4.size() < 4) e4.push_back(1.0);
    Push p;
    for (int i = 0; i < 4; i++) p.f(e4[i]);
    p.f(pw[0]).f(pw[1]).f(pw[2]).f(0.0).f(fade[0]).f(fade[1]).f(a.af("gt_csm_bias", 0)).f(sx)
        .f(df[0]).f(df[1]).f(0.0).f(0.0)
        .u(N).u(uint64_t(H) * W).i(C).i(res).i(a.ai("shader_quality", 0))
        .i(a.truthy("gt_pcf_early_out") ? 1 : 0).i(1);
    Tensor mb = R.stat_host("csm_mats", {C, 4, 4}, DType::F32, mats.data(), mats.size() * 4);
    R.run("gt_csm_shadow", groups(N), {wpos, eye, mb, depth, out}, p);
    return true;
}

static void gt_csm_shadow(Renderer& R, St& st) {
    if (!R.B.truthy("gt_lighting")) return;
    dims(st);
    uint64_t N = npx(st);
    Tensor out = R.scratch("light.csm", d3(st));
    csm_shadow_into(R, st.need("wpos", "gt_csm_shadow"), st.need("eye", "gt_csm_shadow"),
                    st.H, st.W, N, out);
    put(R, st, "csm", out);
}

// ------------------------------------------------------------------ gt_compose
static void gt_compose(Renderer& R, St& st) {
    dims(st);
    uint64_t N = npx(st);
    auto& a = R.B;
    Tensor nrm = st.need("nrm", "gt_compose");
    Tensor wet = st.get("wet_scatter"), ss = st.get("ss_shadow");
    Tensor ndl = R.scratch("light.ndl", {(int64_t)N});
    R.run("post_chain_ndl", groups(N), {nrm, wet ? wet : R.dummy(), ss ? ss : R.dummy(), ndl},
          Push().f4(a.v4("sun_dir")).u(N).u((wet ? 1 : 0) | (ss ? 2 : 0)));
    put(R, st, "ndl", ndl, d3(st));
    if (!a.truthy("gt_lighting")) throw std::runtime_error("REFUSED: vk gt_compose ports only --gt-lighting 1");
    Tensor alb = st.need("alb", "gt_compose");
    Tensor rough = st.has("rough") ? st.t["rough"] : R.full_f("light.rough_def", d3(st), (float)a.af("roughness", 0));
    Tensor metal = st.has("metal") ? st.t["metal"] : R.zeros("light.metal_def", d3(st));
    Tensor view = st.need("view", "gt_compose");
    Tensor dro = st.get("dirocc");
    if (!dro) throw std::runtime_error("REFUSED: vk gt_compose ports only the --dirocc gao");
    Tensor env_spec = st.get("env_spec");
    if (!env_spec) {
        if (a.has_g("CUBE") || a.has_g("SH"))
            throw std::runtime_error("REFUSED: vk gt_spec_cube ports only CUBE=SH=None");
        env_spec = R.scratch("light.env_spec", {(int64_t)N, 3});
        R.run("gt_spec_cube", groups(3 * N), {env_spec}, Push().u(3 * N));
        put(R, st, "env_spec", env_spec, d4(st, 3));
    }
    Tensor lut = R.stat("GT_DFG_LUT");
    Tensor ao = st.get("ao");
    uint32_t flags = 0;
    if (ao && a.as("ao_page_product", "None") != "off") flags |= 1;
    if (ss) flags |= 2;
    if (a.truthy("gt_lm_tint")) flags |= 8;
    Tensor d = R.dummy();
    std::vector<float> occm = {1, 0, 0, 0};
    if (a.truthy("gt_sun_occ_mask")) {
        auto v = a.a("gt_sun_occ_mask").get<std::vector<double>>();
        for (size_t i = 0; i < 4; i++) occm[i] = i < v.size() ? (float)v[i] : 0.f;
    }
    Tensor out = R.scratch("light.gt_rgb", {(int64_t)N, 3});
    R.run("gt_compose", groups(N),
          {alb, nrm, view, rough, metal, st.need("baked", "gt_compose"), st.need("baked_occ", "gt_compose"),
           dro, (flags & 1) ? ao : d, st.need("csm", "gt_compose"), (flags & 2) ? ss : d, d, env_spec, lut, out},
          Push().f4(a.v4("sun_dir")).f4(a.v4("SUN_COLOR")).f4(a.v4("SUN_AMBIENT")).f4(occm)
              .u(N).u(alb.dim(-1)).i(lut.dim(1)).i(lut.dim(0)).u(flags));
    put(R, st, "gt_rgb", out, d4(st, 3));
}

// ------------------------------------------------------------------ lmg_family_shade
static void lmg_family_shade(Renderer& R, St& st) {
    dims(st);
    uint64_t N = npx(st);
    auto& a = R.B;
    Tensor alb = st.need("alb", "lmg_family_shade");
    Tensor rgb = st.need("gt_rgb", "lmg_family_shade");
    if (!(json_truthy(a.g("LMG_LIVE")) && json_truthy(a.g("PBR")))) {
        Tensor out = R.copy_of("light.lmg_rgb", rgb.view(d4(st, 3)));
        put(R, st, "lmg_rgb", out);
        return;
    }
    std::string lb = a.as("lmg_baked", "None");
    if (lb != "auto" && lb != "lightmap" && lb != "none")
        throw std::runtime_error("REFUSED: vk lmg ports --lmg-baked auto/lightmap/none, not " + lb);
    Tensor out = R.copy_of("light.lmg_rgb", rgb.view(d4(st, 3)));
    // lmg_tables
    const NpyArray& X = R.B.stat("MAT_EXT2");
    int M = (int)X.dim(0), NC = (int)X.dim(1);
    std::vector<float> ml(size_t(M) * 4, 0.f);
    const char* ks[] = {"lmg_metalness", "lmg_vcol_opacity_scale", "has_l1ao", "lmg_normalmap_strength"};
    for (int j = 0; j < 4; j++) {
        int c = R.B.ext2_col(ks[j]);
        if (c >= 0) for (int i = 0; i < M; i++) ml[size_t(i) * 4 + j] = X.as<float>()[size_t(i) * NC + c];
    }
    Tensor mat_lmg = R.stat_host("lmg_tab", {M, 4}, DType::F32, ml.data(), ml.size() * 4);
    Tensor ct;
    if (R.has_stat("MAT_CTINT2")) ct = R.stat("MAT_CTINT2");
    else { std::vector<float> o(size_t(M) * 3, 1.f); ct = R.stat_host("lmg_ct1", {M, 3}, DType::F32, o.data(), o.size() * 4); }
    bool hasft = R.has_stat("FAMTEX");
    int TF = hasft ? (int)R.B.stat("FAMTEX").dim(1) : 1;
    Tensor vcol = st.get("vc_o"), ssao = st.get("ssao"), ao = st.get("ao");
    bool l1ao = R.has_stat("T_L1AO") && hasft, l1nr = R.has_stat("T_L1NR") && hasft;
    uint32_t flags = (vcol ? 1 : 0) | (ssao ? 2 : 0) | (ao ? 4 : 0) | (l1ao ? 8 : 0) | (l1nr ? 16 : 0);
    Tensor d = R.dummy();
    Tensor ft;
    if (flags & 24) { Tensor t = R.stat("FAMTEX"); ft = t; }
    Tensor alpha = R.scratch("light.lmg_alpha", {(int64_t)N});
    R.run("lmg_family_shade", groups(N),
          {out, alpha, alb, st.need("mid_o", "lmg"), R.stat("MAT_FAM"), ct, mat_lmg,
           (flags & 8) ? R.stat("T_L1AO") : d, (flags & 16) ? R.stat("T_L1NR") : d,
           (flags & 24) ? ft : d, st.need("uv_o", "lmg"), vcol ? vcol : d, st.t["ndl"], st.t["baked"],
           ssao ? ssao : d, ao ? ao : d, st.t["fg"]},
          Push().f4(a.v4("SUN_COLOR")).f4(a.v4("SUN_AMBIENT")).u(N).u(alb.dim(-1)).i(TF)
              .i(a.gi("FAM_LIGHTMAPPEDGENERIC", -1)).i(a.gi("FAM_IMPORTED", -1))
              .i(a.gi("FAM_GENERIC", -1)).u(flags));
    put(R, st, "lmg_rgb", out);
    put(R, st, "lmg_alpha", alpha, d3(st));
}

// ------------------------------------------------------------------ sun_specular
static void sun_specular(Renderer& R, St& st) {
    dims(st);
    uint64_t N = npx(st);
    auto& a = R.B;
    Tensor rgb = R.copy_of("light.composed", st.need("lmg_rgb", "sun_specular").view(d4(st, 3)));
    Tensor rough = st.has("rough") ? st.t["rough"] : R.full_f("light.rough_def", d3(st), (float)a.af("roughness", 0));
    Tensor metal = st.has("metal") ? st.t["metal"] : R.zeros("light.metal_def", d3(st));
    Tensor alb = st.need("alb", "sun_specular");
    Tensor view = st.get("view"), wet = st.get("wet_f0"), pbr = st.get("own_o"),
           emis = st.get("emis"), unlit = st.get("unlit");
    uint32_t flags = (wet ? 1 : 0) | (pbr ? 2 : 0) | (emis ? 4 : 0) | (unlit ? 8 : 0) | (view ? 16 : 0);
    Tensor d = R.dummy();
    double sg = a.truthy("spec_gain") ? a.af("spec_gain", 1.0) : 1.0;
    double eg = a.has_a("emissive_gain") ? a.af("emissive_gain", 1.0) : 1.0;
    auto tail = [&](const Tensor& out, uint32_t fl) {
        R.run("post_chain_tail", groups(N),
              {out, alb, st.need("nrm", "sun_specular"), view ? view : d, rough, metal,
               st.need("ndl", "sun_specular"), wet ? wet : d, pbr ? pbr : d, emis ? emis : d,
               unlit ? unlit : d},
              Push().f4(a.v4("sun_dir")).f4(a.v4("SUN_COLOR")).u(N).u(alb.dim(-1)).u(fl)
                  .f(a.gf("SUN_ANGULAR_W", 0.04)).f(sg).f(eg));
    };
    if (emis && st.has("emis_flag")) {
        // torch's emis exists iff the chunk had an s3lp pixel (device flag):
        // evaluate both and select, no host round trip
        Tensor rgb0 = R.copy_of("light.composed0", rgb);
        tail(rgb0, flags & ~4u);
        tail(rgb, flags);
        Tensor sel = R.scratch("light.composed_sel", rgb.shape);
        uint64_t nw = rgb.nbytes() / 4;
        if (st.multi)       // per frame: emis exists iff THAT frame's chunk had an s3lp pixel
            R.run("frame_select", groups(nw), {rgb0, rgb, st.t["emis_flag"], sel},
                  Push().u(nw).u(nw / uint64_t(st.B)).u(8).u(1));
        else
            R.run("pm_select", groups(nw), {rgb0, rgb, st.t["emis_flag"], sel}, Push().u(nw).u(1));
        rgb = sel;
    } else {
        tail(rgb, flags);
    }
    put(R, st, "composed", rgb);
}

void register_light(PassReg& r) {
    r.fns["lightmap_uv"] = lightmap_uv;
    r.fns["dirocc"] = dirocc;
    r.fns["ss_shadow"] = ss_shadow;
    r.fns["weather"] = weather;
    r.fns["gt_baked"] = gt_baked;
    r.fns["gt_baked_probe"] = gt_baked_probe;
    r.fns["gt_csm_shadow"] = gt_csm_shadow;
    r.fns["gt_compose"] = gt_compose;
    r.fns["lmg_family_shade"] = lmg_family_shade;
    r.fns["sun_specular"] = sun_specular;
}

}  // namespace vkrn
