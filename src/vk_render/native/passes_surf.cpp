// C++ port of src/vk_render/passes_surf.py: surface_pbr, blend_families (called
// by blend_class between shade_albedo and the composite) and sfam.
//
// The Python pass makes three HOST decisions per inner chunk from GPU data:
// fam_pix = MAT_FAM[mid.numpy()] (+ simple_any / s3lp_any) and water_counts
// (n_iter, ssr_n, rain over the blend raster). None of them is read back here:
// fam_pix is gathered on the device (fam_pix_any.comp, exact int gather); the
// simple/s3lp any() gates are per-pixel in simple_dispatch (any = 1 is exact) and
// the existence of `emis` is a device flag resolved in sun_specular; the water
// loop counts are reduced (water_counts.comp) and finished (water_counts_fin.comp)
// on the device and read by water_fancy_shade (pass_id bit1). No mid-batch sync.
#include <cmath>
#include <fstream>
#include <regex>

#include "renderer.hpp"

#ifndef VKR_SHADER_SRC_DIR
#define VKR_SHADER_SRC_DIR "."
#endif

namespace vkrn {

static const std::vector<std::string> SIMPLE_COLS = {
    "has_simple_ao", "f_simple_metal_tex", "simple_metalness", "f_s3lp_secondary_uv",
    "layer1_offset", "s3lp_refract1", "has_s3lp_refract1", "layer2_offset", "s3lp_refract2",
    "has_s3lp_refract2", "has_l0mask", "f_s3lp_tint_mask", "has_s3lp_tint",
    "has_s3lp_layer2_fresnel", "s3lp_layer2_fresnel", "f_s3lp_layer2_cube",
    "has_s3lp_layer2_cube", "layer2_emissive", "layer1_emissive", "f_s3lp_transmissive"};
static std::vector<std::string> effects_cols() {
    std::vector<std::string> c = {"sf_fx_opacity_scale", "sf_fx_fresnel_exp", "sf_fx_fresnel_falloff",
                                  "sf_fx_fresnel_min", "sf_fx_fresnel_max", "sf_fx_feather_dist",
                                  "sf_fx_feather_falloff", "sf_fx_fade_dist", "sf_fx_fade_falloff",
                                  "sf_fx_fade_min", "sf_fx_fade_max", "sf_fx_color_boost",
                                  "sf_fx_has_tintmask", "sf_fx_has_mask1", "sf_fx_has_mask2",
                                  "sf_fx_has_mask3"};
    for (int i : {1, 2, 3})
        for (auto s : {"pu", "pv", "su", "sv"}) c.push_back("sf_fx_m" + std::to_string(i) + "_" + s);
    return c;
}
static const std::vector<std::string> VERTEXLIT_COLS = {
    "sf_vl_ao_scale", "sf_vl_has_ao", "sf_vl_has_metal", "sf_vl_detail_to_full",
    "sf_vl_detail_blend", "sf_vl_detail", "sf_vl_has_detmask", "sf_vl_has_tintmask",
    "sf_vl_tintmask_bias", "sf_vl_tint_mask", "sf_vl_reflectance", "sf_vl_spec_indirect",
    "sf_vl_spec_direct", "sf_vl_translucent", "sf_vl_opacity_scale", "sf_vl_alpha_test",
    "sf_vl_fog_enabled",
    // S_DECAL_TEXTURE / S_SELF_ILLUM (ported for de_dust2)
    "sf_vl_decal_mode", "sf_vl_has_decal", "sf_vl_decal", "sf_vl_si_scroll_u",
    "sf_vl_si_scroll_v", "sf_vl_si_tint_r", "sf_vl_si_tint_g", "sf_vl_si_tint_b",
    "sf_vl_has_selfillum", "sf_vl_self_illum", "sf_vl_si_albedo"};
static const std::vector<std::string> BLACK_UNLIT_COLS = {"sf_bu_fog_enabled"};

// _water_cols(): the K_* key order parsed from the shader source
static const std::vector<std::string>& water_cols() {
    static std::vector<std::string> keys;
    if (!keys.empty()) return keys;
    std::string p = std::string(VKR_SHADER_SRC_DIR) + "/water_fancy_shade.comp";
    if (const char* e = std::getenv("VKR_SHADER_SRC")) p = std::string(e) + "/water_fancy_shade.comp";
    std::ifstream f(p);
    if (!f) throw std::runtime_error("vkr_render: cannot read " + p + " (water K_* table)");
    std::string src((std::istreambuf_iterator<char>(f)), {});
    std::regex re(R"(#define K_\w+\s+(\d+)\s*//\s*(\w+))");
    std::map<int, std::string> m;
    for (auto it = std::sregex_iterator(src.begin(), src.end(), re); it != std::sregex_iterator(); ++it)
        m[std::stoi((*it)[1])] = (*it)[2];
    for (size_t i = 0; i < m.size(); i++) {
        if (!m.count((int)i)) throw std::runtime_error("water K_* table has a hole");
        keys.push_back(m[(int)i]);
    }
    if (keys.size() != 97) throw std::runtime_error("water K_* table: expected 97 keys");
    return keys;
}

// ------------------------------------------------------------------ env
static int nmat(Renderer& R) { return (int)R.B.stat("MAT_FAM").numel(); }
static int ncol(Renderer& R) { return (int)R.B.stat("MAT_EXT2").dim(1); }
static int tf_edge(Renderer& R) { return (int)R.B.stat("FAMTEX").dim(1); }
static Tensor famtex(Renderer& R) {
    Tensor t = R.stat("FAMTEX");
    return t.as(DType::U32, {t.dim(0), t.dim(1), t.dim(2)});
}
static Tensor u8_words(Renderer& R, const std::string& n) {
    Tensor t = R.stat(n);
    std::vector<int64_t> s(t.shape.begin(), t.shape.end() - 1);
    return t.as(DType::U32, s);
}
static int fam_id(Renderer& R, const std::string& glob, const std::string& fname) {
    if (R.B.has_g(glob)) return (int)R.B.gi(glob, -1);
    return R.B.fam_index(fname);
}
static double inv_s(Renderer& R) {
    float s = (float)R.B.gf("S", 0.0254);
    return (double)(1.0f / s);
}
static std::pair<double, double> lin_sc_bi(Renderer& R) {
    double n = R.B.gf("PROJ_NEAR", 0.05), f = R.B.gf("PROJ_FAR", 800.0);
    double p22 = -(f + n) / (f - n), p23 = -2.0 * f * n / (f - n);
    return {(double)(float)(2.0 / p23), (double)(float)((p22 - 1.0) / p23)};
}
static Tensor cols_buf(Renderer& R, const std::string& key, const std::vector<std::string>& keys) {
    std::vector<int32_t> v;
    std::string miss;
    for (auto& k : keys) {
        int c = R.B.ext2_col(k);
        if (c < 0) miss += " " + k;
        v.push_back(c);
    }
    if (!miss.empty()) throw std::runtime_error("REFUSED: MAT_EXT2 lacks columns" + miss);
    return R.stat_host("cols." + key, {(int64_t)v.size()}, DType::I32, v.data(), v.size() * 4);
}
static std::vector<int32_t> tab(Renderer& R, const std::string& name, int M) {
    if (!R.B.has_static(name)) return std::vector<int32_t>(M, 0);
    const NpyArray& a = R.B.stat(name);
    if ((int)a.numel() != M) throw std::runtime_error("vkr_render: table " + name + " size != nmat");
    return std::vector<int32_t>(a.as<int32_t>(), a.as<int32_t>() + M);
}
static Tensor tab_buf(Renderer& R, const std::string& name) {
    int M = nmat(R);
    auto v = tab(R, name, M);
    return R.stat_host("tab." + name, {M}, DType::I32, v.data(), v.size() * 4);
}
static Tensor ttab_buf(Renderer& R, const std::vector<std::string>& names) {
    int M = nmat(R);
    std::string key = "ttab";
    std::vector<int32_t> v;
    for (auto& n : names) { key += "." + n; auto t = tab(R, n, M); v.insert(v.end(), t.begin(), t.end()); }
    return R.stat_host(key, {(int64_t)names.size(), M}, DType::I32, v.data(), v.size() * 4);
}
static json sf_combo(Renderer& R, const std::string& fam) {
    json c = R.B.g("SF_COMBO");
    if (c.is_object() && c.contains(fam)) return c[fam];
    return json::object();
}
static bool cb(const json& c, const char* k) { return c.contains(k) && json_truthy(c[k]); }
static std::vector<float> v3(Renderer& R, const std::string& n) {
    auto v = R.B.gv(n);
    std::vector<float> o(3, 0.f);
    for (size_t i = 0; i < 3 && i < v.size(); i++) o[i] = (float)v[i];
    return o;
}
// fog_cb(): _sf_fog_cb() (exported as the callable's result) + FOG_COLOR,
// float32 of each double -> the 26-float SSBO of common/sf_fog.glsl
static Tensor fogcb(Renderer& R) {
    std::vector<float> v;
    json d = R.B.g("_sf_fog_cb");
    for (auto k : {"m0x", "m0y", "m0z", "m0w", "m1x", "m1y", "m2w", "m3x", "m3y", "m3z", "m4x", "m4y",
                   "m4z", "m4w", "m5x", "m5y", "m5z", "m5w", "m7x", "m7y", "m7z", "m7w", "m8x"}) {
        if (!d.is_object() || !d.contains(k)) throw std::runtime_error("vkr_render: _sf_fog_cb result lacks " + std::string(k));
        v.push_back((float)d[k].get<double>());
    }
    for (double c : R.B.gv("FOG_COLOR")) v.push_back((float)c);
    if (v.size() != 26) throw std::runtime_error("vkr_render: fog cb needs FOG_COLOR (3)");
    return R.stat_host("fogcb", {26}, DType::F32, v.data(), v.size() * 4);
}

static void refuse_sf(Renderer& R, const std::string& fam) {
    const json& t = R.B.a("sf_tools_vis");
    if (!(t.is_null() || (t.is_number() && t.get<double>() == 0) || (t.is_string() && t == "0")))
        throw std::runtime_error("REFUSED: vk families do not port --sf-tools-vis");
    if (fam == "vertexlit") {
        json c = sf_combo(R, "vertexlit");
        for (auto k : {"additive", "opaque_fade"})
            if (cb(c, k)) throw std::runtime_error(std::string("REFUSED: sf_vertexlit_shade does not port ") + k);
    }
}

static Tensor eye_t(Renderer& R, St& st, const char* key = "eye") {
    return st.need(key, "surf");
}

// ------------------------------------------------------------------ surface_pbr
static int axis(const std::string& s) {
    if (s == "0") return 0;
    if (s == "1") return 1;
    if (s == "auto") return 2;
    throw std::runtime_error("vkr_render: bad axis value " + s);
}

static Tensor layer_begins(Renderer& R, St& st, const std::string& cls);

static void pass_surface_pbr(Renderer& R, St& st) {
    const char* who = "surface_pbr";
    auto& a = R.B;
    if (a.has_a("metal_mode") && a.as("metal_mode", "") != "zero")
        throw std::runtime_error("REFUSED: vk surface_pbr ports --metal-mode zero only");
    Tensor rast = st.need("rast_o", who);
    int Bn = (int)rast.dim(0), H = (int)rast.dim(1), W = (int)rast.dim(2);
    uint64_t N = uint64_t(Bn) * H * W;
    std::vector<int64_t> d3 = {Bn, H, W};
    Tensor f_mid = st.need("tri_mid_o", who);
    int M = nmat(R);
    // k_gt_ref_normal_rough
    Tensor nmap = R.scratch("surf.nmap", {Bn, H, W, 4}), rr = R.scratch("surf.ref_rough", d3);
    Tensor ao = R.scratch("surf.ao", d3), mid = R.scratch("surf.mid_o", d3, DType::I32);
    R.run("gt_ref_normal_rough", groups(N),
          {rast, st.need("uv_o", who), st.need("w_eff", who), f_mid, tab_buf(R, "MAT_NRM1"),
           tab_buf(R, "MAT_NRM2"), tab_buf(R, "MAT_AO"), u8_words(R, "NRM_PAGES"),
           u8_words(R, "AO_PAGES"), nmap, rr, ao, mid},
          Push().u(N).i(a.gi("NRM_EDGE", 64)).i(a.gi("AO_EDGE", 64)));
    st.t["nmap"] = nmap; st.t["ref_rough"] = rr; st.t["mid_o"] = mid;
    R.rec("nmap", nmap); R.rec("ref_rough", rr); R.rec("mid_o", mid);
    auto attr = [&](const char* key, const char* src, const char* skey) {
        if (st.has(key)) return st.t[key];
        return interp(R, skey, rast, st.need(src, who), st.need("tri_o", who));
    };
    Tensor n_raw = attr("n_geo_raw", "vnrm_used", "surf.n_geo_raw");
    Tensor tan4 = attr("tan4", "vtan_used", "surf.tan4");
    Tensor wpos_o = attr("wpos_o", "vpos_attr", "surf.wpos_o");
    Tensor eye = eye_t(R, st);
    Tensor ngo = R.scratch("surf.n_geo", {Bn, H, W, 3}), nrm = R.scratch("surf.nrm", {Bn, H, W, 3});
    Tensor view = R.scratch("surf.view", {Bn, H, W, 3});
    double ns = a.has_a("normal_strength") ? a.af("normal_strength", 1.0) : 1.0;
    R.run("apply_normal_map", groups(N), {n_raw, tan4, nmap, wpos_o, eye, ngo, nrm, view},
          Push().u(N).u(uint64_t(H) * W).f((float)ns));
    st.t["n_geo"] = ngo; st.t["nrm"] = nrm; st.t["view"] = view;
    st.t["wpos_o"] = wpos_o; st.t["tan4"] = tan4; st.t["n_geo_raw"] = n_raw;
    for (auto k : {"n_geo", "nrm", "view", "wpos_o", "tan4", "n_geo_raw"}) R.rec(k, st.t[k]);

    // fam_pix (80:575) + simple/s3lp any; water_counts of the blend class:
    // device reductions, one sync point
    int fs = fam_id(R, "FAM_SIMPLE", "csgo_simple.vfx");
    int f3 = fam_id(R, "FAM_SIMPLE_3LP", "csgo_simple_3layer_parallax.vfx");
    Tensor fp = R.scratch("surf.fam_pix", d3, DType::I32);
    // multi-frame pass: one set of chunk reductions per layer (red[8*b ..])
    Tensor red = R.zeros("surf.red", {st.multi ? 8 * (int64_t)Bn : 8}, DType::U32);
    R.run("fam_pix_any", groups(N),
          {st.need("fg_o", who), mid, R.stat("MAT_FAM"), fp, red},
          Push().u(N).i(a.gi("FAM_UNATTRIBUTED", -1)).i(fs).i(f3).i(M).u(uint64_t(H) * W)
              .u(st.multi ? 1 : 0));
    bool water = a.truthy("water_fancy") && st.has("tri_b");
    if (water) {
        Tensor rb = st.need("rast_b", who);
        int ci = a.ext2_col("wf_wave_iter"), cs = a.ext2_col("wf_ssr_steps"), cr = a.ext2_col("wf_rain_strength");
        if (ci < 0 || cs < 0 || cr < 0) throw std::runtime_error("REFUSED: MAT_EXT2 lacks wf_* columns");
        Tensor lbb = st.multi ? layer_begins(R, st, "b") : R.dummy();
        R.run("water_counts", groups(rb.numel() / 4),
              {rb, st.need("tri_mid_b", who), R.stat("MAT_EXT2"), red, lbb},
              Push().u(rb.numel() / 4).u(ncol(R)).u(ci).u(cs).u(cr).u(st.t["tri_b"].dim(0))
                  .u(uint64_t(H) * W).u(st.multi ? 1 : 0));
    }
    if (water) {
        // rain = max(wf_rain_strength over visible mids) * water_rain must be 0
        // (the rain loop is not ported). Checked over ALL materials (a superset
        // of the visible ones), so no per-chunk readback is needed.
        const NpyArray& X = a.stat("MAT_EXT2");
        int cr = a.ext2_col("wf_rain_strength");
        double mx = -INFINITY;
        for (int64_t i = 0; i < X.dim(0); i++) mx = std::max(mx, (double)X.as<float>()[i * X.dim(1) + cr]);
        if (mx * a.af("water_rain", 0.0) > 0)
            throw std::runtime_error("REFUSED: water_fancy_shade does not port the rain loop "
                                     "(wf_rain_strength * --water-rain > 0)");
        st.t["water_red"] = red;
    }
    st.t["surf_red"] = red;
    bool simple_on = a.has_a("simple_shading") ? a.truthy("simple_shading") : true;
    bool s3lp_on = a.has_a("s3lp_shading") ? a.truthy("s3lp_shading") : true;
    // simple_any / s3lp_any (torch's per-chunk m.any() gates) are NOT read
    // back: both family branches are gated per pixel (fp == fam) inside the
    // kernel, so any = 1 is exact for every pixel; the only chunk-level effect
    // of s3lp_any is whether `emis` exists, which sun_specular resolves on the
    // device from red[1] (two post_chain_tail variants + pm_select).
    uint32_t flags = (simple_on ? 1 : 0) | (s3lp_on ? 2 : 0) | 4 | 8 |
                     (a.as("simple_ao_texture", "None") == "0" ? 16 : 0);
    Tensor alb = R.copy_of("surf.alb", st.need("alb", who));
    Tensor rough = R.copy_of("surf.rough", rr);
    Tensor metal = R.zeros("surf.metal", d3);
    Tensor emis = s3lp_on ? R.zeros("surf.emis", {Bn, H, W, 3}) : Tensor{};
    Tensor uvs = R.stat("MAT_UVSCALE");
    Tensor l1 = R.stat("MAT_L1EM").view({M, 3});
    Tensor l2;
    if (R.has_stat("MAT_L2EM")) l2 = R.stat("MAT_L2EM").view({M, 3});
    else { std::vector<float> z(size_t(M) * 3, 0.f); l2 = R.stat_host("MAT_L2EM_zero", {M, 3}, DType::F32, z.data(), z.size() * 4); }
    static const char* ax_names[] = {"simple_metalness_texture", "s3lp_secondary_uv", "s3lp_tint_mask",
                                     "s3lp_metalness_texture", "s3lp_second_layer_cubemap", "s3lp_transmissive"};
    uint32_t axb = 0;
    for (int i = 0; i < 6; i++) axb |= uint32_t(axis(a.as(ax_names[i], "auto"))) << (2 * i);
    auto sd = v3(R, "sun_dir"), sc = v3(R, "SUN_COLOR");
    auto f_or = [&](const char* k, double d) { return a.has_a(k) ? (json_truthy(a.a(k)) ? a.af(k, d) : d) : d; };
    auto f_nn = [&](const char* k, double d) { return a.has_a(k) ? a.af(k, d) : d; };
    Push p;
    p.f(sd[0]).f(sd[1]).f(sd[2]).f(0.0).f(sc[0]).f(sc[1]).f(sc[2]).f(0.0)
        .u(N).u(W).u(H).u(tf_edge(R)).u(ncol(R)).u(M).u(fs).u(f3).u(flags).u(axb)
        .f((float)f_or("s3lp_refract1", 0.0)).f((float)f_or("s3lp_refract2", 0.0))
        .f((float)f_nn("s3lp_layer2_fresnel", 1.0)).f((float)f_nn("s3lp_depth_scale", 0.0254));
    R.run("simple_dispatch", groups(N),
          {rast, f_mid, fp, R.stat("MAT_EXT2"), cols_buf(R, "simple", SIMPLE_COLS), st.t["uv_o"],
           st.need("uv2_o", who), st.need("vc_o", who), nmap, n_raw, tan4, wpos_o, eye, uvs,
           ttab_buf(R, {"T_SIMPAO", "T_L1COL", "T_L2COL", "T_L0MASK", "T_S3TINT", "T_L2CUBE"}),
           l1, l2, famtex(R), alb, rough, metal, ao, emis ? emis : R.dummy()},
          p);
    st.t["fam_pix"] = fp;
    st.t["alb"] = alb; st.t["rough"] = rough; st.t["metal"] = metal; st.t["ao"] = ao;
    for (auto k : {"fam_pix", "alb", "rough", "metal", "ao"}) R.rec(k, st.t[k]);
    if (emis) {
        st.t["emis"] = emis;
        R.rec("emis", emis);
        // device flag: emis exists in torch iff s3lp_any (red[1]); per layer
        // (red[8*b + 1]) in a multi-frame pass, selected by frame_select
        if (st.multi) {
            st.t["emis_flag"] = red;
        } else {
            Tensor ef = R.scratch("surf.emis_flag", {1}, DType::U32);
            R.cl->hold(red.buf);
            R.cl->copy(*red.buf, 4, *ef.buf, 0, 4);
            st.t["emis_flag"] = ef;
        }
    } else st.t.erase("emis");
}

// the class's per-layer triangle offsets of a multi-frame pass, on the device
static Tensor layer_begins(Renderer& R, St& st, const std::string& cls) {
    const std::vector<uint32_t>& l = st.lay.at(cls);
    return R.upload_vec("surf.lb_" + cls, {(int64_t)l.size()}, DType::U32, l);
}

// ------------------------------------------------------------------ blend_families
void blend_families(Renderer& R, St& st) {
    const char* who = "blend_families";
    auto& a = R.B;
    Tensor rast_b = st.need("rast_b", who);
    int Bn = (int)rast_b.dim(0), H = (int)rast_b.dim(1), W = (int)rast_b.dim(2);
    uint64_t N = uint64_t(Bn) * H * W;
    Tensor alb_b = R.copy_of("surf.alb_b", st.need("alb_b", who));
    st.t["alb_b"] = alb_b;
    Tensor f_mid = st.need("tri_mid_b", who), f_norm = st.need("tri_norm_b", who);
    Tensor eye = st.need("eye", who), fwd = st.need("fwd", who), ts = st.need("tsec", who);
    Tensor tri_b = st.need("tri_b", who);
    Tensor wp = st.has("blend_wpos") ? st.t["blend_wpos"] : interp(R, "surf.blend_wpos", rast_b, st.need("vpos_attr", who), tri_b);
    Tensor vcb = st.has("blend_vcb") ? st.t["blend_vcb"] : interp(R, "surf.blend_vcb", rast_b, st.need("vc_attr", who), tri_b);
    auto [sc, bi] = lin_sc_bi(R);
    int fe = fam_id(R, "FAM_EFFECTS", "csgo_effects.vfx");
    if (a.truthy("sf_effects") && fe >= 0) {
        // effects' scene depth: _frag_depth(depth_o, fg_o) of the OPAQUE class
        // (80:1707), taken by passes_geom.albedo before mask_class
        Tensor zl = st.need("zl_o", who);
        refuse_sf(R, "effects");
        json c = sf_combo(R, "effects");
        uint32_t flags = (cb(c, "backfaces") ? 1 : 0) | (cb(c, "depth_feather") ? 2 : 0) |
                         (cb(c, "tint_mask") ? 4 : 0) | (cb(c, "fog") ? 8 : 0) | (cb(c, "additive") ? 16 : 0);
        R.run("sf_effects_shade", groups(N),
              {rast_b, f_norm, f_mid, R.stat("MAT_FAM"), R.stat("MAT_EXT2"),
               cols_buf(R, "effects", effects_cols()),
               ttab_buf(R, {"T_SF_FXM1", "T_SF_FXM2", "T_SF_FXM3", "T_SF_FXTINT"}), famtex(R),
               st.need("uv_b", who), wp, vcb, zl, eye, fwd, ts, fogcb(R), alb_b},
              Push().u(N).u(uint64_t(H) * W).u(ncol(R)).u(nmat(R)).i(tf_edge(R)).i(fe).u(flags)
                  .f(inv_s(R)).f(sc).f(bi));
        R.rec("wp_e", wp); R.rec("vcb", vcb); R.rec("zl_e", zl); R.rec("alb_b_fx", alb_b);
    }
    if (a.truthy("water_fancy")) {
        json ov = a.g("WATER_OV");
        if (ov.is_object()) for (auto& [k, v] : ov.items()) if (json_truthy(v))
            throw std::runtime_error("REFUSED: water_fancy_shade does not port WATER_OV overrides");
        int M = nmat(R);
        std::vector<int32_t> sl(size_t(M) * 5);
        const char* sn[] = {"T_WWAVES", "T_WFOAM", "T_WDEBRIS", "T_WDEBRISN", "T_WEFFECT"};
        for (int j = 0; j < 5; j++) { auto t = tab(R, sn[j], M); for (int i = 0; i < M; i++) sl[size_t(i) * 5 + j] = t[i]; }
        Tensor slots = R.stat_host("water_slots", {M, 5}, DType::I32, sl.data(), sl.size() * 4);
        Tensor weff = R.stat("WEFFECT"), noise = R.stat("_WATER_NOISE");
        int weff_n = (int)weff.dim(0);
        // frame = cat(eye, fwd, tsec) (B,7) -- host rows of this chunk
        std::vector<float> fr(size_t(Bn) * 7 + 3 * size_t(st.multi ? Bn : 1), 0.f);
        const HostArr &he = st.h.at("eye"), &hf = st.h.at("fwd"), &ht = st.h.at("tsec");
        for (int b = 0; b < Bn; b++) {
            for (int k = 0; k < 3; k++) { fr[b * 7 + k] = he.f32()[b * 3 + k]; fr[b * 7 + 3 + k] = hf.f32()[b * 3 + k]; }
            fr[b * 7 + 6] = ht.f32()[b];
        }
        Tensor frame = R.upload_vec("surf.water_frame", {(int64_t)fr.size()}, DType::F32, fr);
        // n_iter / ssr_n / inv_ssr_n: water_counts.comp maxima (dispatched in
        // surface_pbr) finished on the device into frame[B*7 + 0..2]
        R.run("water_counts_fin", 1, {st.need("water_red", who), frame}, Push().u(Bn).u(st.multi ? 1 : 0));
        auto P = a.gv("proj");
        if (P.size() != 16) throw std::runtime_error("vkr_render: water needs globals.proj (4,4)");
        double sx = (float)((double)(float)P[0] * 0.5), sy = (float)((double)(float)P[5] * 0.5);
        Tensor scene_z = frag_depth(R, "surf.water_sz", st.t["depth"], st.t["fg"]);
        Tensor cx = R.scratch("surf.water_cx", {Bn, H, W});
        std::vector<Tensor> bufs = {rast_b, f_mid, f_norm, R.stat("MAT_FAM"), R.stat("MAT_EXT2"),
                                    cols_buf(R, "water", water_cols()), slots, famtex(R), weff, noise,
                                    wp, vcb, st.t["alb"], scene_z, frame, cx, alb_b,
                                    st.multi ? layer_begins(R, st, "b") : R.dummy()};
        auto sd = v3(R, "sun_dir"), scol = v3(R, "SUN_COLOR"), sky = v3(R, "SKY_TOP");
        for (uint32_t pid : {0u, 1u}) {
            Push p;
            p.u(N).i(H).i(W).i(ncol(R)).i(tf_edge(R)).i(weff_n)
                .i(fam_id(R, "FAM_WATER_FANCY", "csgo_water_fancy.vfx")).i(0).i(0)
                .u(pid | 2u | (st.multi ? 4u : 0u))
                .f(1.0f / (float)W).f(1.0f / (float)H).f(0.0).f(sc).f(bi).f(sx).f(sy)
                .f(sd[0]).f(sd[1]).f(sd[2]).f(scol[0]).f(scol[1]).f(scol[2]).f(sky[0]).f(sky[1]).f(sky[2]);
            R.run("water_fancy_shade", groups(N), bufs, p);
        }
    }
    R.rec("alb_b_fam", alb_b);
}

// ------------------------------------------------------------------ sfam
static void pass_sfam(Renderer& R, St& st) {
    const char* who = "sfam";
    auto& a = R.B;
    Tensor mid = st.need("mid_o", who);
    int Bn = (int)mid.dim(0), H = (int)mid.dim(1), W = (int)mid.dim(2);
    uint64_t N = uint64_t(Bn) * H * W;
    Tensor wpos = st.has("wpos") ? st.t["wpos"] : st.need("wpos_o", who);
    Tensor eye = st.need("eye", who);
    Tensor alb_src = st.need("alb", who);
    R.rec("sfam_alb_in", alb_src);
    bool bu = a.truthy("sf_black_unlit") && fam_id(R, "FAM_BLACK_UNLIT", "csgo_black_unlit.vfx") >= 0;
    bool vl = a.truthy("sf_vertexlit") && fam_id(R, "FAM_VERTEXLIT", "csgo_vertexlitgeneric.vfx") >= 0;
    if (!bu && !vl) return;
    Tensor alb = R.copy_of("surf.sfam_alb", alb_src);
    Tensor unlit = st.has("unlit") ? R.copy_of("surf.sfam_unlit", st.t["unlit"])
                                   : R.zeros("surf.sfam_unlit", {Bn, H, W});
    if (bu) {
        refuse_sf(R, "black_unlit");
        R.run("sf_black_unlit_shade", groups(N),
              {wpos, eye, mid, R.stat("MAT_FAM"), R.stat("MAT_EXT2"),
               cols_buf(R, "black_unlit", BLACK_UNLIT_COLS), fogcb(R), alb, unlit},
              Push().u(N).u(uint64_t(H) * W).u(ncol(R))
                  .i(fam_id(R, "FAM_BLACK_UNLIT", "csgo_black_unlit.vfx")).f(inv_s(R)));
    }
    if (vl) {
        refuse_sf(R, "vertexlit");
        json c = sf_combo(R, "vertexlit");
        std::string baked = c.contains("baked") && c["baked"].is_string() ? c["baked"].get<std::string>() : "lightmap";
        if (baked != "lightmap" && baked != "auto")
            throw std::runtime_error("REFUSED: sf_vertexlit_shade ports baked=lightmap only");
        Tensor ind = st.get("indirect"), dro = st.get("dirocc"), ss = st.get("ss_shadow");
        uint32_t flags = (ind ? 1 : 0) | (dro ? 2 : 0) | (ss ? 4 : 0) | (cb(c, "detail") ? 8 : 0) |
                         (cb(c, "tint_mask") ? 16 : 0) | (cb(c, "spec_indirect") ? 32 : 0) |
                         (cb(c, "spec_direct") ? 64 : 0) | (cb(c, "translucent") ? 128 : 0) |
                         (cb(c, "alpha_test") ? 256 : 0) |
                         ((cb(c, "decal") && R.has_stat("T_DECAL")) ? 512 : 0) |
                         (cb(c, "self_illum") ? 1024 : 0);
        // multi-frame pass (vkr_render --cams-per-pass): each layer is its own
        // torch chunk, so the scroll time is that frame's tsec (flag 2048)
        bool per_frame_t = st.multi && st.has("tsec");
        if (per_frame_t) flags |= 2048;
        // torch's `_sft` = float(tsec[c0]): one float per chunk, its first frame
        float sft = 0.f;
        if (st.h.count("tsec")) sft = st.h.at("tsec").f32()[0];
        Tensor d = R.dummy();
        auto sd = v3(R, "sun_dir"), sc = v3(R, "SUN_COLOR"), ag = v3(R, "AMBIENT_GROUND"), as = v3(R, "AMBIENT_SKY");
        Push p;
        p.u(N).u(uint64_t(H) * W).u(W).u(ncol(R)).u(nmat(R)).u(tf_edge(R))
            .i(fam_id(R, "FAM_VERTEXLIT", "csgo_vertexlitgeneric.vfx")).u(flags).f(inv_s(R));
        for (auto* v : {&sd, &sc, &ag, &as}) p.f((*v)[0]).f((*v)[1]).f((*v)[2]);
        p.f(sft);
        R.run("sf_vertexlit_shade", groups(N),
              {st.need("uv_o", who), st.need("uv2_o", who), mid, R.stat("MAT_FAM"), R.stat("MAT_EXT2"),
               cols_buf(R, "vertexlit", VERTEXLIT_COLS),
               ttab_buf(R, {"T_SF_VLTINT", "T_SF_VLAO", "T_SF_VLMETAL", "T_DETAIL", "T_SF_VLDETMASK",
                            "T_DECAL", "T_SF_VLSELFILLUM"}),
               famtex(R), alb_src, st.need("nmap", who), wpos, eye, st.need("n_geo", who),
               st.need("tan4", who), st.need("vc_o", who), ind ? ind : d, dro ? dro : d, ss ? ss : d,
               st.need("nrm", who), st.need("view", who), fogcb(R), alb, unlit,
               per_frame_t ? st.need("tsec", who) : d},
              p);
    }
    st.t["alb"] = alb;
    st.t["unlit"] = unlit;
    R.rec("alb", alb);
    R.rec("unlit", unlit);
    R.rec("sfam_alb", alb);
    R.rec("sfam_unlit", unlit);
}

void register_surf(PassReg& r) {
    r.fns["surface_pbr"] = pass_surface_pbr;
    r.fns["sfam"] = pass_sfam;
}

}  // namespace vkrn
