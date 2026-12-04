// C++ port of src/vk_render/passes_geom.py: raster -> albedo -> mask -> blend,
// and the output tail sky -> hdr -> tone -> b3 blur. Function-for-function;
// see the Python module for the torch references of every step.
#include <cmath>
#include <cstdio>

#include "engine_exposure.hpp"
#include "renderer.hpp"

namespace vkrn {

static constexpr float FAR = 1e9f;

// --engine-exposure on (FIXES.md #15b): the exporter ships ENGINE_POST_PARAMS
// (the EnginePost push block, packed by tone_lut.engine_params) and AE_PARAMS.
bool engine_exposure_on(Renderer& R) {
    return R.B.as("engine_exposure", "off") == "on";
}

// one controller per session agent, advanced in frame order (72_scope.py
// _ae_state; the warm-up is torch's and is not replayed here)
static std::map<int, EngineExposureCtl> g_ae;
static std::map<int, float> g_ae_row_e;

float engine_row_exposure(int frame) {
    auto it = g_ae_row_e.find(frame);
    return it == g_ae_row_e.end() ? 1.0f : it->second;
}

static Push engine_push(Renderer& R, uint32_t hw, uint32_t npx, bool wf, bool wu8, bool store) {
    const NpyArray& p = R.B.stat("ENGINE_POST_PARAMS");
    Push q;
    q.u(hw).u(npx).u(wf ? 1 : 0).u(wu8 ? 1 : 0).u(store ? 1 : 0);
    q.raw(p.data, p.nbytes);
    return q;
}

// engine_post.comp over (B,H,W,3) float32 `src` with per-frame exposures `e`
void engine_post(Renderer& R, const std::string& key, const Tensor& src, const Tensor& e,
                 int Bn, int H, int W, bool store, const Tensor& out_u8, const Tensor& outf) {
    Tensor cc = R.B.has_static("CC_LUT") ? R.stat("CC_LUT") : R.dummy();
    uint32_t npx = uint32_t(Bn) * H * W;
    R.run("engine_post", groups(npx),
          {src, e, cc, out_u8 ? out_u8 : R.dummy(), outf ? outf : R.dummy()},
          engine_push(R, uint32_t(H) * W, npx, bool(outf), bool(out_u8), store));
    (void)key;
}

// 72_scope.py _ae_expose for each frame of the chunk: step the agent's
// controller with the previous frame's L, pre-multiply the sky, store, build
// the histogram (ae_frame.comp), average it (ae_lum.comp), read L back.
static void ae_expose(Renderer& R, St& st, const Tensor& rgb) {
    const NpyArray& ap = R.B.stat("AE_PARAMS");
    const float* aep = ap.as<float>();
    double dt = 1.0 / std::max(R.B.fps, 1);
    uint32_t hw = uint32_t(st.H) * st.W;
    Tensor fg_f = st.need("fg_f", "hdr_store");
    Tensor sums = R.zeros("geom.ae_sums", {st.B}, DType::U32);
    Tensor lum = R.scratch("geom.ae_lum", {st.B});
    double inv_npx = 1.0 / std::max(double(hw), 1.0);
    std::vector<float> es(st.B);
    for (int b = 0; b < st.B; b++) {
        int f = st.frame_at(b);
        int ag = R.B.frame_val<int32_t>("agent", f);
        auto it = g_ae.find(ag);
        if (it == g_ae.end()) it = g_ae.emplace(ag, EngineExposureCtl::from_params(aep)).first;
        EngineExposureCtl& c = it->second;
        float e = c.step(c.pending_L, dt);
        R.run("ae_frame", groups(hw), {rgb, fg_f, sums}, Push().u(hw).u(b).f(e));
        R.run("ae_lum", 1, {sums, lum}, Push().u(b).u(1).raw(&inv_npx, 8));
        std::vector<uint8_t> lb = R.read_now(lum);
        float L;
        memcpy(&L, lb.data() + 4 * size_t(b), 4);
        c.pending_L = L;
        es[b] = e;
        g_ae_row_e[f] = e;
    }
    st.t["ae_e"] = R.upload_vec("geom.ae_e", {st.B}, DType::F32, es);
    R.rec("ae_exposure", st.t["ae_e"]);
}

static bool py_eq(const json& a, const json& b) {
    if (a.is_null() || b.is_null()) return a.is_null() && b.is_null();
    if ((a.is_number() || a.is_boolean()) && (b.is_number() || b.is_boolean()))
    {
        auto num = [](const json& j) { return j.is_boolean() ? (j.get<bool>() ? 1.0 : 0.0) : j.get<double>(); };
        return num(a) == num(b);
    }
    return a == b;
}

// passes_geom._REQUIRE / _check_flags
static void check_flags(Renderer& R) {
    static bool done = false;
    if (done) return;
    static const std::vector<std::pair<const char*, json>> req = {
        {"mip", "off"}, {"secondary_uv", "off"}, {"cc_mode", "tint"},
        {"model_tint", "always"}, {"blend_weight", "vpaint"}, {"mboit", "off"},
        {"overlay_blend", false}, {"mask_normals", false}, {"foliage", false},
        {"glass", false}, {"water", false}, {"translucent", false},
        {"additive_blend", false}, {"opaque_fade", false}, {"paint_vertex_colors", false},
        {"complex_tint", false}, {"fam_only", nullptr}, {"layer3", false},
        {"detail_texture", false}, {"texture_animation", false},
        // tonemap / srgb_encode / post chain: exact via static/TONE_LUT_* (FIXES.md #8)
        {"bloom", false}, {"supersample", 1}, {"cmaa", "off"},
        {"auto_exposure", false},   // --engine-exposure on: ported (FIXES.md #15b)
        {"gt_lm_direction", nullptr},   // FIXES.md #16: direction page torch-only
        {"vc_tint", "off"}, {"tint_space", "srgb"},   // FIXES.md #8, torch-only
        {"fog", false}, {"hdr_scene_format", "VK_FORMAT_R16G16B16A16_SFLOAT"}};
    // the exporter ships TONE_LUT_F exactly when the run is on the engine chain
    // (tone_lut.tone_mode == 2); a non-default display path without it is unported
    {
        auto& a0 = R.B.m["args"];
        bool chain = (a0.contains("tonemap") && a0["tonemap"] != "off") ||
                     (a0.contains("srgb_encode") && a0["srgb_encode"] != "pow22");
        if (engine_exposure_on(R)) {
            if (!R.B.has_static("ENGINE_POST_PARAMS") || !R.B.has_static("AE_PARAMS"))
                throw std::runtime_error("REFUSED: --engine-exposure on bundle carries no "
                                         "static/ENGINE_POST_PARAMS + AE_PARAMS (re-export "
                                         "with this tree)");
        } else if (chain && !R.B.has_static("TONE_LUT_F"))
            throw std::runtime_error("REFUSED: bundle runs a post chain but carries no "
                                     "static/TONE_LUT_F (re-export with this tree)");
    }
    std::string bad;
    auto& args = R.B.m["args"];
    for (auto& [k, v] : req)
        if (args.contains(k) && !py_eq(args[k], v)) bad += std::string(" --") + k + "=" + args[k].dump();
    if (R.B.af("depth_bias", 0) > 0) bad += " --depth-bias>0";
    if (!bad.empty())
        throw std::runtime_error("REFUSED: vulkan passes_geom ports the production flag set only; "
                                 "this run differs in:" + bad);
    done = true;
}

static std::pair<Tensor, int> textures(Renderer& R) {
    Tensor t = R.stat("textures");
    if (t.shape.size() != 4 || t.dim(3) != 4 || t.dim(1) != t.dim(2))
        throw std::runtime_error("textures must be (M,T,T,4) uint8");
    return {t.as(DType::U32, {t.dim(0), t.dim(1), t.dim(2)}), (int)t.dim(1)};
}

// Engine material colour (FIXES.md #9): shade_albedo b10..b13 + push tail
// (ecc_on, TM, npages). Layout in shaders/shade_albedo.comp; the tables are
// packed once by stages/04_part.py (ECC_TAB / ECC_PAGES) and exported as
// statics. Absent -> dummy bindings, ecc_on = 0.
static void ecc_args(Renderer& R, const Tensor& mids, const Tensor& vc, const Tensor& dummy,
                     std::vector<Tensor>& bufs, Push& pc) {
    if (!R.has_stat("ECC_TAB") || !bool(vc)) {
        for (int k = 0; k < 4; k++) bufs.push_back(dummy);
        pc.u(0).i(1).i(0);
        return;
    }
    Tensor pg = R.stat("ECC_PAGES");
    bufs.push_back(mids);
    bufs.push_back(vc);
    bufs.push_back(R.stat("ECC_TAB"));
    bufs.push_back(pg.as(DType::U32, {pg.dim(0) / 4}));
    pc.u(1).i((int)R.B.gi("ECC_TM", 1)).i((int)R.B.gi("ECC_K", 0));
}

static std::vector<int64_t> dims3(const St& st) { return {st.B, st.H, st.W}; }
static std::vector<int64_t> dims4(const St& st, int64_t c) { return {st.B, st.H, st.W, c}; }

// ------------------------------------------------------------------ raster
static void pass_raster(Renderer& R, St& st) {
    check_flags(R);
    Tensor clip = st.need("clip", "raster");
    st.B = (int)(clip.shape.size() == 3 ? clip.dim(0) : 1);
    st.H = R.B.H; st.W = R.B.W;
    uint64_t npix = uint64_t(st.B) * st.H * st.W;
    uint32_t V = (uint32_t)(clip.shape.size() == 3 ? clip.dim(1) : clip.dim(0));
    Tensor uv_attr = st.get("uv_attr");
    for (char c : std::string("okb")) {
        std::string s(1, c);
        Tensor tri = st.get("tri_" + s);
        if (!tri || tri.dim(0) == 0) {           // empty class: torch zeros
            st.t["rast_" + s] = R.zeros("geom.rast_" + s, dims4(st, 4));
            st.t["uv_" + s] = R.zeros("geom.uv_" + s, dims4(st, 2));
            st.t.erase("tri_" + s);
            continue;
        }
        Tensor r = R.scratch("geom.rast_" + s, dims4(st, 4));
        if (st.multi) R.raster_ranged(clip, tri, st.lay.at(s), V, st.H, st.W, r);
        else R.raster(clip, tri, st.B, V, (uint32_t)tri.dim(0), st.H, st.W, r);
        st.t["rast_" + s] = r;
        Tensor out = R.scratch("geom.uv_" + s, dims4(st, 2));
        R.run("interpolate", groups(npix), {r, uv_attr, tri, out}, Push().u(npix).u(2));
        st.t["uv_" + s] = out;
    }
    st.t["uv_rast_o"] = st.t["uv_o"];
    for (auto n : {"rast_o", "rast_k", "rast_b"}) R.rec(n, st.t[n]);
    R.rec("uv_rast_o", st.t["uv_o"]);
    R.rec("uv_k", st.t["uv_k"]);
    R.rec("uv_b", st.t["uv_b"]);
}

// ------------------------------------------------------------------ albedo
static void pass_albedo(Renderer& R, St& st) {
    uint64_t npix = uint64_t(st.B) * st.H * st.W;
    int fam_unattr = (int)R.B.gi("FAM_UNATTRIBUTED", -1);
    bool has_fam = R.B.has_static("MAT_FAM");
    Tensor rast = st.get("rast_o"), tri = st.get("tri_o");
    auto d3 = dims3(st);
    if (!tri) {                                    // empty opaque class (#83)
        st.t["alb"] = R.zeros("geom.alb", dims4(st, 4));
        st.t["w_eff"] = R.zeros("geom.w_eff", d3);
        st.t["nrm"] = R.zeros("geom.nrm", dims4(st, 3));
        st.t["fg"] = R.zeros("geom.fg", d3, DType::U8);
        st.t["own_o"] = R.zeros("geom.own_o", d3, DType::U8);
        st.t["depth"] = R.full_f("geom.depth", d3, FAR);
        if (has_fam) st.t["fam_pix"] = R.full_i("geom.fam_pix", d3, fam_unattr);
        else st.t.erase("fam_pix");
        st.t["mid_o"] = st.t["i_o"] = R.zeros("geom.mid_o", d3, DType::I32);
        return;
    }
    st.t["uv2_o"] = st.has("uv2_attr") ? interp(R, "geom.uv2_o", rast, st.t["uv2_attr"], tri) : Tensor{};
    st.t["vc_o"] = st.has("vc_attr") ? interp(R, "geom.vc_o", rast, st.t["vc_attr"], tri) : Tensor{};
    if (!st.has("vpaint_attr"))
        throw std::runtime_error("REFUSED: vulkan albedo needs VPAINT (vpaint_attr): "
                                 "--blend-weight vpaint is the only ported weight");
    Tensor vp = interp(R, "geom.vp_o", rast, st.t["vpaint_attr"], tri);
    st.t["vp_o"] = vp.view(d3);
    auto [texb, T] = textures(R);
    Tensor alb = R.scratch("geom.alb_shade", dims4(st, 4));
    Tensor weff = R.scratch("geom.w_eff", d3);
    int remap = R.B.has_a("vpaint_remap") ? (R.B.truthy("vpaint_remap") ? 1 : 0) : 1;
    std::vector<Tensor> ab{rast, st.t["uv_o"], vp, st.need("tri_mat_o", "albedo"),
                           st.need("tri_mat2_o", "albedo"), st.need("tri_has2_o", "albedo"),
                           st.need("tri_params_o", "albedo"), texb, alb, weff};
    Push ap = Push().u(npix).i(T).u(remap);
    ecc_args(R, st.need("tri_mid_o", "albedo"), st.get("vc_o"), rast, ab, ap);
    R.run("shade_albedo", groups(npix), ab, ap);
    st.t["alb"] = alb;
    st.t["w_eff"] = weff;
    R.rec("uv_o", st.t["uv_o"]);
    R.rec("uv2_o", st.get("uv2_o"));
    R.rec("vc_o", st.get("vc_o"));
    R.rec("vp_o", st.t["vp_o"]);
    R.rec("w_eff", weff);
    R.rec("alb_shade", alb);
    // opaque state (80_render_window.py:208-214, 583-640)
    bool f_fam = st.has("tri_fam_o");
    Tensor f_mid = st.need("tri_mid_o", "albedo");
    Tensor fg = R.scratch("geom.fg", d3, DType::U8), depth = R.scratch("geom.depth", d3);
    Tensor nrm = R.scratch("geom.nrm", dims4(st, 3)), fam_pix = R.scratch("geom.fam_pix", d3, DType::I32);
    Tensor own = R.scratch("geom.own_o", d3, DType::U8), mid_o = R.scratch("geom.mid_o", d3, DType::I32);
    Tensor i_o = R.scratch("geom.i_o", d3, DType::I32);
    Tensor ffam = f_fam ? st.t["tri_fam_o"] : f_mid;
    R.run("opaque_init", groups(npix),
          {rast, st.need("tri_norm_o", "albedo"), ffam, f_mid, fg, depth, nrm, fam_pix, own, mid_o, i_o},
          Push().u(npix).i(fam_unattr).u(f_fam ? 1 : 0));
    st.t["fg"] = fg; st.t["depth"] = depth; st.t["nrm"] = nrm;
    if (f_fam) st.t["fam_pix"] = fam_pix; else st.t.erase("fam_pix");
    st.t["own_o"] = own; st.t["mid_o"] = mid_o; st.t["i_o"] = i_o;
    st.t["fg_o"] = fg; st.t["depth_o"] = depth;
    // sf_effects' scene depth = _frag_depth(depth_o, fg_o) of the OPAQUE class
    st.t["zl_o"] = frag_depth(R, "geom.zl_o", depth, fg);
    R.rec("fg_o", fg); R.rec("depth_o", depth); R.rec("i_o", i_o); R.rec("mid_o", mid_o);
}

// ------------------------------------------------------------------ mask
static void pass_mask_class(Renderer& R, St& st) {
    uint64_t npix = uint64_t(st.B) * st.H * st.W;
    R.rec("alb_opaque", st.get("alb")); R.rec("fg_opaque", st.get("fg"));
    R.rec("nrm_opaque", st.get("nrm")); R.rec("depth_opaque", st.get("depth"));
    R.rec("fam_pix_opaque", st.get("fam_pix")); R.rec("own_o_opaque", st.get("own_o"));
    if (!st.has("tri_k")) return;
    auto [texb, T] = textures(R);
    bool f_fam = st.has("tri_fam_k");
    Tensor fam_pix = st.get("fam_pix");
    bool has_fam = f_fam && bool(fam_pix);
    Tensor f_mat = st.need("tri_mat_k", "mask_class");
    Tensor ff = has_fam ? st.t["tri_fam_k"] : f_mat;
    R.run("mask_class", groups(npix),
          {st.t["rast_k"], st.t["uv_k"], f_mat, st.need("tri_cut_k", "mask_class"),
           st.need("tri_norm_k", "mask_class"), ff, texb, st.t["alb"], st.t["nrm"], st.t["depth"],
           st.t["fg"], has_fam ? fam_pix : st.t["depth"], st.t["own_o"]},
          Push().u(npix).i(T).u(has_fam ? 1 : 0));
    R.rec("alb_mask", st.t["alb"]); R.rec("fg_mask", st.t["fg"]); R.rec("depth_mask", st.t["depth"]);
    R.rec("nrm_mask", st.t["nrm"]); R.rec("fam_pix_mask", fam_pix); R.rec("own_o_mask", st.t["own_o"]);
}

// ------------------------------------------------------------------ blend
static void zfc(Renderer& R, St& st) {
    st.t["zfc"] = frag_depth(R, "geom.zfc", st.t["depth"], st.t["fg"]);
    R.rec("zfc", st.t["zfc"]);
}

static void unlit_init(Renderer& R, St& st) {
    if (!st.has("unlit")) st.t["unlit"] = R.zeros("geom.unlit", dims3(st));
}

void blend_families(Renderer& R, St& st);   // passes_surf.cpp

static void pass_blend_class(Renderer& R, St& st) {
    uint64_t npix = uint64_t(st.B) * st.H * st.W;
    if (!st.has("tri_b")) {
        R.rec("alb_blend", st.t["alb"]); R.rec("fg_blend", st.t["fg"]); R.rec("nrm_blend", st.t["nrm"]);
        zfc(R, st);
        unlit_init(R, st);
        return;
    }
    Tensor rast = st.t["rast_b"], tri = st.t["tri_b"];
    bool f_fam = st.has("tri_fam_b");      // MAT_FAM[tri_mid_b], gathered on the device
    Tensor vp = interp(R, "geom.vp_b", rast, st.t["vpaint_attr"], tri);
    // vcb before shade_albedo: the engine colour path reads the instance
    // tint; passes_surf reuses st.t["blend_vcb"] when present.
    if (st.has("vc_attr")) st.t["blend_vcb"] = interp(R, "geom.blend_vcb", rast, st.t["vc_attr"], tri);
    auto [texb, T] = textures(R);
    Tensor alb_b = R.scratch("geom.alb_b", dims4(st, 4));
    Tensor wb = R.scratch("geom.w_b", dims3(st));
    int remap = R.B.has_a("vpaint_remap") ? (R.B.truthy("vpaint_remap") ? 1 : 0) : 1;
    std::vector<Tensor> ab{rast, st.t["uv_b"], vp, st.need("tri_mat_b", "blend"),
                           st.need("tri_mat2_b", "blend"), st.need("tri_has2_b", "blend"),
                           st.need("tri_params_b", "blend"), texb, alb_b, wb};
    Push ap = Push().u(npix).i(T).u(remap);
    ecc_args(R, st.need("tri_mid_b", "blend"), st.get("blend_vcb"), rast, ab, ap);
    R.run("shade_albedo", groups(npix), ab, ap);
    st.t["alb_b"] = alb_b;
    R.rec("vp_b", vp.view(dims3(st)));
    R.rec("alb_b", alb_b);
    // torch runs effects + water INSIDE _shade_blend, between the blend
    // class's shade_albedo and its composite (passes_surf.blend_families)
    blend_families(R, st);
    alb_b = st.t["alb_b"];
    Tensor fam_pix = st.get("fam_pix");
    bool has_fam = f_fam && bool(fam_pix);
    Tensor nb = st.need("tri_norm_b", "blend");
    Tensor ff = has_fam ? st.t["tri_fam_b"] : nb;
    R.run("shade_blend", groups(npix),
          {rast, alb_b, nb, ff, st.t["alb"], st.t["nrm"], st.t["depth"], st.t["fg"],
           has_fam ? fam_pix : st.t["depth"], st.t["own_o"]},
          Push().u(npix).u(has_fam ? 1 : 0));
    R.rec("alb_blend", st.t["alb"]); R.rec("fg_blend", st.t["fg"]); R.rec("nrm_blend", st.t["nrm"]);
    R.rec("fam_pix_blend", fam_pix); R.rec("own_o_blend", st.t["own_o"]);
    zfc(R, st);
    unlit_init(R, st);
}

// ------------------------------------------------------------------ sky
static void pass_sky_pass(Renderer& R, St& st) {
    uint64_t npix = uint64_t(st.B) * st.H * st.W;
    if (!R.B.has_static("SKY_CUBE"))
        throw std::runtime_error("REFUSED: vulkan sky_pass needs SKY_CUBE (the gradient sky "
                                 "fallback is not ported)");
    Tensor cube = R.stat("SKY_CUBE");
    int N = (int)cube.dim(1);
    Tensor composed = st.need("composed", "sky_pass");
    Tensor rgb = R.scratch("geom.scene_rgb", dims4(st, 3));
    flip_rows(R, composed, rgb, st.B, st.H, size_t(st.W) * 3 * 4);
    Tensor fg_f = R.scratch("geom.fg_f", dims3(st), DType::U8);
    flip_rows(R, st.t["fg"], fg_f, st.B, st.H, size_t(st.W));
    // inv(chunk mvp) per frame -- computed by the exporter with torch's own
    // op on the chunk's batch (frames/sky_inv; FIXES.md #2)
    std::vector<float> inv(size_t(st.B) * 16);
    for (int i = 0; i < st.B; i++) memcpy(&inv[i * 16], R.B.frame_row("sky_inv", st.frame_at(i)), 64);
    Tensor invb = R.upload_vec("geom.sky_inv", {st.B, 4, 4}, DType::F32, inv);
    int tb = st.multi ? st.orig_B : st.B;   // torch inverts the chunk's own batch (gemm when 1)
    double th = R.B.af("sky_cube_zrot", 115.0) * 3.141592653589793 / 180.0;
    auto push = [&](uint32_t wa) {
        return Push().u(st.B).u(st.H).u(st.W).i(N).f((float)std::cos(th)).f((float)std::sin(th))
            .f((float)R.B.gf("SKY_LEVEL", 0)).u(wa).u(tb == 1 ? 1 : 0);
    };
    if (R.checking()) {
        Tensor sky = R.scratch("geom.sky", dims4(st, 3));
        R.run("sky_pass", groups(npix), {invb, cube, fg_f, sky}, push(1));
        R.rec("sky", sky);
    }
    R.run("sky_pass", groups(npix), {invb, cube, fg_f, rgb}, push(0));
    st.t["scene_rgb"] = rgb;
    st.t["fg_f"] = fg_f;
    R.rec("scene_rgb", rgb);
}

static void pass_hdr_store(Renderer& R, St& st) {
    Tensor rgb = st.need("scene_rgb", "hdr_store");
    if (R.B.as("hdr_scene_format", "VK_FORMAT_R16G16B16A16_SFLOAT") != "VK_FORMAT_R16G16B16A16_SFLOAT")
        throw std::runtime_error("REFUSED: vulkan hdr_store ports RGBA16F only");
    if (engine_exposure_on(R)) ae_expose(R, st, rgb);
    R.run("hdr_store", groups(rgb.numel()), {rgb}, Push().u(rgb.numel()));
    st.t["hdr"] = rgb;
    R.rec("hdr", rgb);
}

static void pass_tone_encode(Renderer& R, St& st) {
    Tensor hdr = st.need("hdr", "tone_encode");
    uint64_t n = hdr.numel();
    if (engine_exposure_on(R)) {
        Tensor out = R.scratch("geom.post_encode_u8", hdr.shape, DType::U8);
        bool chk = R.checking();
        Tensor outf = chk ? R.scratch("geom.encoded", hdr.shape) : Tensor{};
        engine_post(R, "geom", hdr, st.need("ae_e", "tone_encode"), st.B, st.H, st.W, false,
                    out, outf);
        st.t["post_encode_u8"] = out;
        if (chk) R.rec("encoded", outf);
        R.rec("post_encode_u8", out);
        return;
    }
    // passes_geom.tone_lut(): exact _tone_encode for every float16 in [0, 1]
    // (torch runs the tail in float64: pow with the double 1/2.2, trunc(x*255))
    static std::vector<float> lfv;
    static std::vector<uint8_t> luv;
    if (lfv.empty()) {
        for (uint32_t h = 0; h <= 0x3C00; h++) {
            uint32_t e = (h >> 10) & 31, mnt = h & 1023;
            double x = e == 0 ? std::ldexp((double)mnt, -24) : std::ldexp(1.0 + mnt / 1024.0, (int)e - 15);
            double y = std::pow(x, 1 / 2.2);
            lfv.push_back((float)y);
            luv.push_back((uint8_t)(y * 255));
        }
    }
    Tensor lf = R.stat_host("tone_lut_f", {(int64_t)lfv.size()}, DType::F32, lfv.data(), lfv.size() * 4);
    Tensor lu = R.stat_host("tone_lut_u8", {(int64_t)luv.size()}, DType::U8, luv.data(), luv.size());
    Tensor out = R.scratch("geom.post_encode_u8", hdr.shape, DType::U8);
    bool chk = R.checking();
    Tensor outf = chk ? R.scratch("geom.encoded", hdr.shape) : hdr;
    // FIXES.md #8: when the exporter ran the engine post chain it ships the
    // exact per-channel table (static/TONE_LUT_F/U8, tone_lut.tone_lut_engine)
    // and the kernel reads it in mode 2; otherwise the legacy powf path.
    uint32_t mode = 0;
    if (R.B.has_static("TONE_LUT_F")) {
        lf = R.stat("TONE_LUT_F");
        lu = R.stat("TONE_LUT_U8");
        mode = 2;
    }
    R.run("tone_encode", groups(n), {hdr, out, outf, lf, lu}, Push().u(n).u(chk ? 1 : 0).u(mode));
    st.t["post_encode_u8"] = out;
    if (chk) R.rec("encoded", outf);
    R.rec("post_encode_u8", out);
}

static void pass_b3_blur(Renderer& R, St& st) {
    Tensor src = st.has("pre_blur_u8") ? st.t["pre_blur_u8"] : st.need("post_encode_u8", "b3_blur");
    int Bn = (int)src.dim(0), H = (int)src.dim(1), W = (int)src.dim(2);
    Tensor dst = src;
    if (R.B.ai("b3_filters", 1)) {
        dst = R.scratch("geom.post_blur_u8", src.shape, DType::U8);
        R.run("b3_blur", groups(uint64_t(Bn) * H * W), {src, dst},
              Push().u(Bn).u(H).u(W).u(5).u(0).f(1.0 / W).f(1.0 / H)
                  .f(1.0f / (float)W).f(1.0f / (float)H));
    }
    st.t["post_blur_u8"] = dst;
    st.t["frame"] = dst;
    R.rec("pre_blur_u8", src);
    R.rec("post_blur_u8", dst);
}

void register_geom(PassReg& r) {
    r.fns["raster"] = pass_raster;
    r.fns["albedo"] = pass_albedo;
    r.fns["mask_class"] = pass_mask_class;
    r.fns["blend_class"] = pass_blend_class;
    r.fns["sky_pass"] = pass_sky_pass;
    r.fns["hdr_store"] = pass_hdr_store;
    r.fns["tone_encode"] = pass_tone_encode;
    r.fns["b3_blur"] = pass_b3_blur;
}

}  // namespace vkrn
