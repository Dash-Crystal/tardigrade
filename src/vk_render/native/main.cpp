// vkr_render BUNDLE_DIR [--device N] [--frames A:B] [--aov-dump DIR] [--png-dir DIR]
//            [--out PATH] [--slots N] [--no-video] [--stats-json PATH] [--repeat K]
//
// The native per-frame driver (CONTRACT.md "Native driver"): reads a scene
// bundle, records every batch's passes into one command buffer per batch
// (CmdList), keeps --slots batches in flight (fence per slot, persistent
// device buffers, per-slot upload/readback rings), and hands finished frames
// to a background writer thread (ffmpeg pipes / PNGs). Control flow is
// vk_render_window's: batch-pre passes, one pass list per inner chunk,
// device-side concat of the chunk outputs, batch-post passes.
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>

#include "bundle.hpp"
#include "output.hpp"
#include "renderer.hpp"

#ifndef VKR_DEFAULT_SPV_DIR
#define VKR_DEFAULT_SPV_DIR "spv"
#endif

using namespace vkrn;

static const std::vector<std::string> kDefaultPasses = {
    "cluster_visibility", "lod_select", "raster", "albedo", "surface_pbr", "mask_class",
    "blend_class", "lightmap_uv", "dirocc", "ss_shadow", "weather", "sfam", "gt_baked",
    "gt_baked_probe", "gt_csm_shadow", "gt_compose", "lmg_family_shade", "sun_specular",
    "sky_pass", "hdr_store", "tone_encode", "playermodels", "b3_blur"};
static const std::vector<std::string> kBatchPre = {"cluster_visibility"};
static const std::vector<std::string> kBatchPost = {"playermodels", "b3_blur"};
// the surface _post_chain receives (81_vk_backend VK_POSTCHAIN_IN), snapshotted
// before the first post-chain pass
static const std::vector<std::string> kPostchainIn = {
    "alb", "nrm", "fg", "depth", "n_geo", "tan4", "view", "rough", "metal", "ao", "emis",
    "own_o", "unlit", "fam_pix"};
static const char* kFirstPostchain = "gt_baked";
static const std::set<std::string> kGeoNames = {
    "clip", "uv_attr", "uv2_attr", "vc_attr", "vpaint_attr", "vpos_attr", "tri_o", "tri_k",
    "tri_b", "tri_mat_o", "tri_mid_o", "tri_cut_k", "tri_mat2_o", "tri_has2_o", "tri_params_o",
    "tri_norm_o", "tri_mat_k", "tri_norm_k", "tri_mid_k", "tri_mat_b", "tri_mat2_b",
    "tri_has2_b", "tri_params_b", "tri_norm_b", "tri_mid_b", "lod_idx", "lod_lvl"};

struct BatchRec {
    int index = -1, f0 = 0, f1 = 0;
    std::vector<Capture> caps;
    std::vector<std::pair<int, int>> rows;     // world_rows (batch-relative)
    std::shared_ptr<vkr::Buffer> frame_rb;
    std::vector<vkr::CmdList::Timing> seg;
    double sync_ms = 0;
};

struct Stats {
    std::map<std::string, double> pass_ms, kernel_ms;
    std::map<std::string, int> kernel_calls;
    double gpu_ms = 0, sync_ms = 0;
    void add(const std::vector<vkr::CmdList::Timing>& t) {
        for (auto& x : t) {
            pass_ms[x.pass] += x.ms;
            kernel_ms[x.kernel] += x.ms;
            kernel_calls[x.kernel]++;
            gpu_ms += x.ms;
        }
    }
};

static void usage() {
    fprintf(stderr,
            "usage: vkr_render BUNDLE_DIR [--device N] [--frames A:B] [--aov-dump DIR]\n"
            "                  [--png-dir DIR] [--out PATH] [--slots N] [--no-video]\n"
            "                  [--stats-json PATH] [--repeat K]\n");
}

static void write_aov(const std::string& dir, BatchRec& br) {
    // last capture of a name within a chunk wins (Python dict semantics); chunk
    // arrays concatenate on the batch axis; geometry is name, name@1, ...
    std::map<std::string, std::map<int, Capture*>> by;
    std::vector<std::string> order;
    for (auto& c : br.caps) {
        if (!by.count(c.name)) order.push_back(c.name);
        by[c.name][c.chunk_index] = &c;
    }
    char p[64];
    snprintf(p, sizeof p, "/chunk%04d.npz", br.index);
    NpzWriter w(dir + p);
    for (auto& name : order) {
        auto& m = by[name];
        bool geo = kGeoNames.count(name) || m.begin()->second->geo;
        auto bytes = [](Capture* c) {
            size_t n = 1;
            for (auto s : c->shape) n *= size_t(s);
            n *= dtype_size(c->dt);
            c->rb->invalidate_host(0, n);
            return std::make_pair((const uint8_t*)c->rb->mapped, n);
        };
        if (geo || m.size() == 1) {
            int j = 0;
            for (auto& [ci, c] : m) {
                auto [d, n] = bytes(c);
                w.add(j == 0 ? name : name + "@" + std::to_string(j), c->dt, c->shape, d, n);
                j++;
            }
            continue;
        }
        Capture* c0 = m.begin()->second;
        bool same = true;
        int64_t lead = 0;
        for (auto& [ci, c] : m) {
            if (c->dt != c0->dt || c->shape.size() != c0->shape.size() ||
                !std::equal(c->shape.begin() + 1, c->shape.end(), c0->shape.begin() + 1))
                same = false;
            lead += c->shape.empty() ? 1 : c->shape[0];
        }
        if (!same) {
            int j = 0;
            for (auto& [ci, c] : m) {
                auto [d, n] = bytes(c);
                w.add(j == 0 ? name : name + "@" + std::to_string(j), c->dt, c->shape, d, n);
                j++;
            }
            continue;
        }
        std::vector<uint8_t> all;
        for (auto& [ci, c] : m) { auto [d, n] = bytes(c); all.insert(all.end(), d, d + n); }
        auto shape = c0->shape;
        shape[0] = lead;
        w.add(name, c0->dt, shape, all.data(), all.size());
    }
    int32_t f0 = br.f0, ch = br.index;
    w.add("frame0", DType::I32, {}, &f0, 4);
    std::vector<int32_t> rows;
    for (auto& r : br.rows) { rows.push_back(r.first); rows.push_back(r.second); }
    w.add("world_rows", DType::I32, {(int64_t)br.rows.size(), 2}, rows.data(), rows.size() * 4);
    w.add("chunk", DType::I32, {}, &ch, 4);
    w.close();
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string bdir = argv[1], aov_dir, png_dir, out_override, stats_path;
    int device = 0, fa = -1, fb = -1, slots = 2, repeat = 1;
    bool no_video = false;
    if (const char* e = getenv("VKR_DEVICE")) device = atoi(e);
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); exit(2); }
            return argv[++i];
        };
        if (a == "--device") device = std::stoi(next());
        else if (a == "--frames") {
            std::string s = next();
            auto c = s.find(':');
            if (c == std::string::npos) { usage(); return 2; }
            if (c > 0) fa = std::stoi(s.substr(0, c));
            if (c + 1 < s.size()) fb = std::stoi(s.substr(c + 1));
        } else if (a == "--aov-dump") aov_dir = next();
        else if (a == "--png-dir") png_dir = next();
        else if (a == "--out") out_override = next();
        else if (a == "--slots") slots = std::max(1, std::stoi(next()));
        else if (a == "--no-video") no_video = true;
        else if (a == "--stats-json") stats_path = next();
        else if (a == "--repeat") repeat = std::max(1, std::stoi(next()));
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    try {
        Bundle bundle(bdir);
        std::string spv = getenv("VKR_SPV_DIR") ? getenv("VKR_SPV_DIR") : VKR_DEFAULT_SPV_DIR;
        vkr::Context ctx(device, spv);
        fprintf(stderr, "vkr_render: device %d %s uuid %s; bundle %s: %d frames %dx%d (render %dx%d), "
                        "batch %d, inner chunk %d\n",
                device, ctx.device_name().c_str(), ctx.device_uuid().c_str(), bdir.c_str(),
                bundle.nframes, bundle.Wo, bundle.Ho, bundle.W, bundle.H, bundle.batch, bundle.chunk);

        PassReg& reg = registry();
        register_frame(reg); register_geom(reg); register_surf(reg);
        register_light(reg); register_players(reg);
        std::vector<std::string> passes = bundle.m.contains("passes")
            ? bundle.m["passes"].get<std::vector<std::string>>() : kDefaultPasses;
        std::string missing;
        for (auto& p : passes) if (!reg.fns.count(p)) missing += " " + p;
        if (!missing.empty()) throw std::runtime_error("REFUSED: vkr_render has no port of passes:" + missing);
        for (auto& [p, why] : reg.stub_reason)
            if (std::find(passes.begin(), passes.end(), p) != passes.end())
                fprintf(stderr, "vkr_render: pass %s is a STUB: %s\n", p.c_str(), why.c_str());
        std::vector<std::string> chunk_passes;
        for (auto& p : passes)
            if (!std::count(kBatchPre.begin(), kBatchPre.end(), p) && !std::count(kBatchPost.begin(), kBatchPost.end(), p))
                chunk_passes.push_back(p);

        Options opt;
        opt.aov = !aov_dir.empty();
        opt.slots = slots;
        if (opt.aov) mkdir(aov_dir.c_str(), 0775);
        if (!png_dir.empty()) mkdir(png_dir.c_str(), 0775);
        Renderer R(ctx, bundle, opt);

        // ---- output sinks ---------------------------------------------------
        std::vector<Sink> sinks;
        if (!no_video) {
            auto& o = bundle.m.contains("output") ? bundle.m["output"] : json::object();
            if (!out_override.empty()) sinks.push_back({out_override});
            else if (o.contains("agents")) {
                for (auto& ag : o["agents"]) {
                    Sink s;
                    s.path = ag.at("path");
                    s.f0 = ag.at("frames")[0]; s.f1 = ag.at("frames")[1];
                    sinks.push_back(s);
                }
            } else if (o.contains("out")) sinks.push_back({o["out"].get<std::string>()});
        }
        std::vector<std::string> enc = {"ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                                        "-pix_fmt", "rgb24", "-s", "{w}x{h}", "-r", "{fps}", "-i", "-",
                                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "{out}"};
        if (bundle.m.contains("encoder") && bundle.m["encoder"].contains("argv"))
            enc = bundle.m["encoder"]["argv"].get<std::vector<std::string>>();
        FrameWriter writer(bundle.Wo, bundle.Ho, bundle.fps, enc, sinks, png_dir);

        // ---- batches ----------------------------------------------------------
        std::vector<std::unique_ptr<vkr::CmdList>> cls;
        for (int s = 0; s < slots; s++) cls.push_back(std::make_unique<vkr::CmdList>(ctx));
        std::vector<BatchRec> pending(slots);
        Stats stats;
        int frames_done = 0;
        double t_wait = 0, t_record = 0;
        int Fend = bundle.frame0 + bundle.nframes;
        int A = fa < 0 ? bundle.frame0 : fa, Bend = fb < 0 ? Fend : std::min(fb, Fend);

        auto harvest = [&](int s) {
            BatchRec& br = pending[s];
            if (br.index < 0) return;
            auto t0 = std::chrono::steady_clock::now();
            cls[s]->wait();
            t_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats.add(br.seg);
            stats.add(cls[s]->timings());
            stats.sync_ms += br.sync_ms;
            size_t fbytes = size_t(bundle.Ho) * bundle.Wo * 3;
            br.frame_rb->invalidate_host(0, fbytes * (br.f1 - br.f0));
            for (int f = br.f0; f < br.f1; f++) {
                if (f < A || f >= Bend) continue;
                const uint8_t* p = (const uint8_t*)br.frame_rb->mapped + fbytes * (f - br.f0);
                writer.push(f, std::vector<uint8_t>(p, p + fbytes));
                frames_done++;
            }
            if (opt.aov) write_aov(aov_dir, br);
            br = BatchRec{};
        };

        auto t_start = std::chrono::steady_clock::now();
        int k = 0;
        for (int rep = 0; rep < repeat; rep++)
        for (int b0 = bundle.frame0; b0 < Fend; b0 += bundle.batch) {
            int b1 = std::min(b0 + bundle.batch, Fend);
            if (b1 <= A || b0 >= Bend) continue;
            int s = k % slots;
            harvest(s);                                   // this slot's previous batch
            auto tr0 = std::chrono::steady_clock::now();
            BatchRec& br = pending[s];
            br.index = (b0 - bundle.frame0) / bundle.batch;
            br.f0 = b0; br.f1 = b1;
            vkr::CmdList& cl = *cls[s];
            cl.begin();
            R.begin_slot(s, &cl, &br.caps);
            int Bn = b1 - b0;
            auto rows = [&](const std::string& n, int c0, int c1, size_t elem) {
                std::vector<uint8_t> v((c1 - c0) * elem);
                for (int f = c0; f < c1; f++) memcpy(&v[(f - c0) * elem], bundle.frame_row(n, f), elem);
                return v;
            };
            auto setup_cam = [&](St& st, const std::string& pre) {
                int n = st.c1 - st.c0;
                struct { const char* name; size_t elem; std::vector<int64_t> sh; } cams[] = {
                    {"mvp", 64, {n, 4, 4}}, {"eye", 12, {n, 3}}, {"fwd", 12, {n, 3}}, {"tsec", 4, {n}}};
                for (auto& c : cams) {
                    std::vector<uint8_t> v = bundle.has_frame(c.name) ? rows(c.name, st.c0, st.c1, c.elem)
                                                                      : std::vector<uint8_t>(n * c.elem, 0);
                    st.t[c.name] = R.upload(pre + c.name, c.sh, DType::F32, v.data());
                    HostArr h; h.bytes = v; h.shape = c.sh; h.dt = DType::F32;
                    st.h[c.name] = h;
                }
            };
            St bst;
            bst.c0 = b0; bst.c1 = b1; bst.bc0 = b0; bst.B = Bn; bst.H = bundle.H; bst.W = bundle.W;
            bst.check = opt.aov;
            R.chunk_index = -1;
            setup_cam(bst, "drv.b_");
            for (auto& p : passes)
                if (std::count(kBatchPre.begin(), kBatchPre.end(), p)) { cl.label = p; reg.fns[p](R, bst); }
            Tensor enc_all = R.scratch("drv.enc_all", {Bn, bundle.Ho, bundle.Wo, 3}, DType::U8);
            Tensor zfc_all = R.scratch("drv.zfc_all", {Bn, bundle.H, bundle.W});
            int ci = 0;
            for (int c0 = b0; c0 < b1; c0 += bundle.chunk, ci++) {
                int c1 = std::min(c0 + bundle.chunk, b1);
                St st;
                st.c0 = c0; st.c1 = c1; st.bc0 = b0; st.B = c1 - c0; st.H = bundle.H; st.W = bundle.W;
                st.check = opt.aov;
                for (auto& c : bundle.chunks) if (c.c0 == c0 && c.c1 == c1) st.chunk = &c;
                R.chunk_index = ci;
                setup_cam(st, "drv.c_");
                bool empty = false;
                for (auto& p : chunk_passes) {
                    if (p == "lightmap_uv" && !st.has("wpos") && st.has("tri_o")) {
                        // vk_render_window._vk_ensure_wpos (80:2652-2655)
                        if (st.has("wpos_o")) st.t["wpos"] = st.t["wpos_o"];
                        else st.t["wpos"] = interp(R, "drv.wpos", st.t["rast_o"], st.need("vpos_attr", "wpos"), st.t["tri_o"]);
                    }
                    if (p == kFirstPostchain && opt.aov)
                        for (auto& n : kPostchainIn) R.rec(n, st.get(n));
                    cl.label = p;
                    reg.fns[p](R, st);
                    if (p == "lod_select" && st.empty_view) { empty = true; break; }
                }
                int nb = c1 - c0;
                size_t eb = size_t(bundle.Ho) * bundle.Wo * 3, zb = size_t(bundle.H) * bundle.W * 4;
                if (empty) {
                    fprintf(stderr, "occupancy: frames %d..%d see ZERO world faces (valid empty view, background only)\n", c0, c1 - 1);
                    cl.fill(*enc_all.buf, 0, (c0 - b0) * eb, nb * eb);
                    cl.fill(*zfc_all.buf, 0x7F800000u, (c0 - b0) * zb, nb * zb);
                } else {
                    Tensor e = st.need("post_encode_u8", "driver"), z = st.need("zfc", "driver");
                    cl.copy(*e.buf, 0, *enc_all.buf, (c0 - b0) * eb, nb * eb);
                    cl.copy(*z.buf, 0, *zfc_all.buf, (c0 - b0) * zb, nb * zb);
                    br.rows.push_back({c0 - b0, c1 - b0});
                }
            }
            R.chunk_index = -1;
            bst.t["post_encode_u8"] = enc_all;
            bst.t["zfc"] = zfc_all;
            for (auto& p : passes)
                if (std::count(kBatchPost.begin(), kBatchPost.end(), p)) { cl.label = p; reg.fns[p](R, bst); }
            Tensor frame = bst.has("frame") ? bst.t["frame"] : (bst.has("pre_blur_u8") ? bst.t["pre_blur_u8"] : enc_all);
            br.frame_rb = R.readback("frame", frame.nbytes());
            cl.copy(*frame.buf, 0, *br.frame_rb, 0, frame.nbytes());
            br.seg = R.seg_timings;
            br.sync_ms = R.sync_wait_ms;
            cl.submit();
            t_record += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            k++;
        }
        for (int i = 0; i < slots; i++) harvest((k + i) % slots);
        auto t_gpu_done = std::chrono::steady_clock::now();
        writer.close();
        auto t_end = std::chrono::steady_clock::now();
        double wall = std::chrono::duration<double, std::milli>(t_gpu_done - t_start).count();
        double wall_all = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        int n = std::max(frames_done, 1);
        fprintf(stderr, "vkr_render: %d frames in %.1f ms = %.2f fps (render loop; incl. writer drain %.2f fps)\n",
                frames_done, wall, 1000.0 * frames_done / wall, 1000.0 * frames_done / wall_all);
        fprintf(stderr, "vkr_render: GPU %.3f ms/frame (timestamps); host record %.3f ms/frame, "
                        "fence wait %.3f ms/frame, mid-batch sync %.3f ms/frame, writer %.3f ms/frame\n",
                stats.gpu_ms / n, t_record / n, t_wait / n, stats.sync_ms / n, writer.write_ms / n);
        std::vector<std::pair<double, std::string>> ps;
        for (auto& [p, ms] : stats.pass_ms) ps.push_back({ms, p});
        std::sort(ps.rbegin(), ps.rend());
        fprintf(stderr, "vkr_render: GPU ms/frame per pass:\n");
        for (auto& [ms, p] : ps) fprintf(stderr, "  %-22s %8.3f\n", p.c_str(), ms / n);
        if (!stats_path.empty()) {
            json j;
            j["frames"] = frames_done;
            j["wall_ms"] = wall;
            j["wall_ms_incl_writer"] = wall_all;
            j["fps"] = 1000.0 * frames_done / wall;
            j["gpu_ms_per_frame"] = stats.gpu_ms / n;
            j["record_ms_per_frame"] = t_record / n;
            j["fence_wait_ms_per_frame"] = t_wait / n;
            j["sync_ms_per_frame"] = stats.sync_ms / n;
            j["slots"] = slots;
            for (auto& [p, ms] : stats.pass_ms) j["pass_ms_per_frame"][p] = ms / n;
            for (auto& [kk, ms] : stats.kernel_ms) {
                j["kernel_ms_per_frame"][kk] = ms / n;
                j["kernel_calls"][kk] = stats.kernel_calls[kk];
            }
            std::ofstream(stats_path) << j.dump(2);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
