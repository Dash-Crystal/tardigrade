// vkr_render BUNDLE_DIR [--device N] [--frames A:B] [--aov-dump DIR] [--png-dir DIR] [--png-every N]
//            [--out PATH] [--slots N] [--no-video] [--stats-json PATH] [--repeat K]
//            [--cams-per-pass N]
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
#include <set>
#include <sstream>

#include "bundle.hpp"
#include "output.hpp"
#include "video_encode.hpp"
#include "renderer.hpp"
#include "skip.hpp"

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
    int index = -1, f0 = 0, f1 = 0, row0 = 0;
    std::vector<BatchRec> parts;               // multi-frame mode: one per call of the group
    std::vector<Capture> caps;
    std::vector<std::pair<int, int>> rows;     // world_rows (batch-relative)
    std::shared_ptr<vkr::Buffer> frame_rb;
    std::shared_ptr<vkr::Buffer> vframe;       // --encoder vk-h264: device copy of the frames
    std::vector<vkr::CmdList::Timing> seg;
    double sync_ms = 0;
};

struct Stats {
    std::map<std::string, double> pass_ms, kernel_ms, host_ms;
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
            "                  [--png-dir DIR] [--png-every N] [--out PATH] [--slots N] [--no-video]\n"
            "                  [--stats-json PATH] [--repeat K] [--cams-per-pass N]\n"
            "                  [--agents ID[,ID..]] [--no-skip]\n"
            "                  [--encoder libx264|vk-h264] [--vk-rc cqp|vbr|default] [--vk-qp I[,P]]\n"
            "                  [--vk-bitrate BPS] [--vk-ql LEVEL]\n"
            "  --agents: render only these session agents (ids like p3_ego, or agent indices\n"
            "            / ranges 0-4,7); other agents' calls and sinks are skipped\n"
            "  --no-skip: disable exact skip-work (empty chunks, duplicate world chunks,\n"
            "             off-frustum player instances); always off with --aov-dump\n"
            "  --encoder vk-h264: Vulkan Video encode on the GPU, no raw-frame readback\n"
            "            (default CQP 12/14, highest quality level; BUILD.md)\n");
}

static void write_aov(const std::string& dir, BatchRec& br, Bundle&) {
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
    int32_t f0 = br.row0, ch = br.index;
    w.add("frame0", DType::I32, {}, &f0, 4);
    std::vector<int32_t> rows;
    for (auto& r : br.rows) { rows.push_back(r.first); rows.push_back(r.second); }
    w.add("world_rows", DType::I32, {(int64_t)br.rows.size(), 2}, rows.data(), rows.size() * 4);
    w.add("chunk", DType::I32, {}, &ch, 4);
    w.close();
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string bdir = argv[1], aov_dir, png_dir, out_override, out_dir, stats_path;
    int device = 0, fa = -1, fb = -1, slots = 2, repeat = 1, png_every = 1, cams = 1;
    bool no_video = false, no_skip = false;
    std::string agents_arg;
    // --encoder vk-h264: Vulkan Video encode on the GPU (core/video_encode.*), no
    // raw-frame readback; libx264 (default): manifest ffmpeg argv fed rgb24 frames
    std::string encoder = "libx264";
    vkr::VideoConfig vcfg;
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
        else if (a == "--png-every") png_every = std::max(1, std::stoi(next()));
        else if (a == "--out") out_override = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--slots") slots = std::max(1, std::stoi(next()));
        else if (a == "--no-video") no_video = true;
        else if (a == "--stats-json") stats_path = next();
        else if (a == "--repeat") repeat = std::max(1, std::stoi(next()));
        else if (a == "--cams-per-pass") cams = std::max(1, std::stoi(next()));
        else if (a == "--agents") agents_arg = next();
        else if (a == "--no-skip") no_skip = true;
        else if (a == "--encoder") encoder = next();
        else if (a == "--vk-rc") vcfg.rc = next();
        else if (a == "--vk-qp") { std::string s = next(); auto c = s.find(',');
            vcfg.qp_i = std::stoi(s.substr(0, c)); vcfg.qp_p = c == std::string::npos ? vcfg.qp_i : std::stoi(s.substr(c + 1)); }
        else if (a == "--vk-bitrate") vcfg.bitrate = std::stoul(next());
        else if (a == "--vk-ql") vcfg.quality_level = std::stoi(next());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    try {
        Bundle bundle(bdir);
        std::string spv = getenv("VKR_SPV_DIR") ? getenv("VKR_SPV_DIR") : VKR_DEFAULT_SPV_DIR;
        const bool vk_enc = encoder == "vk-h264";
        if (!vk_enc && encoder != "libx264")
            throw std::runtime_error("--encoder must be libx264 or vk-h264");
        if (vk_enc) vkr::Device::request_video = true;
        vkr::Context ctx(device, spv);
        fprintf(stderr, "vkr_render: device %d %s uuid %s; bundle %s: %d frames %dx%d (render %dx%d), "
                        "%zu calls (batch %d), %zu inner chunks, %s output\n",
                device, ctx.device_name().c_str(), ctx.device_uuid().c_str(), bdir.c_str(),
                bundle.F, bundle.Wo, bundle.Ho, bundle.W, bundle.H, bundle.calls.size(), bundle.batch,
                bundle.chunks.size(), bundle.kind.c_str());

        // ---- --agents: which session agents this process renders -------------
        std::set<int> sel;
        if (!agents_arg.empty()) {
            std::stringstream ss(agents_arg);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok.empty()) continue;
                int found = -1;
                for (auto& o : bundle.sinks) {
                    std::string id = o.path.substr(o.path.find_last_of('/') + 1);
                    id = id.substr(0, id.find_last_of('.'));
                    if (id == tok) found = o.agent;
                }
                if (found >= 0) { sel.insert(found); continue; }
                auto dash = tok.find('-');
                try {
                    if (dash != std::string::npos && dash > 0) {
                        int lo = std::stoi(tok.substr(0, dash)), hi = std::stoi(tok.substr(dash + 1));
                        for (int i = lo; i <= hi; i++) sel.insert(i);
                    } else sel.insert(std::stoi(tok));
                } catch (...) {
                    throw std::runtime_error("REFUSED: --agents: '" + tok + "' is neither a sink id nor an index");
                }
            }
            for (int a2 : sel) {
                bool ok = false;
                for (auto& o : bundle.sinks) ok |= o.agent == a2;
                if (!ok && bundle.kind == "session")
                    throw std::runtime_error("REFUSED: --agents names agent " + std::to_string(a2) + " which the bundle does not have");
            }
            fprintf(stderr, "vkr_render: --agents: %zu of %zu agents\n", sel.size(), bundle.sinks.size());
        }
        auto agent_on = [&](int ag) { return sel.empty() || sel.count(ag); };
        auto call_on = [&](const CallInfo& c) {
            for (int f = c.f0; f < c.f0 + c.n; f++)
                if (bundle.frame_val<uint8_t>("pad", f) == 0 && agent_on(bundle.frame_val<int32_t>("agent", f))) return true;
            return false;
        };

        PassReg& reg = registry();
        register_frame(reg); register_geom(reg); register_surf(reg);
        register_light(reg); register_players(reg);
        // pass order: the manifest's VK_PASSES order (names), else the default
        std::vector<std::string> passes;
        if (bundle.m.contains("passes"))
            for (auto& p : bundle.m["passes"]) passes.push_back(p.is_string() ? p.get<std::string>() : p.at("name").get<std::string>());
        if (passes.empty()) passes = kDefaultPasses;
        // passes_surf.register inserts "sfam" right after "weather"; the
        // exporter applies the same INSERT_AFTER, so a manifest without it
        // was written by an older exporter and would silently skip the SFAM
        // block -- refuse rather than guess the order.
        if (bundle.m.contains("passes")
                && std::count(passes.begin(), passes.end(), "weather")
                && !std::count(passes.begin(), passes.end(), "sfam"))
            throw std::runtime_error("REFUSED: manifest pass list has 'weather' but no 'sfam' "
                                     "(bundle from an exporter before passes_surf.INSERT_AFTER); re-export it");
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
        bool skip = !no_skip && !opt.aov;
        g_skip_pm_cull = skip;
        std::unique_ptr<SkipPlanner> planner;
        if (skip) {
            planner = std::make_unique<SkipPlanner>(bundle);
            fprintf(stderr, "vkr_render: skip-work ON (%d time-dependent materials)\n", planner->n_timedep_materials);
        }
        int n_empty_skip = 0, n_dup = 0, n_chunks = 0, last_world_chunk = -1;

        // ---- output sinks (manifest outputs; session = one mp4 per agent) ------
        std::vector<Sink> sinks;
        if (!no_video) {
            for (auto& o : bundle.sinks) {
                if (!agent_on(o.agent)) continue;
                Sink s;
                s.agent = o.agent;
                s.path = o.path;
                s.argv = o.argv;
                std::string np = o.path;
                if (!out_override.empty() && bundle.kind != "session") np = out_override;
                if (!out_dir.empty()) np = out_dir + "/" + o.path.substr(o.path.find_last_of('/') + 1);
                if (np != o.path) {
                    for (auto& x : s.argv) if (x == o.path) x = np;
                    s.path = np;
                }
                // VKR_FFMPEG: the manifest's argv names the EXPORT host's ffmpeg
                // binary; a render host whose ffmpeg lives elsewhere overrides it
                if (const char* ff = getenv("VKR_FFMPEG"); ff && *ff && !s.argv.empty()) s.argv[0] = ff;
                if (s.argv.empty())
                    s.argv = {"ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", std::to_string(bundle.Wo) + "x" + std::to_string(bundle.Ho), "-r",
                              std::to_string(bundle.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                              "yuv420p", "-crf", "18", s.path};
                auto sl = s.path.find_last_of('/');
                if (sl != std::string::npos) mkdir(s.path.substr(0, sl).c_str(), 0775);
                sinks.push_back(s);
            }
        }
        // vk-h264: the writer only does PNGs; each sink becomes a Vulkan Video stream
        std::unique_ptr<vkr::VideoEncoder> venc;
        std::vector<vkr::VideoStream*> vstreams(sinks.size(), nullptr);
        std::vector<std::shared_ptr<vkr::Buffer>> vbuf(slots);
        std::map<std::pair<int, int>, std::shared_ptr<vkr::Buffer>> vpart;   // --cams-per-pass parts
        // last bundle row of each sink: its stream is closed (drained, muxer done)
        // right after that frame is encoded. The driver allows 12 concurrent
        // encode sessions per GPU; a session bundle can have more agents, and
        // agents render one after another, so few streams are ever open.
        std::vector<int> vlast(sinks.size(), -1);
        for (int f = 0; vk_enc && f < bundle.F; f++) {
            if (bundle.frame_val<uint8_t>("pad", f)) continue;
            int agent = bundle.frame_val<int32_t>("agent", f);
            for (size_t i = 0; i < sinks.size(); i++)
                if (sinks[i].agent == agent) vlast[i] = f;
        }
        if (vk_enc && !sinks.empty()) {
            vcfg.width = bundle.Wo;
            vcfg.height = bundle.Ho;
            vcfg.fps = bundle.fps;
            int mb = 1;
            for (auto& c : bundle.calls) mb = std::max(mb, c.n);
            vcfg.max_batch = mb;
            venc = std::make_unique<vkr::VideoEncoder>(ctx, vcfg);
            fprintf(stderr, "vkr_render: encoder %s\n", venc->describe().c_str());
        }
        FrameWriter writer(bundle.Wo, bundle.Ho, bundle.fps, {}, venc ? std::vector<Sink>{} : sinks, png_dir);
        bool hud = bundle.m.contains("hud") && bundle.m["hud"].value("drawn", false);

        // ---- calls (batches) -------------------------------------------------
        std::vector<std::unique_ptr<vkr::CmdList>> cls;
        for (int s = 0; s < slots; s++) cls.push_back(std::make_unique<vkr::CmdList>(ctx));
        std::vector<BatchRec> pending(slots);
        Stats stats;
        int frames_done = 0;
        double t_wait = 0, t_record = 0;
        int A = fa < 0 ? 0 : fa, Bend = fb < 0 ? bundle.F : std::min(fb, bundle.F);

        // ---- multi-frame passes (--cams-per-pass N > 1) -------------------------
        // A group is the r-th call of every agent (session) -- the same tick range
        // seen by every camera -- recorded into one command list. Its non-empty
        // inner chunks (one frame each under --lod-per-frame) are interleaved
        // (tick-major, agent-minor) and rendered N at a time as ONE pass: one
        // ranged raster over N layers, every kernel dispatched once over N
        // frames. Per-chunk torch semantics stay per layer (St::multi). The
        // batch-post passes (playermodels, b3 blur) still run per call, exactly
        // as torch's render_window call does.
        std::vector<std::vector<int>> groups;
        if (cams > 1) {
            if (opt.aov) throw std::runtime_error("REFUSED: --cams-per-pass > 1 with --aov-dump (use 1)");
            std::map<int, std::vector<int>> by_agent;
            for (int i = 0; i < (int)bundle.calls.size(); i++) {
                const CallInfo& c = bundle.calls[i];
                for (int j = 0; j < c.chunk_count; j++) {
                    const ChunkRec& ch = bundle.chunks.at(c.chunk_begin + j);
                    if (ch.f1 - ch.f0 != 1)
                        throw std::runtime_error("REFUSED: --cams-per-pass > 1 needs one-frame inner chunks "
                                                 "(a --lod-per-frame bundle)");
                }
                // --agents: unselected agents' calls are not rendered at all (their
                // frames would be dropped by the writer anyway)
                int ag = bundle.frame_val<int32_t>("agent", c.f0);
                if (!agent_on(ag)) continue;
                by_agent[ag].push_back(i);
            }
            size_t maxr = 0;
            for (auto& [ag, v] : by_agent) maxr = std::max(maxr, v.size());
            // enough consecutive call ranks per group to fill N layers per pass
            size_t per_rank = size_t(std::max(1, bundle.batch)) * by_agent.size();
            size_t ranks = std::max<size_t>(1, (size_t(cams) + per_rank - 1) / per_rank);
            for (size_t r = 0; r < maxr; r += ranks) {
                std::vector<int> g;
                for (auto& [ag, v] : by_agent)
                    for (size_t q = r; q < std::min(maxr, r + ranks); q++)
                        if (q < v.size()) g.push_back(v[q]);
                groups.push_back(g);
            }
            fprintf(stderr, "vkr_render: --cams-per-pass %d: %zu agent(s), %zu call group(s)\n", cams,
                    by_agent.size(), groups.size());
        }
        int64_t passes_done = 0, layers_done = 0;

        auto emit = [&](BatchRec& br) {
            size_t fbytes = size_t(bundle.Ho) * bundle.Wo * 3;
            if (venc && br.vframe) {
                // runs of consecutive frames of one sink -> one encode job each
                int cur_sink = -1;
                std::vector<uint32_t> idx;
                vkr::HudPixels hp;
                auto flush = [&]() {
                    if (cur_sink >= 0 && !idx.empty()) {
                        if (!vstreams[cur_sink]) vstreams[cur_sink] = venc->open(sinks[cur_sink].path);
                        venc->encode(vstreams[cur_sink], br.vframe, idx, hud ? &hp : nullptr);
                        if (repeat == 1 && int(idx.back()) + br.f0 == vlast[cur_sink]) {
                            venc->close(vstreams[cur_sink]);
                            vstreams[cur_sink] = nullptr;
                        }
                    }
                    idx.clear();
                    hp = vkr::HudPixels{};
                };
                for (int f = br.f0; f < br.f1; f++) {
                    if (f < A || f >= Bend) continue;
                    if (bundle.frame_val<uint8_t>("pad", f)) continue;
                    int agent = bundle.frame_val<int32_t>("agent", f);
                    int sink = -1;
                    for (size_t i = 0; i < sinks.size(); i++)      // sinks are --agents-filtered
                        if (sinks[i].agent == agent) sink = (int)i;
                    if (sink < 0) continue;
                    if (sink != cur_sink) { flush(); cur_sink = sink; }
                    idx.push_back(uint32_t(f - br.f0));
                    if (hud) {
                        int hb = bundle.frame_val<int32_t>("hud_px_begin", f), hc = bundle.frame_val<int32_t>("hud_px_count", f);
                        const int32_t* px = bundle.sched("hud_px").as<int32_t>();
                        const uint8_t* col = bundle.frame_row("hud_color", f);
                        hp.begin.push_back(uint32_t(hp.yx.size() / 2));
                        hp.count.push_back(uint32_t(hc));
                        hp.yx.insert(hp.yx.end(), px + 2 * hb, px + 2 * (hb + hc));
                        hp.rgb.insert(hp.rgb.end(), col, col + 3);
                    }
                }
                flush();
                venc->poll(false);
            }
            if (br.frame_rb) br.frame_rb->invalidate_host(0, fbytes * (br.f1 - br.f0));
            for (int f = br.f0; f < br.f1; f++) {
                if (!br.frame_rb) { if (f >= A && f < Bend) frames_done++; continue; }
                if (f < A || f >= Bend) continue;
                const uint8_t* p = (const uint8_t*)br.frame_rb->mapped + fbytes * (f - br.f0);
                std::vector<uint8_t> rgb(p, p + fbytes);
                if (hud) {     // session sink: HUD pixels painted after the renderer
                    int hb = bundle.frame_val<int32_t>("hud_px_begin", f), hc = bundle.frame_val<int32_t>("hud_px_count", f);
                    const uint8_t* col = bundle.frame_row("hud_color", f);
                    const int32_t* px = bundle.sched("hud_px").as<int32_t>();
                    for (int i = hb; i < hb + hc; i++) {
                        int y = px[2 * i], x = px[2 * i + 1];
                        if (y >= 0 && y < bundle.Ho && x >= 0 && x < bundle.Wo)
                            memcpy(&rgb[(size_t(y) * bundle.Wo + x) * 3], col, 3);
                    }
                }
                bool pad = bundle.frame_val<uint8_t>("pad", f) != 0;
                int agent = bundle.frame_val<int32_t>("agent", f);
                int sink = -1;
                // `sinks` holds only the --agents-selected outputs, so match on the
                // agent, not on the index into bundle.sinks
                if (!pad) for (size_t i = 0; i < sinks.size(); i++)
                    if (sinks[i].agent == agent) sink = (int)i;
                if (!agent_on(agent)) continue;
                // --png-every N: like gpu_render's, keyed by the agent's frame index
                // (frames/fidx), so the PNGs pair 1:1 with a torch --png-every run
                bool want_png = !png_dir.empty() && (png_every <= 1 ||
                    (!pad && bundle.frame_val<int32_t>("fidx", f) % png_every == 0));
                bool to_sink = !pad && sink >= 0;
                if (to_sink || want_png) writer.push(to_sink ? sink : -1, f, std::move(rgb), want_png);
                frames_done++;
            }
        };
        auto harvest = [&](int s) {
            BatchRec& br = pending[s];
            if (br.index < 0) return;
            auto t0 = std::chrono::steady_clock::now();
            cls[s]->wait();
            t_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats.add(br.seg);
            stats.add(cls[s]->timings());
            stats.sync_ms += br.sync_ms;
            if (br.parts.empty()) emit(br);
            else for (auto& p : br.parts) emit(p);
            if (opt.aov) write_aov(aov_dir, br, bundle);
            br = BatchRec{};
        };

        auto t_start = std::chrono::steady_clock::now();
        double writer_ms0 = 0;
        int k = 0;
        for (int rep = 0; rep < repeat; rep++) {
        if (rep == 1) {
            // --repeat K: pass 0 is the warm-up (static uploads, pipeline
            // creation, first-touch allocations); time passes 1..K-1 only
            for (int i = 0; i < slots; i++) harvest((k + i) % slots);
            writer_ms0 = writer.write_ms;
            stats = Stats{};
            frames_done = 0;
            t_wait = t_record = 0;
            t_start = std::chrono::steady_clock::now();
            fprintf(stderr, "vkr_render: warm-up pass done; timing %d more pass(es)\n", repeat - 1);
        }
        if (cams > 1) {
        for (size_t gi = 0; gi < groups.size(); gi++) {
            const std::vector<int>& grp = groups[gi];
            bool in_range = false;
            for (int ci : grp) {
                const CallInfo& c = bundle.calls[ci];
                if (c.f0 + c.n > A && c.f0 < Bend) in_range = true;
            }
            if (!in_range) continue;
            int s = k % slots;
            harvest(s);
            auto tr0 = std::chrono::steady_clock::now();
            BatchRec& br = pending[s];
            br.index = (int)gi;
            vkr::CmdList& cl = *cls[s];
            cl.begin();
            R.begin_slot(s, &cl, &br.caps);
            R.chunk_index = -1;
            size_t eb = size_t(bundle.Ho) * bundle.Wo * 3, zb = size_t(bundle.H) * bundle.W * 4;
            cull_calls(R, grp);                           // the GPU decision of every call
            // per call of the group: an output part + its enc/zfc batch buffers
            std::vector<Tensor> enc(grp.size()), zfc(grp.size());
            std::map<int, int> owner;                      // chunk row -> group slot
            br.parts.resize(grp.size());
            int maxc = 0;
            for (size_t g = 0; g < grp.size(); g++) {
                const CallInfo& c = bundle.calls[grp[g]];
                BatchRec& p = br.parts[g];
                p.index = grp[g]; p.f0 = c.f0; p.f1 = c.f0 + c.n; p.row0 = c.row_begin;
                std::string tag = std::to_string(g);
                enc[g] = R.scratch("drv.enc_all." + tag, {c.n, bundle.Ho, bundle.Wo, 3}, DType::U8);
                zfc[g] = R.scratch("drv.zfc_all." + tag, {c.n, bundle.H, bundle.W});
                for (int j = 0; j < c.chunk_count; j++) owner[c.chunk_begin + j] = (int)g;
                maxc = std::max(maxc, c.chunk_count);
            }
            // interleaved chunk order: tick-major across the group's cameras
            std::vector<int> order;
            for (int j = 0; j < maxc; j++)
                for (int ci : grp)
                    if (j < bundle.calls[ci].chunk_count) order.push_back(bundle.calls[ci].chunk_begin + j);
            auto put_rows = [&](St& st, const std::vector<int>& fr, const std::string& pre) {
                int n = (int)fr.size();
                struct { const char* name; size_t elem; std::vector<int64_t> sh; } cams_[] = {
                    {"mvp", 64, {n, 4, 4}}, {"eye", 12, {n, 3}}, {"fwd", 12, {n, 3}}, {"tsec", 4, {n}}};
                for (auto& c : cams_) {
                    std::vector<uint8_t> v(n * c.elem);
                    for (int b = 0; b < n; b++) memcpy(&v[b * c.elem], bundle.frame_row(c.name, fr[b]), c.elem);
                    st.t[c.name] = R.upload(pre + c.name, c.sh, DType::F32, v.data());
                    HostArr h; h.bytes = v; h.shape = c.sh; h.dt = DType::F32;
                    st.h[c.name] = h;
                }
            };
            auto copy_layer = [&](const Tensor& src, int layer, const Tensor& dst, int drow, size_t bytes) {
                cl.hold(src.buf);
                cl.copy(*src.buf, size_t(layer) * bytes, *dst.buf, size_t(drow) * bytes, bytes);
            };
            std::vector<int> pass;
            int64_t pass_faces = 0;
            auto flush = [&]() {
                if (pass.empty()) return;
                St st;
                st.multi = true;
                st.chunk_ids = pass;
                for (int ch : pass) st.fr.push_back(bundle.chunks.at(ch).f0);
                st.B = (int)pass.size(); st.H = bundle.H; st.W = bundle.W;
                st.c0 = st.fr[0]; st.c1 = st.fr[0] + st.B; st.bc0 = st.c0;
                st.orig_B = 1;
                st.check = false;
                put_rows(st, st.fr, "drv.m_");
                for (auto& p : chunk_passes) {
                    if (p == "lightmap_uv" && !st.has("wpos") && st.has("tri_o")) {
                        if (st.has("wpos_o")) st.t["wpos"] = st.t["wpos_o"];
                        else st.t["wpos"] = interp(R, "drv.wpos", st.t["rast_o"], st.need("vpos_attr", "wpos"), st.t["tri_o"]);
                    }
                    cl.label = p;
                    auto th = std::chrono::steady_clock::now();
                    reg.fns[p](R, st);
                    stats.host_ms[p] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
                }
                Tensor e = st.need("post_encode_u8", "driver"), z = st.need("zfc", "driver");
                for (int b = 0; b < st.B; b++) {
                    int ch = pass[b], g = owner.at(ch);
                    int row = bundle.chunks.at(ch).f0 - br.parts[g].f0;
                    copy_layer(e, b, enc[g], row, eb);
                    copy_layer(z, b, zfc[g], row, zb);
                    br.parts[g].rows.push_back({row, row + 1});
                }
                passes_done++;
                layers_done += st.B;
                pass.clear();
                pass_faces = 0;
            };
            for (int ch : order) {
                const ChunkRec& c = bundle.chunks.at(ch);
                if (c.empty) {
                    // torch: BLACK frame (no sky, no post chain), +inf depth
                    int g = owner.at(ch), row = c.f0 - br.parts[g].f0;
                    cl.fill(*enc[g].buf, 0, size_t(row) * eb, eb);
                    cl.fill(*zfc[g].buf, 0x7F800000u, size_t(row) * zb, zb);
                    continue;
                }
                // tri indices are int32 x 3: keep every class below 2^30 faces
                if (!pass.empty() && (int)pass.size() >= cams) flush();
                if (!pass.empty() && pass_faces + c.n_faces >= (int64_t(1) << 30)) flush();
                pass.push_back(ch);
                pass_faces += c.n_faces;
            }
            flush();
            // batch-post per call (torch render_window's tail), then readback
            for (size_t g = 0; g < grp.size(); g++) {
                BatchRec& p = br.parts[g];
                int b0 = p.f0, b1 = p.f1, Bn = b1 - b0;
                St bst;
                bst.c0 = b0; bst.c1 = b1; bst.bc0 = b0; bst.B = Bn; bst.H = bundle.H; bst.W = bundle.W;
                bst.check = false;
                bst.call = p.index;
                std::vector<int> fr;
                for (int f = b0; f < b1; f++) fr.push_back(f);
                put_rows(bst, fr, "drv.b_");
                bst.t["post_encode_u8"] = enc[g];
                bst.t["zfc"] = zfc[g];
                for (auto& pn : passes) {
                    if (!std::count(kBatchPost.begin(), kBatchPost.end(), pn)) continue;
                    if (pn == "playermodels" && p.rows.empty()) continue;
                    cl.label = pn;
                    auto th = std::chrono::steady_clock::now();
                    reg.fns[pn](R, bst);
                    stats.host_ms[pn] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
                }
                Tensor frame = bst.has("frame") ? bst.t["frame"] : (bst.has("pre_blur_u8") ? bst.t["pre_blur_u8"] : enc[g]);
                cl.hold(frame.buf);
                if (venc) {
                    // device copy per (slot, part): scratch is shared across slots and
                    // the encode reads these frames after the slot's fence (harvest)
                    auto& vb = vpart[{s, (int)g}];
                    if (!vb || vb->nbytes < frame.nbytes()) vb = ctx.create_buffer(frame.nbytes());
                    cl.copy(*frame.buf, 0, *vb, 0, frame.nbytes());
                    cl.hold(vb);
                    p.vframe = vb;
                }
                if (!venc || !png_dir.empty()) {
                    p.frame_rb = R.readback("frame." + std::to_string(g), frame.nbytes());
                    cl.copy(*frame.buf, 0, *p.frame_rb, 0, frame.nbytes());
                }
            }
            br.seg = R.seg_timings;
            br.sync_ms = R.sync_wait_ms;
            cl.submit();
            t_record += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            k++;
        }
        continue;
        }
        for (int ci_call = 0; ci_call < (int)bundle.calls.size(); ci_call++) {
            const CallInfo& call = bundle.calls[ci_call];
            int b0 = call.f0, b1 = call.f0 + call.n;
            if (b1 <= A || b0 >= Bend) continue;
            if (!call_on(call)) continue;
            int s = k % slots;
            harvest(s);                                   // this slot's previous batch
            auto tr0 = std::chrono::steady_clock::now();
            BatchRec& br = pending[s];
            br.index = ci_call;
            br.f0 = b0; br.f1 = b1;
            br.row0 = call.row_begin;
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
                    std::vector<uint8_t> v = rows(c.name, st.c0, st.c1, c.elem);
                    st.t[c.name] = R.upload(pre + c.name, c.sh, DType::F32, v.data());
                    HostArr h; h.bytes = v; h.shape = c.sh; h.dt = DType::F32;
                    st.h[c.name] = h;
                }
            };
            St bst;
            bst.c0 = b0; bst.c1 = b1; bst.bc0 = b0; bst.B = Bn; bst.H = bundle.H; bst.W = bundle.W;
            bst.check = opt.aov;
            bst.call = ci_call;
            R.chunk_index = -1;
            setup_cam(bst, "drv.b_");
            for (auto& p : passes)
                if (std::count(kBatchPre.begin(), kBatchPre.end(), p)) { cl.label = p; reg.fns[p](R, bst); }
            Tensor enc_all = R.scratch("drv.enc_all", {Bn, bundle.Ho, bundle.Wo, 3}, DType::U8);
            Tensor zfc_all = R.scratch("drv.zfc_all", {Bn, bundle.H, bundle.W});
            for (int ci = 0; ci < call.chunk_count; ci++) {
                const ChunkRec& ch = bundle.chunks.at(call.chunk_begin + ci);
                int c0 = ch.f0, c1 = ch.f1;
                St st;
                st.c0 = c0; st.c1 = c1; st.bc0 = b0; st.B = c1 - c0; st.H = bundle.H; st.W = bundle.W;
                st.check = opt.aov;
                st.chunk_index = call.chunk_begin + ci;
                st.call = ci_call;
                R.chunk_index = ci;
                setup_cam(st, "drv.c_");
                bool empty = false, dup = false;
                n_chunks++;
                if (skip && ch.empty) { empty = true; n_empty_skip++; }
                else if (skip && planner->world_dup(call.chunk_begin + ci, last_world_chunk)) { dup = true; n_dup++; }
                if (!empty && !dup)
                for (auto& p : chunk_passes) {
                    if (p == "lightmap_uv" && !st.has("wpos") && st.has("tri_o")) {
                        // vk_render_window._vk_ensure_wpos (80:2652-2655)
                        if (st.has("wpos_o")) st.t["wpos"] = st.t["wpos_o"];
                        else st.t["wpos"] = interp(R, "drv.wpos", st.t["rast_o"], st.need("vpos_attr", "wpos"), st.t["tri_o"]);
                    }
                    if (p == kFirstPostchain && opt.aov)
                        for (auto& n : kPostchainIn) R.rec(n, st.get(n));
                    cl.label = p;
                    { auto th = std::chrono::steady_clock::now(); reg.fns[p](R, st);
                      stats.host_ms[p] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count(); }
                    if (p == "lod_select" && st.empty_view) { empty = true; break; }
                }
                int nb = c1 - c0;
                size_t eb = size_t(bundle.Ho) * bundle.Wo * 3, zb = size_t(bundle.H) * bundle.W * 4;
                Tensor last_e = R.scratch("skip.last_enc", {1, bundle.Ho, bundle.Wo, 3}, DType::U8);
                Tensor last_z = R.scratch("skip.last_zfc", {1, bundle.H, bundle.W});
                if (dup) {
                    // (b) byte-identical world inputs: the previous frame's world outputs
                    cl.copy(*last_e.buf, 0, *enc_all.buf, (c0 - b0) * eb, eb);
                    cl.copy(*last_z.buf, 0, *zfc_all.buf, (c0 - b0) * zb, zb);
                    br.rows.push_back({c0 - b0, c1 - b0});
                } else if (empty) {
                    // torch: BLACK frame (no sky, no post chain), +inf depth
                    cl.fill(*enc_all.buf, 0, (c0 - b0) * eb, nb * eb);
                    cl.fill(*zfc_all.buf, 0x7F800000u, (c0 - b0) * zb, nb * zb);
                } else {
                    Tensor e = st.need("post_encode_u8", "driver"), z = st.need("zfc", "driver");
                    cl.hold(e.buf); cl.hold(z.buf);
                    cl.copy(*e.buf, 0, *enc_all.buf, (c0 - b0) * eb, nb * eb);
                    cl.copy(*z.buf, 0, *zfc_all.buf, (c0 - b0) * zb, nb * zb);
                    br.rows.push_back({c0 - b0, c1 - b0});
                    if (skip && nb == 1) {
                        cl.copy(*e.buf, 0, *last_e.buf, 0, eb);
                        cl.copy(*z.buf, 0, *last_z.buf, 0, zb);
                        last_world_chunk = call.chunk_begin + ci;
                    } else last_world_chunk = -1;
                }
                if (empty) last_world_chunk = -1;
            }
            R.chunk_index = -1;
            bst.t["post_encode_u8"] = enc_all;
            bst.t["zfc"] = zfc_all;
            for (auto& p : passes) {
                if (!std::count(kBatchPost.begin(), kBatchPost.end(), p)) continue;
                // quirk: if EVERY chunk of a call is empty the playermodel pass is skipped
                if (p == "playermodels" && br.rows.empty()) continue;
                cl.label = p;
                { auto th = std::chrono::steady_clock::now(); reg.fns[p](R, bst);
                  stats.host_ms[p] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count(); }
            }
            Tensor frame = bst.has("frame") ? bst.t["frame"] : (bst.has("pre_blur_u8") ? bst.t["pre_blur_u8"] : enc_all);
            if (venc) {
                // device copy per slot: scratch buffers are shared between slots,
                // and the encode reads this batch's frames after its fence (harvest)
                if (!vbuf[s] || vbuf[s]->nbytes < frame.nbytes()) vbuf[s] = ctx.create_buffer(frame.nbytes());
                cl.copy(*frame.buf, 0, *vbuf[s], 0, frame.nbytes());
                cl.hold(vbuf[s]);
                br.vframe = vbuf[s];
            }
            if (!venc || !png_dir.empty()) {
                br.frame_rb = R.readback("frame", frame.nbytes());
                cl.copy(*frame.buf, 0, *br.frame_rb, 0, frame.nbytes());
            }
            br.seg = R.seg_timings;
            br.sync_ms = R.sync_wait_ms;
            cl.submit();
            t_record += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            k++;
        }
        }
        for (int i = 0; i < slots; i++) harvest((k + i) % slots);
        if (venc) venc->poll(true);       // all bitstreams written (encode is part of the loop)
        auto t_gpu_done = std::chrono::steady_clock::now();
        writer.close();
        if (venc) {
            fprintf(stderr, "vkr_render: vk-h264 %llu frames, %.1f MB, host wait on encode %.1f ms\n",
                    (unsigned long long)venc->frames_encoded, venc->bytes_out / 1e6, venc->gpu_wait_ms);
            venc->close_all();           // closes the ffmpeg -c copy muxers
        }
        auto t_end = std::chrono::steady_clock::now();
        double wall = std::chrono::duration<double, std::milli>(t_gpu_done - t_start).count();
        double wall_all = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        int n = std::max(frames_done, 1);
        (void)kDefaultPasses;
        fprintf(stderr, "vkr_render: %d frames in %.1f ms = %.2f fps (render loop; incl. writer drain %.2f fps)\n",
                frames_done, wall, 1000.0 * frames_done / wall, 1000.0 * frames_done / wall_all);
        if (cams > 1)
            fprintf(stderr, "vkr_render: %lld multi-frame passes, %.2f layers/pass\n", (long long)passes_done,
                    passes_done ? double(layers_done) / passes_done : 0.0);
        if (skip && cams > 1)
            // multi-frame passes render every non-empty chunk (empty ones are
            // filled black as torch does); duplicate-chunk reuse is not applied
            fprintf(stderr, "vkr_render: skip-work (--cams-per-pass %d): duplicate-chunk reuse not applied; "
                            "%lld off-frustum player instances culled\n",
                    cams, (long long)g_pm_culled);
        else if (skip)
            fprintf(stderr, "vkr_render: skip-work: %d world chunks, %d empty (filled), %d duplicate (reused), "
                            "%lld off-frustum player instances culled\n",
                    n_chunks, n_empty_skip, n_dup, (long long)g_pm_culled);
        fprintf(stderr, "vkr_render: GPU %.3f ms/frame (timestamps); host record %.3f ms/frame, "
                        "fence wait %.3f ms/frame, mid-batch sync %.3f ms/frame, writer %.3f ms/frame\n",
                stats.gpu_ms / n, t_record / n, t_wait / n, stats.sync_ms / n, (writer.write_ms - writer_ms0) / n);
        std::vector<std::pair<double, std::string>> ps;
        for (auto& [p, ms] : stats.pass_ms) ps.push_back({ms, p});
        std::sort(ps.rbegin(), ps.rend());
        fprintf(stderr, "vkr_render: GPU ms/frame per pass:\n");
        for (auto& [ms, p] : ps) fprintf(stderr, "  %-22s GPU %8.3f   host record %8.3f\n", p.c_str(), ms / n, stats.host_ms[p] / n);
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
            j["cams_per_pass"] = cams;
            j["multi_passes"] = passes_done;
            j["layers_per_pass"] = passes_done ? double(layers_done) / passes_done : 1.0;
            j["skip"] = {{"enabled", skip}, {"chunks", n_chunks}, {"empty", n_empty_skip},
                         {"dup", n_dup}, {"pm_culled", (long long)g_pm_culled}};
            j["encoder"] = encoder;
            if (venc) {
                j["vk_encoder"] = venc->describe();
                j["vk_frames_encoded"] = venc->frames_encoded;
                j["vk_bytes"] = venc->bytes_out;
                j["vk_host_wait_ms"] = venc->gpu_wait_ms;
            }
            for (auto& [p, ms] : stats.pass_ms) j["pass_ms_per_frame"][p] = ms / n;
            for (auto& [p, ms] : stats.host_ms) j["host_record_ms_per_frame"][p] = ms / n;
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
