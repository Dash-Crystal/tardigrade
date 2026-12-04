// vkr_video: Vulkan Video encode probe and benchmark (core/video_encode.*).
//
//   vkr_video probe [--device N]
//   vkr_video bench [--device N] [--png-dir DIR | --synthetic W H U] [--sessions S]
//                   [--frames F] [--batch B] [--out-dir DIR] [--rc cqp|vbr|default]
//                   [--qp-i Q] [--qp-p Q] [--bitrate BPS] [--ql L] [--profile high|main]
//                   [--no-tuning] [--gop G] [--fps N]
//
// bench uploads U distinct RGB frames to ONE device buffer (the same layout the
// renderer produces: (U,H,W,3) u8, top row first), then encodes F frames per
// session (cycling through the U frames) on S concurrent sessions, B frames per
// encode() call, round-robin over sessions. With --out-dir each session muxes
// to DIR/sNN.mp4 (ffmpeg -c copy), else the bitstream is counted and dropped.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "video_encode.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace vkr;

static double cpu_s(int who) {
    rusage r{};
    getrusage(who, &r);
    return r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: vkr_video probe|bench [options]\n");
        return 2;
    }
    std::string cmd = argv[1];
    int device = 0, max_open = 12, sessions = 1, frames = 240, batch = 8, U = 8, sw = 960, sh = 540;
    std::string png_dir, out_dir;
    bool synthetic = false;
    VideoConfig cfg;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--device") device = std::stoi(next());
        else if (a == "--png-dir") png_dir = next();
        else if (a == "--synthetic") { synthetic = true; sw = std::stoi(next()); sh = std::stoi(next()); U = std::stoi(next()); }
        else if (a == "--sessions") sessions = std::stoi(next());
        else if (a == "--max-open") max_open = std::stoi(next());
        else if (a == "--frames") frames = std::stoi(next());
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--rc") cfg.rc = next();
        else if (a == "--qp-i") cfg.qp_i = std::stoi(next());
        else if (a == "--qp-p") cfg.qp_p = std::stoi(next());
        else if (a == "--bitrate") cfg.bitrate = std::stoul(next());
        else if (a == "--ql") cfg.quality_level = std::stoi(next());
        else if (a == "--profile") cfg.high_profile = next() == "high";
        else if (a == "--no-tuning") cfg.tuning_hq = false;
        else if (a == "--gop") cfg.gop = std::stoi(next());
        else if (a == "--fps") cfg.fps = std::stoi(next());
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    try {
        Device::request_video = true;
        Context ctx(device, VKR_DEFAULT_SPV_DIR);
        if (cmd == "probe") {
            printf("%s", video_probe(ctx).c_str());
            return 0;
        }
        if (cmd != "bench") { fprintf(stderr, "unknown command %s\n", cmd.c_str()); return 2; }

        // ---- frames
        std::vector<uint8_t> rgb;
        int W = sw, H = sh;
        if (!png_dir.empty()) {
            std::vector<std::string> names;
            DIR* d = opendir(png_dir.c_str());
            if (!d) throw std::runtime_error("cannot open " + png_dir);
            while (dirent* e = readdir(d)) {
                std::string n = e->d_name;
                if (n.size() > 4 && n.substr(n.size() - 4) == ".png") names.push_back(n);
            }
            closedir(d);
            std::sort(names.begin(), names.end());
            if (names.empty()) throw std::runtime_error("no PNGs in " + png_dir);
            U = (int)names.size();
            for (auto& n : names) {
                int w, h, c;
                uint8_t* p = stbi_load((png_dir + "/" + n).c_str(), &w, &h, &c, 3);
                if (!p) throw std::runtime_error("cannot read " + n);
                if (rgb.empty()) { W = w; H = h; }
                if (w != W || h != H) throw std::runtime_error("PNG size mismatch: " + n);
                rgb.insert(rgb.end(), p, p + size_t(w) * h * 3);
                stbi_image_free(p);
            }
        } else {
            synthetic = true;
            rgb.resize(size_t(U) * W * H * 3);
            for (int f = 0; f < U; f++)       // moving gradients + noise-ish pattern
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++) {
                        uint8_t* p = &rgb[((size_t(f) * H + y) * W + x) * 3];
                        p[0] = uint8_t((x + 4 * f) * 255 / W);
                        p[1] = uint8_t((y + 3 * f) * 255 / H);
                        p[2] = uint8_t(((x * 7) ^ (y * 13) ^ (f * 31)) & 255);
                    }
        }
        auto buf = ctx.create_buffer(rgb.size());
        ctx.upload(*buf, rgb.data(), rgb.size());
        cfg.width = W;
        cfg.height = H;
        cfg.max_batch = batch;
        cfg.streams_hint = std::min(sessions, max_open);
        VideoEncoder enc(ctx, cfg);
        fprintf(stderr, "vkr_video: %s; %d frames %dx%d from %s; %d session(s) x %d frames, batch %d\n",
                enc.describe().c_str(), U, W, H, synthetic ? "synthetic" : png_dir.c_str(), sessions, frames, batch);
        // NVIDIA 610.57 (RTX 5090) allows 12 concurrent encode sessions per GPU:
        // the 13th vkCreateVideoSessionKHR returns VK_ERROR_TOO_MANY_OBJECTS. More
        // streams than --max-open run in waves; a wave's streams are closed
        // (drained, muxers finished) before the next wave opens. Timed throughout.
        double cpu0 = cpu_s(RUSAGE_SELF);
        auto t0 = std::chrono::steady_clock::now();
        for (int w0 = 0; w0 < sessions; w0 += max_open) {
            int w1 = std::min(sessions, w0 + max_open);
            std::vector<VideoStream*> ss;
            for (int s = w0; s < w1; s++) {
                char nm[64];
                snprintf(nm, sizeof nm, "/s%02d.mp4", s);
                ss.push_back(enc.open(out_dir.empty() ? "" : out_dir + nm));
            }
            std::vector<int> done(ss.size(), 0);
            bool any = true;
            while (any) {
                any = false;
                for (size_t s = 0; s < ss.size(); s++) {
                    if (done[s] >= frames) continue;
                    int n = std::min(batch, frames - done[s]);
                    std::vector<uint32_t> idx;
                    for (int k = 0; k < n; k++) idx.push_back(uint32_t((done[s] + k) % U));
                    enc.encode(ss[s], buf, idx);
                    done[s] += n;
                    any = true;
                    enc.poll(false);
                }
            }
            for (auto* s : ss) enc.close(s);
        }
        auto t1 = std::chrono::steady_clock::now();
        double cpu1 = cpu_s(RUSAGE_SELF);
        uint64_t bytes = enc.bytes_out;
        enc.close_all();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        long total = long(sessions) * frames;
        printf("{\"sessions\": %d, \"frames_per_session\": %d, \"batch\": %d, \"total_frames\": %ld, "
               "\"wall_ms\": %.1f, \"fps_total\": %.1f, \"fps_per_session\": %.1f, \"cpu_s\": %.3f, "
               "\"cpu_pct_of_one_core\": %.1f, \"max_open\": %d, \"bytes\": %llu, \"kbps_per_session\": %.0f, "
               "\"encoder\": \"%s\"}\n",
               sessions, frames, batch, total, ms, 1000.0 * total / ms, 1000.0 * frames / ms, cpu1 - cpu0,
               100.0 * (cpu1 - cpu0) / (ms / 1000.0), max_open, (unsigned long long)bytes,
               8.0 * bytes / sessions / (double(frames) / cfg.fps) / 1000.0, enc.describe().c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "vkr_video: %s\n", e.what());
        return 1;
    }
    return 0;
}
