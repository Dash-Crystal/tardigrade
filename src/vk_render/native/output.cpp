#include "output.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace vkrn {

static std::string subst(std::string s, const std::string& k, const std::string& v) {
    for (size_t p; (p = s.find(k)) != std::string::npos;) s.replace(p, k.size(), v);
    return s;
}

FrameWriter::FrameWriter(int w, int h, int fps, std::vector<std::string> argv_tmpl,
                         std::vector<Sink> sinks, std::string png_dir, size_t max_queue)
    : w_(w), h_(h), fps_(fps), argv_(std::move(argv_tmpl)), sinks_(std::move(sinks)),
      png_(std::move(png_dir)), maxq_(max_queue) {
    signal(SIGPIPE, SIG_IGN);
    th_ = std::thread([this] { loop(); });
}

FrameWriter::~FrameWriter() { try { close(); } catch (...) {} }

void FrameWriter::open_sink(Sink& s) {
    std::vector<std::string> a;
    if (!s.argv.empty()) a = s.argv;
    else for (auto& t : argv_) {
        std::string x = subst(t, "{w}", std::to_string(w_));
        x = subst(x, "{h}", std::to_string(h_));
        x = subst(x, "{fps}", std::to_string(fps_));
        x = subst(x, "{out}", s.path);
        a.push_back(x);
    }
    int p[2];
    // O_CLOEXEC: a later encoder child must not inherit this pipe's write end
    // (it would keep the first encoder from ever seeing EOF)
    if (pipe2(p, O_CLOEXEC)) throw std::runtime_error("vkr_render: pipe() failed");
    pid_t pid = fork();
    if (pid == 0) {
        dup2(p[0], 0);
        ::close(p[0]); ::close(p[1]);
        std::vector<char*> av;
        for (auto& x : a) av.push_back(x.data());
        av.push_back(nullptr);
        execvp(av[0], av.data());
        _exit(127);
    }
    ::close(p[0]);
    s.pid = pid;
    s.fd = p[1];
}

void FrameWriter::push(int sink, int frame, std::vector<uint8_t> rgb, bool png) {
    std::unique_lock<std::mutex> l(mu_);
    cv_space_.wait(l, [&] { return q_.size() < maxq_; });
    q_.push_back({sink, frame, std::move(rgb), png});
    cv_.notify_one();
}

void FrameWriter::loop() {
    for (;;) {
        Item item;
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return done_ || !q_.empty(); });
            if (q_.empty()) return;
            item = std::move(q_.front());
            q_.pop_front();
            cv_space_.notify_one();
        }
        auto t0 = std::chrono::steady_clock::now();
        int f = item.frame;
        if (item.sink >= 0 && item.sink < (int)sinks_.size()) {
            Sink& s = sinks_[item.sink];
            if (s.fd < 0) open_sink(s);
            const uint8_t* d = item.rgb.data();
            size_t n = item.rgb.size();
            while (n) {
                ssize_t k = write(s.fd, d, n);
                if (k <= 0) { fprintf(stderr, "vkr_render: encoder pipe for %s closed\n", s.path.c_str()); break; }
                d += k; n -= size_t(k);
            }
        }
        if (!png_.empty() && item.png) {
            char name[64];
            snprintf(name, sizeof name, "/f%05d.png", f);
            stbi_write_png((png_ + name).c_str(), w_, h_, 3, item.rgb.data(), w_ * 3);
        }
        written++;
        write_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void FrameWriter::close() {
    {
        std::lock_guard<std::mutex> l(mu_);
        if (done_ && !th_.joinable()) return;
        done_ = true;
        cv_.notify_all();
    }
    if (th_.joinable()) th_.join();
    for (auto& s : sinks_) {
        if (s.fd >= 0) { ::close(s.fd); s.fd = -1; }
        if (s.pid > 0) {
            int st = 0;
            waitpid(s.pid, &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
                fprintf(stderr, "vkr_render: encoder for %s exited with status %d\n", s.path.c_str(), st);
            s.pid = -1;
        }
    }
}

}  // namespace vkrn
