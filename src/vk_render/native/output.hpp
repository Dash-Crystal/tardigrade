// Background frame writer: ffmpeg subprocess(es) fed raw rgb24 on stdin, and
// optional PNGs. Frames arrive in order from the driver (after their batch's
// fence) and are written on a separate thread so encoding never blocks the
// GPU submission loop (bounded queue).
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vkrn {

struct Sink {
    std::string path;
    std::vector<std::string> argv;     // full encoder argv (bundle outputs); empty = template
    int agent = 0;                     // session agent this sink receives
    FILE* pipe = nullptr;
    int pid = -1;
    int fd = -1;
};

class FrameWriter {
public:
    FrameWriter(int w, int h, int fps, std::vector<std::string> argv_tmpl,
                std::vector<Sink> sinks, std::string png_dir, size_t max_queue = 64);
    ~FrameWriter();
    void push(int sink, int frame, std::vector<uint8_t> rgb, bool png = true);   // sink -1 = png only; blocks when full
    void close();                                     // flush, close pipes, wait for ffmpeg
    double write_ms = 0;
    int written = 0;

private:
    void loop();
    void open_sink(Sink& s);
    int w_, h_, fps_;
    std::vector<std::string> argv_;
    std::vector<Sink> sinks_;
    std::string png_;
    size_t maxq_;
    struct Item { int sink, frame; std::vector<uint8_t> rgb; bool png = true; };
    std::deque<Item> q_;
    std::mutex mu_;
    std::condition_variable cv_, cv_space_;
    bool done_ = false;
    std::thread th_;
};

}  // namespace vkrn
