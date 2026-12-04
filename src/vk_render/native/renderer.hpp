// vkr_render: per-frame GPU pipeline driven from C++ (CONTRACT.md "Native driver").
//
// A Renderer owns the persistent device state (static bundle arrays uploaded
// once, a pool of named scratch buffers that only ever grow, per-slot host
// staging + readback rings) and records the passes of one batch into the
// current slot's CmdList. Passes are plain functions `void(Renderer&, St&)`
// that mirror the Python pass modules line by line (passes_*.py): same
// kernels, same buffer order, same push-constant packing, same dispatch
// sizes, same per-chunk control flow.
#pragma once

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "bundle.hpp"
#include "npy.hpp"
#include "vkr_core.hpp"

namespace vkrn {

// Device tensor: a buffer + the numpy shape/dtype it holds (buffers may be
// larger than shape: pooled scratch keeps its capacity).
struct Tensor {
    std::shared_ptr<vkr::Buffer> buf;
    std::vector<int64_t> shape;
    DType dt = DType::F32;
    explicit operator bool() const { return bool(buf); }
    size_t numel() const { size_t n = 1; for (auto s : shape) n *= size_t(s); return n; }
    size_t nbytes() const { return numel() * dtype_size(dt); }
    int64_t dim(int i) const { return shape.at(i < 0 ? shape.size() + i : i); }
    Tensor view(std::vector<int64_t> s) const { Tensor t = *this; t.shape = std::move(s); return t; }
    Tensor as(DType d, std::vector<int64_t> s) const { Tensor t = *this; t.dt = d; t.shape = std::move(s); return t; }
};

// struct.pack("<...") equivalent: no padding, little endian.
struct Push {
    uint8_t b[128] = {};
    size_t n = 0;
    Push& raw(const void* p, size_t k) {
        if (n + k > sizeof b) throw std::runtime_error("vkr_render: push > 128 bytes");
        memcpy(b + n, p, k); n += k; return *this;
    }
    Push& u(uint64_t v) { uint32_t x = (uint32_t)v; return raw(&x, 4); }
    Push& i(int64_t v) { int32_t x = (int32_t)v; return raw(&x, 4); }
    Push& f(double v) { float x = (float)v; return raw(&x, 4); }   // struct 'f' of a python float
    Push& f4(const std::vector<float>& v) { for (int k = 0; k < 4; k++) f(v.at(k)); return *this; }
};

inline uint32_t groups(uint64_t n) { return uint32_t(std::max<uint64_t>(1, (n + 255) / 256)); }

// Host-side value held in the pass state (decisions / small tables).
struct HostArr {
    std::vector<uint8_t> bytes;
    std::vector<int64_t> shape;
    DType dt = DType::I32;
    const int32_t* i32() const { return (const int32_t*)bytes.data(); }
    const float* f32() const { return (const float*)bytes.data(); }
    size_t numel() const { size_t n = 1; for (auto s : shape) n *= size_t(s); return n; }
};

// Per-batch / per-chunk pass state: the C++ counterpart of the Python `st`.
struct St {
    std::map<std::string, Tensor> t;           // device values by AOV name
    std::map<std::string, HostArr> h;          // host values (tri_mid_*, mvp rows, ...)
    int c0 = 0, c1 = 0;                        // absolute frame range of this state
    int bc0 = 0;                               // first frame of the batch
    int B = 0, H = 0, W = 0;
    bool check = false;                        // AOV capture on
    bool empty_view = false;
    int chunk_index = -1;                      // sched/chunks row (inner chunk)
    int call = -1;                             // sched/calls row (batch)
    // Multi-frame pass (vkr_render --cams-per-pass N > 1): the B layers are B
    // separate torch chunks of ONE frame each (possibly different calls /
    // agents). Every per-chunk quantity stays per layer: face lists are
    // concatenated with per-layer triangle ranges (`lay`), the camera rows come
    // from `fr`, and the chunk-level reductions torch makes (s3lp any, water
    // loop counts, `_sft`) are evaluated per layer.
    bool multi = false;
    std::vector<int> fr;                       // absolute frame of each layer
    std::vector<int> chunk_ids;                // sched/chunks row of each layer
    std::map<std::string, std::vector<uint32_t>> lay;   // class -> B+1 triangle offsets
    int orig_B = 0;                            // torch's chunk size per layer (1)
    int frame_at(int b) const { return multi ? fr.at(b) : c0 + b; }
    bool has(const std::string& k) const { auto it = t.find(k); return it != t.end() && bool(it->second); }
    Tensor get(const std::string& k) const { auto it = t.find(k); return it == t.end() ? Tensor{} : it->second; }
    Tensor need(const std::string& k, const char* who) const {
        Tensor x = get(k);
        if (!x) throw std::runtime_error(std::string("vk pass '") + who + "' needs st['" + k +
                                         "'] (an earlier pass must produce it)");
        return x;
    }
};

struct Capture {                                // one AOV snapshot (GPU -> readback)
    std::string name;
    std::shared_ptr<vkr::Buffer> rb;
    std::vector<int64_t> shape;
    DType dt;
    int chunk_index;                            // inner chunk index in the batch (-1 = batch)
    bool geo;                                   // per-chunk geometry: name, name@1, ...
};

struct Options {
    bool aov = false;                           // --aov-dump given
    int slots = 2;                              // frames (batches) in flight
};

class Renderer;
using PassFn = std::function<void(Renderer&, St&)>;

class Renderer {
public:
    Renderer(vkr::Context& ctx, Bundle& b, Options opt);

    vkr::Context& ctx;
    Bundle& B;
    Options opt;
    vkr::CmdList* cl = nullptr;                 // current slot's command list
    int slot = 0;
    std::vector<Capture>* caps = nullptr;       // current batch's captures
    int chunk_index = -1;
    std::vector<vkr::CmdList::Timing> seg_timings;   // timings of mid-batch sync segments
    double sync_wait_ms = 0;                   // host time blocked in mid-batch syncs

    // ---- kernels / dispatch -----------------------------------------------
    vkr::Kernel& K(const std::string& name);
    void run(const std::string& kernel, uint32_t gx, const std::vector<Tensor>& bufs, const Push& p);
    void raster(const Tensor& pos, const Tensor& tri, uint32_t Bn, uint32_t V, uint32_t T,
                uint32_t H, uint32_t W, const Tensor& out);
    void raster_ranged(const Tensor& pos, const Tensor& tri, const std::vector<uint32_t>& layers,
                       uint32_t V, uint32_t H, uint32_t W, const Tensor& out);

    // ---- buffers -----------------------------------------------------------
    // pooled device buffer `key` (capacity grows; contents undefined)
    Tensor scratch(const std::string& key, std::vector<int64_t> shape, DType dt = DType::F32);
    Tensor zeros(const std::string& key, std::vector<int64_t> shape, DType dt = DType::F32);
    Tensor full_f(const std::string& key, std::vector<int64_t> shape, float v);
    Tensor full_i(const std::string& key, std::vector<int64_t> shape, int32_t v);
    Tensor copy_of(const std::string& key, const Tensor& src);
    // host bytes -> pooled device buffer (through this slot's upload ring)
    Tensor upload(const std::string& key, std::vector<int64_t> shape, DType dt, const void* data);
    Tensor upload_arr(const std::string& key, const NpyArray& a);
    template <class T>
    Tensor upload_vec(const std::string& key, std::vector<int64_t> shape, DType dt, const std::vector<T>& v) {
        return upload(key, std::move(shape), dt, v.data());
    }
    // static bundle array, uploaded once (u8 arrays padded to 4 bytes)
    Tensor stat(const std::string& name);
    bool has_stat(const std::string& name) const { return static_.count(name) || B.has_static(name); }
    Tensor stat_host(const std::string& key, std::vector<int64_t> shape, DType dt, const void* data, size_t n);
    Tensor dummy();

    // ---- AOV capture / sync -----------------------------------------------
    void rec(const std::string& name, const Tensor& t, bool geo = false);
    bool checking() const { return opt.aov; }
    // submit what is recorded, wait, read `t` back, continue recording
    std::vector<uint8_t> read_now(const Tensor& t);

    // ---- per-slot rings (driver) -------------------------------------------
    void begin_slot(int s, vkr::CmdList* c, std::vector<Capture>* cp);
    std::shared_ptr<vkr::Buffer> readback(const std::string& key, size_t n);   // per slot

private:
    struct Ring { std::shared_ptr<vkr::Buffer> buf; size_t cur = 0; };
    std::vector<Ring> up_;
    std::map<std::pair<int, std::string>, std::shared_ptr<vkr::Buffer>> rb_;
    std::unordered_map<std::string, std::shared_ptr<vkr::Buffer>> pool_;
    std::unordered_map<std::string, Tensor> static_;
    std::unordered_map<std::string, std::shared_ptr<vkr::Kernel>> kernels_;
    Tensor dummy_;
};

// ---- pass registry -----------------------------------------------------------
struct PassReg {
    std::map<std::string, PassFn> fns;
    std::map<std::string, std::string> stub_reason;   // passes recorded as stubs
};
PassReg& registry();
void register_geom(PassReg&);
void register_surf(PassReg&);
void register_light(PassReg&);
void register_players(PassReg&);
void register_frame(PassReg&);
// GPU culling of every call of a multi-frame group (passes_frame.cpp; no-op on
// the sched/vis_ranges path): called by the driver before the group's passes.
void cull_calls(Renderer& R, const std::vector<int>& calls);

// helpers shared by the pass files
HostArr host_from(const NpyArray& a);
std::vector<int32_t> gather_i32(const int32_t* table, size_t ntab, const int32_t* idx, size_t n);
void flip_rows(Renderer& R, const Tensor& src, const Tensor& dst, int Bn, int H, size_t row_bytes);
Tensor frag_depth(Renderer& R, const std::string& key, const Tensor& depth, const Tensor& fg);
// gt_csm_shadow (50_lighting_csm.py) at arbitrary world positions: fills `out`
// (B*H*W floats) and returns false (out = 1) when the bundle has no cascades.
// Shared by the world pass and the playermodel pass (FIXES.md #6).
bool csm_shadow_into(Renderer& R, const Tensor& wpos, const Tensor& eye, int H, int W,
                     uint64_t N, const Tensor& out);
Tensor interp(Renderer& R, const std::string& key, const Tensor& rast, const Tensor& attr,
              const Tensor& tri);
// --engine-exposure on (passes_geom.cpp; FIXES.md #15b): whether the bundle runs
// it, the exposure the world of absolute frame `frame` was encoded with (1.0
// when no world pass ran for it), and engine_post.comp over a (B,H,W,3) image.
bool engine_exposure_on(Renderer& R);
float engine_row_exposure(int frame);
void engine_post(Renderer& R, const std::string& key, const Tensor& src, const Tensor& e,
                 int Bn, int H, int W, bool store, const Tensor& out_u8, const Tensor& outf);

}  // namespace vkrn
