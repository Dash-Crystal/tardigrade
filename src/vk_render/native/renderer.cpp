#include "renderer.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace vkrn {

PassReg& registry() {
    static PassReg r;
    return r;
}

Renderer::Renderer(vkr::Context& c, Bundle& b, Options o) : ctx(c), B(b), opt(o) {
    up_.resize(std::max(1, opt.slots));
}

vkr::Kernel& Renderer::K(const std::string& name) {
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return *it->second;
    auto k = ctx.load_kernel(name);
    kernels_[name] = k;
    return *k;
}

void Renderer::run(const std::string& kernel, uint32_t gx, const std::vector<Tensor>& bufs,
                   const Push& p) {
    std::vector<vkr::Buffer*> raw(bufs.size());
    for (size_t i = 0; i < bufs.size(); i++) {
        if (!bufs[i])
            throw std::runtime_error("vkr_render: kernel " + kernel + ": binding " +
                                     std::to_string(i) + " is empty");
        raw[i] = bufs[i].buf.get();
        cl->hold(bufs[i].buf);
    }
    cl->dispatch(K(kernel), gx, 1, 1, raw, p.b, p.n);
}

void Renderer::raster(const Tensor& pos, const Tensor& tri, uint32_t Bn, uint32_t V, uint32_t T,
                      uint32_t H, uint32_t W, const Tensor& out) {
    cl->hold(pos.buf); cl->hold(tri.buf); cl->hold(out.buf);
    cl->rasterize(*pos.buf, *tri.buf, Bn, V, T, H, W, *out.buf, 1);
}

void Renderer::raster_ranged(const Tensor& pos, const Tensor& tri, const std::vector<uint32_t>& layers,
                             uint32_t V, uint32_t H, uint32_t W, const Tensor& out) {
    cl->hold(pos.buf); cl->hold(tri.buf); cl->hold(out.buf);
    cl->rasterize_ranged(*pos.buf, *tri.buf, layers, V, H, W, *out.buf);
}

Tensor Renderer::scratch(const std::string& key, std::vector<int64_t> shape, DType dt) {
    Tensor t;
    t.shape = std::move(shape);
    t.dt = dt;
    size_t n = std::max<size_t>(t.nbytes(), 4);
    auto& b = pool_[key];
    if (!b || b->nbytes < n) {
        if (b) cl->hold(b);              // an in-flight list may still reference it
        b = ctx.create_buffer(n + n / 8);
    }
    t.buf = b;
    return t;
}

Tensor Renderer::zeros(const std::string& key, std::vector<int64_t> shape, DType dt) {
    Tensor t = scratch(key, std::move(shape), dt);
    cl->fill(*t.buf, 0, 0, std::max<size_t>(t.nbytes(), 4));
    return t;
}

Tensor Renderer::full_f(const std::string& key, std::vector<int64_t> shape, float v) {
    Tensor t = scratch(key, std::move(shape), DType::F32);
    uint32_t u;
    memcpy(&u, &v, 4);
    cl->fill(*t.buf, u, 0, std::max<size_t>(t.nbytes(), 4));
    return t;
}

Tensor Renderer::full_i(const std::string& key, std::vector<int64_t> shape, int32_t v) {
    Tensor t = scratch(key, std::move(shape), DType::I32);
    cl->fill(*t.buf, (uint32_t)v, 0, std::max<size_t>(t.nbytes(), 4));
    return t;
}

Tensor Renderer::copy_of(const std::string& key, const Tensor& src) {
    Tensor t = scratch(key, src.shape, src.dt);
    cl->hold(src.buf);
    cl->copy(*src.buf, 0, *t.buf, 0, src.nbytes());
    return t;
}

Tensor Renderer::upload(const std::string& key, std::vector<int64_t> shape, DType dt,
                        const void* data) {
    Tensor t = scratch(key, std::move(shape), dt);
    size_t n = t.nbytes();
    if (!n) return t;
    Ring& r = up_[slot];
    size_t need = (n + 255) & ~size_t(255);
    if (!r.buf || r.cur + need > r.buf->nbytes) {
        size_t cap = std::max<size_t>(r.buf ? r.buf->nbytes * 2 : (64u << 20), r.cur + need);
        if (r.buf) cl->hold(r.buf);      // earlier copies of this batch still read it
        r.buf = ctx.create_buffer(cap, vkr::Mem::Upload);
        r.cur = 0;
    }
    memcpy((uint8_t*)r.buf->mapped + r.cur, data, n);
    r.buf->flush_host(r.cur, n);
    cl->hold(r.buf);
    cl->copy(*r.buf, r.cur, *t.buf, 0, n);
    r.cur += need;
    return t;
}

Tensor Renderer::upload_arr(const std::string& key, const NpyArray& a) {
    return upload(key, a.shape, a.dtype, a.data);
}

Tensor Renderer::stat_host(const std::string& key, std::vector<int64_t> shape, DType dt,
                           const void* data, size_t n) {
    auto it = static_.find(key);
    if (it != static_.end()) return it->second;
    Tensor t;
    t.shape = std::move(shape);
    t.dt = dt;
    t.buf = ctx.create_buffer(std::max<size_t>(n, 4));
    if (n) ctx.upload(*t.buf, data, n);     // once, at setup (synchronous)
    static_[key] = t;
    return t;
}

Tensor Renderer::stat(const std::string& name) {
    auto it = static_.find(name);
    if (it != static_.end()) return it->second;
    const NpyArray& a = B.stat(name);
    return stat_host(name, a.shape, a.dtype, a.data, a.nbytes);
}

Tensor Renderer::dummy() {
    if (!dummy_) {
        std::vector<float> z(4, 0.f);
        dummy_ = stat_host("_dummy", {4}, DType::F32, z.data(), 16);
    }
    return dummy_;
}

std::shared_ptr<vkr::Buffer> Renderer::readback(const std::string& key, size_t n) {
    auto& b = rb_[{slot, key}];
    if (!b || b->nbytes < n) b = ctx.create_buffer(std::max<size_t>(n, 4), vkr::Mem::Readback);
    return b;
}

void Renderer::rec(const std::string& name, const Tensor& t, bool geo) {
    if (!opt.aov || !caps || !t) return;
    Capture c;
    c.name = name;
    c.shape = t.shape;
    c.dt = t.dt;
    c.chunk_index = chunk_index;
    c.geo = geo;
    c.rb = ctx.create_buffer(std::max<size_t>(t.nbytes(), 4), vkr::Mem::Readback);
    cl->hold(t.buf);
    cl->copy(*t.buf, 0, *c.rb, 0, t.nbytes());
    caps->push_back(std::move(c));
}

std::vector<uint8_t> Renderer::read_now(const Tensor& t) {
    auto rb = readback("_sync", std::max<size_t>(t.nbytes(), 4));
    cl->hold(t.buf);
    cl->copy(*t.buf, 0, *rb, 0, t.nbytes());
    auto t0 = std::chrono::steady_clock::now();
    cl->submit();
    cl->wait();
    sync_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (auto& x : cl->timings()) seg_timings.push_back(x);
    std::string lab = cl->label;
    cl->begin();
    cl->label = lab;
    // the upload ring of this slot is free again (everything before is done)
    rb->invalidate_host(0, t.nbytes());
    std::vector<uint8_t> out(t.nbytes());
    memcpy(out.data(), rb->mapped, t.nbytes());
    return out;
}

void Renderer::begin_slot(int s, vkr::CmdList* c, std::vector<Capture>* cp) {
    slot = s;
    cl = c;
    caps = cp;
    up_[s].cur = 0;
    seg_timings.clear();
    sync_wait_ms = 0;
}

// ------------------------------------------------------------------ helpers
HostArr host_from(const NpyArray& a) {
    HostArr h;
    h.bytes.assign(a.data, a.data + a.nbytes);
    h.shape = a.shape;
    h.dt = a.dtype;
    return h;
}

std::vector<int32_t> gather_i32(const int32_t* table, size_t ntab, const int32_t* idx, size_t n) {
    std::vector<int32_t> o(n);
    for (size_t i = 0; i < n; i++) {
        int64_t j = idx[i];
        if (j < 0) j += (int64_t)ntab;                  // numpy negative indexing
        if (j < 0 || (size_t)j >= ntab) throw std::runtime_error("vkr_render: gather index out of range");
        o[i] = table[j];
    }
    return o;
}

void flip_rows(Renderer& R, const Tensor& src, const Tensor& dst, int Bn, int H, size_t row_bytes) {
    // passes_geom._flip_rows (flip_rows.comp); rows must be whole 32-bit words
    if (row_bytes % 4)
        throw std::runtime_error("vkr_render: flip_rows needs W*elem % 4 == 0 (the Python pass "
                                 "falls back to a host flip there; not ported)");
    uint32_t rw = uint32_t(row_bytes / 4);
    R.run("flip_rows", groups(uint64_t(Bn) * H * rw), {src, dst},
          Push().u(Bn).u(H).u(rw));
}

Tensor frag_depth(Renderer& R, const std::string& key, const Tensor& depth, const Tensor& fg) {
    Tensor z = R.scratch(key, depth.shape, DType::F32);
    R.run("frag_depth", groups(depth.numel()), {depth, fg, z}, Push().u(depth.numel()));
    return z;
}

Tensor interp(Renderer& R, const std::string& key, const Tensor& rast, const Tensor& attr,
              const Tensor& tri) {
    int64_t C = attr.shape.size() == 1 ? 1 : attr.dim(1);
    int64_t Bn = rast.dim(0), H = rast.dim(1), W = rast.dim(2);
    uint64_t npix = uint64_t(Bn) * H * W;
    Tensor out = R.scratch(key, {Bn, H, W, C});
    R.run("interpolate", groups(npix), {rast, attr, tri, out}, Push().u(npix).u(C));
    return out;
}

}  // namespace vkrn
