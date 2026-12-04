// vk_render core: headless Vulkan 1.3 context, SSBO buffers, compute kernels,
// GPU timestamps and an nvdiffrast-compatible rasterizer. See ../CONTRACT.md.
//
// One library, two front ends:
//   * `_vkr` (vkr_python.cpp, nanobind): the immediate API -- every call records
//     into the context's own command buffer and submits+waits unless inside a
//     batch (Context::begin_batch/end_batch).
//   * `vkr_render` (../native/): the explicit command-list API (CmdList) -- many
//     dispatches/rasters recorded into one command buffer, submitted with a fence
//     and waited on later, so N command lists can be in flight.
// Both record through the same helpers (Context::record_dispatch /
// Context::record_raster), so a kernel bound from C++ and from Python executes
// the identical pipeline with the identical barriers.
#pragma once

#include <volk.h>
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vkr {

// Owns the raw Vulkan objects. Shared by Context, Buffer and Kernel so that a
// buffer outliving its Context (Python GC order) never touches a dead device.
struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    std::string uuid_hex;
    // Vulkan Video encode (core/video_encode.*). Off unless requested before the
    // Context is built: the encode queue family and VK_KHR_video_* extensions are
    // only enabled then, so the default device is unchanged.
    static inline bool request_video = false;
    bool video = false;
    bool video_h265 = false;
    uint32_t encode_family = ~0u;
    std::vector<VkQueue> encode_queues;
    ~Device();
};

// Where a buffer lives. Device: VRAM SSBO (the default, what kernels bind).
// Upload: host-visible, persistently mapped, write-combined (staging for
// per-frame inputs). Readback: host-visible + cached, persistently mapped
// (GPU -> host ring buffers).
enum class Mem { Device, Upload, Readback };

class Buffer {
public:
    Buffer(std::shared_ptr<Device> dev, size_t nbytes, Mem mem = Mem::Device);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    std::shared_ptr<Device> dev;
    size_t nbytes = 0;   // requested size (allocation is >= 4 bytes)
    Mem mem = Mem::Device;
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    void* mapped = nullptr;   // non-null for Upload / Readback
    void flush_host(size_t off, size_t n);       // after CPU writes (Upload)
    void invalidate_host(size_t off, size_t n);  // before CPU reads (Readback)
};

class Kernel {
public:
    Kernel(std::shared_ptr<Device> dev, std::string name, const std::vector<uint32_t>& spv);
    ~Kernel();
    std::shared_ptr<Device> dev;
    std::string name;
    VkShaderModule module = VK_NULL_HANDLE;
    // one pipeline per number of bound buffers (pipeline layout depends on it)
    std::map<uint32_t, std::pair<VkPipelineLayout, VkPipeline>> pipelines;
};

// Timestamp sink used by the shared recorders: the immediate path (Context) and
// CmdList each own a query pool. begin() may switch command buffers (the
// immediate path flushes when its pool is full), hence the reference.
struct TsSink {
    virtual ~TsSink() = default;
    virtual uint32_t ts_begin(VkCommandBuffer& c) = 0;
    virtual void ts_end(VkCommandBuffer c, uint32_t q, const std::string& name) = 0;
    virtual void keep(std::shared_ptr<void> p) = 0;
};

class Context : private TsSink {
public:
    Context(int device_index, std::string spv_dir);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    std::string device_name() const { return dev_->props.deviceName; }
    std::string device_uuid() const { return dev_->uuid_hex; }
    std::string spv_dir() const { return spv_dir_; }
    const std::shared_ptr<Device>& device() const { return dev_; }

    std::shared_ptr<Buffer> create_buffer(size_t nbytes, Mem mem = Mem::Device);
    void upload(Buffer& b, const void* src, size_t n, size_t offset = 0);
    // Inside a batch: copy `src` into a per-batch host arena and RECORD the
    // copy (no flush, keeps `b` alive until the submit). Returns false when
    // not batching or too large; the caller then uses upload().
    bool upload_batched(const std::shared_ptr<Buffer>& b, const void* src, size_t n,
                        size_t offset = 0);
    void download(Buffer& b, void* dst, size_t n, size_t offset = 0);
    void fill_zero(const std::shared_ptr<Buffer>& b);

    std::shared_ptr<Kernel> load_kernel(const std::string& name);
    void dispatch(const std::shared_ptr<Kernel>& k, uint32_t gx, uint32_t gy, uint32_t gz,
                  const std::vector<std::shared_ptr<Buffer>>& bufs,
                  const std::string& push);

    // pos: (B,V,4) float32, tri: (T,3) int32 -> (B,H,W,4) float32 nvdiffrast layout.
    std::shared_ptr<Buffer> rasterize(const std::shared_ptr<Buffer>& pos,
                                      const std::shared_ptr<Buffer>& tri,
                                      uint32_t B, uint32_t V, uint32_t T,
                                      uint32_t H, uint32_t W, uint32_t snap);

    void begin_batch();
    void end_batch();          // submits + waits
    bool in_batch() const { return batch_; }
    void flush();              // submit pending work and wait

    std::vector<std::pair<std::string, double>> timings(bool reset);

    // ---- shared recorders (immediate path and CmdList) ---------------------
    static constexpr uint32_t kPushBytes = 128;
    std::pair<VkPipelineLayout, VkPipeline> compute_pipeline(Kernel& k, uint32_t nbuf);
    // full memory barrier, timestamp, bind, push descriptors, push constants, dispatch
    void record_dispatch(VkCommandBuffer& c, TsSink& ts, Kernel& k, uint32_t gx, uint32_t gy,
                         uint32_t gz, Buffer* const* bufs, uint32_t nbuf, const void* push,
                         size_t npush, const std::string& label);
    // nvdiffrast raster into `out` ((B,H,W,4) f32, no allocation)
    void record_raster(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri, uint32_t B,
                       uint32_t V, uint32_t T, uint32_t H, uint32_t W, Buffer& out,
                       uint32_t snap, const std::string& label);
    static void barrier_all(VkCommandBuffer c);
    // one-time raster setup (pipelines, cudaraster counters); synchronous, so call it
    // before recording (CmdList::rasterize does)
    void prepare_raster(uint32_t snap);
    double ts_period_ns() const { return ts_period_ns_; }
    uint64_t ts_mask() const { return ts_mask_; }
    VkDescriptorSetLayout set_layout(uint32_t nbuf, VkShaderStageFlags stages);

private:
    VkCommandBuffer cmd();     // current recording command buffer (begins if needed)
    uint32_t ts_begin(VkCommandBuffer& c) override;
    void ts_end(VkCommandBuffer c, uint32_t q, const std::string& name) override;
    void keep(std::shared_ptr<void> p) override { keepalive_.push_back(std::move(p)); }
    void maybe_flush() { if (!batch_) flush(); }
    void ensure_staging(size_t n);
    std::vector<uint32_t> read_spv(const std::string& file);
    void init_raster();
    void init_cr();
    void record_raster_cr(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri, uint32_t B,
                          uint32_t V, uint32_t T, uint32_t H, uint32_t W, Buffer& out,
                          const std::string& label, const std::vector<uint32_t>* layers = nullptr);
public:
    // Ranged cudaraster raster: `tri` is the concatenation of B per-layer lists,
    // layer b owning triangles [layers[b], layers[b+1]) (layers.size() == B+1,
    // T = layers[B]); ids in the output index the concatenation. Per layer the
    // result equals rasterizing that layer's list alone (ids offset by layers[b]).
    void record_raster_ranged(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri,
                              const std::vector<uint32_t>& layers, uint32_t V, uint32_t H,
                              uint32_t W, Buffer& out, const std::string& label);
private:
    void record_resolve(VkCommandBuffer& c, TsSink& ts, Buffer& src, Buffer& pos, Buffer& tri,
                        Buffer& out, uint32_t B, uint32_t V, uint32_t T, uint32_t H, uint32_t W,
                        uint32_t mode);
    struct RasterTargets;
    RasterTargets& raster_targets(uint32_t B, uint32_t H, uint32_t W);

    std::shared_ptr<Device> dev_;
    std::string spv_dir_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmdbuf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool recording_ = false;
    bool batch_ = false;
    std::vector<std::shared_ptr<void>> keepalive_;

    VkQueryPool qpool_ = VK_NULL_HANDLE;
    uint32_t qcap_ = 4096, qused_ = 0;
    std::vector<std::pair<std::string, uint32_t>> pending_ts_;
    std::vector<std::pair<std::string, double>> timings_;
    double ts_period_ns_ = 1.0;
    uint64_t ts_mask_ = ~0ull;

    VkBuffer staging_ = VK_NULL_HANDLE;
    VmaAllocation staging_alloc_ = VK_NULL_HANDLE;
    void* staging_ptr_ = nullptr;
    size_t staging_size_ = 0;

    // per-batch upload arena (upload_batched); reset at every flush
    VkBuffer arena_ = VK_NULL_HANDLE;
    VmaAllocation arena_alloc_ = VK_NULL_HANDLE;
    void* arena_ptr_ = nullptr;
    size_t arena_size_ = 0, arena_used_ = 0;

    std::unordered_map<std::string, std::shared_ptr<Kernel>> kernels_;
    std::map<std::pair<uint32_t, VkShaderStageFlags>, VkDescriptorSetLayout> set_layouts_;

    // raster
    bool raster_ready_ = false;
    VkPipelineLayout raster_layout_ = VK_NULL_HANDLE;
    VkPipeline raster_pipe_ = VK_NULL_HANDLE;
    std::shared_ptr<Kernel> resolve_;
    struct RasterTargets {
        uint32_t B = 0, H = 0, W = 0;
        VkImage color = VK_NULL_HANDLE, depth = VK_NULL_HANDLE;
        VmaAllocation color_alloc = VK_NULL_HANDLE, depth_alloc = VK_NULL_HANDLE;
        VkImageView color_view = VK_NULL_HANDLE, depth_view = VK_NULL_HANDLE;
        std::shared_ptr<Buffer> ids;
    };
    // One target set per (B,H,W), kept for the context's lifetime: the native
    // driver alternates world (B,H,W), playermodel and CSM sizes inside one
    // command buffer, so targets must not be recycled mid-recording.
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<RasterTargets>> rts_;

    // cudaraster-exact path (snap = 1): u32 depth planes + 64-bit atomic keys
    bool cr_ready_ = false;
    VkPipelineLayout cr_layout_ = VK_NULL_HANDLE;
    VkPipeline cr_pipe_ = VK_NULL_HANDLE, cr_sub_pipe_ = VK_NULL_HANDLE;
    std::shared_ptr<Kernel> clip_;
    std::shared_ptr<Buffer> cr_keys_, cr_args_, cr_sub_;
    size_t cr_keys_px_ = 0;      // pixels the key buffer holds
    uint32_t cr_sub_cap_ = 0;    // sub-triangle records the sub buffer holds
    void destroy_targets();
public:
    // Sub-triangles dropped because the clip buffer was full (reads back, flushes).
    uint64_t raster_overflow();
};

// ---------------------------------------------------------------- CmdList
// Explicit command list: record many dispatches/rasters/copies into ONE command
// buffer, submit with a fence (non-blocking), wait later. A full memory barrier
// precedes every recorded operation (the same semantics as the Python batch
// mode), and one is recorded at begin(), so consecutive submissions on the
// queue are ordered even when they share device buffers. Owns its command
// pool, fence and timestamp query pool, so several can be in flight.
class CmdList : private TsSink {
public:
    explicit CmdList(Context& ctx, uint32_t max_queries = 16384);
    ~CmdList();
    CmdList(const CmdList&) = delete;
    CmdList& operator=(const CmdList&) = delete;

    void begin();                  // waits if still in flight, resets, begins recording
    void dispatch(Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz,
                  const std::vector<Buffer*>& bufs, const void* push, size_t npush);
    void rasterize(Buffer& pos, Buffer& tri, uint32_t B, uint32_t V, uint32_t T, uint32_t H,
                   uint32_t W, Buffer& out, uint32_t snap = 1);
    // per-layer triangle ranges (Context::record_raster_ranged; snap = 1 only)
    void rasterize_ranged(Buffer& pos, Buffer& tri, const std::vector<uint32_t>& layers,
                          uint32_t V, uint32_t H, uint32_t W, Buffer& out);
    void copy(Buffer& src, size_t src_off, Buffer& dst, size_t dst_off, size_t n);
    void fill(Buffer& b, uint32_t value, size_t off = 0, size_t n = VK_WHOLE_SIZE);
    void barrier() { Context::barrier_all(cb_); }
    void submit();                 // end + vkQueueSubmit2 with the fence (no wait)
    void wait();                   // wait for the fence, collect timestamps
    bool in_flight() const { return in_flight_; }
    bool recording() const { return recording_; }

    // label prefix for timestamps ("pass" name); entries are "prefix/kernel"
    std::string label;
    struct Timing { std::string pass, kernel; double ms; };
    const std::vector<Timing>& timings() const { return timings_; }
    void hold(std::shared_ptr<void> p) { keepalive_.push_back(std::move(p)); }

private:
    uint32_t ts_begin(VkCommandBuffer& c) override;
    void ts_end(VkCommandBuffer c, uint32_t q, const std::string& name) override;
    void keep(std::shared_ptr<void> p) override { keepalive_.push_back(std::move(p)); }

    Context& ctx_;
    VkDevice dev_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    uint32_t qcap_, qused_ = 0;
    bool recording_ = false, in_flight_ = false;
    std::vector<std::tuple<std::string, std::string, uint32_t>> pending_;
    std::vector<Timing> timings_;
    std::vector<std::shared_ptr<void>> keepalive_;
};

}  // namespace vkr
