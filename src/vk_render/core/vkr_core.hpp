// vk_render core: headless Vulkan 1.3 context, SSBO buffers, compute kernels,
// GPU timestamps and an nvdiffrast-compatible rasterizer. See ../CONTRACT.md.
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
    ~Device();
};

class Buffer {
public:
    Buffer(std::shared_ptr<Device> dev, size_t nbytes);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    std::shared_ptr<Device> dev;
    size_t nbytes = 0;   // requested size (allocation is >= 4 bytes)
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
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

class Context {
public:
    Context(int device_index, std::string spv_dir);
    ~Context();

    std::string device_name() const { return dev_->props.deviceName; }
    std::string device_uuid() const { return dev_->uuid_hex; }
    std::string spv_dir() const { return spv_dir_; }

    std::shared_ptr<Buffer> create_buffer(size_t nbytes);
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

private:
    VkCommandBuffer cmd();     // current recording command buffer (begins if needed)
    void barrier_all(VkCommandBuffer c);
    uint32_t ts_begin(VkCommandBuffer c);
    void ts_end(VkCommandBuffer c, uint32_t q, const std::string& name);
    void maybe_flush() { if (!batch_) flush(); }
    void ensure_staging(size_t n);
    std::vector<uint32_t> read_spv(const std::string& file);
    VkDescriptorSetLayout set_layout(uint32_t nbuf, VkShaderStageFlags stages);
    void init_raster();
    void init_cr();
    std::shared_ptr<Buffer> rasterize_cr(const std::shared_ptr<Buffer>& pos,
                                         const std::shared_ptr<Buffer>& tri, uint32_t B,
                                         uint32_t V, uint32_t T, uint32_t H, uint32_t W);
    void record_resolve(VkCommandBuffer c, const std::shared_ptr<Buffer>& src,
                        const std::shared_ptr<Buffer>& pos, const std::shared_ptr<Buffer>& tri,
                        const std::shared_ptr<Buffer>& out, uint32_t B, uint32_t V,
                        uint32_t T, uint32_t H, uint32_t W, uint32_t mode);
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
    std::unique_ptr<RasterTargets> rt_;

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

}  // namespace vkr
