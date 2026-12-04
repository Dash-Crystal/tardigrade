#include "vkr_core.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vkr {

#define VK_CHECK(expr)                                                                   \
    do {                                                                                 \
        VkResult _r = (expr);                                                            \
        if (_r != VK_SUCCESS)                                                            \
            throw std::runtime_error(std::string("vkr: ") + #expr + " failed: VkResult " + \
                                     std::to_string((int)_r));                           \
    } while (0)

static bool g_volk_ready = false;

// ------------------------------------------------------------------ Device
Device::~Device() {
    if (device) vkDeviceWaitIdle(device);
    if (allocator) vmaDestroyAllocator(allocator);
    if (device) vkDestroyDevice(device, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
}

// ------------------------------------------------------------------ Buffer
static constexpr VkBufferUsageFlags kBufUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

Buffer::Buffer(std::shared_ptr<Device> d, size_t n, Mem m) : dev(std::move(d)), nbytes(n), mem(m) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<size_t>((n + 3) & ~size_t(3), 4);
    bi.usage = kBufUsage;
    VmaAllocationCreateInfo ai{};
    if (m == Mem::Device) {
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    } else {
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                   (m == Mem::Upload ? VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                                     : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
    }
    VmaAllocationInfo info{};
    VK_CHECK(vmaCreateBuffer(dev->allocator, &bi, &ai, &buf, &alloc, &info));
    if (m != Mem::Device) mapped = info.pMappedData;
}

Buffer::~Buffer() {
    if (buf) vmaDestroyBuffer(dev->allocator, buf, alloc);
}

void Buffer::flush_host(size_t off, size_t n) {
    if (mapped) vmaFlushAllocation(dev->allocator, alloc, off, n);
}

void Buffer::invalidate_host(size_t off, size_t n) {
    if (mapped) vmaInvalidateAllocation(dev->allocator, alloc, off, n);
}

// ------------------------------------------------------------------ Kernel
Kernel::Kernel(std::shared_ptr<Device> d, std::string n, const std::vector<uint32_t>& spv)
    : dev(std::move(d)), name(std::move(n)) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spv.size() * 4;
    ci.pCode = spv.data();
    VK_CHECK(vkCreateShaderModule(dev->device, &ci, nullptr, &module));
}

Kernel::~Kernel() {
    for (auto& [n, lp] : pipelines) {
        vkDestroyPipeline(dev->device, lp.second, nullptr);
        vkDestroyPipelineLayout(dev->device, lp.first, nullptr);
    }
    if (module) vkDestroyShaderModule(dev->device, module, nullptr);
}

// ------------------------------------------------------------------ Context
Context::Context(int device_index, std::string spv_dir) : spv_dir_(std::move(spv_dir)) {
    if (!g_volk_ready) {
        VK_CHECK(volkInitialize());
        g_volk_ready = true;
    }
    dev_ = std::make_shared<Device>();
    Device& D = *dev_;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vkr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char* val = std::getenv("VKR_VALIDATION");
    if (val && val[0] == '1') {
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = layers;
    }
    VK_CHECK(vkCreateInstance(&ici, nullptr, &D.instance));
    volkLoadInstanceOnly(D.instance);

    // NVIDIA physical devices, ordered by PCI bus id when available (matches
    // nvidia-smi / CUDA_DEVICE_ORDER=PCI_BUS_ID numbering).
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(D.instance, &n, nullptr);
    std::vector<VkPhysicalDevice> all(n);
    vkEnumeratePhysicalDevices(D.instance, &n, all.data());
    struct Cand { VkPhysicalDevice p; uint64_t key; };
    std::vector<Cand> nv;
    for (auto p : all) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        if (pr.vendorID != 0x10DE) continue;
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ne, exts.data());
        bool has_pci = false;
        for (auto& e : exts)
            if (!strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) has_pci = true;
        uint64_t key = nv.size();
        if (has_pci) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &pci;
            vkGetPhysicalDeviceProperties2(p, &p2);
            key = (uint64_t(pci.pciDomain) << 40) | (uint64_t(pci.pciBus) << 16) |
                  (uint64_t(pci.pciDevice) << 8) | pci.pciFunction;
        }
        nv.push_back({p, key});
    }
    std::stable_sort(nv.begin(), nv.end(), [](auto& a, auto& b) { return a.key < b.key; });
    if (device_index < 0 || device_index >= (int)nv.size())
        throw std::runtime_error("vkr: device_index " + std::to_string(device_index) +
                                 " out of range; NVIDIA Vulkan devices found: " +
                                 std::to_string(nv.size()));
    D.phys = nv[device_index].p;

    VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &idp;
    vkGetPhysicalDeviceProperties2(D.phys, &p2);
    D.props = p2.properties;
    char hex[3];
    for (int i = 0; i < VK_UUID_SIZE; i++) {
        snprintf(hex, sizeof hex, "%02x", idp.deviceUUID[i]);
        D.uuid_hex += hex;
    }
    ts_period_ns_ = D.props.limits.timestampPeriod;

    // queue family with graphics + compute
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(D.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(D.phys, &nq, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < nq; i++) {
        if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            D.queue_family = i;
            found = true;
            if (qf[i].timestampValidBits < 64)
                ts_mask_ = qf[i].timestampValidBits ? ((1ull << qf[i].timestampValidBits) - 1) : 0;
            break;
        }
    }
    if (!found) throw std::runtime_error("vkr: no graphics+compute queue family");

    // features: query what exists, enable the useful subset that is supported
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(D.phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(D.phys, nullptr, &ne, exts.data());
    auto has_ext = [&](const char* name) {
        for (auto& e : exts) if (!strcmp(e.extensionName, name)) return true;
        return false;
    };
    std::vector<const char*> dev_exts = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (!has_ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
        throw std::runtime_error("vkr: VK_KHR_push_descriptor not supported");
    bool atomic_float = has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (atomic_float) {
        dev_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        f13.pNext = &af;
    }
    vkGetPhysicalDeviceFeatures2(D.phys, &f2);

    auto need = [](VkBool32 have, const char* what) {
        if (!have) throw std::runtime_error(std::string("vkr: required feature missing: ") + what);
    };
    need(f13.dynamicRendering, "dynamicRendering");
    need(f13.synchronization2, "synchronization2");
    need(f12.hostQueryReset, "hostQueryReset");
    need(f12.shaderOutputLayer, "shaderOutputLayer");
    need(f2.features.geometryShader, "geometryShader (gl_PrimitiveID in fragment shader)");

    // Enable exactly what we query as supported among a fixed useful list.
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT eaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    e2.pNext = &e11; e11.pNext = &e12; e12.pNext = &e13;
    e2.features.geometryShader = VK_TRUE;
    e2.features.shaderInt64 = f2.features.shaderInt64;
    e2.features.shaderInt16 = f2.features.shaderInt16;
    e2.features.shaderFloat64 = f2.features.shaderFloat64;
    e2.features.fragmentStoresAndAtomics = f2.features.fragmentStoresAndAtomics;
    e2.features.vertexPipelineStoresAndAtomics = f2.features.vertexPipelineStoresAndAtomics;
    e11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    e11.uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess;
    e11.storagePushConstant16 = f11.storagePushConstant16;
    e12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    e12.uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;
    e12.storagePushConstant8 = f12.storagePushConstant8;
    e12.shaderInt8 = f12.shaderInt8;
    e12.shaderFloat16 = f12.shaderFloat16;
    e12.shaderBufferInt64Atomics = f12.shaderBufferInt64Atomics;
    e12.scalarBlockLayout = f12.scalarBlockLayout;
    e12.hostQueryReset = VK_TRUE;
    e12.shaderOutputLayer = VK_TRUE;
    e12.vulkanMemoryModel = f12.vulkanMemoryModel;
    e12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
    e13.dynamicRendering = VK_TRUE;
    e13.synchronization2 = VK_TRUE;
    e13.maintenance4 = f13.maintenance4;
    e13.shaderIntegerDotProduct = f13.shaderIntegerDotProduct;
    e13.subgroupSizeControl = f13.subgroupSizeControl;
    e13.computeFullSubgroups = f13.computeFullSubgroups;
    if (atomic_float) {
        e13.pNext = &eaf;
        eaf.shaderBufferFloat32Atomics = af.shaderBufferFloat32Atomics;
        eaf.shaderBufferFloat32AtomicAdd = af.shaderBufferFloat32AtomicAdd;
    }

    float prio = 1.0f;
    std::vector<float> enc_prio;
    std::vector<VkDeviceQueueCreateInfo> qcis(1);
    VkDeviceQueueCreateInfo& qci = qcis[0];
    qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = D.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    // Vulkan Video encode (opt-in, Device::request_video): every queue of the
    // first family that advertises VIDEO_ENCODE (NVIDIA: one per NVENC engine
    // exposed), plus the video extensions.
    uint32_t enc_count = 0;
    if (Device::request_video && has_ext(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME) &&
        has_ext(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME) &&
        has_ext(VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME)) {
        for (uint32_t i = 0; i < nq; i++)
            if (qf[i].queueFlags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) {
                D.encode_family = i;
                enc_count = qf[i].queueCount;
                break;
            }
        if (enc_count) {
            dev_exts.push_back(VK_KHR_VIDEO_QUEUE_EXTENSION_NAME);
            dev_exts.push_back(VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME);
            dev_exts.push_back(VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME);
            if (has_ext(VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME)) {
                dev_exts.push_back(VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME);
                D.video_h265 = true;
            }
            enc_prio.assign(enc_count, 1.0f);
            VkDeviceQueueCreateInfo eq{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            eq.queueFamilyIndex = D.encode_family;
            eq.queueCount = enc_count;
            eq.pQueuePriorities = enc_prio.data();
            qcis.push_back(eq);
            D.video = true;
        }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e2;
    dci.queueCreateInfoCount = (uint32_t)qcis.size();
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = (uint32_t)dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();
    VK_CHECK(vkCreateDevice(D.phys, &dci, nullptr, &D.device));
    volkLoadDevice(D.device);
    vkGetDeviceQueue(D.device, D.queue_family, 0, &D.queue);
    for (uint32_t i = 0; i < enc_count; i++) {
        VkQueue q;
        vkGetDeviceQueue(D.device, D.encode_family, i, &q);
        D.encode_queues.push_back(q);
    }

    VmaVulkanFunctions vf{};
    vf.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vf.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo aci{};
    aci.vulkanApiVersion = VK_API_VERSION_1_3;
    aci.physicalDevice = D.phys;
    aci.device = D.device;
    aci.instance = D.instance;
    aci.pVulkanFunctions = &vf;
    VK_CHECK(vmaCreateAllocator(&aci, &D.allocator));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = D.queue_family;
    VK_CHECK(vkCreateCommandPool(D.device, &pci, nullptr, &pool_));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(D.device, &cai, &cmdbuf_));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(D.device, &fci, nullptr, &fence_));

    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = qcap_;
    VK_CHECK(vkCreateQueryPool(D.device, &qpi, nullptr, &qpool_));
    vkResetQueryPool(D.device, qpool_, 0, qcap_);
}

Context::~Context() {
    try { flush(); } catch (...) {}
    VkDevice d = dev_->device;
    vkDeviceWaitIdle(d);
    keepalive_.clear();
    destroy_targets();
    resolve_.reset();
    kernels_.clear();
    if (raster_pipe_) vkDestroyPipeline(d, raster_pipe_, nullptr);
    if (raster_layout_) vkDestroyPipelineLayout(d, raster_layout_, nullptr);
    clip_.reset();
    cr_keys_.reset(); cr_args_.reset(); cr_sub_.reset();
    if (cr_pipe_) vkDestroyPipeline(d, cr_pipe_, nullptr);
    if (cr_sub_pipe_) vkDestroyPipeline(d, cr_sub_pipe_, nullptr);
    if (cr_layout_) vkDestroyPipelineLayout(d, cr_layout_, nullptr);
    for (auto& [k, l] : set_layouts_) vkDestroyDescriptorSetLayout(d, l, nullptr);
    if (staging_) vmaDestroyBuffer(dev_->allocator, staging_, staging_alloc_);
    if (arena_) vmaDestroyBuffer(dev_->allocator, arena_, arena_alloc_);
    if (qpool_) vkDestroyQueryPool(d, qpool_, nullptr);
    if (fence_) vkDestroyFence(d, fence_, nullptr);
    if (pool_) vkDestroyCommandPool(d, pool_, nullptr);
    // dev_ (device/instance/allocator) dies with the last Buffer/Kernel reference.
}

// ------------------------------------------------------------------ recording
VkCommandBuffer Context::cmd() {
    if (!recording_) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdbuf_, &bi));
        recording_ = true;
    }
    return cmdbuf_;
}

void Context::barrier_all(VkCommandBuffer c) {  // static
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(c, &di);
}

uint32_t Context::ts_begin(VkCommandBuffer& c) {
    if (qused_ + 2 > qcap_) {
        // query pool full: submit what we have (also in batch mode) and recycle.
        flush();
        c = cmd();
    }
    uint32_t q = qused_;
    qused_ += 2;
    vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool_, q);
    return q;
}

void Context::ts_end(VkCommandBuffer c, uint32_t q, const std::string& name) {
    vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool_, q + 1);
    pending_ts_.push_back({name, q});
}

void Context::flush() {
    if (!recording_) return;
    VK_CHECK(vkEndCommandBuffer(cmdbuf_));
    recording_ = false;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmdbuf_;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    VK_CHECK(vkQueueSubmit2(dev_->queue, 1, &si, fence_));
    VkResult wr = vkWaitForFences(dev_->device, 1, &fence_, VK_TRUE, UINT64_MAX);
    vkResetFences(dev_->device, 1, &fence_);
    vkResetCommandBuffer(cmdbuf_, 0);
    keepalive_.clear();
    arena_used_ = 0;
    if (wr != VK_SUCCESS)
        throw std::runtime_error("vkr: vkWaitForFences failed: " + std::to_string((int)wr));
    if (qused_) {
        std::vector<uint64_t> v(qused_);
        VK_CHECK(vkGetQueryPoolResults(dev_->device, qpool_, 0, qused_, v.size() * 8, v.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (auto& [name, q] : pending_ts_) {
            uint64_t dt = (v[q + 1] - v[q]) & ts_mask_;
            timings_.push_back({name, double(dt) * ts_period_ns_ * 1e-6});
        }
        vkResetQueryPool(dev_->device, qpool_, 0, qused_);
        qused_ = 0;
        pending_ts_.clear();
    }
}

void Context::begin_batch() { batch_ = true; }
void Context::end_batch() {
    batch_ = false;
    flush();
}

std::vector<std::pair<std::string, double>> Context::timings(bool reset) {
    flush();
    auto out = timings_;
    if (reset) timings_.clear();
    return out;
}

// ------------------------------------------------------------------ buffers
std::shared_ptr<Buffer> Context::create_buffer(size_t nbytes, Mem mem) {
    return std::make_shared<Buffer>(dev_, nbytes, mem);
}

void Context::ensure_staging(size_t n) {
    if (staging_size_ >= n) return;
    if (staging_) {
        flush();
        vmaDestroyBuffer(dev_->allocator, staging_, staging_alloc_);
        staging_ = VK_NULL_HANDLE;
    }
    size_t sz = std::max<size_t>(n, 16u << 20);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info{};
    VK_CHECK(vmaCreateBuffer(dev_->allocator, &bi, &ai, &staging_, &staging_alloc_, &info));
    staging_ptr_ = info.pMappedData;
    staging_size_ = sz;
}

static constexpr size_t kStagingChunk = size_t(256) << 20;

void Context::upload(Buffer& b, const void* src, size_t n, size_t offset) {
    if (offset + n > b.nbytes) throw std::runtime_error("vkr: upload out of range");
    flush();  // staging is shared; also orders the copy after pending work
    ensure_staging(std::min(n, kStagingChunk));
    size_t done = 0;
    while (done < n) {
        size_t m = std::min(n - done, staging_size_);
        std::memcpy(staging_ptr_, (const char*)src + done, m);
        vmaFlushAllocation(dev_->allocator, staging_alloc_, 0, m);
        VkCommandBuffer c = cmd();
        VkBufferCopy r{0, offset + done, m};
        vkCmdCopyBuffer(c, staging_, b.buf, 1, &r);
        flush();
        done += m;
    }
}

void Context::download(Buffer& b, void* dst, size_t n, size_t offset) {
    if (offset + n > b.nbytes) throw std::runtime_error("vkr: download out of range");
    flush();
    ensure_staging(std::min(n, kStagingChunk));
    size_t done = 0;
    while (done < n) {
        size_t m = std::min(n - done, staging_size_);
        VkCommandBuffer c = cmd();
        barrier_all(c);
        VkBufferCopy r{offset + done, 0, m};
        vkCmdCopyBuffer(c, b.buf, staging_, 1, &r);
        flush();
        vmaInvalidateAllocation(dev_->allocator, staging_alloc_, 0, m);
        std::memcpy((char*)dst + done, staging_ptr_, m);
        done += m;
    }
}

void Context::fill_zero(const std::shared_ptr<Buffer>& b) {
    VkCommandBuffer c = cmd();
    barrier_all(c);
    vkCmdFillBuffer(c, b->buf, 0, VK_WHOLE_SIZE, 0);
    keepalive_.push_back(b);
    maybe_flush();
}

static constexpr size_t kArenaBytes = size_t(64) << 20;

bool Context::upload_batched(const std::shared_ptr<Buffer>& b, const void* src, size_t n,
                             size_t offset) {
    if (!batch_ || n == 0 || n > kArenaBytes / 2) return false;
    if (offset + n > b->nbytes) throw std::runtime_error("vkr: upload out of range");
    if (!arena_) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = kArenaBytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                   VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        VK_CHECK(vmaCreateBuffer(dev_->allocator, &bi, &ai, &arena_, &arena_alloc_, &info));
        arena_ptr_ = info.pMappedData;
        arena_size_ = kArenaBytes;
        arena_used_ = 0;
    }
    size_t at = (arena_used_ + 255) & ~size_t(255);
    if (at + n > arena_size_) {
        flush();            // resets the arena
        at = 0;
    }
    std::memcpy((char*)arena_ptr_ + at, src, n);
    vmaFlushAllocation(dev_->allocator, arena_alloc_, at, n);
    VkCommandBuffer c = cmd();
    barrier_all(c);         // WAR/WAW against recorded work on b
    VkBufferCopy r{at, offset, n};
    vkCmdCopyBuffer(c, arena_, b->buf, 1, &r);
    keepalive_.push_back(b);
    arena_used_ = at + n;
    return true;
}

// ------------------------------------------------------------------ kernels
std::vector<uint32_t> Context::read_spv(const std::string& file) {
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("vkr: cannot open SPIR-V " + file);
    size_t sz = f.tellg();
    if (sz == 0 || sz % 4) throw std::runtime_error("vkr: bad SPIR-V size " + file);
    std::vector<uint32_t> v(sz / 4);
    f.seekg(0);
    f.read((char*)v.data(), sz);
    return v;
}

VkDescriptorSetLayout Context::set_layout(uint32_t nbuf, VkShaderStageFlags stages) {
    auto key = std::make_pair(nbuf, stages);
    auto it = set_layouts_.find(key);
    if (it != set_layouts_.end()) return it->second;
    std::vector<VkDescriptorSetLayoutBinding> b(nbuf);
    for (uint32_t i = 0; i < nbuf; i++)
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stages, nullptr};
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    ci.bindingCount = nbuf;
    ci.pBindings = b.data();
    VkDescriptorSetLayout l;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_->device, &ci, nullptr, &l));
    set_layouts_[key] = l;
    return l;
}

std::shared_ptr<Kernel> Context::load_kernel(const std::string& name) {
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;
    auto k = std::make_shared<Kernel>(dev_, name, read_spv(spv_dir_ + "/" + name + ".comp.spv"));
    kernels_[name] = k;
    return k;
}

std::pair<VkPipelineLayout, VkPipeline> Context::compute_pipeline(Kernel& k, uint32_t nbuf) {
    auto pit = k.pipelines.find(nbuf);
    if (pit != k.pipelines.end()) return pit->second;
    VkDescriptorSetLayout sl = set_layout(nbuf, VK_SHADER_STAGE_COMPUTE_BIT);
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &sl;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev_->device, &li, nullptr, &pl));
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = k.module;
    ci.stage.pName = "main";
    ci.layout = pl;
    VkPipeline p;
    VkResult r = vkCreateComputePipelines(dev_->device, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(dev_->device, pl, nullptr);
        throw std::runtime_error("vkr: compute pipeline creation failed for " + k.name +
                                 " with " + std::to_string(nbuf) + " buffers: VkResult " +
                                 std::to_string((int)r));
    }
    return k.pipelines.emplace(nbuf, std::make_pair(pl, p)).first->second;
}

void Context::record_dispatch(VkCommandBuffer& c, TsSink& ts, Kernel& k, uint32_t gx,
                              uint32_t gy, uint32_t gz, Buffer* const* bufs, uint32_t nbuf,
                              const void* push, size_t npush, const std::string& label) {
    if (npush > kPushBytes)
        throw std::runtime_error("vkr: push constants > 128 bytes for kernel " + k.name);
    if (nbuf > 64) throw std::runtime_error("vkr: more than 64 buffers for " + k.name);
    for (uint32_t i = 0; i < nbuf; i++) {
        if (!bufs[i])
            throw std::runtime_error("vkr: " + k.name + ": null buffer at binding " + std::to_string(i));
        if (bufs[i]->dev != dev_) throw std::runtime_error("vkr: buffer belongs to another Context");
    }
    auto [pl, pipe] = compute_pipeline(k, nbuf);
    barrier_all(c);
    uint32_t q = ts.ts_begin(c);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (nbuf) {
        VkDescriptorBufferInfo infos[64];
        VkWriteDescriptorSet w[64];
        for (uint32_t i = 0; i < nbuf; i++) {
            infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &infos[i];
        }
        vkCmdPushDescriptorSetKHR(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, nbuf, w);
    }
    if (npush) {
        uint8_t pc[kPushBytes] = {};
        std::memcpy(pc, push, npush);
        uint32_t sz = (uint32_t)((npush + 3) & ~size_t(3));
        vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
    }
    vkCmdDispatch(c, gx, gy, gz);
    ts.ts_end(c, q, label);
}

void Context::dispatch(const std::shared_ptr<Kernel>& k, uint32_t gx, uint32_t gy, uint32_t gz,
                       const std::vector<std::shared_ptr<Buffer>>& bufs, const std::string& push) {
    std::vector<Buffer*> raw(bufs.size());
    for (size_t i = 0; i < bufs.size(); i++) raw[i] = bufs[i].get();
    VkCommandBuffer c = cmd();
    record_dispatch(c, *this, *k, gx, gy, gz, raw.data(), (uint32_t)raw.size(), push.data(),
                    push.size(), k->name);
    for (auto& b : bufs) keepalive_.push_back(b);
    keepalive_.push_back(k);
    maybe_flush();
}

// ------------------------------------------------------------------ raster
void Context::init_raster() {
    if (raster_ready_) return;
    VkDevice d = dev_->device;
    auto vs = read_spv(spv_dir_ + "/raster.vert.spv");
    auto fs = read_spv(spv_dir_ + "/raster.frag.spv");
    VkShaderModule mv, mf;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = vs.size() * 4; ci.pCode = vs.data();
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &mv));
    ci.codeSize = fs.size() * 4; ci.pCode = fs.data();
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &mf));

    VkDescriptorSetLayout sl = set_layout(1, VK_SHADER_STAGE_VERTEX_BIT);
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1; li.pSetLayouts = &sl;
    li.pushConstantRangeCount = 1; li.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(d, &li, nullptr, &raster_layout_));

    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = mv; st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = mf; st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;            // nvdiffrast never culls
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.depthClampEnable = VK_FALSE;             // clip at -w <= z <= w like cudaraster
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    // Reversed depth (1 = near). >= : equal depth -> the LATER triangle wins, as in cudaraster.
    ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2; dy.pDynamicStates = dyn;
    VkFormat cfmt = VK_FORMAT_R32_UINT;
    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &cfmt;
    rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.pNext = &rci;
    gp.stageCount = 2; gp.pStages = st;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = raster_layout_;
    VkResult r = vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &gp, nullptr, &raster_pipe_);
    vkDestroyShaderModule(d, mv, nullptr);
    vkDestroyShaderModule(d, mf, nullptr);
    VK_CHECK(r);

    resolve_ = std::make_shared<Kernel>(dev_, "raster_resolve",
                                        read_spv(spv_dir_ + "/raster_resolve.comp.spv"));
    raster_ready_ = true;
}

// resolve: per-pixel barycentrics / depth with nvdiffrast's exact formula.
// mode 0: `src` = triangle-id image (hardware raster); mode 1: `src` = 64-bit keys.
void Context::record_resolve(VkCommandBuffer& c, TsSink& ts, Buffer& src, Buffer& pos, Buffer& tri,
                             Buffer& out, uint32_t B, uint32_t V, uint32_t T, uint32_t H,
                             uint32_t W, uint32_t mode) {
    Buffer* bs[4] = {&src, &pos, &tri, &out};
    // identical float expressions to torch_rasterize.cpp: xs = 2/W, xo = 1/W - 1
    struct { uint32_t B, H, W, V, T; float xs, xo, ys, yo; uint32_t mode; } pc{
        B, H, W, V, T, 2.f / float(W), 1.f / float(W) - 1.f, 2.f / float(H), 1.f / float(H) - 1.f,
        mode};
    uint64_t npix = uint64_t(B) * H * W;
    record_dispatch(c, ts, *resolve_, uint32_t((npix + 255) / 256), 1, 1, bs, 4, &pc, sizeof pc,
                    "raster_resolve");
}

// ------------------------------------------------------------- cudaraster-exact raster
// snap = 1. Visibility exactly as nvdiffrast's cudaraster decides it: per-triangle u32
// depth planes from the snapped vertices (shaders/common/cr_setup.glsl), a 64-bit
// atomicMin key per pixel (nearest wins, the later triangle wins exact ties), and
// frustum-crossing triangles clipped and re-snapped into sub-triangles with their own
// planes (core/shaders/raster_clip.comp). Hardware rasterization only supplies coverage,
// on vertices that already lie on cudaraster's 1/16-px lattice.
void Context::init_cr() {
    if (cr_ready_) return;
    init_raster();                    // resolve kernel
    VkDevice d = dev_->device;
    auto vs = read_spv(spv_dir_ + "/raster_cr.vert.spv");
    auto vss = read_spv(spv_dir_ + "/raster_cr_sub.vert.spv");
    auto fs = read_spv(spv_dir_ + "/raster_cr.frag.spv");
    VkShaderModule mv, mvs, mf;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = vs.size() * 4; ci.pCode = vs.data();
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &mv));
    ci.codeSize = vss.size() * 4; ci.pCode = vss.data();
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &mvs));
    ci.codeSize = fs.size() * 4; ci.pCode = fs.data();
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &mf));

    VkShaderStageFlags st_vf = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayout sl = set_layout(4, st_vf);
    VkPushConstantRange pr{st_vf, 0, 20};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1; li.pSetLayouts = &sl;
    li.pushConstantRangeCount = 1; li.pPushConstantRanges = &pr;
    VK_CHECK(vkCreatePipelineLayout(d, &li, nullptr, &cr_layout_));

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;            // nvdiffrast never culls
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.depthClampEnable = VK_FALSE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2; dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};   // no attachments
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = mf; st[1].pName = "main";
    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.pNext = &rci;
    gp.stageCount = 2; gp.pStages = st;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = cr_layout_;
    st[0].module = mv;
    VkResult r1 = vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &gp, nullptr, &cr_pipe_);
    st[0].module = mvs;
    VkResult r2 = vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &gp, nullptr, &cr_sub_pipe_);
    vkDestroyShaderModule(d, mv, nullptr);
    vkDestroyShaderModule(d, mvs, nullptr);
    vkDestroyShaderModule(d, mf, nullptr);
    VK_CHECK(r1);
    VK_CHECK(r2);
    clip_ = std::make_shared<Kernel>(dev_, "raster_clip", read_spv(spv_dir_ + "/raster_clip.comp.spv"));
    cr_args_ = create_buffer(32);
    uint32_t zero[8] = {};
    upload(*cr_args_, zero, 32);      // word 4 = dropped sub-triangles, never reset
    cr_ready_ = true;
}

void Context::prepare_raster(uint32_t snap) {
    if (snap) init_cr(); else init_raster();
}

uint64_t Context::raster_overflow() {
    if (!cr_args_) return 0;
    uint32_t a[8] = {};
    download(*cr_args_, a, 32);
    return a[4];
}

// Records the cudaraster-exact raster into `c` (no submit, no allocation of the
// output). The key / sub-triangle scratch is shared by every recording of this
// Context; command buffers on the one queue execute in order with a full barrier
// at each step, so sharing is safe; a buffer that must grow is replaced and the old
// one kept alive by `ts` (it may still be referenced by commands recorded earlier).
void Context::record_raster_cr(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri,
                               uint32_t B, uint32_t V, uint32_t T, uint32_t H, uint32_t W,
                               Buffer& out, const std::string& label,
                               const std::vector<uint32_t>* layers) {
    // nvdiffrast splits viewports above CR_MAXVIEWPORT_SIZE into tiles with their own
    // viewport adjust; only the single-tile case (xs = 1, xo = 0) is reproduced.
    if (W > 8192 || H > 8192)
        throw std::runtime_error("vkr: rasterize (snap) supports up to 8192x8192");
    if (uint64_t(T) * 3 > 0xFFFFFFFFull) throw std::runtime_error("vkr: too many triangles");
    if (uint64_t(B) * H * W >= (1ull << 31))
        throw std::runtime_error("vkr: rasterize (snap) needs B*H*W < 2^31; split the batch");
    init_cr();
    size_t npix = size_t(B) * H * W;
    if (!cr_keys_ || cr_keys_px_ < npix) {
        if (cr_keys_) ts.keep(cr_keys_);
        cr_keys_ = create_buffer(npix * 8);
        cr_keys_px_ = npix;
    }
    // Sub-triangle capacity (<= 7 per clipped triangle); sized for the call, bounded.
    uint64_t work = layers ? uint64_t(T) : uint64_t(B) * T;    // triangle-layer pairs
    uint64_t want = std::min<uint64_t>(std::max<uint64_t>(work, 65536), 4u << 20);
    if (!cr_sub_ || cr_sub_cap_ < want) {
        if (cr_sub_) ts.keep(cr_sub_);
        cr_sub_ = create_buffer(size_t(want) * 48);
        cr_sub_cap_ = uint32_t(want);
    }
    auto keys = cr_keys_, args = cr_args_, sub = cr_sub_;
    ts.keep(keys); ts.keep(args); ts.keep(sub);
    // layer table (ranged mode); the args buffer stands in for it otherwise
    std::shared_ptr<Buffer> lbuf = args;
    if (layers) {
        if (layers->size() != size_t(B) + 1 || layers->back() != T)
            throw std::runtime_error("vkr: rasterize_ranged: layers must be B+1 offsets ending at T");
        lbuf = create_buffer(layers->size() * 4);
        ts.keep(lbuf);
        barrier_all(c);
        vkCmdUpdateBuffer(c, lbuf->buf, 0, layers->size() * 4, layers->data());
    }

    barrier_all(c);
    uint32_t q = ts.ts_begin(c);
    vkCmdFillBuffer(c, keys->buf, 0, npix * 8, 0xFFFFFFFFu);
    uint32_t init_args[4] = {0, 1, 0, 0};          // vertexCount, instanceCount, first, first
    vkCmdUpdateBuffer(c, args->buf, 0, sizeof init_args, init_args);
    barrier_all(c);

    auto push_set = [&](VkPipelineBindPoint bp, VkPipelineLayout pl,
                        std::initializer_list<Buffer*> bl) {
        std::vector<VkDescriptorBufferInfo> infos;
        infos.reserve(bl.size());
        for (auto* b : bl) infos.push_back({b->buf, 0, VK_WHOLE_SIZE});
        std::vector<VkWriteDescriptorSet> w(infos.size());
        for (size_t k = 0; k < w.size(); k++) {
            w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[k].dstBinding = uint32_t(k);
            w[k].descriptorCount = 1;
            w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[k].pBufferInfo = &infos[k];
        }
        vkCmdPushDescriptorSetKHR(c, bp, pl, 0, (uint32_t)w.size(), w.data());
    };

    // clip pass: frustum-crossing triangles -> snapped sub-triangles with their own planes
    auto [cpl, cpipe] = compute_pipeline(*clip_, 5);
    uint64_t BT = work;
    if (BT > 0) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, cpipe);
        push_set(VK_PIPELINE_BIND_POINT_COMPUTE, cpl, {&pos, &tri, args.get(), sub.get(), lbuf.get()});
        struct { uint32_t B, V, T, W, H, cap, ranged; } pcc{B, V, T, W, H, cr_sub_cap_, layers ? 1u : 0u};
        uint8_t pcb[kPushBytes] = {};
        std::memcpy(pcb, &pcc, sizeof pcc);
        vkCmdPushConstants(c, cpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcc, pcb);
        vkCmdDispatch(c, uint32_t((BT + 63) / 64), 1, 1);
    }
    barrier_all(c);

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = 1;
    vkCmdBeginRendering(c, &ri);
    if (T > 0) {
        VkViewport vpt{0.0f, 0.0f, float(W), float(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        vkCmdSetViewport(c, 0, 1, &vpt);
        vkCmdSetScissor(c, 0, 1, &sc);
        struct { uint32_t V, T, W, H, cap; } pc{V, T, W, H, cr_sub_cap_};
        VkShaderStageFlags st_vf = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, cr_pipe_);
        push_set(VK_PIPELINE_BIND_POINT_GRAPHICS, cr_layout_, {&pos, &tri, keys.get(), sub.get()});
        vkCmdPushConstants(c, cr_layout_, st_vf, 0, sizeof pc, &pc);
        if (layers) {
            // one draw per layer: gl_VertexIndex = 3*(global triangle) (firstVertex),
            // gl_InstanceIndex = layer (firstInstance)
            for (uint32_t b = 0; b < B; b++) {
                uint32_t t0 = (*layers)[b], n = (*layers)[b + 1] - t0;
                if (n) vkCmdDraw(c, n * 3, 1, t0 * 3, b);
            }
        } else {
            vkCmdDraw(c, T * 3, B, 0, 0);
        }
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, cr_sub_pipe_);
        push_set(VK_PIPELINE_BIND_POINT_GRAPHICS, cr_layout_, {&pos, &tri, keys.get(), sub.get()});
        vkCmdPushConstants(c, cr_layout_, st_vf, 0, sizeof pc, &pc);
        vkCmdDrawIndirect(c, args->buf, 0, 1, 16);
    }
    vkCmdEndRendering(c);
    ts.ts_end(c, q, label.empty() ? std::string("raster") : label);

    record_resolve(c, ts, *keys, pos, tri, out, B, V, T, H, W, 1u);
}

void Context::record_raster_ranged(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri,
                                   const std::vector<uint32_t>& layers, uint32_t V, uint32_t H,
                                   uint32_t W, Buffer& out, const std::string& label) {
    if (layers.size() < 2) throw std::runtime_error("vkr: rasterize_ranged needs >= 1 layer");
    uint32_t B = uint32_t(layers.size() - 1), T = layers.back();
    if (pos.nbytes < size_t(B) * V * 16) throw std::runtime_error("vkr: pos buffer too small");
    if (tri.nbytes < size_t(T) * 12) throw std::runtime_error("vkr: tri buffer too small");
    if (out.nbytes < size_t(B) * H * W * 16) throw std::runtime_error("vkr: raster out buffer too small");
    for (uint32_t b = 0; b < B; b++)
        if (layers[b + 1] < layers[b]) throw std::runtime_error("vkr: rasterize_ranged: layers not sorted");
    record_raster_cr(c, ts, pos, tri, B, V, T, H, W, out, label, &layers);
}

void Context::destroy_targets() {
    if (rts_.empty()) return;
    flush();
    VkDevice d = dev_->device;
    vkDeviceWaitIdle(d);
    for (auto& [key, rt] : rts_) {
        if (rt->color_view) vkDestroyImageView(d, rt->color_view, nullptr);
        if (rt->depth_view) vkDestroyImageView(d, rt->depth_view, nullptr);
        if (rt->color) vmaDestroyImage(dev_->allocator, rt->color, rt->color_alloc);
        if (rt->depth) vmaDestroyImage(dev_->allocator, rt->depth, rt->depth_alloc);
    }
    rts_.clear();
}

Context::RasterTargets& Context::raster_targets(uint32_t B, uint32_t H, uint32_t W) {
    auto key = std::make_tuple(B, H, W);
    auto it = rts_.find(key);
    if (it != rts_.end()) return *it->second;
    if (B > dev_->props.limits.maxFramebufferLayers || W > dev_->props.limits.maxFramebufferWidth ||
        H > dev_->props.limits.maxFramebufferHeight)
        throw std::runtime_error("vkr: rasterize size exceeds framebuffer limits");
    auto rt = std::make_unique<RasterTargets>();
    rt->B = B; rt->H = H; rt->W = W;
    auto make = [&](VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                    VkImage& img, VmaAllocation& al, VkImageView& view) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {W, H, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = B;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        VK_CHECK(vmaCreateImage(dev_->allocator, &ii, &ai, &img, &al, nullptr));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, B};
        VK_CHECK(vkCreateImageView(dev_->device, &vi, nullptr, &view));
    };
    make(VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         VK_IMAGE_ASPECT_COLOR_BIT, rt->color, rt->color_alloc, rt->color_view);
    make(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
         rt->depth, rt->depth_alloc, rt->depth_view);
    rt->ids = create_buffer(size_t(B) * H * W * 4);
    auto& ref = *rt;
    rts_.emplace(key, std::move(rt));
    return ref;
}

// snap = 1: cudaraster-exact (record_raster_cr); snap = 0: the hardware raster
// (unsnapped, depth-tested id image, experiments only).
void Context::record_raster(VkCommandBuffer& c, TsSink& ts, Buffer& pos, Buffer& tri, uint32_t B,
                            uint32_t V, uint32_t T, uint32_t H, uint32_t W, Buffer& out,
                            uint32_t snap, const std::string& label) {
    if (pos.nbytes < size_t(B) * V * 16) throw std::runtime_error("vkr: pos buffer too small");
    if (tri.nbytes < size_t(T) * 12) throw std::runtime_error("vkr: tri buffer too small");
    if (out.nbytes < size_t(B) * H * W * 16) throw std::runtime_error("vkr: raster out buffer too small");
    if (pos.dev != dev_ || tri.dev != dev_ || out.dev != dev_)
        throw std::runtime_error("vkr: buffer belongs to another Context");
    if (snap) {
        record_raster_cr(c, ts, pos, tri, B, V, T, H, W, out, label);
        return;
    }
    init_raster();
    RasterTargets& rt = raster_targets(B, H, W);
    ts.keep(rt.ids);

    barrier_all(c);
    uint32_t q = ts.ts_begin(c);

    VkImageMemoryBarrier2 ib[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2},
                                   {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2}};
    ib[0].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ib[0].srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    ib[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    ib[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    ib[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ib[0].srcQueueFamilyIndex = ib[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib[0].image = rt.color;
    ib[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, B};
    ib[1] = ib[0];
    ib[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    ib[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    ib[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    ib[1].image = rt.depth;
    ib[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, B};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 2;
    di.pImageMemoryBarriers = ib;
    vkCmdPipelineBarrier2(c, &di);

    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = rt.color_view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.uint32[0] = 0;
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = rt.depth_view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    da.clearValue.depthStencil.depth = 0.0f;   // reversed depth: 0 = far
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = B;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(c, &ri);
    if (T > 0) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, raster_pipe_);
        VkDescriptorBufferInfo bi{pos.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkCmdPushDescriptorSetKHR(c, VK_PIPELINE_BIND_POINT_GRAPHICS, raster_layout_, 0, 1, &w);
        struct { uint32_t V; float sx, sy; uint32_t snap; } pc{V, float(W * 8), float(H * 8), snap};
        vkCmdPushConstants(c, raster_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof pc, &pc);
        // Row 0 of the output is NDC y = -1, which is exactly Vulkan's framebuffer row 0
        // with a positive-height viewport: no flip needed.
        VkViewport vpt{0.0f, 0.0f, float(W), float(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        vkCmdSetViewport(c, 0, 1, &vpt);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindIndexBuffer(c, tri.buf, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(c, T * 3, B, 0, 0, 0);
    }
    vkCmdEndRendering(c);

    VkImageMemoryBarrier2 cb = ib[0];
    cb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    cb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    cb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    cb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    cb.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    cb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &cb;
    vkCmdPipelineBarrier2(c, &di);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, B};
    reg.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(c, rt.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rt.ids->buf, 1, &reg);
    ts.ts_end(c, q, label.empty() ? std::string("raster") : label);

    record_resolve(c, ts, *rt.ids, pos, tri, out, B, V, T, H, W, 0u);
}

std::shared_ptr<Buffer> Context::rasterize(const std::shared_ptr<Buffer>& pos,
                                           const std::shared_ptr<Buffer>& tri, uint32_t B,
                                           uint32_t V, uint32_t T, uint32_t H, uint32_t W,
                                           uint32_t snap) {
    if (snap) init_cr();              // synchronous setup BEFORE recording starts
    else init_raster();
    auto out = create_buffer(size_t(B) * H * W * 16);
    VkCommandBuffer c = cmd();
    record_raster(c, *this, *pos, *tri, B, V, T, H, W, *out, snap, "raster");
    keepalive_.push_back(pos);
    keepalive_.push_back(tri);
    keepalive_.push_back(out);
    maybe_flush();
    return out;
}

// ------------------------------------------------------------------ CmdList
CmdList::CmdList(Context& ctx, uint32_t max_queries)
    : ctx_(ctx), dev_(ctx.device()->device), qcap_(max_queries) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = ctx.device()->queue_family;
    VK_CHECK(vkCreateCommandPool(dev_, &pci, nullptr, &pool_));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev_, &cai, &cb_));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = qcap_;
    VK_CHECK(vkCreateQueryPool(dev_, &qpi, nullptr, &qpool_));
    vkResetQueryPool(dev_, qpool_, 0, qcap_);
}

CmdList::~CmdList() {
    try { if (in_flight_) wait(); } catch (...) {}
    if (recording_) vkEndCommandBuffer(cb_);
    keepalive_.clear();
    if (qpool_) vkDestroyQueryPool(dev_, qpool_, nullptr);
    if (fence_) vkDestroyFence(dev_, fence_, nullptr);
    if (pool_) vkDestroyCommandPool(dev_, pool_, nullptr);
}

void CmdList::begin() {
    if (in_flight_) wait();
    if (recording_) throw std::runtime_error("vkr: CmdList::begin while recording");
    VK_CHECK(vkResetCommandBuffer(cb_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
    recording_ = true;
    timings_.clear();
    Context::barrier_all(cb_);   // order after every earlier submission on the queue
}

uint32_t CmdList::ts_begin(VkCommandBuffer& c) {
    if (qused_ + 2 > qcap_) return UINT32_MAX;     // pool full: stop timing, keep recording
    uint32_t q = qused_;
    qused_ += 2;
    vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool_, q);
    return q;
}

void CmdList::ts_end(VkCommandBuffer c, uint32_t q, const std::string& name) {
    if (q == UINT32_MAX) return;
    vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool_, q + 1);
    pending_.emplace_back(label, name, q);
}

void CmdList::dispatch(Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz,
                       const std::vector<Buffer*>& bufs, const void* push, size_t npush) {
    if (!recording_) throw std::runtime_error("vkr: CmdList::dispatch outside begin/submit");
    ctx_.record_dispatch(cb_, *this, k, gx, gy, gz, bufs.data(), (uint32_t)bufs.size(), push,
                         npush, k.name);
}

void CmdList::rasterize(Buffer& pos, Buffer& tri, uint32_t B, uint32_t V, uint32_t T,
                        uint32_t H, uint32_t W, Buffer& out, uint32_t snap) {
    if (!recording_) throw std::runtime_error("vkr: CmdList::rasterize outside begin/submit");
    ctx_.prepare_raster(snap);
    ctx_.record_raster(cb_, *this, pos, tri, B, V, T, H, W, out, snap, "raster");
}

void CmdList::rasterize_ranged(Buffer& pos, Buffer& tri, const std::vector<uint32_t>& layers,
                               uint32_t V, uint32_t H, uint32_t W, Buffer& out) {
    if (!recording_) throw std::runtime_error("vkr: CmdList::rasterize_ranged outside begin/submit");
    ctx_.prepare_raster(1);
    ctx_.record_raster_ranged(cb_, *this, pos, tri, layers, V, H, W, out, "raster");
}

void CmdList::copy(Buffer& src, size_t so, Buffer& dst, size_t dof, size_t n) {
    if (!n) return;
    if (so + n > src.nbytes || dof + n > dst.nbytes)
        throw std::runtime_error("vkr: CmdList::copy out of range");
    Context::barrier_all(cb_);
    VkBufferCopy r{so, dof, n};
    vkCmdCopyBuffer(cb_, src.buf, dst.buf, 1, &r);
}

void CmdList::fill(Buffer& b, uint32_t value, size_t off, size_t n) {
    Context::barrier_all(cb_);
    if (n != VK_WHOLE_SIZE) n = (n + 3) & ~size_t(3);
    vkCmdFillBuffer(cb_, b.buf, off, n, value);
}

void CmdList::submit() {
    if (!recording_) throw std::runtime_error("vkr: CmdList::submit without begin");
    // make every device write visible to the host after the fence
    VkMemoryBarrier2 hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    hb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    hb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    hb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    hb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &hb;
    vkCmdPipelineBarrier2(cb_, &di);
    VK_CHECK(vkEndCommandBuffer(cb_));
    recording_ = false;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb_;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    VK_CHECK(vkQueueSubmit2(ctx_.device()->queue, 1, &si, fence_));
    in_flight_ = true;
}

void CmdList::wait() {
    if (!in_flight_) return;
    VkResult wr = vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
    vkResetFences(dev_, 1, &fence_);
    in_flight_ = false;
    keepalive_.clear();
    if (wr != VK_SUCCESS)
        throw std::runtime_error("vkr: CmdList vkWaitForFences failed: " + std::to_string((int)wr));
    if (qused_) {
        std::vector<uint64_t> v(qused_);
        VK_CHECK(vkGetQueryPoolResults(dev_, qpool_, 0, qused_, v.size() * 8, v.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (auto& [pass, name, q] : pending_) {
            uint64_t dt = (v[q + 1] - v[q]) & ctx_.ts_mask();
            timings_.push_back({pass, name, double(dt) * ctx_.ts_period_ns() * 1e-6});
        }
        vkResetQueryPool(dev_, qpool_, 0, qused_);
        qused_ = 0;
        pending_.clear();
    }
}

}  // namespace vkr
