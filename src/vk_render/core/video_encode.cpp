// Vulkan Video H.264 encode; see video_encode.hpp for the data flow.
//
// Structure follows the public "vulkan-video-encode-simple" sample (Schrenk &
// Hlavacs, Univ. Vienna, MIT) for the session/DPB/rate-control/feedback
// mechanics; written from scratch for vk_render (batched jobs, many streams,
// ring of input images, no swapchain, muxing by `ffmpeg -c copy`).
#include "video_encode.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <signal.h>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace vkr {

#define VV_CHECK(expr)                                                                   \
    do {                                                                                 \
        VkResult _r = (expr);                                                            \
        if (_r != VK_SUCCESS)                                                            \
            throw std::runtime_error(std::string("vkr video: ") + #expr + " failed: VkResult " + \
                                     std::to_string((int)_r));                           \
    } while (0)

static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return a <= 1 ? v : (v + a - 1) / a * a; }

static std::vector<uint32_t> read_spv_file(const std::string& file) {
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("vkr video: cannot open SPIR-V " + file);
    size_t sz = f.tellg();
    std::vector<uint32_t> v(sz / 4);
    f.seekg(0);
    f.read((char*)v.data(), sz);
    return v;
}

static const char* fmt_name(VkFormat f) {
    switch (f) {
    case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: return "G8_B8R8_2PLANE_420_UNORM (NV12)";
    case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM: return "G8_B8_R8_3PLANE_420_UNORM (I420)";
    case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: return "P010";
    case VK_FORMAT_G8_B8R8_2PLANE_444_UNORM: return "NV24";
    default: return "other";
    }
}

static std::string rc_modes(VkVideoEncodeRateControlModeFlagsKHR m) {
    std::string s;
    if (m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR) s += "DISABLED(CQP) ";
    if (m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR) s += "CBR ";
    if (m & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR) s += "VBR ";
    return s.empty() ? "none" : s;
}

// ------------------------------------------------------------------ probe
std::string video_probe(Context& ctx) {
    auto D = ctx.device();
    std::ostringstream o;
    o << "device: " << D->props.deviceName << " (driver " << (D->props.driverVersion >> 22) << "."
      << ((D->props.driverVersion >> 14) & 0xff) << ")\n";
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties2(D->phys, &nq, nullptr);
    std::vector<VkQueueFamilyVideoPropertiesKHR> vp(nq, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR});
    std::vector<VkQueueFamilyProperties2> qf(nq, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
    for (uint32_t i = 0; i < nq; i++) qf[i].pNext = &vp[i];
    vkGetPhysicalDeviceQueueFamilyProperties2(D->phys, &nq, qf.data());
    for (uint32_t i = 0; i < nq; i++) {
        auto f = qf[i].queueFamilyProperties.queueFlags;
        o << "queue family " << i << ": count " << qf[i].queueFamilyProperties.queueCount << " flags"
          << ((f & VK_QUEUE_GRAPHICS_BIT) ? " GRAPHICS" : "") << ((f & VK_QUEUE_COMPUTE_BIT) ? " COMPUTE" : "")
          << ((f & VK_QUEUE_TRANSFER_BIT) ? " TRANSFER" : "")
          << ((f & VK_QUEUE_VIDEO_DECODE_BIT_KHR) ? " VIDEO_DECODE" : "")
          << ((f & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) ? " VIDEO_ENCODE" : "");
        auto c = vp[i].videoCodecOperations;
        if (c) {
            o << " codecs:";
            if (c & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) o << " enc-h264";
            if (c & VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR) o << " enc-h265";
            if (c & VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR) o << " enc-av1";
            if (c & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) o << " dec-h264";
            if (c & VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR) o << " dec-h265";
            if (c & VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR) o << " dec-av1";
        }
        o << "\n";
    }
    o << "device.video (encode queues enabled in this context): " << (D->video ? "yes" : "no")
      << ", encode family " << (D->video ? std::to_string(D->encode_family) : "-") << ", queues "
      << D->encode_queues.size() << ", h265 ext " << (D->video_h265 ? "yes" : "no") << "\n";

    struct P { const char* name; VkVideoCodecOperationFlagBitsKHR op; int idc; };
    P profiles[] = {
        {"H.264 High", VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR, STD_VIDEO_H264_PROFILE_IDC_HIGH},
        {"H.264 Main", VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR, STD_VIDEO_H264_PROFILE_IDC_MAIN},
        {"H.265 Main", VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR, STD_VIDEO_H265_PROFILE_IDC_MAIN},
    };
    for (auto& pr : profiles) {
        VkVideoEncodeH264ProfileInfoKHR h264p{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR};
        VkVideoEncodeH265ProfileInfoKHR h265p{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR};
        VkVideoProfileInfoKHR prof{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR};
        prof.videoCodecOperation = pr.op;
        prof.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
        prof.lumaBitDepth = prof.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
        if (pr.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
            h264p.stdProfileIdc = (StdVideoH264ProfileIdc)pr.idc;
            prof.pNext = &h264p;
        } else {
            h265p.stdProfileIdc = (StdVideoH265ProfileIdc)pr.idc;
            prof.pNext = &h265p;
        }
        VkVideoEncodeH264CapabilitiesKHR c264{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR};
        VkVideoEncodeH265CapabilitiesKHR c265{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR};
        VkVideoEncodeCapabilitiesKHR ec{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR};
        ec.pNext = (pr.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) ? (void*)&c264 : (void*)&c265;
        VkVideoCapabilitiesKHR caps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR};
        caps.pNext = &ec;
        VkResult r = vkGetPhysicalDeviceVideoCapabilitiesKHR(D->phys, &prof, &caps);
        o << pr.name << ": ";
        if (r != VK_SUCCESS) { o << "not supported (VkResult " << r << ")\n"; continue; }
        o << "coded extent " << caps.minCodedExtent.width << "x" << caps.minCodedExtent.height << " .. "
          << caps.maxCodedExtent.width << "x" << caps.maxCodedExtent.height << ", granularity "
          << caps.pictureAccessGranularity.width << "x" << caps.pictureAccessGranularity.height
          << ", input granularity " << ec.encodeInputPictureGranularity.width << "x"
          << ec.encodeInputPictureGranularity.height << ", maxDpbSlots " << caps.maxDpbSlots
          << ", maxActiveRefs " << caps.maxActiveReferencePictures << ", bitstream align off/size "
          << caps.minBitstreamBufferOffsetAlignment << "/" << caps.minBitstreamBufferSizeAlignment
          << ", std header " << caps.stdHeaderVersion.extensionName << " v" << caps.stdHeaderVersion.specVersion
          << "\n    rate control: " << rc_modes(ec.rateControlModes) << "(max layers "
          << ec.maxRateControlLayers << ", max bitrate " << ec.maxBitrate << "), quality levels "
          << ec.maxQualityLevels << ", feedback flags 0x" << std::hex << ec.supportedEncodeFeedbackFlags
          << std::dec;
        if (pr.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR)
            o << "\n    h264: maxLevelIdc " << c264.maxLevelIdc << ", maxSlices " << c264.maxSliceCount
              << ", maxP-L0 " << c264.maxPPictureL0ReferenceCount << ", maxB-L0/L1 "
              << c264.maxBPictureL0ReferenceCount << "/" << c264.maxL1ReferenceCount << ", QP "
              << c264.minQp << ".." << c264.maxQp << ", stdSyntaxFlags 0x" << std::hex
              << c264.stdSyntaxFlags << ", flags 0x" << c264.flags << std::dec;
        else
            o << "\n    h265: maxLevelIdc " << c265.maxLevelIdc << ", QP " << c265.minQp << ".." << c265.maxQp
              << ", ctb sizes 0x" << std::hex << c265.ctbSizes << std::dec;
        o << "\n";
        for (uint32_t ql = 0; ql < ec.maxQualityLevels; ql++) {
            VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR qi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR};
            qi.pVideoProfile = &prof;
            qi.qualityLevel = ql;
            VkVideoEncodeH264QualityLevelPropertiesKHR q264{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUALITY_LEVEL_PROPERTIES_KHR};
            VkVideoEncodeH265QualityLevelPropertiesKHR q265{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUALITY_LEVEL_PROPERTIES_KHR};
            VkVideoEncodeQualityLevelPropertiesKHR qp{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_PROPERTIES_KHR};
            qp.pNext = (pr.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) ? (void*)&q264 : (void*)&q265;
            if (vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(D->phys, &qi, &qp) != VK_SUCCESS) continue;
            o << "    quality level " << ql << ": preferred rc " << rc_modes(qp.preferredRateControlMode);
            if (pr.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR)
                o << ", preferred gop " << q264.preferredGopFrameCount << " idr " << q264.preferredIdrPeriod
                  << " B " << q264.preferredConsecutiveBFrameCount << " cqp I/P/B "
                  << q264.preferredConstantQp.qpI << "/" << q264.preferredConstantQp.qpP << "/"
                  << q264.preferredConstantQp.qpB << " maxL0 " << q264.preferredMaxL0ReferenceCount;
            o << "\n";
        }
        VkVideoProfileListInfoKHR pl{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};
        pl.profileCount = 1;
        pl.pProfiles = &prof;
        for (int k = 0; k < 2; k++) {
            VkPhysicalDeviceVideoFormatInfoKHR fi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR};
            fi.pNext = &pl;
            fi.imageUsage = k == 0 ? VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR : VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
            uint32_t nf = 0;
            if (vkGetPhysicalDeviceVideoFormatPropertiesKHR(D->phys, &fi, &nf, nullptr) != VK_SUCCESS) continue;
            std::vector<VkVideoFormatPropertiesKHR> fp(nf, {VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
            vkGetPhysicalDeviceVideoFormatPropertiesKHR(D->phys, &fi, &nf, fp.data());
            o << "    " << (k == 0 ? "src" : "dpb") << " formats:";
            for (auto& f : fp)
                o << " " << fmt_name(f.format) << "[create 0x" << std::hex << f.imageCreateFlags << " usage 0x"
                  << f.imageUsageFlags << std::dec << "]";
            o << "\n";
        }
    }
    return o.str();
}

// ------------------------------------------------------------------ encoder
VideoEncoder::VideoEncoder(Context& ctx, const VideoConfig& cfg) : ctx_(ctx), dev_(ctx.device()), cfg_(cfg) {
    if (!dev_->video || dev_->encode_queues.empty())
        throw std::runtime_error("vkr video: the device has no Vulkan Video encode queue (set "
                                 "vkr::Device::request_video before creating the Context; driver support "
                                 "for VK_KHR_video_encode_queue + h264 is required)");
    if (!cfg_.width || !cfg_.height) throw std::runtime_error("vkr video: width/height not set");
    cw_ = (cfg_.width + 15) & ~15u;
    ch_ = (cfg_.height + 15) & ~15u;
    init_profile();
    fill_rate_control();
    init_pipelines();
    uint32_t n = cfg_.max_batch * std::max(2u, cfg_.streams_hint) * 2;
    ring_.resize(std::max(n, 4u));
}

void VideoEncoder::init_profile() {
    h264_profile_.stdProfileIdc = cfg_.high_profile ? STD_VIDEO_H264_PROFILE_IDC_HIGH : STD_VIDEO_H264_PROFILE_IDC_MAIN;
    usage_.videoUsageHints = VK_VIDEO_ENCODE_USAGE_RECORDING_BIT_KHR;
    usage_.videoContentHints = VK_VIDEO_ENCODE_CONTENT_RENDERED_BIT_KHR;
    usage_.tuningMode = VK_VIDEO_ENCODE_TUNING_MODE_HIGH_QUALITY_KHR;
    h264_profile_.pNext = cfg_.tuning_hq ? &usage_ : nullptr;
    profile_.pNext = &h264_profile_;
    profile_.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
    profile_.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
    profile_.lumaBitDepth = profile_.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
    profile_list_.profileCount = 1;
    profile_list_.pProfiles = &profile_;

    VkVideoEncodeH264CapabilitiesKHR c264{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR};
    VkVideoEncodeCapabilitiesKHR ec{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR};
    ec.pNext = &c264;
    VkVideoCapabilitiesKHR caps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR};
    caps.pNext = &ec;
    VV_CHECK(vkGetPhysicalDeviceVideoCapabilitiesKHR(dev_->phys, &profile_, &caps));
    if (caps.maxCodedExtent.width < cw_ || caps.maxCodedExtent.height < ch_)
        throw std::runtime_error("vkr video: coded size exceeds maxCodedExtent");
    if (caps.maxDpbSlots < 2 || caps.maxActiveReferencePictures < 1)
        throw std::runtime_error("vkr video: driver offers fewer than 2 DPB slots / 1 reference");
    bs_off_align_ = caps.minBitstreamBufferOffsetAlignment;
    bs_size_align_ = caps.minBitstreamBufferSizeAlignment;
    max_quality_levels_ = std::max(1u, ec.maxQualityLevels);
    quality_level_ = cfg_.quality_level < 0 ? max_quality_levels_ - 1
                                            : std::min<uint32_t>(cfg_.quality_level, max_quality_levels_ - 1);
    min_qp_ = c264.minQp;
    max_qp_ = c264.maxQp;
    auto want = [&](VkVideoEncodeRateControlModeFlagBitsKHR m) { return (ec.rateControlModes & m) != 0; };
    if (cfg_.rc == "cqp") {
        if (!want(VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR))
            throw std::runtime_error("vkr video: driver lacks rate-control DISABLED (constant QP)");
        rc_mode_ = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
    } else if (cfg_.rc == "vbr") {
        if (!want(VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR))
            throw std::runtime_error("vkr video: driver lacks VBR");
        rc_mode_ = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
    } else {
        rc_mode_ = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
    }
    cfg_.qp_i = std::clamp(cfg_.qp_i, min_qp_, max_qp_);
    cfg_.qp_p = std::clamp(cfg_.qp_p, min_qp_, max_qp_);

    auto pick = [&](VkImageUsageFlags usage, bool src) {
        VkPhysicalDeviceVideoFormatInfoKHR fi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR};
        fi.pNext = &profile_list_;
        fi.imageUsage = usage;
        uint32_t nf = 0;
        VV_CHECK(vkGetPhysicalDeviceVideoFormatPropertiesKHR(dev_->phys, &fi, &nf, nullptr));
        std::vector<VkVideoFormatPropertiesKHR> fp(nf, {VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
        VV_CHECK(vkGetPhysicalDeviceVideoFormatPropertiesKHR(dev_->phys, &fi, &nf, fp.data()));
        for (auto& f : fp)
            if (!src || f.format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) return f.format;
        throw std::runtime_error(std::string("vkr video: no ") + (src ? "NV12 source" : "DPB") + " format");
    };
    src_fmt_ = pick(VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR, true);
    dpb_fmt_ = pick(VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, false);
}

void VideoEncoder::fill_rate_control() {
    rc_layer_.pNext = &rc_layer_h264_;
    rc_layer_.frameRateNumerator = cfg_.fps;
    rc_layer_.frameRateDenominator = 1;
    rc_layer_.averageBitrate = cfg_.bitrate;
    rc_layer_.maxBitrate = cfg_.bitrate * 2;
    rc_h264_.flags = VK_VIDEO_ENCODE_H264_RATE_CONTROL_REGULAR_GOP_BIT_KHR |
                     VK_VIDEO_ENCODE_H264_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR;
    rc_h264_.gopFrameCount = cfg_.gop;
    rc_h264_.idrPeriod = cfg_.gop;
    rc_h264_.consecutiveBFrameCount = 0;
    rc_h264_.temporalLayerCount = 1;
    rc_.pNext = &rc_h264_;
    rc_.rateControlMode = rc_mode_;
    rc_.layerCount = 1;
    rc_.pLayers = &rc_layer_;
    rc_.initialVirtualBufferSizeInMs = 500;
    rc_.virtualBufferSizeInMs = 1000;
    if (rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR ||
        rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR) {
        rc_h264_.temporalLayerCount = 0;
        rc_.layerCount = 0;
        rc_.pLayers = nullptr;
        rc_.initialVirtualBufferSizeInMs = rc_.virtualBufferSizeInMs = 0;
    }
}

void VideoEncoder::init_pipelines() {
    VkDevice d = dev_->device;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = dev_->queue_family;
    VV_CHECK(vkCreateCommandPool(d, &pci, nullptr, &conv_pool_));
    pci.queueFamilyIndex = dev_->encode_family;
    VkCommandPool ep;
    VV_CHECK(vkCreateCommandPool(d, &pci, nullptr, &ep));
    enc_pools_.push_back(ep);

    auto make = [&](const char* spv, std::vector<VkDescriptorType> types, uint32_t push,
                    VkDescriptorSetLayout& sl, VkPipelineLayout& pl, VkPipeline& pipe) {
        std::vector<VkDescriptorSetLayoutBinding> b(types.size());
        for (uint32_t i = 0; i < types.size(); i++) {
            b[i].binding = i;
            b[i].descriptorType = types[i];
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = (uint32_t)b.size();
        li.pBindings = b.data();
        VV_CHECK(vkCreateDescriptorSetLayout(d, &li, nullptr, &sl));
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &sl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        VV_CHECK(vkCreatePipelineLayout(d, &pli, nullptr, &pl));
        auto code = read_spv_file(ctx_.spv_dir() + "/" + spv);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4;
        smi.pCode = code.data();
        VkShaderModule sm;
        VV_CHECK(vkCreateShaderModule(d, &smi, nullptr, &sm));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm;
        cpi.stage.pName = "main";
        cpi.layout = pl;
        VV_CHECK(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
        vkDestroyShaderModule(d, sm, nullptr);
    };
    make("rgb_to_nv12.comp.spv",
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
         20, conv_set_, conv_layout_, conv_pipe_);
    make("hud_paint.comp.spv", {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 24,
         hud_set_, hud_layout_, hud_pipe_);
}

std::string VideoEncoder::describe() const {
    std::ostringstream o;
    o << "vk-h264 " << (cfg_.high_profile ? "High" : "Main") << " " << cfg_.width << "x" << cfg_.height
      << " (coded " << cw_ << "x" << ch_ << ") @" << cfg_.fps << ", rc "
      << (rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR ? "CQP" :
          rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR ? "VBR" : "default");
    if (rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR) o << " qp I/P " << cfg_.qp_i << "/" << cfg_.qp_p;
    if (rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR) o << " " << cfg_.bitrate / 1000 << " kb/s";
    o << ", quality level " << quality_level_ << "/" << max_quality_levels_ - 1 << ", gop " << cfg_.gop
      << ", tuning " << (cfg_.tuning_hq ? "HQ" : "default") << ", " << dev_->encode_queues.size()
      << " encode queue(s)";
    return o.str();
}

// ------------------------------------------------------------------ streams
static void transition(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                       VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = ss;
    b.srcAccessMask = sa;
    b.dstStageMask = ds;
    b.dstAccessMask = da;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}

VideoStream::VideoStream(VideoEncoder& enc, std::string path, uint32_t queue)
    : enc_(enc), path_(std::move(path)), queue_(queue) {
    auto D = enc.dev_;
    VkDevice d = D->device;
    const uint32_t cw = enc.cw_, ch = enc.ch_;

    static const VkExtensionProperties hdr = {VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME,
                                              VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION};
    VkVideoSessionCreateInfoKHR sci{VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR};
    sci.queueFamilyIndex = D->encode_family;
    sci.pVideoProfile = &enc.profile_;
    sci.pictureFormat = enc.src_fmt_;
    sci.maxCodedExtent = {cw, ch};
    sci.referencePictureFormat = enc.dpb_fmt_;
    sci.maxDpbSlots = 2;
    sci.maxActiveReferencePictures = 1;
    sci.pStdHeaderVersion = &hdr;
    VV_CHECK(vkCreateVideoSessionKHR(d, &sci, nullptr, &session_));

    uint32_t nm = 0;
    VV_CHECK(vkGetVideoSessionMemoryRequirementsKHR(d, session_, &nm, nullptr));
    std::vector<VkVideoSessionMemoryRequirementsKHR> mr(nm, {VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR});
    VV_CHECK(vkGetVideoSessionMemoryRequirementsKHR(d, session_, &nm, mr.data()));
    std::vector<VkBindVideoSessionMemoryInfoKHR> bind(nm, {VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR});
    session_mem_.resize(nm);
    for (uint32_t i = 0; i < nm; i++) {
        VmaAllocationCreateInfo ai{};
        ai.memoryTypeBits = mr[i].memoryRequirements.memoryTypeBits;
        VmaAllocationInfo inf;
        VV_CHECK(vmaAllocateMemory(D->allocator, &mr[i].memoryRequirements, &ai, &session_mem_[i], &inf));
        bind[i].memoryBindIndex = mr[i].memoryBindIndex;
        bind[i].memory = inf.deviceMemory;
        bind[i].memoryOffset = inf.offset;
        bind[i].memorySize = inf.size;
    }
    if (nm) VV_CHECK(vkBindVideoSessionMemoryKHR(d, session_, nm, bind.data()));

    // ---- SPS / PPS
    const VideoConfig& c = enc.cfg_;
    StdVideoH264SequenceParameterSetVui vui{};
    vui.flags.timing_info_present_flag = 1;
    vui.flags.fixed_frame_rate_flag = 1;
    vui.num_units_in_tick = 1;
    vui.time_scale = c.fps * 2;
    if (c.vui_bt601) {
        vui.flags.video_signal_type_present_flag = 1;
        vui.flags.color_description_present_flag = 1;
        vui.flags.video_full_range_flag = 0;
        vui.video_format = 5;   // unspecified
        vui.colour_primaries = 6;
        vui.transfer_characteristics = 6;
        vui.matrix_coefficients = 6;   // SMPTE 170M = BT.601 (what ffmpeg assumes)
    }
    StdVideoH264SequenceParameterSet sps{};
    sps.flags.direct_8x8_inference_flag = 1;
    sps.flags.frame_mbs_only_flag = 1;
    sps.flags.vui_parameters_present_flag = 1;
    sps.profile_idc = enc.h264_profile_.stdProfileIdc;
    sps.level_idc = STD_VIDEO_H264_LEVEL_IDC_4_1;
    sps.chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    sps.log2_max_frame_num_minus4 = 4;            // frame_num < 256 > gop (<= 250)
    sps.pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_0;
    sps.log2_max_pic_order_cnt_lsb_minus4 = 5;    // POC lsb < 512 > 2*gop
    sps.max_num_ref_frames = 1;
    sps.pic_width_in_mbs_minus1 = cw / 16 - 1;
    sps.pic_height_in_map_units_minus1 = ch / 16 - 1;
    if (cw != c.width || ch != c.height) {
        sps.flags.frame_cropping_flag = 1;
        sps.frame_crop_right_offset = (cw - c.width) / 2;    // 4:2:0 crop units = 2 px
        sps.frame_crop_bottom_offset = (ch - c.height) / 2;
    }
    sps.pSequenceParameterSetVui = &vui;
    StdVideoH264PictureParameterSet pps{};
    pps.flags.entropy_coding_mode_flag = 1;
    pps.flags.deblocking_filter_control_present_flag = 1;
    pps.flags.transform_8x8_mode_flag = c.high_profile ? 1 : 0;
    pps.num_ref_idx_l0_default_active_minus1 = 0;
    pps.pic_init_qp_minus26 = 0;

    VkVideoEncodeH264SessionParametersAddInfoKHR add{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR};
    add.stdSPSCount = 1;
    add.pStdSPSs = &sps;
    add.stdPPSCount = 1;
    add.pStdPPSs = &pps;
    VkVideoEncodeH264SessionParametersCreateInfoKHR h264pci{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR};
    h264pci.maxStdSPSCount = 1;
    h264pci.maxStdPPSCount = 1;
    h264pci.pParametersAddInfo = &add;
    VkVideoEncodeQualityLevelInfoKHR qli{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR};
    qli.qualityLevel = enc.quality_level_;
    qli.pNext = &h264pci;
    VkVideoSessionParametersCreateInfoKHR spci{VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR};
    spci.pNext = &qli;
    spci.videoSession = session_;
    VV_CHECK(vkCreateVideoSessionParametersKHR(d, &spci, nullptr, &params_));

    VkVideoEncodeH264SessionParametersGetInfoKHR h264gi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR};
    h264gi.writeStdSPS = VK_TRUE;
    h264gi.writeStdPPS = VK_TRUE;
    VkVideoEncodeSessionParametersGetInfoKHR gi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR};
    gi.pNext = &h264gi;
    gi.videoSessionParameters = params_;
    size_t hn = 0;
    VV_CHECK(vkGetEncodedVideoSessionParametersKHR(d, &gi, nullptr, &hn, nullptr));
    header_.resize(hn);
    VV_CHECK(vkGetEncodedVideoSessionParametersKHR(d, &gi, nullptr, &hn, header_.data()));
    header_.resize(hn);

    // ---- DPB (2 images, ping-pong)
    for (int i = 0; i < 2; i++) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.pNext = &enc.profile_list_;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = enc.dpb_fmt_;
        ici.extent = {cw, ch, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VV_CHECK(vmaCreateImage(D->allocator, &ici, &ai, &dpb_[i], &dpb_alloc_[i], nullptr));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = dpb_[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = enc.dpb_fmt_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VV_CHECK(vkCreateImageView(d, &vi, nullptr, &dpb_view_[i]));
    }

    // ---- bitstream ring + feedback queries
    ring_ = c.max_batch * 2;
    VkDeviceSize slot = align_up(VkDeviceSize(cw) * ch * 2, std::max(enc.bs_size_align_, enc.bs_off_align_));
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &enc.profile_list_;
    bci.size = slot * ring_;
    bci.usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo bai{};
    bai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    bai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo binf;
    VV_CHECK(vmaCreateBuffer(D->allocator, &bci, &bai, &bits_, &bits_alloc_, &binf));
    bits_ptr_ = (uint8_t*)binf.pMappedData;

    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR fci{VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR};
    fci.encodeFeedbackFlags = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
                              VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR;
    fci.pNext = &enc.profile_;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.pNext = &fci;
    qci.queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR;
    qci.queryCount = ring_;
    VV_CHECK(vkCreateQueryPool(d, &qci, nullptr, &queries_));
    if (!path_.empty()) spawn_muxer();
}

void VideoStream::spawn_muxer() {
    auto sl = path_.find_last_of('/');
    std::string fps = std::to_string(enc_.cfg_.fps);
    std::vector<std::string> a = {"ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-framerate", fps,
                                  "-i", "-", "-c", "copy", path_};
    (void)sl;
    std::vector<char*> argv;
    for (auto& s : a) argv.push_back(s.data());
    argv.push_back(nullptr);
    // O_CLOEXEC: otherwise every later muxer child inherits this pipe's write end,
    // and closing it here never delivers EOF to this muxer (measured: a 12-stream
    // wave hung in close() -> waitpid). posix_spawn's dup2 onto fd 0 clears the
    // flag for the child's own stdin.
    int p[2];
    if (pipe2(p, O_CLOEXEC)) throw std::runtime_error("vkr video: pipe2() failed");
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[0], 0);
    posix_spawn_file_actions_addclose(&fa, p[1]);
    if (posix_spawnp(&pid_, "ffmpeg", &fa, nullptr, argv.data(), environ) != 0)
        throw std::runtime_error("vkr video: cannot spawn ffmpeg (muxer)");
    posix_spawn_file_actions_destroy(&fa);
    close(p[0]);
    fd_ = p[1];
    signal(SIGPIPE, SIG_IGN);
}

void VideoStream::write(const void* p, size_t n) {
    bytes_ += n;
    if (fd_ < 0) return;
    const char* c = (const char*)p;
    while (n) {
        ssize_t w = ::write(fd_, c, n);
        if (w <= 0) throw std::runtime_error("vkr video: muxer pipe closed for " + path_);
        c += w;
        n -= w;
    }
}

VideoStream::~VideoStream() {
    auto D = enc_.dev_;
    VkDevice d = D->device;
    if (fd_ >= 0) close(fd_);
    if (pid_ > 0) { int st; waitpid(pid_, &st, 0); }
    if (queries_) vkDestroyQueryPool(d, queries_, nullptr);
    if (bits_) vmaDestroyBuffer(D->allocator, bits_, bits_alloc_);
    for (int i = 0; i < 2; i++) {
        if (dpb_view_[i]) vkDestroyImageView(d, dpb_view_[i], nullptr);
        if (dpb_[i]) vmaDestroyImage(D->allocator, dpb_[i], dpb_alloc_[i]);
    }
    if (params_) vkDestroyVideoSessionParametersKHR(d, params_, nullptr);
    if (session_) vkDestroyVideoSessionKHR(d, session_, nullptr);
    for (auto a : session_mem_) vmaFreeMemory(D->allocator, a);
}

VideoStream* VideoEncoder::open(const std::string& mp4_path) {
    uint32_t q = next_queue_++ % dev_->encode_queues.size();
    streams_.push_back(std::unique_ptr<VideoStream>(new VideoStream(*this, mp4_path, q)));
    return streams_.back().get();
}

// ------------------------------------------------------------------ input ring
uint32_t VideoEncoder::acquire_image() {
    for (uint32_t tries = 0; tries < ring_.size(); tries++) {
        uint32_t i = ring_next_;
        ring_next_ = (ring_next_ + 1) % ring_.size();
        InImage& im = ring_[i];
        if (im.busy && im.busy->fence == VK_NULL_HANDLE) continue;   // the job being built
        if (im.busy) {
            auto t0 = std::chrono::steady_clock::now();
            VV_CHECK(vkWaitForFences(dev_->device, 1, &im.busy->fence, VK_TRUE, UINT64_MAX));
            gpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            poll(false);    // retires that job (and any finished before it) in order
            if (im.busy) continue;
        }
        if (!im.img) {
            VkDevice d = dev_->device;
            uint32_t fam[2] = {dev_->queue_family, dev_->encode_family};
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.pNext = &profile_list_;
            ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = src_fmt_;
            ici.extent = {cw_, ch_, 1};
            ici.mipLevels = ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_STORAGE_BIT;
            if (fam[0] != fam[1]) {
                ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
                ici.queueFamilyIndexCount = 2;
                ici.pQueueFamilyIndices = fam;
            }
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VV_CHECK(vmaCreateImage(dev_->allocator, &ici, &ai, &im.img, &im.alloc, nullptr));
            VkImageViewUsageCreateInfo vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            vu.usage = VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.pNext = &vu;
            vi.image = im.img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = src_fmt_;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VV_CHECK(vkCreateImageView(d, &vi, nullptr, &im.view));
            vu.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            vi.format = VK_FORMAT_R8_UNORM;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
            VV_CHECK(vkCreateImageView(d, &vi, nullptr, &im.y));
            vi.format = VK_FORMAT_R8G8_UNORM;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
            VV_CHECK(vkCreateImageView(d, &vi, nullptr, &im.uv));
        }
        return i;
    }
    throw std::runtime_error("vkr video: input image ring exhausted");
}

void VideoEncoder::record_session_init(VkCommandBuffer cb, VideoStream& s) {
    for (int i = 0; i < 2; i++)
        transition(cb, s.dpb_[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
                   VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
                   VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR);
    VkVideoBeginCodingInfoKHR bi{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR};
    bi.videoSession = s.session_;
    bi.videoSessionParameters = s.params_;
    vkCmdBeginVideoCodingKHR(cb, &bi);
    VkVideoEncodeQualityLevelInfoKHR ql{VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR};
    ql.qualityLevel = quality_level_;
    ql.pNext = &rc_;
    VkVideoCodingControlInfoKHR cc{VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR};
    cc.flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR |
               VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR;
    cc.pNext = &ql;
    vkCmdControlVideoCodingKHR(cb, &cc);
    VkVideoEndCodingInfoKHR ei{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
    vkCmdEndVideoCodingKHR(cb, &ei);
    s.initialized_ = true;
}

// ------------------------------------------------------------------ encode
void VideoEncoder::encode(VideoStream* s, std::shared_ptr<Buffer> rgb, const std::vector<uint32_t>& frames,
                          const HudPixels* hud) {
    if (frames.empty()) return;
    if (frames.size() > s->ring_ / 2)
        throw std::runtime_error("vkr video: batch larger than VideoConfig::max_batch");
    VkDevice d = dev_->device;
    // bitstream/query ring back-pressure: slots of frames [frames_, frames_+n)
    // must have been read out (retired) before this job may overwrite them
    while (s->frames_ + frames.size() > s->written_ + s->ring_) {
        Job* oldest = nullptr;
        for (auto& j : jobs_)
            if (j->s == s) { oldest = j.get(); break; }
        if (!oldest) break;
        auto t0 = std::chrono::steady_clock::now();
        VV_CHECK(vkWaitForFences(d, 1, &oldest->fence, VK_TRUE, UINT64_MAX));
        gpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        poll(false);
    }
    auto job = std::make_unique<Job>();
    job->s = s;
    job->first = s->frames_;
    job->n = frames.size();
    job->rgb = rgb;
    const uint32_t W = cfg_.width, H = cfg_.height;
    const size_t fbytes = size_t(W) * H * 3;

    // ---- compute: HUD, RGB -> NV12
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = conv_pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VV_CHECK(vkAllocateCommandBuffers(d, &cai, &job->conv));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkCommandBuffer cb = job->conv;
    VV_CHECK(vkBeginCommandBuffer(cb, &cbi));
    Context::barrier_all(cb);   // renderer writes (earlier submissions) -> our reads
    if (hud && !hud->yx.empty()) {
        job->hud_buf = ctx_.create_buffer(hud->yx.size() * 4, Mem::Upload);
        memcpy(job->hud_buf->mapped, hud->yx.data(), hud->yx.size() * 4);
        job->hud_buf->flush_host(0, hud->yx.size() * 4);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, hud_pipe_);
        VkDescriptorBufferInfo bi[2] = {{rgb->buf, 0, VK_WHOLE_SIZE}, {job->hud_buf->buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (int i = 0; i < 2; i++) {
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, hud_layout_, 0, 2, w);
        for (size_t k = 0; k < frames.size(); k++) {
            if (!hud->count[k]) continue;
            uint32_t pc[6] = {uint32_t(frames[k] * fbytes), hud->begin[k], hud->count[k], W, H,
                              uint32_t(hud->rgb[3 * k]) | uint32_t(hud->rgb[3 * k + 1]) << 8 |
                                  uint32_t(hud->rgb[3 * k + 2]) << 16};
            vkCmdPushConstants(cb, hud_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
            vkCmdDispatch(cb, (hud->count[k] + 255) / 256, 1, 1);
        }
        Context::barrier_all(cb);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, conv_pipe_);
    for (size_t k = 0; k < frames.size(); k++) {
        uint32_t ii = acquire_image();
        ring_[ii].busy = job.get();
        job->images.push_back(ii);
        transition(cb, ring_[ii].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                   VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        VkDescriptorBufferInfo bi{rgb->buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo yi{VK_NULL_HANDLE, ring_[ii].y, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo ui{VK_NULL_HANDLE, ring_[ii].uv, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].pBufferInfo = &bi;
        w[1].dstBinding = 1; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &yi;
        w[2].dstBinding = 2; w[2].descriptorCount = 1; w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[2].pImageInfo = &ui;
        vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, conv_layout_, 0, 3, w);
        uint32_t pc[5] = {uint32_t(frames[k] * fbytes), W, H, cw_, ch_};
        vkCmdPushConstants(cb, conv_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(cb, (cw_ / 2 + 15) / 16, (ch_ / 2 + 7) / 8, 1);
    }
    VV_CHECK(vkEndCommandBuffer(cb));
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VV_CHECK(vkCreateSemaphore(d, &sci, nullptr, &job->sem));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &job->conv;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &job->sem;
    VV_CHECK(vkQueueSubmit(dev_->queue, 1, &si, VK_NULL_HANDLE));

    // ---- encode queue
    cai.commandPool = enc_pools_[0];
    VV_CHECK(vkAllocateCommandBuffers(d, &cai, &job->enc));
    VkCommandBuffer eb = job->enc;
    VV_CHECK(vkBeginCommandBuffer(eb, &cbi));
    if (!s->initialized_) record_session_init(eb, *s);
    const uint32_t MaxPocLsb = 1u << (5 + 4);
    for (size_t k = 0; k < frames.size(); k++) {
        uint64_t n = s->frames_ + k;
        uint32_t g = uint32_t(n % cfg_.gop);
        bool idr = g == 0;
        uint32_t cur = uint32_t(n & 1), ref = cur ^ 1;
        uint32_t q = uint32_t(n % s->ring_);
        vkCmdResetQueryPool(eb, s->queries_, q, 1);
        InImage& im = ring_[job->images[k]];
        VkVideoPictureResourceInfoKHR setup_res{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
        setup_res.imageViewBinding = s->dpb_view_[cur];
        setup_res.codedExtent = {cw_, ch_};
        VkVideoPictureResourceInfoKHR ref_res = setup_res;
        ref_res.imageViewBinding = s->dpb_view_[ref];
        StdVideoEncodeH264ReferenceInfo setup_info{};
        setup_info.FrameNum = g;
        setup_info.PicOrderCnt = int32_t((g * 2) % MaxPocLsb);
        setup_info.primary_pic_type = idr ? STD_VIDEO_H264_PICTURE_TYPE_IDR : STD_VIDEO_H264_PICTURE_TYPE_P;
        StdVideoEncodeH264ReferenceInfo ref_info{};
        ref_info.FrameNum = g ? g - 1 : 0;
        ref_info.PicOrderCnt = int32_t(((g ? g - 1 : 0) * 2) % MaxPocLsb);
        ref_info.primary_pic_type = (g == 1) ? STD_VIDEO_H264_PICTURE_TYPE_IDR : STD_VIDEO_H264_PICTURE_TYPE_P;
        VkVideoEncodeH264DpbSlotInfoKHR setup_slot{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR};
        setup_slot.pStdReferenceInfo = &setup_info;
        VkVideoEncodeH264DpbSlotInfoKHR ref_slot{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR};
        ref_slot.pStdReferenceInfo = &ref_info;
        VkVideoReferenceSlotInfoKHR slots[2] = {{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR},
                                                {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR}};
        slots[0].pNext = &setup_slot;
        slots[0].slotIndex = -1;
        slots[0].pPictureResource = &setup_res;
        slots[1].pNext = &ref_slot;
        slots[1].slotIndex = int32_t(ref);
        slots[1].pPictureResource = &ref_res;

        VkVideoBeginCodingInfoKHR bi{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR};
        bi.pNext = &rc_;
        bi.videoSession = s->session_;
        bi.videoSessionParameters = s->params_;
        bi.referenceSlotCount = idr ? 1 : 2;
        bi.pReferenceSlots = slots;
        vkCmdBeginVideoCodingKHR(eb, &bi);
        transition(eb, im.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
                   VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
                   VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR);

        StdVideoEncodeH264SliceHeader sh{};
        sh.flags.direct_spatial_mv_pred_flag = 1;
        sh.slice_type = idr ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P;
        sh.cabac_init_idc = STD_VIDEO_H264_CABAC_INIT_IDC_0;
        sh.disable_deblocking_filter_idc = (StdVideoH264DisableDeblockingFilterIdc)0;   // idc 0 = deblocking ON
        VkVideoEncodeH264NaluSliceInfoKHR slice{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR};
        slice.pStdSliceHeader = &sh;
        slice.constantQp = (rc_mode_ == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR)
                               ? (idr ? cfg_.qp_i : cfg_.qp_p) : 0;
        StdVideoEncodeH264ReferenceListsInfo rl{};
        rl.num_ref_idx_l0_active_minus1 = 0;
        std::fill_n(rl.RefPicList0, STD_VIDEO_H264_MAX_NUM_LIST_REF, STD_VIDEO_H264_NO_REFERENCE_PICTURE);
        std::fill_n(rl.RefPicList1, STD_VIDEO_H264_MAX_NUM_LIST_REF, STD_VIDEO_H264_NO_REFERENCE_PICTURE);
        if (!idr) rl.RefPicList0[0] = uint8_t(ref);
        StdVideoEncodeH264PictureInfo pic{};
        pic.flags.IdrPicFlag = idr;
        pic.flags.is_reference = 1;
        pic.flags.no_output_of_prior_pics_flag = 0;
        pic.primary_pic_type = setup_info.primary_pic_type;
        pic.frame_num = g;
        pic.PicOrderCnt = setup_info.PicOrderCnt;
        pic.idr_pic_id = uint16_t((n / cfg_.gop) & 0xffff);
        pic.pRefLists = &rl;
        VkVideoEncodeH264PictureInfoKHR h264pic{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR};
        h264pic.naluSliceEntryCount = 1;
        h264pic.pNaluSliceEntries = &slice;
        h264pic.pStdPictureInfo = &pic;

        VkVideoEncodeInfoKHR ei{VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR};
        ei.pNext = &h264pic;
        VkDeviceSize slot_bytes = align_up(VkDeviceSize(cw_) * ch_ * 2, std::max(bs_size_align_, bs_off_align_));
        ei.dstBuffer = s->bits_;
        ei.dstBufferOffset = slot_bytes * q;
        ei.dstBufferRange = slot_bytes;
        ei.srcPictureResource = {VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
        ei.srcPictureResource.imageViewBinding = im.view;
        ei.srcPictureResource.codedExtent = {cw_, ch_};
        slots[0].slotIndex = int32_t(cur);
        ei.pSetupReferenceSlot = &slots[0];
        if (!idr) {
            ei.referenceSlotCount = 1;
            ei.pReferenceSlots = &slots[1];
        }
        vkCmdBeginQuery(eb, s->queries_, q, 0);
        vkCmdEncodeVideoKHR(eb, &ei);
        vkCmdEndQuery(eb, s->queries_, q);
        VkVideoEndCodingInfoKHR eci{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
        vkCmdEndVideoCodingKHR(eb, &eci);
    }
    VV_CHECK(vkEndCommandBuffer(eb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VV_CHECK(vkCreateFence(d, &fi, nullptr, &job->fence));
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo es{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    es.waitSemaphoreCount = 1;
    es.pWaitSemaphores = &job->sem;
    es.pWaitDstStageMask = &ws;
    es.commandBufferCount = 1;
    es.pCommandBuffers = &job->enc;
    VV_CHECK(vkQueueSubmit(dev_->encode_queues[s->queue_], 1, &es, job->fence));
    s->frames_ += frames.size();
    jobs_.push_back(std::move(job));
}

void VideoEncoder::retire(Job& j) {
    VideoStream& s = *j.s;
    VkDevice d = dev_->device;
    VkDeviceSize slot_bytes = align_up(VkDeviceSize(cw_) * ch_ * 2, std::max(bs_size_align_, bs_off_align_));
    vmaInvalidateAllocation(dev_->allocator, s.bits_alloc_, 0, VK_WHOLE_SIZE);
    for (uint64_t n = j.first; n < j.first + j.n; n++) {
        uint32_t q = uint32_t(n % s.ring_);
        // 32-bit results: NVIDIA 610.57 writes 32-bit values for encode-feedback
        // queries even when VK_QUERY_RESULT_64_BIT is requested (measured: the
        // "64-bit offset" came back as bytes << 32), and 32-bit is plenty here.
        struct { uint32_t off, bytes; int32_t status; } r{};
        if (getenv("VKR_VIDEO_DEBUG") && n < 2) {
            uint32_t w32[8] = {}; uint64_t w64[8] = {};
            VkResult a = vkGetQueryPoolResults(d, s.queries_, q, 1, sizeof w32, w32, 12,
                                               VK_QUERY_RESULT_WITH_STATUS_BIT_KHR | VK_QUERY_RESULT_WAIT_BIT);
            VkResult b = vkGetQueryPoolResults(d, s.queries_, q, 1, sizeof w64, w64, 24,
                                               VK_QUERY_RESULT_WITH_STATUS_BIT_KHR | VK_QUERY_RESULT_WAIT_BIT |
                                               VK_QUERY_RESULT_64_BIT);
            fprintf(stderr, "raw32 (r=%d): %u %u %d %u | raw64 (r=%d): %llu %llu %lld %llu\n", a, w32[0], w32[1],
                    (int)w32[2], w32[3], b, (unsigned long long)w64[0], (unsigned long long)w64[1],
                    (long long)w64[2], (unsigned long long)w64[3]);
        }
        VV_CHECK(vkGetQueryPoolResults(d, s.queries_, q, 1, sizeof r, &r, sizeof r,
                                       VK_QUERY_RESULT_WITH_STATUS_BIT_KHR | VK_QUERY_RESULT_WAIT_BIT));
        if (getenv("VKR_VIDEO_DEBUG") && n < 4)
            fprintf(stderr, "vkr video: frame %llu query slot %u: off %llu bytes %llu status %lld\n",
                    (unsigned long long)n, q, (unsigned long long)r.off, (unsigned long long)r.bytes,
                    (long long)r.status);
        if (r.status <= 0)
            throw std::runtime_error("vkr video: encode of frame " + std::to_string(n) + " of " + s.path_ +
                                     " failed (query status " + std::to_string(r.status) + ")");
        if (n % cfg_.gop == 0) s.write(s.header_.data(), s.header_.size());
        s.write(s.bits_ptr_ + slot_bytes * q + r.off, r.bytes);
        frames_encoded++;
        bytes_out += r.bytes;
    }
    s.written_ = j.first + j.n;
    for (uint32_t ii : j.images) ring_[ii].busy = nullptr;
    vkFreeCommandBuffers(d, conv_pool_, 1, &j.conv);
    vkFreeCommandBuffers(d, enc_pools_[0], 1, &j.enc);
    vkDestroySemaphore(d, j.sem, nullptr);
    vkDestroyFence(d, j.fence, nullptr);
}

void VideoEncoder::poll(bool wait) {
    VkDevice d = dev_->device;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& j = **it;
        VkResult r = vkGetFenceStatus(d, j.fence);
        if (r == VK_NOT_READY && wait) {
            auto t0 = std::chrono::steady_clock::now();
            VV_CHECK(vkWaitForFences(d, 1, &j.fence, VK_TRUE, UINT64_MAX));
            gpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            r = VK_SUCCESS;
        }
        if (r == VK_SUCCESS) {
            // a stream's jobs share one queue, so they finish in order: retire
            // only if no earlier job of the same stream is still pending
            bool earlier = false;
            for (auto jt = jobs_.begin(); jt != it; ++jt)
                if ((*jt)->s == j.s) earlier = true;
            if (!earlier) {
                retire(j);
                it = jobs_.erase(it);
                continue;
            }
        } else if (r != VK_NOT_READY) {
            VV_CHECK(r);
        }
        ++it;
    }
}

void VideoEncoder::close(VideoStream* s) {
    bool pending = true;
    while (pending) {
        pending = false;
        for (auto& j : jobs_)
            if (j->s == s) pending = true;
        if (pending) poll(true);
    }
    for (auto it = streams_.begin(); it != streams_.end(); ++it)
        if (it->get() == s) { streams_.erase(it); break; }
}

void VideoEncoder::close_all() {
    poll(true);
    while (!jobs_.empty()) poll(true);
    streams_.clear();
}

VideoEncoder::~VideoEncoder() {
    try { close_all(); } catch (...) {}
    VkDevice d = dev_->device;
    vkDeviceWaitIdle(d);
    for (auto& im : ring_) {
        if (im.y) vkDestroyImageView(d, im.y, nullptr);
        if (im.uv) vkDestroyImageView(d, im.uv, nullptr);
        if (im.view) vkDestroyImageView(d, im.view, nullptr);
        if (im.img) vmaDestroyImage(dev_->allocator, im.img, im.alloc);
    }
    if (conv_pipe_) vkDestroyPipeline(d, conv_pipe_, nullptr);
    if (hud_pipe_) vkDestroyPipeline(d, hud_pipe_, nullptr);
    if (conv_layout_) vkDestroyPipelineLayout(d, conv_layout_, nullptr);
    if (hud_layout_) vkDestroyPipelineLayout(d, hud_layout_, nullptr);
    if (conv_set_) vkDestroyDescriptorSetLayout(d, conv_set_, nullptr);
    if (hud_set_) vkDestroyDescriptorSetLayout(d, hud_set_, nullptr);
    if (conv_pool_) vkDestroyCommandPool(d, conv_pool_, nullptr);
    for (auto p : enc_pools_) vkDestroyCommandPool(d, p, nullptr);
}

}  // namespace vkr
