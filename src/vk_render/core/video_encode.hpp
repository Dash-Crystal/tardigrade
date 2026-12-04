// Vulkan Video H.264 encode for vk_render: frames go from the renderer's RGB
// SSBO straight to NVENC without a raw-frame GPU->host copy.
//
//   frame SSBO (B,H,W,3) u8  --(compute, own cmdbuf)-->  [hud_paint]  rgb_to_nv12
//        --> NV12 encode-source image (ring, CONCURRENT compute+encode)
//        --(binary semaphore)--> encode queue: vkCmdEncodeVideoKHR per frame
//        --> host-visible bitstream ring + feedback query (offset, bytes)
//        --> poll(): compressed bytes only -> `ffmpeg -f h264 -i - -c copy out.mp4`
//
// One VideoStream = one encode session (one output mp4). Streams round-robin
// over the encode queues the device exposes. Every stream is IP-only (no B
// frames), one reference (2-image DPB ping-pong), IDR every `gop` frames, SPS/PPS
// re-sent before each IDR. Requires vkr::Device::request_video = true before the
// Context is created (device.video tells whether the driver granted it).
#pragma once

#include "vkr_core.hpp"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace vkr {

// Human-readable capability report of the device's encode support (queue
// families, codecs, profiles, formats, rate-control modes, quality levels).
std::string video_probe(Context& ctx);

struct VideoConfig {
    uint32_t width = 0, height = 0, fps = 32;   // display size (cropped from the coded size)
    // rate control: "cqp" (rate control disabled, constant QP per frame type) or
    // "vbr" (average bitrate, max = 2x) or "default" (driver's choice)
    std::string rc = "cqp";
    // CQP 12/14 at the highest quality level: measured >= libx264 crf18 (the
    // production encoder) on BOTH RGB PSNR and SSIM on a 444-frame render, at
    // ~1.5 Mb/s (BUILD.md "Vulkan Video encode")
    int qp_i = 12, qp_p = 14;
    uint32_t bitrate = 8000000;
    int quality_level = -1;      // -1 = highest the driver advertises
    uint32_t gop = 250;          // IDR period (libx264's keyint default)
    bool high_profile = true;    // High (CABAC + 8x8 transform) else Main
    bool tuning_hq = true;       // VkVideoEncodeUsageInfoKHR tuning = HIGH_QUALITY
    uint32_t max_batch = 24;     // largest batch handed to encode() (sizes the rings)
    uint32_t streams_hint = 1;   // concurrent streams expected (sizes the input-image ring)
    // VUI colour description: BT.601 limited range, matching ffmpeg's default
    // rgb24 -> yuv420p conversion (swscale's ITU601 coefficients) used by the
    // libx264 path, so the same decoder settings apply to both outputs.
    bool vui_bt601 = true;
};

struct HudPixels {               // per frame: pixel list into a (y,x) int32 table
    std::vector<int32_t> yx;     // all pixels of the batch, (y,x) pairs
    std::vector<uint32_t> begin, count;   // per frame of the batch
    std::vector<uint8_t> rgb;    // per frame colour (3 bytes)
};

class VideoEncoder;

class VideoStream {
public:
    ~VideoStream();
    const std::string& path() const { return path_; }
    uint64_t frames() const { return frames_; }
    uint64_t bytes() const { return bytes_; }

private:
    friend class VideoEncoder;
    explicit VideoStream(VideoEncoder& enc, std::string path, uint32_t queue);
    void spawn_muxer();
    void write(const void* p, size_t n);
    VideoEncoder& enc_;
    std::string path_;
    uint32_t queue_;
    VkVideoSessionKHR session_ = VK_NULL_HANDLE;
    VkVideoSessionParametersKHR params_ = VK_NULL_HANDLE;
    std::vector<VmaAllocation> session_mem_;
    std::vector<char> header_;   // SPS + PPS NAL units
    VkImage dpb_[2] = {};
    VmaAllocation dpb_alloc_[2] = {};
    VkImageView dpb_view_[2] = {};
    VkBuffer bits_ = VK_NULL_HANDLE;
    VmaAllocation bits_alloc_ = VK_NULL_HANDLE;
    uint8_t* bits_ptr_ = nullptr;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    uint32_t ring_ = 0;          // bitstream/query slots
    uint64_t frames_ = 0;        // frames submitted
    uint64_t written_ = 0;       // frames whose bitstream was written out
    uint64_t bytes_ = 0;
    bool initialized_ = false;   // session reset + rate control recorded
    int pid_ = -1;
    int fd_ = -1;
};

class VideoEncoder {
public:
    VideoEncoder(Context& ctx, const VideoConfig& cfg);
    ~VideoEncoder();
    VideoEncoder(const VideoEncoder&) = delete;
    VideoEncoder& operator=(const VideoEncoder&) = delete;

    // New stream writing `mp4_path` (ffmpeg muxer, `-c copy`); empty path = no
    // muxing (bitstream counted and dropped: throughput benchmarks).
    VideoStream* open(const std::string& mp4_path);
    // Encode `frames` (indices into `rgb`, a (B,H,W,3) u8 device buffer, top row
    // first) in order onto `s`. Records + submits: compute (optional HUD, RGB ->
    // NV12) then encode, chained by a semaphore. Non-blocking; `rgb` is held
    // until the job retires. The compute submission goes to the context's queue,
    // so it is ordered after everything submitted there before this call.
    void encode(VideoStream* s, std::shared_ptr<Buffer> rgb, const std::vector<uint32_t>& frames,
                const HudPixels* hud = nullptr);
    // Retire finished jobs (write their bitstream). wait=true: block until all done.
    void poll(bool wait);
    void close(VideoStream* s);  // drain s, close its muxer (waits for ffmpeg)
    void close_all();

    const VideoConfig& config() const { return cfg_; }
    uint32_t coded_w() const { return cw_; }
    uint32_t coded_h() const { return ch_; }
    uint32_t queue_count() const { return (uint32_t)dev_->encode_queues.size(); }
    // totals for reports
    double gpu_wait_ms = 0;      // host time blocked in poll(wait) / ring reuse
    uint64_t frames_encoded = 0, bytes_out = 0;
    std::string describe() const;

private:
    friend class VideoStream;
    struct Job {
        VideoStream* s;
        uint64_t first, n;       // stream frame numbers [first, first+n)
        std::vector<uint32_t> images;   // input-ring images used
        VkCommandBuffer conv = VK_NULL_HANDLE, enc = VK_NULL_HANDLE;
        VkSemaphore sem = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;   // encode done
        std::shared_ptr<Buffer> rgb, hud_buf;
    };
    struct InImage {
        VkImage img = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE, y = VK_NULL_HANDLE, uv = VK_NULL_HANDLE;
        Job* busy = nullptr;     // job reading it (nullptr = free)
    };
    void init_profile();
    void init_pipelines();
    uint32_t acquire_image();
    void retire(Job& j);
    void record_session_init(VkCommandBuffer cb, VideoStream& s);
    void fill_rate_control();

    Context& ctx_;
    std::shared_ptr<Device> dev_;
    VideoConfig cfg_;
    uint32_t cw_ = 0, ch_ = 0;
    // profile chain (must be identical everywhere it is passed)
    VkVideoEncodeUsageInfoKHR usage_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR};
    VkVideoEncodeH264ProfileInfoKHR h264_profile_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR};
    VkVideoProfileInfoKHR profile_{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR};
    VkVideoProfileListInfoKHR profile_list_{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};
    VkFormat src_fmt_ = VK_FORMAT_UNDEFINED, dpb_fmt_ = VK_FORMAT_UNDEFINED;
    VkDeviceSize bs_off_align_ = 1, bs_size_align_ = 1;
    uint32_t quality_level_ = 0, max_quality_levels_ = 1;
    VkVideoEncodeRateControlModeFlagBitsKHR rc_mode_ = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
    int min_qp_ = 0, max_qp_ = 51;
    // rate control state (identical on every begin-coding of every stream)
    VkVideoEncodeH264RateControlLayerInfoKHR rc_layer_h264_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR};
    VkVideoEncodeRateControlLayerInfoKHR rc_layer_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR};
    VkVideoEncodeH264RateControlInfoKHR rc_h264_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR};
    VkVideoEncodeRateControlInfoKHR rc_{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR};

    VkCommandPool conv_pool_ = VK_NULL_HANDLE;
    std::vector<VkCommandPool> enc_pools_;   // one per encode queue
    VkDescriptorSetLayout conv_set_ = VK_NULL_HANDLE, hud_set_ = VK_NULL_HANDLE;
    VkPipelineLayout conv_layout_ = VK_NULL_HANDLE, hud_layout_ = VK_NULL_HANDLE;
    VkPipeline conv_pipe_ = VK_NULL_HANDLE, hud_pipe_ = VK_NULL_HANDLE;

    std::vector<InImage> ring_;
    uint32_t ring_next_ = 0;
    std::deque<std::unique_ptr<Job>> jobs_;      // submission order
    std::vector<std::unique_ptr<VideoStream>> streams_;
    uint32_t next_queue_ = 0;
};

}  // namespace vkr
