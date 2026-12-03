// Scene bundle reader (CONTRACT.md "Scene bundle"): manifest.json + .npy files.
#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "npy.hpp"

namespace vkrn {

using json = nlohmann::json;

struct ChunkInfo {
    int c0 = 0, c1 = 0;            // absolute frame range [c0, c1)
    bool empty = false;            // no world face visible (zero frame, +inf depth)
    std::string dir;
    json arrays;                   // name -> {file, dtype, shape}
};

struct TeamInfo {
    std::string key;
    int nv = 0, uvc = 2, ntri1 = 0, nmat = 0;
    json arrays;                   // static: tri, uv, mat_of_tri, pages, ptab
};

class Bundle {
public:
    explicit Bundle(const std::string& dir);

    std::string dir;
    json m;                        // manifest
    int Wo = 0, Ho = 0, H = 0, W = 0, fps = 0, nframes = 0, frame0 = 0, batch = 1, chunk = 1;
    std::vector<ChunkInfo> chunks;
    std::vector<TeamInfo> teams;

    // ---- arrays ----------------------------------------------------------
    bool has_static(const std::string& n) const { return m["static"].contains(n); }
    const NpyArray& stat(const std::string& n);                   // mmapped, cached
    bool has_frame(const std::string& n) const { return m["frame_arrays"].contains(n); }
    const NpyArray& frame_arr(const std::string& n);              // leading axis = frame
    const uint8_t* frame_row(const std::string& n, int f);        // absolute frame f
    NpyArray chunk_arr(const ChunkInfo& c, const std::string& n) const;
    bool chunk_has(const ChunkInfo& c, const std::string& n) const { return c.arrays.contains(n); }
    NpyArray team_arr(const TeamInfo& t, const std::string& n) const;

    // ---- renderer globals (manifest "globals") ----------------------------
    bool has_g(const std::string& n) const;
    const json& g(const std::string& n) const;
    double gf(const std::string& n, double def) const;
    long long gi(const std::string& n, long long def) const;
    std::vector<double> gv(const std::string& n) const;     // flattened numbers
    std::vector<float> v4(const std::string& n, float w = 0.f) const;   // passes_light _v4
    int fam_index(const std::string& name) const;            // FAM_NAMES.index or -1
    int ext2_col(const std::string& key) const;              // EXT2[key] or -1

    // ---- resolved flags (manifest "args") --------------------------------
    bool has_a(const std::string& n) const;                  // present and not null
    const json& a(const std::string& n) const;
    bool truthy(const std::string& n) const;                 // Python bool(args.n)
    double af(const std::string& n, double def) const;       // None -> def
    long long ai(const std::string& n, long long def) const;
    std::string as(const std::string& n, const std::string& def) const;  // str(args.n)

private:
    NpyArray load_entry(const json& e, const std::string& base) const;
    std::map<std::string, NpyArray> cache_, fcache_;
};

bool json_truthy(const json& v);

}  // namespace vkrn
