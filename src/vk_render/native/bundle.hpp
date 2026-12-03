// Scene bundle reader (CONTRACT.md "Bundle v1 as implemented"; Python reference
// reader: export_bundle.load_bundle). manifest.json + static/ frames/ sched/.
#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

#include "npy.hpp"

namespace vkrn {

using json = nlohmann::json;

struct CallInfo {           // sched/calls: one render_window call (= batch)
    int row_begin, n, chunk_begin, chunk_count, draw_begin, draw_count;
    int f0 = 0;             // first frame index (frames/ order) of the call
};
struct ChunkRec {           // sched/chunks: one inner world chunk
    int call, row0, row1, range_begin, range_count, empty, n_vis, n_faces;
    int f0 = 0, f1 = 0;     // frame indices
};
struct DrawRec { int call, kind, bundle, nslots; };   // sched/pm_draws
struct OutSink {
    std::string path;
    std::vector<std::string> argv;
    int agent = 0;
};

class Bundle {
public:
    explicit Bundle(const std::string& dir);

    std::string dir;
    json m;
    int Wo = 0, Ho = 0, H = 0, W = 0, fps = 0, F = 0, batch = 1, chunk = 1;
    bool lod_per_frame = false;
    std::vector<CallInfo> calls;
    std::vector<ChunkRec> chunks;
    std::vector<DrawRec> draws;
    std::vector<OutSink> sinks;
    std::string kind;                        // single | session

    // ---- arrays ----------------------------------------------------------
    const NpyArray& array(const std::string& rel);          // "static/X.npy" etc (mmapped, cached)
    bool has_array(const std::string& rel) const;
    // a namespace global stored as an array ({"array": rel}) or static/<name>.npy
    bool has_static(const std::string& name) const;
    const NpyArray& stat(const std::string& name);
    const uint8_t* frame_row(const std::string& n, int f);  // frames/<n>.npy row f
    const NpyArray& frames(const std::string& n) { return array("frames/" + n + ".npy"); }
    const NpyArray& sched(const std::string& n) { return array("sched/" + n + ".npy"); }
    template <class T> T frame_val(const std::string& n, int f) {
        T v; memcpy(&v, frame_row(n, f), sizeof(T)); return v;
    }

    // ---- renderer globals (value trees resolved to plain JSON) ------------
    bool has_g(const std::string& n) const;                  // present and not null
    json g(const std::string& n);                            // resolved (small arrays -> lists)
    double gf(const std::string& n, double def);
    long long gi(const std::string& n, long long def);
    std::vector<double> gv(const std::string& n);            // flattened numbers
    std::vector<float> v4(const std::string& n, float w = 0.f);   // passes_light _v4
    int fam_index(const std::string& name);
    int ext2_col(const std::string& key);

    // ---- resolved flags --------------------------------------------------
    bool has_a(const std::string& n) const;
    const json& a(const std::string& n) const;
    bool truthy(const std::string& n) const;
    double af(const std::string& n, double def) const;
    long long ai(const std::string& n, long long def) const;
    std::string as(const std::string& n, const std::string& def) const;

    json resolve(const json& d);

private:
    std::map<std::string, NpyArray> cache_;
    std::map<std::string, json> gcache_;
    std::map<std::string, int> ext2_;
    std::vector<std::string> fam_names_;
    bool ext2_done_ = false, fam_done_ = false;
};

bool json_truthy(const json& v);

}  // namespace vkrn
