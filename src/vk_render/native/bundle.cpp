#include "bundle.hpp"

#include <fstream>
#include <stdexcept>

namespace vkrn {

static const json kNull = nullptr;

bool json_truthy(const json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number_integer()) return v.get<long long>() != 0;
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) return !v.get<std::string>().empty();
    if (v.is_array() || v.is_object()) return !v.empty();
    return true;
}

Bundle::Bundle(const std::string& d) : dir(d) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("vkr_render: no manifest.json in " + dir);
    m = json::parse(f);
    std::string schema = m.value("schema", "");
    if (schema != "vkr/scene-bundle/v1")
        throw std::runtime_error("vkr_render: manifest schema '" + schema +
                                 "' is not vkr/scene-bundle/v1");
    for (const char* k : {"static", "frame_arrays", "globals", "args"})
        if (!m.contains(k)) m[k] = json::object();
    Wo = m.at("width"); Ho = m.at("height");
    H = m.value("H", Ho); W = m.value("W", Wo);
    fps = m.value("fps", 32);
    nframes = m.at("frames");
    frame0 = m.value("frame0", 0);
    batch = m.value("batch", 1);
    chunk = m.value("chunk", 1);
    for (auto& c : m.value("chunks", json::array())) {
        ChunkInfo ci;
        ci.c0 = c.at("c0"); ci.c1 = c.at("c1");
        ci.empty = c.value("empty", false);
        ci.dir = c.value("dir", "");
        ci.arrays = c.value("arrays", json::object());
        chunks.push_back(ci);
    }
    if (m.contains("players"))
        for (auto& t : m["players"].value("teams", json::array())) {
            TeamInfo ti;
            ti.key = t.at("key");
            ti.nv = t.at("nv"); ti.uvc = t.value("uvc", 2);
            ti.ntri1 = t.at("ntri1"); ti.nmat = t.value("nmat", 0);
            ti.arrays = t.at("arrays");
            teams.push_back(ti);
        }
}

NpyArray Bundle::load_entry(const json& e, const std::string& base) const {
    std::string file = e.is_string() ? e.get<std::string>() : e.at("file").get<std::string>();
    std::string p = file.size() && file[0] == '/' ? file : base + "/" + file;
    NpyArray a = npy_load(p);
    if (e.is_object() && e.contains("shape")) {
        std::vector<int64_t> s = e["shape"].get<std::vector<int64_t>>();
        if (s != a.shape) throw std::runtime_error("vkr_render: manifest shape mismatch for " + p);
    }
    return a;
}

const NpyArray& Bundle::stat(const std::string& n) {
    auto it = cache_.find(n);
    if (it != cache_.end()) return it->second;
    if (!has_static(n)) throw std::runtime_error("vkr_render: bundle has no static array '" + n + "'");
    return cache_[n] = load_entry(m["static"][n], dir);
}

const NpyArray& Bundle::frame_arr(const std::string& n) {
    auto it = fcache_.find(n);
    if (it != fcache_.end()) return it->second;
    if (!has_frame(n)) throw std::runtime_error("vkr_render: bundle has no frame array '" + n + "'");
    return fcache_[n] = load_entry(m["frame_arrays"][n], dir);
}

const uint8_t* Bundle::frame_row(const std::string& n, int f) {
    const NpyArray& a = frame_arr(n);
    int r = f - frame0;
    if (r < 0 || r >= a.dim(0)) throw std::runtime_error("vkr_render: frame " + std::to_string(f) + " out of range for " + n);
    return a.data + size_t(r) * a.row_bytes();
}

NpyArray Bundle::chunk_arr(const ChunkInfo& c, const std::string& n) const {
    if (!c.arrays.contains(n)) throw std::runtime_error("vkr_render: chunk " + c.dir + " lacks '" + n + "'");
    return load_entry(c.arrays[n], dir);
}

NpyArray Bundle::team_arr(const TeamInfo& t, const std::string& n) const {
    return load_entry(t.arrays.at(n), dir);
}

bool Bundle::has_g(const std::string& n) const {
    return m["globals"].contains(n) && !m["globals"][n].is_null();
}
const json& Bundle::g(const std::string& n) const {
    return has_g(n) ? m["globals"][n] : kNull;
}
static void flat(const json& j, std::vector<double>& out) {
    if (j.is_array()) for (auto& x : j) flat(x, out);
    else if (j.is_number() || j.is_boolean()) out.push_back(j.get<double>());
}
double Bundle::gf(const std::string& n, double def) const {
    if (!has_g(n)) return def;
    std::vector<double> v;
    flat(g(n), v);
    return v.empty() ? def : v[0];
}
long long Bundle::gi(const std::string& n, long long def) const {
    if (!has_g(n)) return def;
    std::vector<double> v;
    flat(g(n), v);
    return v.empty() ? def : (long long)v[0];
}
std::vector<double> Bundle::gv(const std::string& n) const {
    std::vector<double> v;
    if (has_g(n)) flat(g(n), v);
    return v;
}
std::vector<float> Bundle::v4(const std::string& n, float w) const {
    std::vector<double> v = gv(n);
    std::vector<float> o;
    for (size_t i = 0; i < 4; i++) o.push_back(i < v.size() ? (float)v[i] : w);
    return o;
}
int Bundle::fam_index(const std::string& name) const {
    if (!has_g("FAM_NAMES")) return -1;
    auto& f = g("FAM_NAMES");
    for (size_t i = 0; i < f.size(); i++) if (f[i].get<std::string>() == name) return (int)i;
    return -1;
}
int Bundle::ext2_col(const std::string& key) const {
    if (!has_g("EXT2")) return -1;
    auto& e = g("EXT2");
    return e.contains(key) ? e[key].get<int>() : -1;
}

bool Bundle::has_a(const std::string& n) const {
    return m["args"].contains(n) && !m["args"][n].is_null();
}
const json& Bundle::a(const std::string& n) const { return has_a(n) ? m["args"][n] : kNull; }
bool Bundle::truthy(const std::string& n) const { return json_truthy(a(n)); }
double Bundle::af(const std::string& n, double def) const {
    if (!has_a(n)) return def;
    auto& v = a(n);
    if (v.is_string()) return std::stod(v.get<std::string>());
    return v.get<double>();
}
long long Bundle::ai(const std::string& n, long long def) const {
    if (!has_a(n)) return def;
    auto& v = a(n);
    if (v.is_string()) return std::stoll(v.get<std::string>());
    if (v.is_boolean()) return v.get<bool>();
    return (long long)v.get<double>();
}
std::string Bundle::as(const std::string& n, const std::string& def) const {
    if (!has_a(n)) return def;
    auto& v = a(n);
    if (v.is_string()) return v.get<std::string>();
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    return v.dump();
}

}  // namespace vkrn
