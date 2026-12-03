#include "bundle.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>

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

static bool file_exists(const std::string& p) {
    struct stat sb;
    return stat(p.c_str(), &sb) == 0;
}

Bundle::Bundle(const std::string& d) : dir(d) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("vkr_render: no manifest.json in " + dir);
    m = json::parse(f);
    std::string schema = m.value("schema", "");
    if (schema != "vkr/scene-bundle/v1")
        throw std::runtime_error("vkr_render: manifest schema '" + schema + "' is not vkr/scene-bundle/v1");
    auto& dims = m.at("dims");
    Wo = dims.value("out_width", dims.at("width").get<int>());
    Ho = dims.value("out_height", dims.at("height").get<int>());
    H = dims.at("H"); W = dims.at("W");
    if (dims.value("supersample", 1) != 1) throw std::runtime_error("REFUSED: supersample != 1");
    fps = m.value("fps", 32);
    F = m.at("frames").at("count");
    auto& sc = m.at("schedule");
    batch = sc.value("batch", 1);
    chunk = sc.value("inner_chunk", 1);
    lod_per_frame = sc.value("lod_per_frame", false);

    // frame index of each absolute row (rows are unique per frame within a call)
    const NpyArray& rows = frames("row");
    const NpyArray& fcall = frames("call");
    auto row_of = [&](int fi) { return rows.as<int32_t>()[fi]; };
    const NpyArray& ca = sched("calls");
    for (int i = 0; i < (int)ca.dim(0); i++) {
        const int32_t* r = ca.as<int32_t>() + i * 6;
        CallInfo c{r[0], r[1], r[2], r[3], r[4], r[5]};
        c.f0 = -1;
        for (int fi = 0; fi < F; fi++)
            if (fcall.as<int32_t>()[fi] == i) { c.f0 = fi; break; }
        if (c.f0 < 0) throw std::runtime_error("vkr_render: call " + std::to_string(i) + " has no frames");
        for (int k = 0; k < c.n; k++)
            if (fcall.as<int32_t>()[c.f0 + k] != i || row_of(c.f0 + k) != c.row_begin + k)
                throw std::runtime_error("vkr_render: frames of call " + std::to_string(i) + " are not contiguous");
        calls.push_back(c);
    }
    const NpyArray& ch = sched("chunks");
    for (int i = 0; i < (int)ch.dim(0); i++) {
        const int32_t* r = ch.as<int32_t>() + i * 8;
        ChunkRec c{r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]};
        const CallInfo& cl = calls.at(c.call);
        c.f0 = cl.f0 + (c.row0 - cl.row_begin);
        c.f1 = cl.f0 + (c.row1 - cl.row_begin);
        chunks.push_back(c);
    }
    if (has_array("sched/pm_draws.npy")) {
        const NpyArray& dr = sched("pm_draws");
        for (int i = 0; i < (int)dr.dim(0); i++) {
            const int32_t* r = dr.as<int32_t>() + i * 4;
            draws.push_back({r[0], r[1], r[2], r[3]});
        }
    }
    auto& o = m.at("outputs");
    kind = o.value("kind", "single");
    if (kind == "session") {
        for (auto& ag : o.at("agents"))
            sinks.push_back({ag.at("path"), ag.at("argv").get<std::vector<std::string>>(), ag.value("index", 0)});
    } else if (o.contains("path") && !o["path"].is_null()) {
        sinks.push_back({o.at("path"), o.value("argv", std::vector<std::string>{}), 0});
    }
}

bool Bundle::has_array(const std::string& rel) const {
    return m.contains("arrays") && m["arrays"].contains(rel);
}

const NpyArray& Bundle::array(const std::string& rel) {
    auto it = cache_.find(rel);
    if (it != cache_.end()) return it->second;
    std::string p = dir + "/" + rel;
    if (!file_exists(p)) throw std::runtime_error("vkr_render: bundle lacks " + rel);
    return cache_[rel] = npy_load(p);
}

const uint8_t* Bundle::frame_row(const std::string& n, int f) {
    const NpyArray& a = frames(n);
    if (f < 0 || f >= a.dim(0)) throw std::runtime_error("vkr_render: frame " + std::to_string(f) + " out of range for " + n);
    return a.data + size_t(f) * a.row_bytes();
}

static const json* gdesc(const json& m, const std::string& n) {
    auto& g = m.at("globals");
    if (!g.contains(n) || g[n].is_null()) return nullptr;
    return &g[n];
}

bool Bundle::has_static(const std::string& name) const {
    const json* d = gdesc(m, name);
    if (d && d->is_object() && d->contains("array")) return true;
    return has_array("static/" + name + ".npy");
}

const NpyArray& Bundle::stat(const std::string& name) {
    const json* d = gdesc(m, name);
    if (d && d->is_object() && d->contains("array")) return array((*d)["array"].get<std::string>());
    if (has_array("static/" + name + ".npy")) return array("static/" + name + ".npy");
    throw std::runtime_error("vkr_render: bundle has no static array '" + name + "'");
}

static json npy_to_json(const NpyArray& a) {
    std::function<json(size_t, size_t&)> rec = [&](size_t dim, size_t& i) -> json {
        if (dim == a.shape.size()) {
            size_t k = i++;
            switch (a.dtype) {
                case DType::F32: return (double)a.as<float>()[k];
                case DType::I32: return (long long)a.as<int32_t>()[k];
                case DType::U32: return (long long)a.as<uint32_t>()[k];
                case DType::U8: return (long long)a.as<uint8_t>()[k];
                default: return nullptr;
            }
        }
        json arr = json::array();
        for (int64_t j = 0; j < a.shape[dim]; j++) arr.push_back(rec(dim + 1, i));
        return arr;
    };
    size_t i = 0;
    return rec(0, i);
}

json Bundle::resolve(const json& d) {
    if (!d.is_object()) return d;
    if (d.contains("array")) {
        const NpyArray& a = array(d["array"].get<std::string>());
        if (a.numel() > 65536) return d;          // large: stays a reference
        return npy_to_json(a);
    }
    if (d.contains("scalar")) return d["scalar"];
    if (d.contains("list")) { json o = json::array(); for (auto& x : d["list"]) o.push_back(resolve(x)); return o; }
    if (d.contains("set")) { json o = json::array(); for (auto& x : d["set"]) o.push_back(resolve(x)); return o; }
    if (d.contains("dict")) { json o = json::object(); for (auto& [k, x] : d["dict"].items()) o[k] = resolve(x); return o; }
    if (d.contains("strings")) return d["strings"];
    if (d.contains("float")) {
        std::string s = d["float"];
        double v = s == "inf" ? INFINITY : s == "-inf" ? -INFINITY : NAN;
        return v;
    }
    if (d.contains("callable") && d.contains("result")) return resolve(d["result"]);
    return d;
}

bool Bundle::has_g(const std::string& n) const { return gdesc(m, n) != nullptr; }

json Bundle::g(const std::string& n) {
    auto it = gcache_.find(n);
    if (it != gcache_.end()) return it->second;
    const json* d = gdesc(m, n);
    return gcache_[n] = d ? resolve(*d) : json(nullptr);
}

static void flat(const json& j, std::vector<double>& out) {
    if (j.is_array()) for (auto& x : j) flat(x, out);
    else if (j.is_boolean()) out.push_back(j.get<bool>() ? 1.0 : 0.0);
    else if (j.is_number()) out.push_back(j.get<double>());
}
double Bundle::gf(const std::string& n, double def) {
    std::vector<double> v = gv(n);
    return v.empty() ? def : v[0];
}
long long Bundle::gi(const std::string& n, long long def) {
    std::vector<double> v = gv(n);
    return v.empty() ? def : (long long)v[0];
}
std::vector<double> Bundle::gv(const std::string& n) {
    std::vector<double> v;
    if (has_g(n)) flat(g(n), v);
    return v;
}
std::vector<float> Bundle::v4(const std::string& n, float w) {
    std::vector<double> v = gv(n);
    std::vector<float> o;
    for (size_t i = 0; i < 4; i++) o.push_back(i < v.size() ? (float)v[i] : w);
    return o;
}
int Bundle::fam_index(const std::string& name) {
    if (!fam_done_) {
        json f = g("FAM_NAMES");
        if (f.is_array()) for (auto& x : f) fam_names_.push_back(x.get<std::string>());
        fam_done_ = true;
    }
    for (size_t i = 0; i < fam_names_.size(); i++) if (fam_names_[i] == name) return (int)i;
    return -1;
}
int Bundle::ext2_col(const std::string& key) {
    if (!ext2_done_) {
        json e = g("EXT2");
        if (e.is_object()) for (auto& [k, v] : e.items()) ext2_[k] = v.get<int>();
        ext2_done_ = true;
    }
    auto it = ext2_.find(key);
    return it == ext2_.end() ? -1 : it->second;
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
    if (v.is_boolean()) return v.get<bool>() ? 1.0 : 0.0;
    if (v.is_array()) throw std::runtime_error("vkr_render: args." + n + " is a list");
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
