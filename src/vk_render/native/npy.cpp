#include "npy.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vkrn {

size_t dtype_size(DType d) {
    switch (d) {
        case DType::F32: case DType::I32: case DType::U32: return 4;
        case DType::F16: return 2;
        case DType::U8: return 1;
    }
    return 0;
}

const char* dtype_descr(DType d) {
    switch (d) {
        case DType::F32: return "<f4";
        case DType::F16: return "<f2";
        case DType::I32: return "<i4";
        case DType::U32: return "<u4";
        case DType::U8: return "|u1";
    }
    return "";
}

const char* dtype_name(DType d) {
    switch (d) {
        case DType::F32: return "float32";
        case DType::F16: return "float16";
        case DType::I32: return "int32";
        case DType::U32: return "uint32";
        case DType::U8: return "uint8";
    }
    return "";
}

DType dtype_from_name(const std::string& s) {
    if (s == "float32" || s == "<f4") return DType::F32;
    if (s == "float16" || s == "<f2") return DType::F16;
    if (s == "int32" || s == "<i4") return DType::I32;
    if (s == "uint32" || s == "<u4") return DType::U32;
    if (s == "uint8" || s == "|u1" || s == "bool" || s == "|b1") return DType::U8;
    throw std::runtime_error("vkr_render: unsupported dtype " + s);
}

size_t NpyArray::numel() const {
    size_t n = 1;
    for (auto s : shape) n *= size_t(s);
    return n;
}

size_t NpyArray::row_bytes() const {
    if (shape.empty()) return nbytes;
    size_t n = dtype_size(dtype);
    for (size_t i = 1; i < shape.size(); i++) n *= size_t(shape[i]);
    return n;
}

struct Mmap {
    void* p = nullptr;
    size_t n = 0;
    ~Mmap() { if (p && p != MAP_FAILED) munmap(p, n); }
};

static std::string field(const std::string& h, const std::string& key) {
    auto k = h.find("'" + key + "'");
    if (k == std::string::npos) throw std::runtime_error("npy header lacks " + key);
    auto c = h.find(':', k);
    size_t i = c + 1;
    while (i < h.size() && h[i] == ' ') i++;
    if (h[i] == '\'') {
        auto e = h.find('\'', i + 1);
        return h.substr(i + 1, e - i - 1);
    }
    if (h[i] == '(') {
        auto e = h.find(')', i);
        return h.substr(i, e - i + 1);
    }
    auto e = h.find_first_of(",}", i);
    return h.substr(i, e - i);
}

NpyArray npy_load(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("vkr_render: cannot open " + path);
    struct stat sb;
    fstat(fd, &sb);
    auto m = std::make_shared<Mmap>();
    m->n = size_t(sb.st_size);
    m->p = m->n ? mmap(nullptr, m->n, PROT_READ, MAP_SHARED, fd, 0) : nullptr;
    close(fd);
    if (m->n && m->p == MAP_FAILED) throw std::runtime_error("vkr_render: mmap failed " + path);
    const uint8_t* b = (const uint8_t*)m->p;
    if (m->n < 10 || memcmp(b, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("vkr_render: not a .npy file: " + path);
    int major = b[6];
    size_t hlen, hoff;
    if (major == 1) { hlen = b[8] | (b[9] << 8); hoff = 10; }
    else { hlen = b[8] | (b[9] << 8) | (b[10] << 16) | (size_t(b[11]) << 24); hoff = 12; }
    std::string h((const char*)b + hoff, hlen);
    std::string descr = field(h, "descr");
    if (field(h, "fortran_order").find("True") != std::string::npos)
        throw std::runtime_error("vkr_render: Fortran-order npy not supported: " + path);
    std::string shp = field(h, "shape");
    NpyArray a;
    a.path = path;
    for (size_t i = 1; i < shp.size();) {
        while (i < shp.size() && (shp[i] == ' ' || shp[i] == ',')) i++;
        if (i >= shp.size() || shp[i] == ')') break;
        size_t e;
        a.shape.push_back(std::stoll(shp.substr(i), &e));
        i += e;
    }
    const uint8_t* data = b + hoff + hlen;
    size_t raw_n = m->n - hoff - hlen;
    size_t n = a.numel();
    if (descr == "<i8" || descr == "<f8" || descr == "|b1" || descr == "<u2" || descr == "<i2") {
        // converted copies (AOVS.md dtype rules): int64 -> int32, float64 -> float32, bool -> uint8
        auto buf = std::shared_ptr<uint8_t>(new uint8_t[std::max<size_t>(n * 4, 1)],
                                            std::default_delete<uint8_t[]>());
        if (descr == "<i8") {
            a.dtype = DType::I32;
            for (size_t i = 0; i < n; i++) { int64_t v; memcpy(&v, data + 8 * i, 8); ((int32_t*)buf.get())[i] = (int32_t)v; }
        } else if (descr == "<f8") {
            a.dtype = DType::F32;
            for (size_t i = 0; i < n; i++) { double v; memcpy(&v, data + 8 * i, 8); ((float*)buf.get())[i] = (float)v; }
        } else if (descr == "|b1") {
            a.dtype = DType::U8;
            memcpy(buf.get(), data, n);
        } else {
            a.dtype = DType::I32;
            for (size_t i = 0; i < n; i++) {
                if (descr == "<u2") { uint16_t v; memcpy(&v, data + 2 * i, 2); ((int32_t*)buf.get())[i] = v; }
                else { int16_t v; memcpy(&v, data + 2 * i, 2); ((int32_t*)buf.get())[i] = v; }
            }
        }
        a.data = buf.get();
        a.nbytes = n * dtype_size(a.dtype);
        a.owner = buf;
        return a;
    }
    a.dtype = dtype_from_name(descr);
    a.nbytes = n * dtype_size(a.dtype);
    if (raw_n < a.nbytes) throw std::runtime_error("vkr_render: truncated npy " + path);
    a.data = data;
    a.owner = m;
    return a;
}

// ------------------------------------------------------------------ npz
static uint32_t crc_table[256];
static bool crc_init = false;

uint32_t crc32_update(uint32_t crc, const void* data, size_t n) {
    if (!crc_init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
        crc_init = true;
    }
    const uint8_t* p = (const uint8_t*)data;
    crc = ~crc;
    for (size_t i = 0; i < n; i++) crc = crc_table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

NpzWriter::NpzWriter(const std::string& path) {
    f_ = fopen(path.c_str(), "wb");
    if (!f_) throw std::runtime_error("vkr_render: cannot write " + path);
}

NpzWriter::~NpzWriter() { try { close(); } catch (...) {} }

static void put16(std::string& s, uint16_t v) { s.append((const char*)&v, 2); }
static void put32(std::string& s, uint32_t v) { s.append((const char*)&v, 4); }
static void put64(std::string& s, uint64_t v) { s.append((const char*)&v, 8); }

static std::string npy_header(const std::string& descr, const std::vector<int64_t>& shape) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); i++) {
        sh += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) sh += ",";
        if (i + 1 < shape.size()) sh += " ";
    }
    sh += ")";
    std::string d = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t total = 10 + d.size() + 1;
    size_t pad = (64 - total % 64) % 64;
    d.append(pad, ' ');
    d += '\n';
    std::string h = "\x93NUMPY";
    h += char(1); h += char(0);
    put16(h, (uint16_t)d.size());
    return h + d;
}

void NpzWriter::write_member(const std::string& fname, const std::string& header,
                             const void* data, size_t nbytes) {
    uint64_t size = header.size() + nbytes;
    uint32_t crc = crc32_update(0, header.data(), header.size());
    crc = crc32_update(crc, data, nbytes);
    std::string lh;
    put32(lh, 0x04034b50); put16(lh, 45); put16(lh, 0); put16(lh, 0);  // stored
    put16(lh, 0); put16(lh, 0x21);                                      // time/date
    put32(lh, crc); put32(lh, 0xFFFFFFFF); put32(lh, 0xFFFFFFFF);
    put16(lh, (uint16_t)fname.size()); put16(lh, 20);
    lh += fname;
    put16(lh, 0x0001); put16(lh, 16); put64(lh, size); put64(lh, size);
    entries_.push_back({fname, crc, size, pos_});
    fwrite(lh.data(), 1, lh.size(), f_);
    fwrite(header.data(), 1, header.size(), f_);
    if (nbytes) fwrite(data, 1, nbytes, f_);
    pos_ += lh.size() + size;
}

void NpzWriter::add(const std::string& name, DType dt, const std::vector<int64_t>& shape,
                    const void* data, size_t nbytes) {
    write_member(name + ".npy", npy_header(dtype_descr(dt), shape), data, nbytes);
}

void NpzWriter::add_str(const std::string& name, const std::string& s) {
    std::vector<uint32_t> u(s.begin(), s.end());   // ASCII -> UCS4
    write_member(name + ".npy", npy_header("<U" + std::to_string(std::max<size_t>(u.size(), 1)), {}),
                 u.data(), u.size() * 4);
}

void NpzWriter::close() {
    if (!f_) return;
    uint64_t cd_start = pos_;
    std::string cd;
    for (auto& e : entries_) {
        put32(cd, 0x02014b50); put16(cd, 45); put16(cd, 45); put16(cd, 0); put16(cd, 0);
        put16(cd, 0); put16(cd, 0x21); put32(cd, e.crc);
        put32(cd, 0xFFFFFFFF); put32(cd, 0xFFFFFFFF);
        put16(cd, (uint16_t)e.name.size()); put16(cd, 28); put16(cd, 0); put16(cd, 0);
        put16(cd, 0); put32(cd, 0); put32(cd, 0xFFFFFFFF);
        cd += e.name;
        put16(cd, 0x0001); put16(cd, 24); put64(cd, e.size); put64(cd, e.size); put64(cd, e.offset);
    }
    fwrite(cd.data(), 1, cd.size(), f_);
    uint64_t cd_end = cd_start + cd.size();
    std::string tail;
    put32(tail, 0x06064b50); put64(tail, 44); put16(tail, 45); put16(tail, 45);
    put32(tail, 0); put32(tail, 0); put64(tail, entries_.size()); put64(tail, entries_.size());
    put64(tail, cd.size()); put64(tail, cd_start);
    put32(tail, 0x07064b50); put32(tail, 0); put64(tail, cd_end); put32(tail, 1);
    put32(tail, 0x06054b50); put16(tail, 0); put16(tail, 0);
    put16(tail, 0xFFFF); put16(tail, 0xFFFF); put32(tail, 0xFFFFFFFF); put32(tail, 0xFFFFFFFF);
    put16(tail, 0);
    fwrite(tail.data(), 1, tail.size(), f_);
    fclose(f_);
    f_ = nullptr;
}

}  // namespace vkrn
