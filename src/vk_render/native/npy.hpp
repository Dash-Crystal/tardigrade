// .npy reader (mmap; little-endian, C-contiguous; f32/f16/i32/u32/u8, plus
// i64/f64/bool which are converted on load) and an uncompressed .npz writer
// (a stored ZIP of .npy members, what np.savez writes, so np.load reads it).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vkrn {

enum class DType { F32, F16, I32, U32, U8 };

size_t dtype_size(DType d);
const char* dtype_descr(DType d);   // numpy descr, e.g. "<f4"
const char* dtype_name(DType d);    // "float32", ...
DType dtype_from_name(const std::string& s);

struct NpyArray {
    std::string path;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::shared_ptr<void> owner;      // mmap (or converted heap copy)

    size_t numel() const;
    int64_t dim(int i) const { return shape.at(i < 0 ? shape.size() + i : i); }
    size_t row_bytes() const;         // bytes of one index along axis 0
    template <class T> const T* as() const { return reinterpret_cast<const T*>(data); }
};

NpyArray npy_load(const std::string& path);

// Stored (uncompressed) ZIP of .npy members; ZIP64 so members/archives may
// exceed 4 GiB. Members are written as they come (streaming).
class NpzWriter {
public:
    explicit NpzWriter(const std::string& path);
    ~NpzWriter();
    void add(const std::string& name, DType dt, const std::vector<int64_t>& shape,
             const void* data, size_t nbytes);
    void add_str(const std::string& name, const std::string& s);   // 0-d '<U' array
    void close();

private:
    struct Entry { std::string name; uint32_t crc; uint64_t size, offset; };
    void write_member(const std::string& fname, const std::string& header, const void* data,
                      size_t nbytes);
    FILE* f_ = nullptr;
    uint64_t pos_ = 0;
    std::vector<Entry> entries_;
};

uint32_t crc32_update(uint32_t crc, const void* data, size_t n);

}  // namespace vkrn
