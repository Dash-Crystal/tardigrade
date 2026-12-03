// nanobind bindings for the vkr core. The user-facing API lives in vkr/__init__.py;
// this module only moves raw bytes and handles.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "vkr_core.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using Bytes = nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

NB_MODULE(_vkr, m) {
    m.doc() = "vk_render core (Vulkan 1.3 compute + nvdiffrast-compatible raster)";

    nb::class_<vkr::Buffer>(m, "Buffer")
        .def_ro("nbytes", &vkr::Buffer::nbytes);

    nb::class_<vkr::Kernel>(m, "Kernel")
        .def_ro("name", &vkr::Kernel::name);

    nb::class_<vkr::Context>(m, "Context")
        .def(nb::init<int, std::string>(), "device_index"_a, "spv_dir"_a)
        .def_prop_ro("device_name", &vkr::Context::device_name)
        .def_prop_ro("device_uuid", &vkr::Context::device_uuid)
        .def_prop_ro("spv_dir", &vkr::Context::spv_dir)
        .def("create_buffer",
             [](vkr::Context& c, size_t n) { return c.create_buffer(n, vkr::Mem::Device); },
             "nbytes"_a)
        .def("upload",
             [](vkr::Context& c, const std::shared_ptr<vkr::Buffer>& b, Bytes a, size_t offset) {
                 nb::gil_scoped_release rel;
                 // in a batch: recorded copy from the batch arena, no flush
                 if (!c.upload_batched(b, a.data(), a.shape(0), offset))
                     c.upload(*b, a.data(), a.shape(0), offset);
             },
             "buffer"_a, "data"_a, "offset"_a = 0)
        .def("download",
             [](vkr::Context& c, vkr::Buffer& b, Bytes a, size_t offset) {
                 nb::gil_scoped_release rel;
                 c.download(b, a.data(), a.shape(0), offset);
             },
             "buffer"_a, "out"_a, "offset"_a = 0)
        .def("fill_zero", &vkr::Context::fill_zero)
        .def("load_kernel", &vkr::Context::load_kernel, "name"_a)
        .def("dispatch",
             [](vkr::Context& c, const std::shared_ptr<vkr::Kernel>& k, uint32_t gx, uint32_t gy,
                uint32_t gz, const std::vector<std::shared_ptr<vkr::Buffer>>& bufs, nb::bytes push) {
                 c.dispatch(k, gx, gy, gz, bufs, std::string(push.c_str(), push.size()));
             },
             "kernel"_a, "gx"_a, "gy"_a, "gz"_a, "buffers"_a, "push"_a)
        .def("rasterize", &vkr::Context::rasterize, "pos"_a, "tri"_a, "B"_a, "V"_a, "T"_a,
             "H"_a, "W"_a, "snap"_a = 1)
        .def("raster_overflow", &vkr::Context::raster_overflow)
        .def("begin_batch", &vkr::Context::begin_batch)
        .def("end_batch", &vkr::Context::end_batch)
        .def_prop_ro("in_batch", &vkr::Context::in_batch)
        .def("flush", &vkr::Context::flush)
        .def("timings", &vkr::Context::timings, "reset"_a = false);
}
