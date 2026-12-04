# vk_render: core library `vkr_core`, Python extension `_vkr` + package `vkr`,
# native driver `vkr_render`, and SPIR-V for every shader.
#
# No root, no system Vulkan SDK: Vulkan-Headers, volk, VMA and glslang are fetched;
# nanobind comes from the configuring Python (`python -m nanobind --cmake_dir`) and
# falls back to FetchContent. See BUILD.md for the exact commands.
cmake_minimum_required(VERSION 3.24)
project(vk_render LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(VKR_SDK_TAG vulkan-sdk-1.4.363.0 CACHE STRING "Khronos SDK tag for headers/volk/glslang")
set(VKR_VMA_TAG v3.5.0 CACHE STRING "VulkanMemoryAllocator tag")

include(FetchContent)
set(FETCHCONTENT_QUIET ON)

FetchContent_Declare(vulkan_headers
  GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
  GIT_TAG ${VKR_SDK_TAG} GIT_SHALLOW TRUE)
FetchContent_Declare(volk
  GIT_REPOSITORY https://github.com/zeux/volk.git
  GIT_TAG ${VKR_SDK_TAG} GIT_SHALLOW TRUE
  SOURCE_SUBDIR _populate_only)   # sources only: volk is compiled into vkr_core
FetchContent_Declare(vma
  GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
  GIT_TAG ${VKR_VMA_TAG} GIT_SHALLOW TRUE
  SOURCE_SUBDIR _populate_only)
FetchContent_Declare(glslang
  GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
  GIT_TAG ${VKR_SDK_TAG} GIT_SHALLOW TRUE)

# glslang: only the standalone compiler is needed (no optimizer, no HLSL, no tests).
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(vulkan_headers glslang volk vma)

# ---------------------------------------------------------------- shaders -> SPIR-V
# Every shaders/*.comp|vert|frag (plus core/shaders/*) is compiled. The glob uses
# CONFIGURE_DEPENDS, so a newly added shader is picked up by the next `cmake --build`
# without editing this file. `#include "common/foo.glsl"` resolves against shaders/.
set(VKR_SHADER_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(VKR_PKG_DIR ${CMAKE_BINARY_DIR}/python/vkr)
set(VKR_SPV_DIR ${VKR_PKG_DIR}/spv)
file(GLOB VKR_SHADERS CONFIGURE_DEPENDS
  ${VKR_SHADER_SRC_DIR}/*.comp ${VKR_SHADER_SRC_DIR}/*.vert ${VKR_SHADER_SRC_DIR}/*.frag
  ${CMAKE_CURRENT_SOURCE_DIR}/core/shaders/*.comp)
file(GLOB_RECURSE VKR_SHADER_INCLUDES CONFIGURE_DEPENDS
  ${VKR_SHADER_SRC_DIR}/*.glsl ${CMAKE_CURRENT_SOURCE_DIR}/core/shaders/*.glsl)

set(VKR_SPV_OUTPUTS)
foreach(src ${VKR_SHADERS})
  get_filename_component(fname ${src} NAME)          # e.g. gt_direct.comp
  set(out ${VKR_SPV_DIR}/${fname}.spv)
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${VKR_SPV_DIR}
    COMMAND $<TARGET_FILE:glslang-standalone> -V --target-env vulkan1.3
            -I${VKR_SHADER_SRC_DIR} -I${CMAKE_CURRENT_SOURCE_DIR}/core/shaders
            -o ${out} ${src}
    DEPENDS ${src} ${VKR_SHADER_INCLUDES} glslang-standalone
    COMMENT "glslang ${fname}"
    VERBATIM)
  list(APPEND VKR_SPV_OUTPUTS ${out})
endforeach()
add_custom_target(vkr_shaders ALL DEPENDS ${VKR_SPV_OUTPUTS})

# ---------------------------------------------------------------- nanobind
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE nb_res
  ERROR_QUIET)
if(nb_res EQUAL 0 AND EXISTS "${nanobind_ROOT}")
  find_package(nanobind CONFIG REQUIRED)
else()
  message(STATUS "nanobind not importable from ${Python_EXECUTABLE}; fetching it")
  FetchContent_Declare(nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind.git
    GIT_TAG v2.9.2 GIT_SHALLOW TRUE GIT_SUBMODULES_RECURSE TRUE)
  FetchContent_MakeAvailable(nanobind)
endif()

# ---------------------------------------------------------------- vkr_core
# ONE core library (Context, Buffer, Kernel, CmdList, the nvdiffrast raster),
# two front ends: the nanobind module `_vkr` and the native driver `vkr_render`.
add_library(vkr_core STATIC
  core/vkr_core.cpp
  core/video_encode.cpp
  core/third_party_impl.cpp)
target_include_directories(vkr_core PUBLIC
  ${volk_SOURCE_DIR} ${vma_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/core)
target_link_libraries(vkr_core PUBLIC Vulkan::Headers ${CMAKE_DL_LIBS})
target_compile_definitions(vkr_core PUBLIC VK_NO_PROTOTYPES)
add_dependencies(vkr_core vkr_shaders)

# ---------------------------------------------------------------- _vkr
nanobind_add_module(_vkr NB_STATIC core/vkr_python.cpp)
target_link_libraries(_vkr PRIVATE vkr_core)
set_target_properties(_vkr PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${VKR_PKG_DIR})

# ---------------------------------------------------------------- vkr_render
# Native per-frame driver (CONTRACT.md "Native driver"): scene bundle in,
# mp4(s) / PNGs / AOV npz out, no Python per frame.
set(VKR_JSON_TAG v3.11.3 CACHE STRING "nlohmann/json tag")
FetchContent_Declare(nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG ${VKR_JSON_TAG} GIT_SHALLOW TRUE)
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_Declare(stb
  GIT_REPOSITORY https://github.com/nothings/stb.git
  GIT_TAG master GIT_SHALLOW TRUE
  SOURCE_SUBDIR _populate_only)
FetchContent_MakeAvailable(nlohmann_json stb)

add_executable(vkr_render
  native/main.cpp native/bundle.cpp native/npy.cpp native/renderer.cpp native/output.cpp
  native/passes_frame.cpp native/passes_geom.cpp native/passes_surf.cpp
  native/passes_light.cpp native/passes_players.cpp native/skip.cpp)
target_include_directories(vkr_render PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/native ${stb_SOURCE_DIR})
target_link_libraries(vkr_render PRIVATE vkr_core nlohmann_json::nlohmann_json Threads::Threads)
# Host float math must follow Python/numpy op by op (push constants, player
# vertex placement = export_bundle.player_vertices, "no FMA"): no contraction.
target_compile_options(vkr_render PRIVATE -ffp-contract=off)
target_compile_definitions(vkr_render PRIVATE
  VKR_DEFAULT_SPV_DIR="${VKR_SPV_DIR}"
  VKR_SHADER_SRC_DIR="${VKR_SHADER_SRC_DIR}")
set_target_properties(vkr_render PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
find_package(Threads REQUIRED)

# Vulkan Video encode probe/benchmark (core/video_encode.*)
add_executable(vkr_video native/video_tool.cpp)
target_include_directories(vkr_video PRIVATE ${stb_SOURCE_DIR})
target_link_libraries(vkr_video PRIVATE vkr_core)
target_compile_definitions(vkr_video PRIVATE VKR_DEFAULT_SPV_DIR="${VKR_SPV_DIR}")
set_target_properties(vkr_video PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Python package: vkr/*.py copied next to the extension so build/python is importable.
file(GLOB VKR_PY CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/vkr/*.py)
set(VKR_PY_OUT)
foreach(py ${VKR_PY})
  get_filename_component(fname ${py} NAME)
  add_custom_command(OUTPUT ${VKR_PKG_DIR}/${fname}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${py} ${VKR_PKG_DIR}/${fname}
    DEPENDS ${py} VERBATIM)
  list(APPEND VKR_PY_OUT ${VKR_PKG_DIR}/${fname})
endforeach()
add_custom_target(vkr_py ALL DEPENDS ${VKR_PY_OUT})

# `cmake --install build --prefix DIR` -> DIR/vkr/{__init__.py,_vkr*.so,spv/*.spv}
install(DIRECTORY ${VKR_PKG_DIR} DESTINATION .)
