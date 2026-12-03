# vk_render: build, test, measured parity

## Build (no root, no Vulkan SDK)

Needs cmake >= 3.24, ninja, g++ (C++20), git/network for FetchContent, the NVIDIA
Vulkan ICD (`libvulkan.so.1`), and a Python with nanobind. On ws-2 the shared venv is
read-only, so use a private venv that layers on top of it:

```bash
cd ~/tardigrade-render/wt-core                     # = repo root (rsync of the worktree)
uv venv --python ~/tardigrade-render/.venv/bin/python .venv
echo ~/tardigrade-render/.venv/lib/python3.12/site-packages \
  > .venv/lib/python3.12/site-packages/shared_venv.pth      # torch, nvdiffrast, numpy
VIRTUAL_ENV=.venv uv pip install nanobind pytest

cmake -S src/vk_render -B build -G Ninja -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build -j 4          # the first build compiles glslang. Keep -j low: one
                                  # glslang TU needs about 2 GB and the OOM killer fires
                                  # when another job is building CUDA at the same time
export PYTHONPATH=$PWD/build/python               # -> import vkr
```

Output: `build/python/vkr/{__init__.py, _vkr.cpython-312-*.so, spv/*.spv}`.
`cmake --install build --prefix DIR` copies the same `vkr/` package into `DIR`.

FetchContent pins: Vulkan-Headers, volk and glslang are at `vulkan-sdk-1.4.363.0`, and
VMA is at `v3.5.0`. nanobind comes from `python -m nanobind --cmake_dir`; if it is
missing, the build fetches v2.9.2.

The same build produces the native driver `build/bin/vkr_render` (CONTRACT.md
"Native driver"). CMake targets: `vkr_core` (static library: `core/`), `_vkr`
(nanobind front end, links `vkr_core`) and `vkr_render` (native front end,
`native/`, also fetches nlohmann/json `v3.11.3` and stb for PNG writing; compiled
with `-ffp-contract=off` so host float math follows Python op by op).

```bash
build/bin/vkr_render ~/tardigrade-render/bundles/inferno_p0_ego_prod --device 1 \
    --out out/prod.mp4 [--png-dir DIR] [--aov-dump DIR] [--repeat K --no-video]
VKR_DEVICE=1 .venv/bin/python -m pytest -q -s src/vk_render/tests/test_native.py
# C++ vs the Python-driven Vulkan passes, AOV by AOV (0 differences expected):
VKR_CHECK_SAVE=$PWD/out/pyvk GPU=1 src/vk_render/tools/e2e_run.sh ego 530 546 out/run --vk-check
build/bin/vkr_render BUNDLE --device 1 --no-video --aov-dump out/native
.venv/bin/python src/vk_render/tools/native_vs_pyvk.py out/native out/pyvk
```

### Native driver: measured (ws-2, RTX 5090, GPU 1, branch vk-native)
Bundle `inferno_p0_ego_prod` (production flags, lod-per-frame, 2 teams of players,
batch 2), `--repeat 41` (first pass = warm-up, 320 timed frames):

| | fps | ms/frame |
|---|---|---|
| torch renderer (coordinator, p0_ego 444 frames) | 9 | |
| Python-driven Vulkan (`--backend vulkan`, same run) | 72 render / 68 e2e | 14.1 wall, 2.0 GPU |
| **vkr_render, no video** | **328** (344 with `--slots 3`, 272 with 1) | 3.05 wall, 2.47 GPU, 0.70 host record |
| **vkr_render + libx264 writer thread** | **287** incl. encoder drain | |

GPU ms/frame per pass (timestamps around every dispatch, full barrier between
dispatches like the Python batch mode): lod_select 0.74 (world_clip over all
8.4 M vertices + face gathers), raster 0.50, gt_baked 0.24, surface_pbr 0.14,
blend_class 0.13, playermodels 0.11, albedo 0.07, everything else < 0.05 each.
The loop is GPU-bound: host recording is 0.7 ms/frame and there is no mid-batch
host sync (the Python passes' per-frame host decisions run on the device, see
CONTRACT.md).

Parity, same bundle (AOPROXY_SET patched to torch's, see the bundle note below):
all 83 AOVs `vkr_render --aov-dump` and the Python-driven Vulkan passes
(`VKR_CHECK_SAVE`) both produce are **bit-identical** on all 8 frames
(rast_*, alb, nrm, fam_pix, dirocc, baked, csm, gt_rgb, composed, hdr,
post_encode_u8, pre_blur_u8 incl. playermodels, post_blur_u8, ...). Against torch
the residuals are the known ones (raster ties, float64 weather/lighting): frame gate
PASS, frac(|d|>4) 0.007-0.015 %.

Bundle note: the v1 exporter's `globals.AOPROXY_SET` differs from the set torch's
render uses (bundles inferno_p0_ego_prod and surf_fam: torch's dumps hold the sphere
at (1.0096, -0.0474, 5.6697) r² 0.86 in both windows; the bundles hold other
centres) -- dirocc then differs on ~50 % of pixels (max 0.02). And its `passes`
list lacks `sfam` (vkr_render inserts it after `weather`, as passes_surf.register).

### Shaders
CMake globs every top-level `shaders/*.comp|*.vert|*.frag` plus `core/shaders/*.comp`
with `CONFIGURE_DEPENDS`. A new shader therefore builds on the next
`cmake --build build` with no CMake edit. Files in `shaders/common/*.glsl` are not
compiled on their own. They are include dependencies, resolved with
`-I src/vk_render/shaders`, so `#include "common/foo.glsl"` works. The compiler is
`glslang -V --target-env vulkan1.3`, and `name.comp` becomes `spv/name.comp.spv`.
`ctx.kernel("name")` loads that file. Set `VKR_SPV_DIR` (or `Context(shader_dir=)`)
to use a different directory.

### Device features enabled (only those the device supports)
Required: dynamicRendering, synchronization2, hostQueryReset, shaderOutputLayer,
geometryShader (needed for `gl_PrimitiveID` in the fragment shader) and
VK_KHR_push_descriptor.
Also enabled when the device supports them, for kernels: storageBuffer8/16BitAccess,
uniformAndStorageBuffer8/16BitAccess, storagePushConstant8/16, shaderInt8/16/64,
shaderFloat16/64, shaderBufferInt64Atomics, scalarBlockLayout, vulkanMemoryModel,
maintenance4, subgroupSizeControl, and VK_EXT_shader_atomic_float (float32 atomics /
atomicAdd).

## Tests

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build/python .venv/bin/python -m pytest -q -s src/vk_render/tests/test_core.py
```
The suite has 21 tests and all 21 pass on ws-2 (RTX 5090, driver 610.57, GPU 0). It
covers:
- buffer round-trip for every dtype, odd byte sizes, 80 MB uploads, and torch CPU/CUDA inputs;
- the `test_add` kernel (binding order follows list order) and a full 128-byte push block;
- batch mode and timings;
- the raster conventions;
- raster parity against nvdiffrast, both synthetic and on the real world.

All 26 kernels from the merged `vulkan-backend` branch (965821c) compile and create
pipelines.

## API notes beyond CONTRACT.md (additive only)
- Inside `ctx.batch()` an upload (`ctx.buffer`, `Buffer.write`) up to 32 MiB
  does not flush: the bytes go to a 64 MiB per-batch host arena and the
  copy is RECORDED (barrier before it, buffer kept alive until the
  submit). Larger uploads and every download still flush. `fill_zero`
  keeps its buffer alive until the submit.
- `ctx.timings(reset=True)` returns `{name: [ms per call, ...]}`. The values come from
  GPU timestamps around each dispatch. `rasterize` logs two entries: `raster`
  (draw + id copy) and `raster_resolve`.
- `with ctx.batch():` records kernel/raster calls into one submission. A full memory
  barrier separates consecutive calls, and the batch is submitted on exit. An upload
  or download inside the batch flushes it first. Outside a batch, each call submits
  and waits.
- `Buffer.write(arr, offset_bytes)`, `Buffer.zero_()`, `Buffer.view(shape, dtype)`,
  `ctx.zeros()`, `ctx.sync()`, and `ctx.device_uuid` (to match
  `torch.cuda.get_device_properties(i).uuid`). NVIDIA devices are numbered in PCI-bus
  order.
- Allocations are padded to a multiple of 4 bytes. bool input is stored as uint8.
  float64 and int64 inputs raise TypeError, so cast them explicitly.
- `rasterize(pos, tri, H, W)` accepts numpy arrays, torch tensors or `vkr.Buffer`s.
  `pos` may be (V,4), which is treated as B=1. `snap=False` exists only for experiments.

## nvdiffrast conventions (measured on nvdiffrast 0.4.0 + reading its source)
All measured with `RasterizeCudaContext` (cudaraster). The source checkout used is
`/home/user/src/nvdiffrast`.
- **Output** `(u, v, z/w, id+1)`. The position is `p = u*v0 + v*v1 + (1-u-v)*v2`
  (checked: the reconstruction error at a pixel centre is 0). Barycentrics are
  perspective-correct, clamped to [0,1] and then to `u+v <= 1`. `z/w` is clip z/w in
  [-1,1], clamped. The id channel is `float(id+1)` up to 2^24; above that it is a
  bit-cast (`triidx_to_float`).
- **Rows**: row 0 is NDC y = -1, so the image is bottom-up. **Pixel centres** are at
  `(i+0.5)/W*2-1` (checked with a 0.01-NDC triangle around a centre).
- **Depth**: the nearest (smallest z/w) fragment wins. On exactly equal depth the
  **later** triangle wins (three identical triangles give id 3). cudaraster depth is a
  u32 per-triangle plane `lerp(DEPTH_MIN, DEPTH_MAX, (z/w+1)/2)`, set up in fixed
  point from per-vertex float values.
- **No culling**: back faces are rasterised and the winding is swapped internally.
- **Clipping**: triangles are clipped against all six planes `|x|,|y|,|z| <= w`. A
  triangle entirely beyond far draws nothing. Partially clipped triangles are split
  into sub-triangles, each snapped and depth-planed separately. There is no guard band.
- **Sub-pixel snapping**: vertices are snapped to a **1/16-pixel** lattice with
  round-to-nearest-even of `x * (1/w) * (W*8)` (`snapTriangle`). Vulkan/NVIDIA uses
  1/256.
- **Fill rule**: a pixel centre exactly on an edge belongs to the triangle on its
  right (vertical edge) or above it in NDC (horizontal edge). In Vulkan framebuffer
  coordinates, where row 0 is NDC -1, this is exactly the top-left rule.

## How `Context.rasterize` reproduces it
1. **Graphics pass.** Dynamic rendering into a layered R32_UINT id image plus a
   D32_SFLOAT depth image, one layer per frame (`gl_Layer = gl_InstanceIndex`, and one
   `vkCmdDrawIndexed` with instanceCount = B). The vertex shader pulls from the pos
   SSBO and snaps every in-frustum vertex to cudaraster's 1/16-px lattice. It maps GL
   z to reversed depth `z' = (w-z)/2`, which gives the same clip volume as `|z| <= w`,
   with near = 1 and better float precision for distant geometry. The depth test is
   `GREATER_OR_EQUAL`, so on equal depth the later primitive wins, as in cudaraster.
   No culling, no depth clamp, and a positive-height viewport (Vulkan row 0 is already
   NDC y = -1, so no flip). The fragment shader (early tests) writes `gl_PrimitiveID+1`.
2. **Copy** of the id image to an SSBO.
3. **`raster_resolve.comp`** (`core/shaders/`) ports `RasterizeCudaFwdShaderKernel`
   (`rasterize.cu:15-94`) line by line, so (u, v, z/w) use nvdiffrast's own formula
   for the surviving triangle.

## Measured parity (ws-2, GPU 0)
**Real world**: de_inferno world pack (8,412,460 vertices, 8,415,971 triangles,
vertices already in metres and in the renderer's y-up frame). The camera is
`p0_ego.camera.json` rows 0..7, with view/proj built exactly as in
`stages/06_part.py:1355-1394` (hfov 106.2602°, near 0.05, far 800, 960x540, B=8).

| metric | value |
|---|---|
| identical triangle id, covered px | **99.9544 %** (1892 of 4,147,200 px differ) |
| coverage agreement | 4,147,199 / 4,147,200 (1 px: nvdiffrast leaves a hole, vkr covers it) |
| max \|du\|,\|dv\| on equal-id px | **1.19e-07** |
| \|dz\| on equal-id px | 99.999 % <= 1e-5 (typically 0-2e-7), max 9.0e-4 on 14 px |
| nvdiffrast, 8 frames | 29.9 ms = **3.74 ms/frame** (wall clock, synchronised) |
| vkr, 8 frames | raster 6.03 + resolve 0.034 ms = **0.76 ms/frame** (GPU timestamps) |

The snap matters. Without it (`snap=False`) the id match falls to 99.47 %
(22,154 px differ).

**Where the 0.046 % residual comes from.** 1640 of the 1892 differing pixels are depth
ties: the two candidate surfaces are within 1e-4 relative depth (median 5e-6), and
nvdiffrast picks the larger id only 46 % of the time, which is coin-flip z-fighting.
1565 of those 1640 involve triangles that cross the frustum. cudaraster clips such
triangles into sub-triangles with their own fixed-point u32 depth planes; vkr
interpolates the unclipped plane in float. On coplanar or near-coplanar duplicate
surfaces the rounding noise of the two depth pipelines picks different winners. The
remaining 252 pixels are edge pixels of frustum-crossing triangles. There, cudaraster
snaps the clipped polygon's new vertices, while the hardware keeps the unsnapped
out-of-frustum vertex and the line differs by <= 1/32 px. Fully in-frustum
geometry matches bit for bit on coverage: 20,000 isolated sub-pixel triangles give
identical ids with 0 coverage mismatches. Matching the residual exactly would mean
emulating cudaraster's clipper and u32 depth planes per fragment (64-bit atomic
visibility buffer). That is not done.

The max |dz| of 9e-4 occurs on 14 sliver pixels where the barycentrics are clamped
(the pixel lies outside the triangle in float arithmetic). There, z/w comes from
catastrophically cancelling edge functions, and nvcc's FMA contraction differs from
the Vulkan compiler's.

**Synthetic** (270x480, `test_raster_parity_*`; id match on covered px, max
|du,dv|, max |dz| on equal ids):

| case | id match | max\|duv\| | max\|dz\| |
|---|---|---|---|
| isolated sub-pixel tris in frustum (B=50) | **100 %**, 0 coverage diff | 1.2e-7 | 2e-7 |
| jittered grid mesh, B=2 (shared edges) | 99.994 % | 1.2e-7 | 9e-8 |
| 300 large interpenetrating tris in frustum | 99.94 % | 1.2e-7 | 2.4e-7 |
| 300 large tris, xy+z clipped | 99.92 % | 1.2e-7 | 2.4e-7 |
| 20k small interpenetrating tris, z clipped | 99.21 % | 1.2e-7 | 3e-7 |
| 200k sub-pixel tris, z clipped | 96.4 % | 1.2e-7 | 2.4e-7 |
| vertices behind camera (w < 0) | 98.9 % | 1.2e-7 | 1e-6 |

The random cases are adversarial: thousands of interpenetrating triangles at random
depths, most of them crossing the near/far planes. Their mismatches are the same two
mechanisms as the world residual (clipped-triangle depth planes, and unsnapped clip
vertices). Coplanar duplicates with reversed winding match only about 68 %, because
cudaraster swaps them back to an identical plane and lets the later one win, while
the hardware sees different vertex order.
