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
batch 2), cudaraster-exact raster (da076aa), `--repeat 41` (first pass = warm-up,
320 timed frames):

| | fps | ms/frame |
|---|---|---|
| torch renderer (coordinator, p0_ego 444 frames) | 9 | |
| Python-driven Vulkan (`--backend vulkan`, coordinator) | 72 render / 68 e2e | 14.1 wall, 2.0 GPU |
| **vkr_render, no video** | **356** | 2.81 wall, 2.25 GPU, 0.75 host record |
| **vkr_render + libx264 writer thread** | **310** incl. encoder drain | |

(Before the cudaraster raster: 328 fps; `--slots 3` 344, `--slots 1` 272.)
GPU ms/frame per pass (timestamps around every dispatch, full barrier between
dispatches like the Python batch mode): lod_select 0.78 (world_clip over all
8.4 M vertices + range_ids + face gathers), raster 0.40, gt_baked 0.25,
surface_pbr 0.14, blend_class 0.13, playermodels 0.09, albedo 0.08, sfam 0.07,
everything else < 0.05 each. The loop is GPU-bound: host recording is 0.75
ms/frame (playermodels' vertex placement 0.31 of it) and there is no mid-batch
host sync (the Python passes' per-frame host decisions run on the device, see
CONTRACT.md).

Parity (AOPROXY_SET patched to torch's, see the bundle note below):
- vs the Python-driven Vulkan passes (`VKR_CHECK_SAVE` of `--vk-check` runs of the
  same windows, `tools/native_vs_pyvk.py`): `inferno_p0_ego_prod` 8 frames, **83/83
  AOVs bit-identical** (rast_*, alb, nrm, fam_pix, dirocc, baked, csm, gt_rgb,
  composed, hdr, post_encode_u8, pre_blur_u8 incl. both player teams,
  post_blur_u8, ...); `surf_fam` 4 frames (water, vertexlit, black_unlit, lmg):
  81/83 identical, the 2 others are pre/post_blur_u8 because that bundle was
  exported without `--playermodels` while the check run drew players
  (post_encode_u8 identical).
- vs torch (`aov/inferno_p0_ego_prod`): rast_o/k/b, dirocc bit-exact;
  post_blur_u8 PSNR 100-102 dB (3-20 px of 1 code per pair of frames); alb /
  composed differ only by torch's float64 weather (RIPPLE) residual.

Bundle note: the v1 exporter's `globals.AOPROXY_SET` differs from the set torch's
render uses (bundles inferno_p0_ego_prod and surf_fam: torch's dumps hold the sphere
at (1.0096, -0.0474, 5.6697) r² 0.86 in both windows; the bundles hold other
centres) -- with the bundle as written dirocc differs on ~50 % of pixels (max 0.02),
frame gate still PASS. And the manifest `passes` list lacks `sfam` (vkr_render
inserts it after `weather`, as passes_surf.register does).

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
  `pos` may be (V,4), which is treated as B=1. `snap=False` (old hardware-depth path)
  exists only for experiments. `ctx.raster_overflow()` returns the number of clipped
  sub-triangles dropped for lack of buffer space (0 expected).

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

## How `Context.rasterize` reproduces it (cudaraster-exact, default `snap=True`)
Visibility is decided the way cudaraster decides it, not with hardware depth. Read from
`csrc/common/cudaraster/impl/{TriangleSetup,FineRaster,Util}.inl` and from PTX of
`RasterImpl_kernel.cu` compiled with the CUDA 13.3 nvcc that built ws-2's nvdiffrast
(that is where nvcc's FMA contractions are read; see `shaders/common/cr_setup.glsl`).

1. **Clear** a 64-bit key per pixel to all ones (`vkCmdFillBuffer`).
2. **`core/shaders/raster_clip.comp`**, one thread per (frame, triangle):
   - cudaraster's frustum cull (all three vertices outside one plane);
   - triangles fully inside (`w >= max(|x|,|y|,|z|)` for all three, the strict fast-path
     test) are left to step 3;
   - the rest go through `clipTriangleWithFrustum` / `clipPolygonWithPlane` with the
     same operation order and contractions (`div.rn` for `bc`, fma-chained plane values
     and clip-vertex lerps), are fanned into sub-triangles, and each is snapped and
     given its own depth plane. Records (snapped vertices, plane, parent key, frame) are
     appended for an indirect draw. Capacity is `clamp(B*T, 64k, 4M)` records;
     `ctx.raster_overflow()` reports drops (0 in every test).
3. **Main draw** (`shaders/raster_cr.vert`), non-indexed, T*3 vertices x B instances.
   Each invocation pulls its whole triangle and runs cudaraster's setup:
   - snap: `rcp.rn(w)`, `(x * rcpW) * (W*8)`, round-to-nearest-even with saturation;
   - the area-sign swap of vertices 1 and 2;
   - `zvert = fma(z * zcoef, rcpW, 2^31)`;
   - `setupPleq` in int64, giving the u32 plane `(zx, zy, zb)`.
   The vertex is emitted at its snapped lattice position with w = 1, so the hardware
   decides coverage on exactly cudaraster's 1/16-px lattice (top-left rule = cudaraster's
   rule, see above). Zero-area and out-of-frustum triangles are emitted degenerate.
4. **Sub-triangle draw** (`shaders/raster_cr_sub.vert`, `vkCmdDrawIndirect`).
5. **Fragment** (`shaders/raster_cr.frag`, both draws, no attachments):
   - evaluates `depth = zx*px + zy*py + zb` in wrapping u32 at the integer pixel
     (`FineRaster.inl:348`);
   - drops `depth > CR_DEPTH_MAX` (the cleared depth);
   - does `atomicMin` on `key = depth << 32 | (0xFFFFFFFE - triIdx)`. Nearest wins, and on
     equal depth the later triangle wins, as `executeROP` does.
6. **`raster_resolve.comp`** (mode 1) decodes the winner from the key and ports
   `RasterizeCudaFwdShaderKernel` (`rasterize.cu:15-94`) for (u, v, z/w).

`snap=False` keeps the older hardware-depth path (D32 depth test, no snap) for
experiments only.

## Measured parity (ws-2, GPU 0)
**Real world**: de_inferno world pack (8,412,460 vertices, 8,415,971 triangles); camera
`p0_ego.camera.json` rows 0..7, view/proj exactly as `stages/06_part.py:1355-1394`
(hfov 106.2602°, near 0.05, far 800, 960x540, B=8).

| metric | cudaraster-exact (now) | before (hardware depth) |
|---|---|---|
| identical triangle id, covered px | **100 %** (0 of 4,147,199 differ) | 99.9544 % (1892 differ) |
| coverage agreement | **exact** (0 mismatches) | 1 px |
| whole output (u, v, z/w, id) | **bit-identical** (`np.array_equal`) | max \|duv\| 1.2e-7, max \|dz\| 9e-4 |
| vkr, 8 frames | raster 4.31 + resolve 0.035 ms = **0.54 ms/frame** | 0.76 ms/frame |
| nvdiffrast, 8 frames | 3.73 ms/frame (wall clock, synchronised) | |

**Synthetic** (270x480, `test_raster_parity_*`, plus `val/adversarial.py`). All rows are
now bit-identical to nvdiffrast, with 0 coverage mismatches and max |duv| = max |dz| = 0.

| case | now | before |
|---|---|---|
| isolated sub-pixel tris in frustum (B=50) | 100 % | 100 % |
| jittered grid mesh, B=2 | 100 % | 99.994 % |
| 300 large interpenetrating tris in frustum | 100 % | 99.94 % |
| 300 large tris, xy+z clipped | 100 % | 99.92 % |
| 20k small interpenetrating tris, z clipped | 100 % | 99.21 % |
| 200k sub-pixel tris, z clipped | 100 % | 96.4 % |
| vertices behind camera (w < 0) | 100 % | 98.9 % |
| coplanar reversed-winding pairs | 100 % | 48 % |
| coplanar duplicates, all 6 vertex orders | 100 % | 18 % |
| near-plane-heavy big tris (w in [-1, 3]) | 100 % | 99.64 % |
| huge interpenetrating tris (20x screen) | 100 % | 99.95 % |

**End to end** (`--backend vulkan --vk-check`, production argv, ticks 530-546;
`tools/e2e_run.sh`):

| window | gate | PSNR now | PSNR before | rast_o/k/b vs torch |
|---|---|---|---|---|
| ego | 8/8 | 98.3-103.1 | 62.8-69.4 | identical |
| gow | 8/8 | 95.6-98.0 | 62.5-71.0 | identical |
| sm64 | 8/8 | 95.1-100.5 | 61.2-70.0 | identical |
| ac | 8/8 | 95.7-97.5 | 63.0-66.9 | identical |
| surf_fam | **4/4** (f0 failed before) | 98.3-110.0 | 45.5-61.0 | identical |

The frames now differ by at most 1 code value (0 % of pixels over 4/255). What remains is
torch's float64 promotion through `RIPPLE` (weather), documented in KERNELS.md.

**Speed**: p0_ego ticks 0..886, batch 24, video only:
- 71 fps pure-render, 67 end to end (was 72 / 68). The run is host-bound.
- GPU raster is 0.316 ms/frame for about 3.1 calls/frame (opaque, mask and blend
  classes), down from 0.42 ms/frame. Resolve is 0.042 ms/frame.
- The main draw re-runs triangle setup in each of a triangle's 3 vertex invocations
  (non-indexed pulling). It is still cheaper than the old depth-attachment path.

**`div_rn` special operands** (`shaders/common/fmath.glsl`): the FMA correction step
turned `x/0` into NaN where CUDA's `div.rn` gives ±inf. On one zero-area blend pixel
(ac view) torch saturated the infinite barycentric to 1 and vkr produced 0. `div_rn`
now returns the plain quotient when the corrected one is NaN but the quotient is not.
Every validation suite is unchanged: test_core 23, val_geom 9, val_light 4, val_surf 6,
val_players 21, parity_tools 12, e2e 4, all passing.

## vkr_render `--cams-per-pass N` (multi-camera passes) and device player placement

`vkr_render BUNDLE --cams-per-pass N` renders N one-frame chunks -- from any
session agents; a group is the same call rank of every agent, i.e. the same
tick range seen by every camera -- as ONE pass: per-layer face lists
concatenated (GPU cull per call, `cull_calls`, or the exported ranges), one
ranged cudaraster raster (`CmdList::rasterize_ranged`: one draw per layer,
`raster_clip` ranged mode), every kernel dispatched once over N frames, then the
batch-post passes (playermodels, b3 blur) per call as before. Needs a
`--lod-per-frame` bundle; refuses `--aov-dump` (use N = 1).
Per-chunk torch semantics stay per layer: sky gemm order from the original chunk
size, vertexlit scroll time per frame (flag 2048), s3lp `emis` existence per
frame (`fam_pix_any` per-frame + `frame_select.comp`), water loop counts and the
uncovered-pixel fallback face per layer. Triangle ids are decoded with
`common/tid.glsl` (`vkr_tid`: equals `int(w)` up to 2^24, exact beyond), so a pass
may exceed 2^24 faces (bound 2^30).
Player vertices are placed on the device (`pm_place.comp`) from pose stacks
uploaded once per bundle; `VKR_PM_HOST_PLACE=1` keeps the host reference.

Exactness (`tests/test_native_batch.py`, `tools/batch_invariance.sh`): N = 2, 4,
8, 16 byte-identical to N = 1 on `inferno_p0_ego_prodw4` (1 agent) and
`sess2_ego` (2 agents, layers of both agents mixed in one 16-layer pass,
47 M faces); GPU cull verified (`VKR_CULL_VERIFY=1`: 0 mismatches); device
placement bit-identical to host (`pm_posw_*`, 4.2 M values).

Throughput (`tools/batch_bench.sh`, ws-2 GPU 0 with an idle co-tenant holding
12.5 GB; video off; 10-agent ego session of replay 0, 600 frames x 3 repeats;
bundle `sess10s_ego` is BENCHMARK-ONLY, see its BENCHMARK_ONLY.txt):

| N | fps | GPU ms/frame | host record ms/frame | VRAM MiB |
|---|---|---|---|---|
| 1 | 418.7 | 1.949 | 0.372 | 6358 |
| 2 | 449.0 | 1.819 | 0.176 | 7218 |
| 5 | 447.0 | 1.883 | 0.112 | 9674 |
| 10 | 434.4 | 1.960 | 0.088 | 13394 |
| 20 | 20.5 | 47.6 | 0.077 | 19621 (+12.5 GB co-tenant: paging) |

The gain is small (+7%): the per-frame GPU work is per-face/per-pixel work
(face_gather ~0.4 ms, world_clip ~0.19 ms, raster ~0.3 ms, probe ~0.2 ms per
frame) that batching does not shrink; one command buffer per call already kept
launch overhead low. VRAM grows ~0.8 GB per layer. N = 2..5 is the sweet spot.
