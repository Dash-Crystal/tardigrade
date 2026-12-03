# vk_render — interface contract for the Vulkan backend

Plan: `--backend vulkan` replaces only `render_window` (stages/80_render_window.py)
inside the existing renderer. All setup, CPU logic, session handling and output stay
in the torch renderer's shared namespace. This file fixes the interfaces so the core,
the kernels and the Python integration can be built in parallel.

## Design rule: mirror the torch pipeline pass by pass
1. **Raster = nvdiffrast semantics.** `Context.rasterize` returns a buffer identical in
   meaning to `nvdiffrast.torch.rasterize(...)[0]`: float32 `(B, H, W, 4)` =
   `(u, v, z/w, triangle_id + 1)`, all zero where no triangle covers the pixel.
   - Barycentrics: `p = u*v0 + v*v1 + (1-u-v)*v2` (nvdiffrast convention — verify
     empirically against nvdiffrast, do not assume).
   - Row 0 is NDC y = -1 (nvdiffrast is bottom-up; the torch renderer flips in
     `_post_chain`, `S/40_post_chain.py` ~:877). Pixel centres at `(i+0.5)/W*2-1`.
   - Clip-space input is OpenGL style (z in [-w, w]); nearest fragment wins.
   - Triangle ids index the triangle buffer passed to that call.
2. **Every later pass is a compute kernel over flat SSBOs** (std430, tightly packed,
   same layout as a contiguous numpy/torch array). One kernel per torch function it
   ports. No sampled images in phase 1–2 (keeps layout == torch tensors, so a kernel
   can be checked against the torch function on the same arrays).
3. **Kernels are checked against the torch functions** on identical inputs (dumped
   AOVs or synthetic arrays) with `vk_render.parity.compare`.

## Layout
```
src/vk_render/
  CMakeLists.txt            # fetches Vulkan-Headers, volk, VMA, glslang, nanobind (no root)
  core/                     # C++20, Vulkan 1.3, headless; builds python module `_vkr`
  shaders/                  # GLSL 460; *.comp kernels, raster.vert/raster.frag
    common/                 # shared GLSL helpers (bilinear_wrap, srgb, ggx, ...)
  vkr/__init__.py           # thin Python wrapper over _vkr (numpy/torch in, numpy out)
  parity.py                 # comparison metrics (below)
  tests/                    # pytest; GPU tests skip when no Vulkan device
```

## Python API (`import vkr`; `stages/81_vk_backend.py` puts `src/vk_render` on `sys.path`)
```python
ctx = vkr.Context(device_index=0)            # picks physical device by index among NVIDIA GPUs
b   = ctx.buffer(np_or_torch_array)          # upload; dtype/shape remembered
b   = ctx.empty(shape, dtype)                # device buffer (float32/int32/uint32/uint8/float16)
arr = b.numpy()                              # download (blocking)
k   = ctx.kernel("gt_direct")                # loads shaders/gt_direct.comp (SPIR-V built by CMake)
k(groups=(gx, gy, gz), buffers=[b0, b1, ...], push=struct_bytes)
                                             # buffers bind to set=0, binding=i in list order
                                             # push constants <= 128 bytes, std430 layout
rast = ctx.rasterize(pos, tri, H, W)         # pos: (B, V, 4) float32 clip coords, tri: (T, 3) int32
                                             # -> buffer (B, H, W, 4) float32, nvdiffrast semantics
ctx.timings()                                # dict of GPU timestamps per kernel/raster, ms
```
- Kernel file header comment MUST cite the torch function and `file:line` it ports.
- Kernels use `local_size_x = 256` (1-D over pixels) unless noted; index = `gl_GlobalInvocationID.x`.
- Constants that the torch code reads from globals (e.g. `SUN_COLOR`, `SKY_LEVEL`) are
  passed via push constants or a small uniform SSBO — never hard-coded unless the torch
  code hard-codes them.

## Parity tooling (`vk_render/parity.py`)
`compare(name, ref, got, mask=None, tol=...) -> dict` with `max_abs`, `p999_abs`,
`mean_abs`, `frac_over_tol`, `psnr` (for [0,1] or uint8 images); `report(rows)` prints a
table. Final-frame gates: PSNR >= 45 dB, <= 0.5% pixels any channel |d| > 4/255,
no connected region > 64 px with |d| > 16/255.

## AOV dumps from the torch backend
`gpu_render.py ... --aov-dump DIR [--aov-frames A:B]` (default off; output-identical when
on) writes `DIR/chunk{c:04d}.npz` (125 named intermediates of `render_window`, e.g.
`rast_o`, `uv_o`, `alb`, `baked`, `direct`, `csm`, `dirocc`, `composed`,
`post_encode_u8`, `post_blur_u8`) plus `DIR/globals.npz`. Authoritative list:
`vk_render/AOVS.md`. Reference dump (Inferno, p0_ego, frames 0–7):
`ws-2:~/tardigrade-render/aov/inferno_p0_ego/`.

Findings that change what "parity" means (measured on that dump):
- `composed = gt_rgb + sun_spec * SUN_COLOR` — the fitted sun specular is still added
  under `--gt-lighting` despite the comment saying it is skipped.
- Final encode truncates (`(x*255).to(uint8)`), it does not round.
- `vk_render_window` must return what `render_window` returns: CUDA `torch.uint8`
  `(B, H, W, 3)`, top row first, after playermodels and b3 blur.
- Pass registry: `VK_PASSES` in `stages/81_vk_backend.py`, each pass `fn(st)` reading and
  writing a per-batch dict keyed by AOV names; the last pass sets `st["frame"]`.

## ws-2 conventions (`ssh user@ws-2.tailnet.dashcrystal.com`)
- Shared, read-only: `~/tardigrade-render/.venv` (py3.12, torch 2.14 cu130, nvdiffrast),
  `content/worlds/de_inferno.*`, `inputs/`, `replays/`, `run.sh` (reference usage).
- Each agent works in its OWN dir `~/tardigrade-render/wt-<name>/` (rsync its worktree
  there); never write into another agent's dir or the shared content.
- CUDA/Vulkan device: use only the GPU index you were assigned.
- CUDA 13.3 at `/usr/local/cuda`; NVIDIA Vulkan ICD at `/etc/vulkan/icd.d/nvidia_icd.json`;
  cmake, g++, ninja present; no root.
