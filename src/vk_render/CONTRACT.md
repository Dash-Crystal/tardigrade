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

## Native driver (`vkr_render`, C++): no Python per frame
Decision (user, 2026-12-03): the per-frame loop moves from Python to C++ (not Rust).
Python keeps one-time setup AND every per-frame *decision* (so parity with torch
stays by construction); C++ does all per-frame GPU work and encoding.

### Scene bundle (written by `src/vk_render/export_bundle.py`, read by `vkr_render`)
A directory:
- `manifest.json` — schema `vkr/scene-bundle/v1`; width, height, fps, frame count,
  output spec (single `out` mp4 or session agents `[{id, path, frames:[a,b)}]`), encoder
  argv, resolved flag values the passes read (`args.*`), the ordered pass list with
  each kernel's push-constant values (or the formula inputs) exactly as the Python pass
  modules compute them, and a table of every array file below (name, dtype, shape).
- `static/*.npy` — arrays uploaded once (world vertex attrs, LOD index buffers per
  level, cluster tables, texture pages, material/family tables, lightmaps, probes, CSM
  depth + matrices, DFG LUT, sky cube, player bundles' unique skinned poses, ...).
  Plain `.npy` (little-endian, C-contiguous) so C++ can mmap them; int64 → int32.
- `frames/*.npy` — per-frame records stacked over frames: mvp, inv(mvp) for the sky
  (incl. the torch `SKY_MVP[:B]` quirk), eye, fwd, tsec, visible-cluster/LOD selection
  as index ranges into the static LOD buffers, player instances (pose id, transform,
  team bundle, weapon), HUD state.
Rule: anything the Python pass modules compute per frame on the CPU is either exported
here or ported to C++ with a parity test against the Python value.

#### Bundle v1 as implemented (`--export-bundle DIR`, stages/82_vk_export.py)
`gpu_render.py <render argv> --export-bundle DIR` runs setup AND `90_selftests`
(stage 82 sits after it in ORDER, just before `90_selftestsb`), then the REAL torch
warm-up render (rows `[0, batch)`, discarded as in a real run: it advances `pm_script`
and builds lazily-made globals), then walks the batch schedule
of 90_selftestsb (session agent clamping, `--lod-per-frame` inner chunks) calling the
same decision code in the same order, writes the bundle and exits 0. Without the flag
nothing in stage 82 executes. Reader: `export_bundle.load_bundle(dir)`.
Two facts the exporter must reproduce (both were bundle bugs, fixed in vk-phase6):
- `AOPROXY_SET` (dirocc's proxy set) is cached by the FIRST `_aoproxy_set_for` call,
  which in torch is `cs2filt_reachability_selftest` (13_part.py:123, run by
  90_selftests) on its SYNTHETIC scene -- not the warm-up render. A torch quirk,
  reproduced as-is; exporting before 90_selftests gave a different set (dirocc ~50 %
  of pixels off).
- Pass modules can ADD registry entries at `register()` time (passes_surf: `sfam`
  after `weather`). They declare it as a module-level `INSERT_AFTER = {...}` literal;
  the exporter applies it (`export_bundle.pipeline_order`) because under
  `--backend torch` no `register()` runs. vkr_render refuses a manifest with
  `weather` but no `sfam`.
Addition to the layout above: a third group `sched/` holds the ragged tables.
- `frames/` (leading dim F = rendered rows, schedule order): `row tick call chunk
  empty agent fidx pad mvp eye fwd tsec sky_mvp sky_inv flash pm_inst_begin
  pm_inst_count hud_px_begin hud_px_count hud_color`. `sky_inv` is torch's own CUDA
  `linalg.inv(SKY_MVP[:Bc])` (the frame-0 sky quirk). `empty`=1: torch emits a BLACK
  frame (no sky, no post chain) and +inf depth for that chunk.
- `sched/calls (n,6)` [row_begin, n, chunk_begin, chunk_count, draw_begin,
  draw_count]; `sched/chunks (n,8)` [call, row0, row1, range_begin, range_count,
  empty, n_visible_clusters, n_faces]; `sched/chunk_t` f64 vertex/uv-stage time;
  `sched/chunk_eye (n,3)` f32 = torch's `eye[c0:c1].mean(0)` per chunk (the LOD eye);
  the culling / LOD / face-order DECISION is made by the renderer on the GPU from
  `frames/mvp` + `sched/chunk_eye` + the static cluster tables (`cull_lod.comp`,
  `cull_expand.comp`; manifest `cull.decided_on = "gpu"`), so a bundle carries camera
  rows, not per-camera face lists. Only with `--export-vis-ranges` (verification):
  `sched/vis_ranges (R,2)` [face_begin, count] into the level-concatenated
  `static/LOD_*` face tables (`static/LOD_FACE0` = level offsets) — concatenated in
  order they ARE render_window's `sub_faces` (faces keep GLOBAL vertex ids; torch's
  per-chunk `unique` compaction changes no raster value) — and `chunks.range_*`;
  without it those two columns are 0. `chunks.empty / n_visible_clusters / n_faces`
  are always recorded (cheap cross-check: vkr_render compares its GPU decision with
  them at start-up);
  `sched/pm_draws (D,4)` [call, kind 0 team/1 weapon, bundle, nslots] in torch draw
  order; `sched/pm_inst_i (I,6)` [frame, draw, slot, pose, ent_j, team];
  `sched/pm_inst_f (I,5)` [cos, sin, x, y, z] f32; `sched/hud_px (P,2)` [y, x]
  painted with `frames/hud_color` (session sink only).
- Players, `players.mode == "gpu-skin"` (default): NO skinned poses are stored.
  `static/pm.<kind>.<name>.pose_*` holds only pose 0 (team bind / weapon zeros);
  `pm_inst_i[:,3]` = anim id + 1 (0 = that base pose). `players.anims`: per unique
  (clip, t) the local bones torch sampled (`anim_t/anim_q` f32 at `anim_off`,
  `anim_clip`), per clip its parents and socket tracks (`clip_sock`: wpn,
  wpnHand_L, wpnHand_R); per bundle `anim`: `loc`, `nrm_src`/`tan_src` (source
  axes), team skin `index/weight/dead`, `bind_t/bind_q`, `maps` (palette join per
  clip), weapon `part` + `root_bind` + `sockets`. vkr_render composes, builds the
  palette (native/anim_core.hpp) and skins on the GPU (shaders/pm_skin.comp, f64)
  -- bit-equal to pm_pose_arrays / pm_weapon_geom (BUILD.md "GPU skinning"). The
  t of each anim is the t torch's pose / socket caches would pose at (the exporter
  simulates both caches from PM_POSE_T / PM_WPN_T).
- Players, `--export-pose-stacks` (`players.mode == "pose-stacks"`, verification):
  `static/pm.<kind>.<name>.pose_{pos,nrm,tan}` (P, nv, 3) = every UNIQUE
  skinned pose (pose 0 = bind / zeros), plus `.tri .uv .mat_of_tri .page<mi>.<slot>`.
  Placed vertices = `export_bundle.player_vertices` (float32, no FMA:
  `r0=a2*s+a0*c; r2=a2*c-a0*s; pos=((r0+y)*S,(a1+z)*S,(r2+x)*S)`), bit-equal to
  `pm_place_batch` (checked during export, `selfcheck`).
- `manifest.globals`: every namespace key the pass modules read (scanned from their
  source; a module may declare `NS_READS`/`ARGS_READS` tuples), as a value tree
  (`array`/`scalar`/`list`/`dict`/`callable`/null = absent in this run);
  `decisions`: keys replaced by records; `passes`: VK_PASSES order + owning module +
  its reads; `push_constants`: values that are pure functions of run constants
  (sky_pass, playermodels shade); `gaps`: what this run needs that is not exported.

### `vkr_render` CLI
`vkr_render BUNDLE_DIR [--device N] [--frames A:B] [--aov-dump DIR] [--png-dir DIR]`
Writes the mp4(s) named in the manifest. `--aov-dump` writes the same AOV names as the
torch dump (`AOVS.md`) so `parity.py` compares C++ ↔ torch directly. Records many frames
per command buffer, keeps >= 2 batches in flight, pipes frames to ffmpeg from a
background thread. Shares shaders and `core/` with the Python module (one library, two
front ends: `_vkr` for Python, `vkr_render` executable).

#### `vkr_render` as implemented (branch `vk-native`)
```
build/bin/vkr_render BUNDLE_DIR [--device N] [--frames A:B] [--aov-dump DIR] [--png-dir DIR]
                     [--out PATH | --out-dir DIR] [--no-video] [--slots N] [--repeat K]
                     [--stats-json PATH]
```
- `--frames A:B` are frame indices (frames/ order); whole calls overlapping it are
  rendered, frames outside are not written. `--out` replaces a single output path,
  `--out-dir` re-roots every output (session: one mp4 per agent, `pad` frames
  dropped, `sched/hud_px` painted with `frames/hud_color` when `hud.drawn`).
  `--repeat K` renders the schedule K times and times passes 1..K-1 (pass 0 = warm-up:
  static uploads, pipeline creation). `--slots N` = batches in flight (default 2).
- `--aov-dump DIR` writes `DIR/chunk{call:04d}.npz` (stored ZIP64 `.npz`, `np.load`
  reads it, so `parity.py` / `tools/aov_diff.py` work unchanged) with the AOV names
  of AOVS.md, torch's packing (per-pixel arrays concatenated over inner chunks, last
  write of a name within a chunk wins like the Python `st["aov"]` dict, `frame0` =
  first row, `world_rows`, `chunk`). Geometry AOVs (tri_*, clip) are not written:
  faces keep GLOBAL vertex ids. Extra names: `nmap ref_rough n_geo_raw wpos_o
  alb_b_fx alb_b_fam pm_cnt_<team> pm_posw_<team>`.
- Code: `core/` = `vkr_core` static library (Context, Buffer with `Mem::{Device,
  Upload, Readback}`, `CmdList` = explicit command list: one command buffer + fence
  + timestamp pool, many dispatches/rasters, submit/wait; shared recorders
  `record_dispatch`/`record_raster` used by the immediate Python path too).
  `native/`: `bundle.*` (manifest + mmapped .npy, value-tree globals), `npy.*`
  (npy reader, npz writer), `renderer.*` (persistent scratch pool, per-slot upload
  ring + readback, AOV capture), `passes_{frame,geom,surf,light,players}.cpp`
  (one function per Python pass, same kernels / buffer order / push packing /
  dispatch sizes), `output.*` (ffmpeg + PNG writer thread), `main.cpp` (call loop).
- Per-frame host DECISIONS of the Python passes moved to the device (exact, no
  per-frame download): fam_pix (`fam_pix_any.comp`), simple/s3lp `any` gates (gated
  per pixel in simple_dispatch, so 1 is exact; `emis` existence = device flag,
  post_chain_tail evaluated with and without it + `pm_select.comp`), water loop
  counts (`water_counts.comp` + `water_counts_fin.comp` -> `water_fancy_shade`
  `pass_id` bit1 reads them from the frame buffer tail), playermodel `any_pm`
  (pm_composite with any_pm 0/1 + `pm_select.comp`), per-class face lists
  (`range_ids.comp` over a run-length index of LOD_MODE, `face_gather.comp`
  for every LOD_* table incl. a once-built `LOD_FAM = MAT_FAM[LOD_MATID]`).
- Player vertices: `export_bundle.player_vertices` in C++ (`-ffp-contract=off`).
