# vk_render — Vulkan backend for the CS2 match renderer

The torch renderer (`src/counter_strike_render/gpu_render.py`, PyTorch + nvdiffrast)
ported to Vulkan compute + raster, **output-equivalent** to it (production frames
match to within 1 code value). Two ways to run it:

| path | what runs per frame | when to use |
|---|---|---|
| `gpu_render.py ... --backend vulkan` | Python drives `vkr` kernels | development, `--vk-check` parity runs |
| **native**: `--export-bundle DIR` then `vkr_render DIR` | C++ only (no Python per frame) | production |

Docs: `CONTRACT.md` (interfaces, bundle format), `BUILD.md` (build, measured
numbers, nvdiffrast conventions), `KERNELS.md` (every kernel and its torch source),
`AOVS.md` (named intermediates), `REFERENCE_DUMPS.md` (torch reference dumps).

## Build (ws-2; no root)
See `BUILD.md`. Produces `build/python/vkr` (Python module) and `build/bin/vkr_render`.

## Run the native path end to end
Same argv as a torch render, plus `--export-bundle`; then `vkr_render` writes the
same output files (single `--out PATH`, or `--session-out DIR/<agent id>.mp4`):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0   # same GPU index as vkr's --device
python src/counter_strike_render/gpu_render.py <usual argv> --export-bundle /tmp/b
src/vk_render/build/bin/vkr_render /tmp/b --device 0        # [--png-dir D] [--aov-dump D] [--no-video]
rm -rf /tmp/b                                               # ~4.5 GiB, mostly world static
```

From the tooling:
- `scripts/cs_match_three_view_videos.py render`: `RENDER_BACKEND=native` (default
  `torch`); `VKR_RENDER` overrides the node path of `vkr_render`.
- `scripts/cs_render_service.py`: profile key `"renderer_backend": "native"`
  (closed table in `src/variant_config.py`; absent = torch). Backend:
  `vk_render/native_backend.py::render_session(argv, cwd)`; env `VKR_RENDER`,
  `VKR_DEVICE`, `VKR_BUNDLE_DIR`, `VKR_KEEP_BUNDLE`.

## What is validated (production config on de_inferno)
- Raster: bit-identical to nvdiffrast (cudaraster depth planes, tie rule, clipper).
- Every world pass, players and weapons: bit-exact vs torch on torch inputs; end to
  end ≤ 1 code from torch on the post-fix references (`_prodw2`, REFERENCE_DUMPS.md).
- `vkr_render` vs the Python-driven Vulkan path: all 83 shared AOVs bit-identical.
- Full match (replay 0, 10 players × 4 views): see "Full-match results" below.
- Not validated: other maps' families beyond the Inferno windows, `--viewmodel`,
  supersampling, rain (all refused or off in production).

## Torch behaviour the port reproduces (parity target = torch as it is)
After the renderer fixes (`FIXES.md`: RIPPLE float32, per-frame sky, G-buffer,
player colour space/clips, two-part weapons) the remaining deliberate quirks are:
- dirocc's `AOPROXY_SET` comes from `cs2filt_reachability_selftest`'s synthetic
  scene (13_part.py:123), not the map.
- The legacy sun specular is added on top of `gt_compose` despite the comment.
- No sun shadowing on players (`FIXES.md` 4c: the world CSM is built from the
  wrong side for them).
- Water on Inferno is drawn by the opaque pass (water_fancy never reaches a pixel).
- Final encode truncates (`(x*255).to(uint8)`), then the 5-tap horizontal blur.

## Full-match results (replay 0, ego view, ws-2 GPU 0, batch 24, production argv)
Code: torch side and native side both from vk-phase6 at 7a5bddc/40c56dc (post FIXES
#1-#5; before FIXES #6/#7 and the decoded Inferno family table -- the native export
pins `--fam-side` to the pre-15:23 file the torch run loaded, sha1 6684b1c0a044).

| | frames | wall | fps | peak VRAM |
|---|---|---|---|---|
| torch, 10 agents (`--png-every 64`, ~1 % cost) | 40,613 | 1:53:41 | 6.0 | 31.3 GB |
| native export (p0+p1 full length) | 6,035 | 6:01 | 16.7 | 22.5 GB |
| native `vkr_render` (same bundle, libx264) | 6,035 | 0:14.8 | **422** | 9.8 GB |
| native end to end (export + render) | 6,035 | 6:16 | 16.0 | |

- Exact frames: 95 sampled frames (every 64th, both agents, HUD masked) all pass the
  gate, max |d| 1, 0 px > 1 code (`tools/fullmatch_compare.py`).
- Decoded videos: torch-decoded vs native-decoded median 53.6 dB (p0) / 99 dB (p1),
  offset 0 always best (no misalignment); each side vs its own frames is 36-40 dB
  (libx264 crf 23 + yuv420p), so frame-gate thresholds do not apply to decoded mp4s.
- Bottleneck is now the export walk (Python per-frame decisions + CPU skinning,
  ~17 fps): a full 10-agent ego export projects to ~39 min (+ ~1.6 min render) vs
  torch's 114 min, ~2.8x end to end. The bundle stores every unique skinned pose
  (30,222 for 2 agents -> 15 GB; ~100 GB projected for 10 agents): exporting bone
  palettes and skinning on the GPU is the next step for production use.
- All 10 agents x 4 views natively was not completed: on the shared node the native
  export was OOMed by other jobs on the same GPU and, once, terminated by an external
  SIGTERM after 39.5 min (logged in `wt-phase6/fm/log/`).
