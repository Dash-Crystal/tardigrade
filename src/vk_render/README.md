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

## Full-match results
(filled in from the phase-6 run; see below)
