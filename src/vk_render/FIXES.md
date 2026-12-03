# Renderer fixes (approved 2026-12-03: "fix all 5")

Each fix changes the TORCH renderer (the reference) first, then the Vulkan
passes (`src/vk_render/passes_*.py` + shaders), the native driver
(`src/vk_render/native/`) and the exporter where they reproduced the old
behaviour. One commit per fix.

## 1. RIPPLE float64 promoted the lighting tail to float64

**Wrong.** The procedural weather-ripple stand-in (`stages/45_sky.py`, offset 116)
is built in numpy float64 (`meshgrid` + division) and was uploaded without a
dtype, so `RIPPLE` was a float64 tensor. Through `weather_wet` it made wet
`alb`/`rough` float64, and from there every lighting term, `composed`, `hdr`
and `encoded` was evaluated in double. The AOV dumps cast it back to float32,
which hid it; it was the only residual left between Vulkan and torch
(KERNELS.md "Torch's own float64 promotion").

**Changed.**
- torch: `RIPPLE = torch.tensor(..., dtype=torch.float32)` (both the file and the
  procedural branch).
- `tone_encode`: the exact float64 LUT (built to reproduce the double tail) is
  no longer used; the kernel's float32 path now calls `powf_cuda` (libdevice
  `__nv_powf` port) with the float32 exponent, which is torch's arithmetic for
  `rgb.clamp(0, 1) ** (1 / 2.2)` on a float32 CUDA tensor (Python and native).
- `post_chain_tail.comp`: once torch's tail was float32 the remaining 1-ulp
  `composed` mismatch was isolated by recomputing torch's expression from the
  dumped inputs (exact) and emulating candidate driver rewrites: the NVIDIA
  driver re-associates `f * q * ndl` (vec·scalar·scalar) to `f * (q * ndl)`
  despite `precise`. Fixed with `vmul_t` (the surface agent's helper), and the
  `rgb + spec * SUN_COLOR` product is rounded explicitly before the add.

**Effect.** torch frames change by 1 code on ~0.001% of pixels (ego prod window).
Vulkan world path vs torch: `post_encode_u8` (everything before players) is now
**bit-identical** (was ≤1 code); `composed`, `hdr`, `encoded` exact.

## 2. Sky drew the batch's first camera under `--lod-per-frame`

**Wrong.** `render_window` set `SKY_MVP = mvp` for the whole batch, and
`_post_chain` takes `SKY_MVP[:B_chunk]`. Under `--lod-per-frame` every inner
chunk is one frame, so every frame of a batch drew frame 0's sky (production
batch 24: the sky lagged the camera by up to 23 frames). The Vulkan passes, the
native driver and the exporter all reproduced the quirk for parity.

**Changed.** torch: `SKY_MVP = mvp[c0:c1]` at the top of each chunk
(`80_render_window.py`), so `_post_chain` gets the chunk's own cameras; without
`--lod-per-frame` one chunk is the whole batch, so that path is unchanged.
Vulkan Python (`passes_geom.pass_sky_pass` uses the chunk's `st["mvp"]`, inverse
on the chunk's batch, `gemm` when it is one frame), native
(`passes_geom.cpp`, `tb = st.B`), exporter (`frames/sky_inv` = torch inverse of
`mvp[c0:c1]`; manifest notes updated); `st["sky_mvp"]` removed.

**Effect.** Measured with `--batch 8 --vk-check` (ego prod window): torch's
`sky` for frames 4–7 (camera moving) now differs from frame 0's by up to 1.55
(mean 0.03–0.18 linear) where before all 8 were identical; Vulkan `sky` is
bit-identical to torch. This window shows no sky pixels on screen, so final
frames are unchanged here; any view with visible sky changes on every
non-first frame of a batch.

## 3. G-buffer pack raised on every batch under `--lod-per-frame`

**Wrong.** The `--dgb-gbuffer` step (on by default) packs albedo/normal/depth/
lighting-terms after the chunk loop, but read `depth`, which is chunk-local: the
LAST chunk's. Under `--lod-per-frame` that is one frame against `frame`'s B, so
`torch.cat` raised `Sizes of tensors must match ... Expected size B but got size
1` on every batch; it was caught and logged, so no output was affected but the
G-buffer was never built in production.

**Changed.** `render_window` collects each chunk's `depth` in `douts` (beside
`zouts`), with empty-view chunks recorded by frame count and materialised as
`FAR` (the value an uncovered pixel's depth is initialised to) — the same
convention `zouts`/`zbuf_all` already use. The pack concatenates them.

**Output / Vulkan.** The packed G-buffer is carried, not consumed: its only
reader is the reach counter (`GBUF_STATE["packed"]`). Rendered frames are
byte-identical before/after (8/8, `--batch 8`). The Vulkan backend replaces
`render_window` and has nothing to mirror.

**Effect.** `gbuffer=53913600` packed values for an 8-frame batch (was RAISED).
