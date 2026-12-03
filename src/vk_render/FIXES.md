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
