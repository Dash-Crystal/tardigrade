#!/usr/bin/env python3
"""Exposure, the Hable curve, and the sRGB transfer function.

WHAT REPLACED `--pre-exposure` — AND THE CORRECTION THE SHADER FORCED
----------------------------------------------------------------------
`--pre-exposure` was a FITTED scalar (2.05, and 2.2 in older scripts) whose
job was to put our arbitrary lighting units on the tonemap curve's scale.
POSTPROCESS_FINDINGS.md:135-141 flags it as such and asserts "The scene
exposure multiply is not in this shader — only a hardcoded x2.8 on the
tonemap input". **That assertion is WRONG, and the extracted shader says
so.** cs2_post_process_ps.glsl:50-51 is:

    float _5099 = _4459._m0 * _4349._m0;     // THE scene exposure
    vec3  _9407 = _10875.xyz * _5099;        // applied to the scene fetch

A per-view scalar times a post-parameter scalar, applied to the scene
colour at :51 and to the bloom at :104 — a real exposure multiply, in this
shader, exactly where the fitted flag was standing in. The 2.8 at :67 is a
SEPARATE, later term (`min(rgb * 2.8, vec3(_4349._m7))`), and treating it
as the exposure conflates two multiplies that sit on opposite sides of the
bloom composite. Both are implemented, separately.

THE THREE EXPOSURES ARE DIFFERENT THINGS AND ALL THREE ARE HERE
----------------------------------------------------------------
1. The SCENE EXPOSURE, `_4459._m0 * _4349._m0` (:50), applied before the
   bloom composite. :func:`scene_exposure`.
2. The SHADER's fixed pre-curve gain `TM_PRESCALE = 2.8` with its
   `min(rgb * 2.8, vec3(_4349._m7))` clamp (:67), applied after it.
3. The `post_processing_volume` entity's AUTO-EXPOSURE band —
   enableexposure true, minexposure 0.8, maxexposure 1.1, speed up/down
   1.0, fadetime 1.5 (gpu_render.py:1855-1862, decoded from the map). This
   is a temporal adaptation computed on the CPU and is one of the two
   factors of (1); :func:`adapt_exposure` is the recurrence and
   :func:`exposure_gain` its clamped output.

The fitted flag is not deprecated-with-a-warning; it is deleted, per the
standing rule that a validated replacement means the old config goes rather
than becoming an env gate.

THE HABLE COEFFICIENTS ARE UNIFORMS, NOT LITERALS, AND THEY MATCH
------------------------------------------------------------------
The curve at :68-69 reads its coefficients from the `_4349` block rather
than baking them, and the mapping onto Hable's A..F is exact:

    _21494 = x * _m1
    F(x) = ((x*(_21494 + _m3*_m2) + _m4*_m5)
          / (x*(_21494 + _m2)     + _m4*_m6)) - _m5/_m6) * _m8

  => A=_m1, B=_m2, C=_m3, D=_m4, E=_m5, F=_m6, _m7 = the clamp ceiling,
     _m8 = the white-point normaliser 1/F(W).

Substituting the .vpost's decoded values (.15/.5/.1/.2/.02/.3, W=4.0)
gives the constants below. Two independent sources — the shader's
structure and the map's parameter block — agree on the same seven numbers.

The auto-exposure was previously measured as a no-op — the clamp saturates
on all 48 frames (POSTPROCESS_FINDINGS.md:46-63). That is a statement about
our linear units against a corpus, not about the computation, so it is not
a reason to omit the term. It IS a reason to print the saturation fraction
at runtime, which :func:`exposure_report` does: a term pinned at a clamp
bound on every frame is data, not a silent pass-through.

CONSTANT PROVENANCE
-------------------
Every constant below is READ. The Hable coefficients and white point come
from `de_inferno_prefab.vpost`'s tonemap block, transcribed at
gpu_render.py:1863-1872 and POSTPROCESS_FINDINGS.md:10-12; the sRGB
constants are the shader's own (exponent 0.41666666 = 1/2.4, NOT 1/2.2);
the 2.8 and the white-point normalisation by a CPU-side `m8 = 1/F(W)` are
read from `post_process_vulkan_50_ps`.
"""
from __future__ import annotations

from ._backend import (clip, is_array as _is_array, maximum, minimum,
                       scalar_like as _scalar_like, where)

# -- de_inferno_prefab.vpost, m_bHasTonemapParams block --------------------
# The vpost's field names map 1:1 onto Hable/Uncharted-2's A..F,W.
TM_A = 0.15   # m_flShoulderStrength
TM_B = 0.50   # m_flLinearStrength
TM_C = 0.10   # m_flLinearAngle
TM_D = 0.20   # m_flToeStrength
TM_E = 0.02   # m_flToeNum
TM_F = 0.30   # m_flToeDenom
TM_WHITE_POINT = 4.0   # m_flWhitePoint -- NOT the usual 11.2
TM_EXPOSURE_BIAS = 0.0  # all three ExposureBias fields are 0.0

# -- post_process_vulkan_50_ps ---------------------------------------------
# The shader's own hardcoded gain into the curve, and the clamp that
# follows it. This is the term `--pre-exposure` was standing in for.
TM_PRESCALE = 2.8

# -- post_processing_volume (hammerUniqueId 13885), decoded from the map ----
AE_MIN = 0.8
AE_MAX = 1.1
AE_SPEED_UP = 1.0
AE_SPEED_DOWN = 1.0
AE_FADE_TIME = 1.5

# -- CTonemapSystem, READ OUT of libscenesystem.so (CS2 build 2000880) -----
# Ghidra addresses (image base 0x100000; subtract it for ELF vaddrs).
# Constructor FUN_004957d0, effective-parameter resolve FUN_004955b0,
# per-frame update FUN_004958e0 (vtable slot 0 is FUN_00495e40, which
# re-resolves the parameters then runs the same update); measured-luminance
# setter = vtable slot 8 at 0x00495330 (`xchg %eax, 0x4c(%rdi)`).
#
# target   = AE_KEY / L                     (FUN_004958e0: DAT_00293510)
# smoothed = sum(w_i * target_{t-i}) / sum(w), the last 10 targets
# E_band   = clamp(smoothed, min, max)      (min/max resolved below)
# E        = E_band * scale (if scale > 0)  (object +0x90, default 1.0)
# then adapted in log2 space toward E at the up/down rates, and blended
# through a fade; the result is the per-view g_flToneMapScalarLinear that
# post_process_vulkan_50_ps reads as _4459._m0 (per-view CB offset 288).
AE_KEY = 0.18000000715255737            # float32 of 0.18, DAT_00293510
AE_HISTORY_WEIGHTS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
# ^ DAT_0028fdb0.. / DAT_00291640.. / DAT_00292740, in ring order; see FIXES #10
# Engine defaults used when neither a mat_tonemap_force_* convar nor the
# post_processing_volume sets a value (constructor, DAT_0028fbf0 /
# DAT_002925e0). gameinfo.gi may override the two band defaults through
# Engine2/RenderingPipeline Tonemapping_DefaultAutoExposureMin/Max; CS2's
# gameinfo.gi does not.
AE_DEFAULT_MIN = 0.25
AE_DEFAULT_MAX = 8.0
# Resolution order for the band (FUN_004955b0): force convar if >= 0, else
# the volume's value if >= 0, else the default; max = max(min, max). With
# mat_tonemap_uncap_exposure the band is (0, 100). On de_inferno the volume
# sets 0.8 / 1.1, so E is in [0.8, 1.1] for ANY measured luminance.
# The mat_tonemap_force_percent_target / _percent_bright_pixels /
# _average_lum_min / _rate / _log_lum_min / _log_lum_max /
# _accelerate_exposure_down convars are registered but have NO readers in
# this build (legacy). How L is reduced from the 256-bin log2 histogram
# (histogram_cs_vulkan_50_cs) is NOT recovered: its caller reaches the
# setter through a virtual call from libclient.so.

# -- display gamma: post_process_vulkan_50_ps's last step ------------------
# rgb = pow(rgb, _5618._m3 * 0.454545...); _5618._m3 is r_fullscreen_gamma,
# registered in librendersystem*.so with default 0x400ccccd = 2.2, so the
# step is the identity unless the user moved the brightness setting. The
# GT capture manifest records no gamma, i.e. the default.
DISPLAY_GAMMA_DEFAULT = 2.200000047683716

# -- sRGB transfer function, THE SHADER'S LITERALS, NOT THE IDEAL VALUES ---
# These are transcribed from cs2_post_process_ps.glsl:71-99 exactly as they
# appear, because they are float32 constants and the textbook values are
# not the same numbers:
#
#     1.0/2.4 = 0.4166666666666667   the shader: 0.4166666567325592041015625
#     1.055                          the shader: 1.05499994754791259765625
#     0.055                          the shader: 0.054999999701976776123046875
#
# Using the ideal values measured max|delta| 5.215e-08 against the
# transcription. That is INSIDE the 1e-6 epsilon and it would have passed
# unnoticed -- and it is a difference we introduced by rounding the
# reference to what the constant "means" rather than to what it IS. Same
# rule as the 1e-8 floor removed earlier: the epsilon band is for float and
# reduction order, not for our own edits to the reference.
SRGB_LINEAR_CUTOFF = 0.003130800090730190277099609375
SRGB_LINEAR_SLOPE = 12.9200000762939453125
SRGB_ALPHA = 1.05499994754791259765625
SRGB_OFFSET = 0.054999999701976776123046875
SRGB_EXPONENT = 0.4166666567325592041015625
SRGB_DECODE_CUTOFF = 0.04045

# Rec.709 luminance weights -- the coefficients the exposure meter uses.
LUMA_R, LUMA_G, LUMA_B = 0.2126, 0.7152, 0.0722


# --------------------------------------------------------------------------
# The curve
# --------------------------------------------------------------------------
def hable(x):
    """Uncharted-2 filmic, with the vpost's coefficients.

        F(x) = ((x*(A*x + C*B) + D*E) / (x*(A*x + B) + D*F)) - E/F

    Unnormalised. `x` is linear radiance; the caller divides by F(W)."""
    return ((x * (TM_A * x + TM_C * TM_B) + TM_D * TM_E)
            / (x * (TM_A * x + TM_B) + TM_D * TM_F)) - TM_E / TM_F


def hable_white(white_point: float = TM_WHITE_POINT) -> float:
    """F(W). The shader does not evaluate this inline: it multiplies by a
    CPU-side uniform `m8` which holds 1/F(W). Same number, computed once."""
    return float(hable(white_point))


def tonemap(x, prescale: float = TM_PRESCALE, clamp_max: float = None,
            white_point: float = TM_WHITE_POINT):
    """The shader's full tonemap: prescale, optional clamp, curve, divide
    by F(W), saturate.

    `clamp_max` is the shader's `min(rgb * 2.8, m7)`. m7 is a per-frame
    uniform this project has never read; None leaves the clamp out rather
    than substituting a value, so a run cannot silently carry a made-up
    ceiling. Passing a number applies the clamp exactly."""
    x = maximum(x, 0.0)
    x = x * prescale
    if clamp_max is not None:
        x = minimum(x, clamp_max)
    return clip(hable(x) / hable_white(white_point), 0.0, 1.0)


# --------------------------------------------------------------------------
# Exposure
# --------------------------------------------------------------------------
def scene_exposure(view_exposure: float, post_exposure: float) -> float:
    """cs2_post_process_ps.glsl:50 -- `_4459._m0 * _4349._m0`.

    The scene exposure is a PRODUCT of two uniforms: a per-view scalar
    (the auto-exposure controller's output) and a post-parameter scalar.
    Kept as two arguments rather than one because they come from different
    places and only one of them adapts over time; collapsing them is how a
    fitted single scalar got here in the first place."""
    return view_exposure * post_exposure


def luminance(rgb):
    """Rec.709 relative luminance of a (..., 3) linear array."""
    return (rgb[..., 0] * LUMA_R + rgb[..., 1] * LUMA_G
            + rgb[..., 2] * LUMA_B)


def exposure_gain(avg_luminance, key: float,
                  lo: float = AE_MIN, hi: float = AE_MAX):
    """The entity's exposure, clamped to its own band.

    `key` is the controller's target luminance; the engine's is AE_KEY
    (0.18). It stays a required argument because the engine's L (how it
    reduces its histogram) is unread -- see EXPOSURE_KEY_UNREAD -- so a key
    paired with our own mean-luminance L is not the engine's computation."""
    return clip(key / maximum(avg_luminance, 1e-5), lo, hi)


EXPOSURE_KEY_UNREAD = (
    "The controller's key IS read now: AE_KEY = 0.18 (CTonemapSystem, "
    "libscenesystem.so FUN_004958e0, DAT_00293510). What is still unread is "
    "how the engine reduces the 256-bin log2 luminance histogram to the L "
    "it divides by (the setter is vtable slot 8, called from libclient.so "
    "through a virtual call). Whatever L is, E is clamped to the volume's "
    "band, [0.8, 1.1] on de_inferno -- so no in-band exposure can be the "
    "0.4425 the GT corpus fits (FIXES.md #10): that gap is in the scene "
    "radiance, not in the exposure.")


def adapt_exposure(prev, target, dt: float,
                   speed_up: float = AE_SPEED_UP,
                   speed_down: float = AE_SPEED_DOWN,
                   fade_time: float = AE_FADE_TIME):
    """The entity's temporal adaptation toward `target`.

    Exponential approach with separate up/down speeds, as the entity's
    exposurespeedup / exposurespeeddown pair specifies, over `fade_time`
    seconds. Frame-rate independent: the per-step factor is derived from
    dt, so a 64 Hz and a 128 Hz replay of the same demo converge the same
    way rather than at different rates.

    The up and down speeds are separate multipliers on the approach rate,
    which is what the entity's two fields mean: a scene getting brighter and
    one getting darker adapt at independently-set rates. Here both are 1.0,
    so the branches coincide numerically — a property of de_inferno's
    values, not of the code. The branch is written rather than folded away
    so a map with different speeds is expressible.
    """
    import math
    base = 1.0 - math.exp(-dt / max(fade_time, 1e-6))
    up, down = base * speed_up, base * speed_down
    if _is_array(prev) or _is_array(target):
        arr = prev if _is_array(prev) else target
        rate = where(target > prev, _scalar_like(arr, up), _scalar_like(arr, down))
    else:
        rate = up if target > prev else down
    return prev + (target - prev) * clip(rate, 0.0, 1.0)


# --------------------------------------------------------------------------
# The engine's auto-exposure, end to end (FIXES.md #15). Every constant below
# is READ from CS2 build 2000880; nothing is fitted.
# --------------------------------------------------------------------------
# Scene luminance L: two GPU passes of histogram_cs_vulkan_50_cs, driven by
# libclient.so's CHistogramRenderer (vtable 0x4430090; pass names
# "Resolve + Build Luminance Histogram" / "Average Luminance Histogram"):
#   build   (variant r0_m1): per scene pixel, Y = dot(rgb, HIST_LUMA);
#           bin = uint(clamp((log2(max(Y, 0.005)) - HIST_LOG_MIN) * HIST_LOG_SCALE,
#                            0, 1) * 255); atomic count into 256 bins. Every pixel
#           is counted (sample step 1; >1 only on vendor 0x8086).
#   average (variant r0_m2): L = exp2((sum(bin * count) / max(W*H, 1)) * (1/255)
#                                     * HIST_LOG_RANGE + HIST_LOG_MIN)
# The constant buffer is filled at libclient 0x204c2a0..0x204c357: dims (view
# size), then the 8 bytes at 0xafd1a8 = (-8.0, 13.0) and 0x3d9d89d9 = 1/13.
# The single float L is read back by CHistogramReadback (vtable 0x44300c0,
# slot 3 = 0x20363f0) and handed to CTonemapSystem slot 8 (SetLuminance).
HIST_LUMA = (0.2125000059604644775390625, 0.7153999805450439453125,
             0.07209999859333038330078125)
HIST_Y_FLOOR = 0.004999999888241291046142578125
HIST_LOG_MIN = -8.0
HIST_LOG_RANGE = 13.0
HIST_LOG_SCALE = 0.07692307978868484    # 0x3d9d89d9, the float the build pass reads
HIST_INV_255 = 0.0039215688593685626983642578125

# Which post_processing_volume parameters reach CTonemapSystem, and when
# (libclient.so / libserver.so, build 2000880):
#  - the camera services' m_PostProcessingVolumes list (schema offset 296) is
#    filled by the SERVER: non-master volumes on StartTouch (libserver 0xe02690),
#    MASTER volumes for every player on Activate (0xe07850), on their enable
#    input (0xe076a0) and on the game events "player_activate" and
#    "player_respawned" (listener 0xe07ee0). de_inferno's only volume is master,
#    StartDisabled 0, enableexposure 1, so a connected player always has it.
#  - the client (0x173fc10 -> 0x173fa50) makes the last valid list entry the
#    active volume (m_hActivePostProcessingVolume, offset 508); with no
#    env_tonemap_controller (de_inferno has none) it calls 0xe6e120, which, when
#    m_bExposureControl is set, passes {min = m_flMinExposure if > 0 else
#    2^m_flMinLogExposure, max likewise, 2^m_flExposureCompensation,
#    m_flExposureFadeSpeedUp, m_flExposureFadeSpeedDown,
#    m_flTonemapEVSmoothingRange} to CTonemapSystem SetParams (slot 4). Only
#    with NO active volume does it fall back to SetParams(NULL) = the engine
#    defaults (0xdf8ae0).
# de_inferno therefore runs with min 0.8, max 1.1, scale 2^0 = 1 (the key is
# absent; the server constructor zeroes it, libserver 0xe1ac89), rate up 1.0,
# rate down 1.0, smoothing range 0 (absent; zeroed at 0xe1acb4).
AE_SMOOTHING_RANGE = 0.0
AE_INITIAL = 1.0        # constructor: target and current both 1.0 (DAT_0028ff40)


def histogram_luminance(rgb, torch_mod=None):
    """L of one or more frames, exactly as histogram_cs computes it.

    `rgb` is (..., H, W, 3) linear scene radiance (the resolved HDR scene the
    build pass reads, sky included). Returns one L per leading index."""
    if torch_mod is None:
        import torch as torch_mod
    t = torch_mod
    y = (rgb[..., 0] * HIST_LUMA[0] + rgb[..., 1] * HIST_LUMA[1]
         + rgb[..., 2] * HIST_LUMA[2])
    v = ((t.log2(t.clamp(y, min=HIST_Y_FLOOR)) - HIST_LOG_MIN) * HIST_LOG_SCALE)
    b = (t.clamp(v, 0.0, 1.0) * 255.0).to(t.int64)          # uint(...) truncates
    lead = b.shape[:-2]
    npx = b.shape[-2] * b.shape[-1]
    s = b.reshape(*lead, npx).sum(-1).to(t.float64)
    mean = (s / max(float(npx), 1.0)).to(t.float32)
    return t.exp2(mean * HIST_INV_255 * HIST_LOG_RANGE + HIST_LOG_MIN)


# The controller's log2/exp2 are libm's float32 log2f/exp2f (the engine is a
# Linux binary calling libm), not numpy's: numpy 2.x dispatches float32
# log2/exp2 to its own SIMD kernels, which differ from glibc on ~11% of
# float32 inputs in [0.2, 9] (measured on ws-2, FIXES.md #15b). Calling libm
# here makes the C++ port (vk_render/native, compiled against the same libm)
# reproduce this controller bit for bit.
def _libm_f32():
    import ctypes
    import ctypes.util
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
        lg, ex = lib.log2f, lib.exp2f
        for fn in (lg, ex):
            fn.restype = ctypes.c_float
            fn.argtypes = [ctypes.c_float]
        return lg, ex
    except (OSError, AttributeError):          # no libm (not Linux)
        import numpy as np
        print("post/tonemap.py: libm log2f/exp2f unavailable; EngineExposure "
              "falls back to numpy (not bit-identical to vkr_render)", flush=True)
        return (lambda x: np.log2(np.float32(x)), lambda x: np.exp2(np.float32(x)))


_LIBM_LOG2F, _LIBM_EXP2F = _libm_f32()


def _log2f(x):
    import numpy as np
    return np.float32(_LIBM_LOG2F(float(x)))


def _exp2f(x):
    import numpy as np
    return np.float32(_LIBM_EXP2F(float(x)))


class EngineExposure:
    """CTonemapSystem's per-view controller, step for step (libscenesystem.so
    FUN_004958e0 update, FUN_00495340 SetParams, FUN_004957d0 constructor;
    Ghidra addresses, image base 0x100000). Float32 throughout, like the engine.

    step(L, dt) is one engine frame: L is the luminance the readback delivered,
    dt the frame time in seconds; returns the exposure written to the per-view
    g_flToneMapScalarLinear for this frame."""

    def __init__(self, lo=AE_MIN, hi=AE_MAX, scale=1.0, rate_up=AE_SPEED_UP,
                 rate_down=AE_SPEED_DOWN, smoothing=AE_SMOOTHING_RANGE):
        import numpy as np
        f = np.float32
        self.f = f
        self.lo, self.hi = f(lo), f(max(lo, hi))        # max = max(min, max)
        self.scale, self.up, self.down = f(scale), f(rate_up), f(rate_down)
        self.smooth = f(smoothing)
        self.target = f(AE_INITIAL)
        self.current = f(AE_INITIAL)
        self.ring = []
        self.L = f(0.0)

    def copy(self):
        import copy
        return copy.deepcopy(self)

    def step(self, L, dt):
        import math
        import numpy as np
        f = self.f
        self.L = f(L)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            T = f(AE_KEY) / self.L
        if not np.isfinite(T):
            return float(self.current)
        if len(self.ring) < 10:
            self.ring.append(T)
            if len(self.ring) < 10:
                t = T if (self.lo <= T <= self.hi) else (self.lo if T < self.lo else self.hi)
                self.target = f(t)
                return self._adapt(dt)
        else:
            self.ring = self.ring[1:] + [T]
        r, w = self.ring, AE_HISTORY_WEIGHTS
        acc = (f(w[6]) * r[6] + f(w[5]) * r[5] + f(w[3]) * r[3] + f(w[2]) * r[2]
               + f(w[1]) * r[1] + f(w[0]) * r[0] + f(0.0) + f(w[4]) * r[4]
               + f(w[7]) * r[7] + r[8] * f(w[8]) + r[9] * f(w[9]))
        norm = f(w[0]) / (f(w[1]) + f(w[4]) + f(w[1]) + f(w[0]) + f(w[2]) + f(w[3])
                          + f(w[4]) + f(w[3]) + f(w[2]))
        sm = f(acc * norm)
        t = sm if (self.lo <= sm <= self.hi) else (self.lo if sm < self.lo else self.hi)
        if np.isfinite(t):
            self.target = f(t)
        return self._adapt(dt)

    def _adapt(self, dt):
        import numpy as np
        f = self.f
        if self.scale > 0:
            self.target = f(self.target * self.scale)
        tgt = self.target
        if self.up == 0:                      # 0x3959de: rate 0 -> jump to target
            self.current = tgt
            return float(self.current)
        rate = self.down if self.current > tgt else self.up
        lc = f(_log2f(self.current))
        lt = f(_log2f(tgt))
        d = f(abs(lt - lc))
        if d < self.smooth:
            rate = min(rate, f(d * f(0.5)))
        if self.current > tgt:
            rate = f(-rate)
        new = f(_exp2f(f(f(max(f(dt), f(0.0))) * rate + lc)))
        new = max(new, tgt) if rate < 0 else min(new, tgt)
        if np.isfinite(new):
            self.current = f(new)
        return float(self.current)

    def settle(self, lum_of, dt, max_seconds=30.0, tol=1e-7):
        """Run frames at a fixed camera until the exposure stops moving.
        `lum_of(e)` returns L for the scene rendered at exposure e (the sky is
        pre-multiplied by e, so L depends on e). Returns (e, frames)."""
        n = int(max_seconds / max(dt, 1e-6))
        e = float(self.current)
        for k in range(n):
            e2 = self.step(lum_of(e), dt)
            if k > 10 and abs(e2 - e) <= tol * max(e, 1e-12):
                return e2, k + 1
            e = e2
        return e, n


def exposure_report(gain, lo: float = AE_MIN, hi: float = AE_MAX) -> str:
    """Runtime print: mean and the fraction pinned at each bound.

    A term that sits on a clamp bound on every frame contributes a
    constant, and a constant is indistinguishable from an absent term
    unless the pinning is measured and printed."""
    import numpy as _np
    g = _np.asarray(gain, dtype=_np.float64).ravel()
    n = max(g.size, 1)
    at_lo = float((g <= lo + 1e-9).sum()) / n
    at_hi = float((g >= hi - 1e-9).sum()) / n
    return (f"exposure gain mean {g.mean():.4f} min {g.min():.4f} max "
            f"{g.max():.4f}; pinned at lo({lo}) {at_lo:.1%} hi({hi}) "
            f"{at_hi:.1%}; free {1.0 - at_lo - at_hi:.1%}")


# --------------------------------------------------------------------------
# The transfer function
# --------------------------------------------------------------------------
def srgb_encode(x):
    """TRUE sRGB with the linear toe, as post_process_vulkan_50_ps writes
    it. The shader's exponent literal is 0.41666666 = 1/2.4; pow(1/2.2) is
    a different curve and was never what the reference did."""
    # The shader has NO epsilon floor here (:72 is a bare pow). An added
    # 1e-8 guard measured 5.215e-08 against the transcription -- inside
    # the 1e-6 epsilon, and still a divergence introduced by us rather
    # than read from the reference, so it is removed. The preceding
    # max(x, 0) already makes the base non-negative, which is what the
    # guard was for.
    x = maximum(x, 0.0)
    return where(x <= SRGB_LINEAR_CUTOFF,
                 x * SRGB_LINEAR_SLOPE,
                 x ** SRGB_EXPONENT * SRGB_ALPHA - SRGB_OFFSET)


def srgb_decode(x):
    """The shader decodes back to linear after the colour-correction LUT."""
    x = clip(x, 0.0, 1.0)
    return where(x <= SRGB_DECODE_CUTOFF,
                 x / SRGB_LINEAR_SLOPE,
                 maximum((x + SRGB_OFFSET) / SRGB_ALPHA, 1e-8) ** 2.4)


def final_gamma(x, m5: float = 1.0):
    """The shader's adjustable final gamma, `pow(c, m5 / 2.2)`."""
    return maximum(x, 1e-8) ** (m5 / 2.2)
