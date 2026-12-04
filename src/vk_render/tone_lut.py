"""The engine post chain as an exact per-channel float16 table (FIXES.md #8).

Shared by passes_geom (Python Vulkan), passes_players and the bundle exporter
(stages/82_vk_export.py, for vkr_render). No vkr import: the exporter must
run without the compiled module.
"""
import numpy as np

TONE_HALVES = 0x7C00          # every finite non-negative float16 bit pattern


def tone_mode(ns):
    """0: the legacy display path (clamp^(1/2.2), tone_encode.comp's float32
    powf). 2: the engine post chain through an exact per-channel table over
    every float16 the HDR store can hold. The table is exact only because
    every step of that chain is per element; bloom, auto-exposure and the
    colour-correction LUT are not, and are refused.

    ns is None when a pass is driven standalone (the validation tests feed
    dumped torch inputs without a renderer namespace): no post flags exist
    then, which is the production default, the legacy path."""
    if ns is None:
        return 0
    a = ns["args"]
    if getattr(a, "engine_exposure", "off") == "on":
        return engine_mode(ns)
    if (a.tonemap == "off" and not a.bloom and ns.get("CC_LUT") is None
            and a.srgb_encode != "true"):
        return 0
    bad = [n for n, on in (("--bloom", a.bloom),
                           ("--auto-exposure", a.auto_exposure),
                           ("--engine-exposure", getattr(a, "engine_exposure", "off") == "on"),
                           ("--post-cc", ns.get("CC_LUT") is not None)) if on]
    if bad:
        raise SystemExit(f"REFUSED: vulkan tone_encode ports only per-element "
                         f"post chains; {', '.join(bad)} need neighbourhood/"
                         f"frame statistics (unported)")
    return 2


def tone_lut_engine(ns):
    """`_tone_encode` itself, evaluated by torch on every float16 value per
    channel: (3, TONE_HALVES) encoded float32 and the uint8 the post chain's
    `(rgb * 255).to(torch.uint8)` makes of it. Bit-exact by construction --
    the same elementwise CUDA ops the frame runs through."""
    torch = ns["torch"]
    h = np.arange(TONE_HALVES, dtype=np.uint16).view(np.float16).astype(np.float32)
    t = torch.tensor(h, device=ns["device"]).view(1, 1, -1, 1).expand(1, 1, -1, 3).contiguous()
    fg = torch.ones(t.shape[:3], dtype=torch.bool, device=t.device)
    enc = ns["_tone_encode"](t, fg)
    u8 = (enc * 255).to(torch.uint8)
    lf = enc[0, 0].t().contiguous().float().cpu().numpy()
    lu = u8[0, 0].t().contiguous().cpu().numpy()
    return lf, lu


def engine_mode(ns):
    """3: CS2's per-frame auto-exposure + the engine post chain (FIXES.md #15,
    #15b), per pixel in engine_post.comp (the colour-correction volume mixes
    channels and the exposure differs per frame, so no per-channel table).
    Refuses what that kernel does not port."""
    a = ns["args"]
    bad = []
    if a.tonemap != "filmic":
        bad.append(f"--tonemap {a.tonemap}")
    if a.post_order != "engine":
        bad.append(f"--post-order {a.post_order}")
    if a.srgb_encode != "true":
        bad.append(f"--srgb-encode {a.srgb_encode}")
    if a.bloom:
        bad.append("--bloom")
    if a.auto_exposure:
        bad.append("--auto-exposure")
    if getattr(a, "engine_exposure_settle", "off") == "on":
        bad.append("--engine-exposure-settle on (stills only; runs the controller "
                   "to convergence per row, torch-only)")
    pe = [float(v) for v in str(a.pre_exposure).split(",")]
    if any(v != 1.0 for v in pe):
        bad.append(f"--pre-exposure {a.pre_exposure}")
    cc = ns.get("CC_LUT")
    if cc is not None and tuple(cc.shape[:3]) != (cc.shape[0],) * 3:
        bad.append("--post-cc with a non-cubic volume")
    if bad:
        raise SystemExit("REFUSED: vulkan --engine-exposure on ports the engine "
                         "post chain without " + ", ".join(bad))
    return 3


def engine_params(ns):
    """The EnginePost block of shaders/common/engine_post.glsl (15 words,
    little endian) for the run, every value rounded the way torch's CUDA
    kernels receive it (Python double -> float32; the reciprocal of
    _TM_WHITE computed in float32 on the host, as ATen's div-by-scalar)."""
    import struct
    a = ns["args"]
    f32 = np.float32
    cc = ns.get("CC_LUT")
    flags = ((1 if float(a.tm_prescale) != 1.0 else 0)
             | (2 if cc is not None else 0)
             | (4 if cc is not None and float(a.cc_amount) != 1.0 else 0)
             | (8 if a.post_decode else 0))
    A, B, C, D, E, F = (float(ns[k]) for k in
                        ("TM_A", "TM_B", "TM_C", "TM_D", "TM_E", "TM_F"))
    inv_white = f32(1.0) / f32(float(ns["_TM_WHITE"]))
    vals = [f32(a.tm_prescale), f32(a.tm_clamp), inv_white, f32(A), f32(C * B),
            f32(D * E), f32(B), f32(D * F), f32(E / F), f32(1 / 2.4),
            f32(a.final_gamma / 2.2), f32(a.cc_amount), f32(1 - a.cc_amount)]
    n = int(cc.shape[0]) if cc is not None else 0
    return struct.pack("<I13fI", flags, *vals, n)


def cc_lut_array(ns):
    """CC_LUT as float32 (n, n, n, 3) numpy, or None."""
    cc = ns.get("CC_LUT")
    if cc is None:
        return None
    return cc.detach().float().cpu().numpy().astype(np.float32) \
        if hasattr(cc, "detach") else np.asarray(cc, np.float32)
