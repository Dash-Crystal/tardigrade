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
