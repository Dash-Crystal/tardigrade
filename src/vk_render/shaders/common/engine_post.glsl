// engine_post.glsl -- the engine post chain of stages/72_scope.py `_tone_encode`
// (--post-order engine, --tonemap filmic, --srgb-encode true; FIXES.md #15b),
// one pixel at a time, with torch's CUDA arithmetic op for op:
//
//   x  = h * PRE_EXPOSURE(=1) * e                     72_scope.py `rgb * exposure`
//   x  = (x * tm_prescale).clamp(max=tm_clamp)        _tonemap (only if prescale != 1)
//   t  = (_hable(x.clamp(min=0)) / _TM_WHITE).clamp(0, 1)
//   s  = _srgb_encode(t)                              true sRGB, exponent float32(1/2.4)
//   s  = _apply_cc(s)                                 32^3 trilinear, half-texel inset
//   [s = srgb_to_linear(s.clamp(0,1)).clamp(min=1e-8) ** (final_gamma/2.2)]  --post-decode
//   out = s.clamp(0, 1); u8 = uint8(out * 255)        40_post_chain.py: truncation
//
// Every tensor op is its own CUDA kernel in eager torch, so every product and
// sum here is rounded on its own (`precise`, no contraction). Scalars that
// torch receives as Python doubles arrive as float32 (the kernel's opmath);
// `tensor / python_scalar` is ATen's multiply by the float32 reciprocal
// computed on the host (BinaryDivTrueKernel.cu), passed in as `inv_white`;
// `tensor / tensor` is IEEE division (div_rn). pow is libdevice powf
// (powf_cuda) except torch's special-cased exponents (pow_tensor_scalar:
// 0, 1, 0.5, -0.5, -1, 2, 3, -2).
// Requires common/fmath.glsl.

struct EnginePost {
    uint flags;           // EP_* bits below
    float tm_prescale;
    float tm_clamp;
    float inv_white;      // float32(1) / float32(_TM_WHITE), host-computed
    float hA;             // float32(TM_A)
    float hCB;            // float32(TM_C * TM_B)   (Python double product)
    float hDE;            // float32(TM_D * TM_E)
    float hB;             // float32(TM_B)
    float hDF;            // float32(TM_D * TM_F)
    float hEF;            // float32(TM_E / TM_F)
    float srgb_exp;       // float32(1 / 2.4)
    float final_exp;      // float32(final_gamma / 2.2)
    float cc_amount;      // float32(cc_amount)
    float cc_rest;        // float32(1 - cc_amount)
    uint cc_n;            // LUT edge (32)
};
const uint EP_PRESCALE = 1u;     // tm_prescale != 1.0
const uint EP_CC = 2u;           // CC_LUT is not None
const uint EP_CC_AMOUNT = 4u;    // cc_amount != 1.0
const uint EP_DECODE = 8u;       // --post-decode

// ATen pow_tensor_scalar: the special-cased exponents, else powf.
float ep_pow_scalar(float x, float e) {
    if (e == 0.0) return 1.0;
    if (e == 1.0) return x;
    if (e == 0.5) return sqrt_rn(x);
    if (e == -1.0) return rcp_rn(x);
    if (e == 2.0) { precise float r = x * x; return r; }
    if (e == 3.0) { precise float r = x * x; precise float r3 = r * x; return r3; }
    if (e == -2.0) { precise float xx = x * x; return rcp_rn(xx); }
    if (e == -0.5) return rcp_rn(sqrt_rn(x));
    return powf_cuda(x, e);
}

float ep_tonemap_encode(float h, float e, EnginePost P) {
    precise float x = h * e;
    if ((P.flags & EP_PRESCALE) != 0u) {
        precise float t = x * P.tm_prescale;
        x = min(t, P.tm_clamp);
    }
    float xc = max(x, 0.0);
    // _hable(x) = ((x*(A*x + C*B) + D*E) / (x*(A*x + B) + D*F)) - E/F
    precise float a1 = P.hA * xc;
    precise float a2 = a1 + P.hCB;
    precise float a3 = xc * a2;
    precise float a4 = a3 + P.hDE;
    precise float b2 = a1 + P.hB;
    precise float b3 = xc * b2;
    precise float b4 = b3 + P.hDF;
    float q = div_rn(a4, b4);
    precise float hab = q - P.hEF;
    precise float tw = hab * P.inv_white;
    float t = clamp(tw, 0.0, 1.0);
    // _srgb_encode: x.clamp(min=0); where(x <= 0.0031308, x*12.92,
    //               x.clamp(min=1e-8) ** (1/2.4) * 1.055 - 0.055)
    float s0 = max(t, 0.0);
    precise float lo = s0 * 12.92;
    float pw = ep_pow_scalar(max(s0, 1e-8), P.srgb_exp);
    precise float hi1 = pw * 1.055;
    precise float hi = hi1 - 0.055;
    return (s0 <= 0.0031308) ? lo : hi;
}

// passes/loopfam/filters.py srgb_to_linear (dispatched to torch)
float ep_srgb_to_linear(float c) {
    precise float lo = c * 0.077399380505084991455078125;
    precise float m = c * 0.947867333889007568359375;
    precise float a = m + 0.052132703363895416259765625;
    float hi = ep_pow_scalar(a, 2.400000095367431640625);
    return (c <= 0.040449999272823333740234375) ? lo : hi;
}
