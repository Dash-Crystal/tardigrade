// log2f_cuda -- CUDA's log2f (libdevice __nv_log2f, non-fast-math), op for op
// from the PTX nvcc 13.3 emits for `log2f(x)` (sm_120): subnormal pre-scale by
// 2^23, exponent/mantissa split around 0x3F35_04F3, a degree-10 FMA
// polynomial in t = m - 1, and the inf/NaN/zero special cases. torch.log2 on a
// float32 CUDA tensor calls it; GLSL log2 (the hardware approximation) differs
// by an ulp on ~1.6e-6 of float32 inputs, enough to move histogram bins
// (FIXES.md #15b, tests/test_engine_post.py).
float log2f_cuda(float a) {
    bool sub = a < 1.17549435082228750797e-38;           // 0f00800000
    precise float as = a * 8388608.0;                    // 0f4B000000 = 2^23
    float x = sub ? as : a;
    float bias = sub ? -23.0 : 0.0;                      // 0fC1B80000
    int xi = floatBitsToInt(x);
    int r6 = xi - 1060439283;
    int e = r6 & -8388608;
    int mi = xi - e;
    float ef = float(e);                                 // cvt.rn.f32.s32
    precise float r10 = fma(ef, 1.1920928955078125e-07, bias);   // 0f34000000
    float m = intBitsToFloat(mi);
    precise float t = m + -1.0;
    precise float p = fma(t, uintBitsToFloat(0x3DC6B27Fu), uintBitsToFloat(0xBE2C7F30u));
    p = fma(p, t, uintBitsToFloat(0x3E2FCF2Au));
    p = fma(p, t, uintBitsToFloat(0xBE374E43u));
    p = fma(p, t, uintBitsToFloat(0x3E520BF4u));
    p = fma(p, t, uintBitsToFloat(0xBE763C8Bu));
    p = fma(p, t, uintBitsToFloat(0x3E93BF99u));
    p = fma(p, t, uintBitsToFloat(0xBEB8AA49u));
    p = fma(p, t, uintBitsToFloat(0x3EF6384Au));
    p = fma(p, t, uintBitsToFloat(0xBF38AA3Bu));
    precise float r21 = t * p;
    precise float r22 = t * r21;
    precise float r23 = fma(t, uintBitsToFloat(0x3FB8AA3Bu), r22);
    precise float r24 = r10 + r23;
    if (uint(floatBitsToInt(x)) > 2139095039u) {         // inf, NaN, negative
        float inf = uintBitsToFloat(0x7F800000u);
        precise float s = fma(x, inf, inf);
        r24 = s;
    }
    if (x == 0.0) r24 = uintBitsToFloat(0xFF800000u);
    return r24;
}
