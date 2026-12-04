// CS2's auto-exposure controller (--engine-exposure on; FIXES.md #15, #15b):
// post/tonemap.py `EngineExposure.step`, line for line, in float32 with libm's
// log2f/exp2f -- the torch controller calls the same libm (post/tonemap.py
// _log2f/_exp2f), and this file is compiled with -ffp-contract=off, so every
// product and sum rounds exactly where numpy's float32 scalars do.
#pragma once

#include <cmath>
#include <vector>

namespace vkrn {

struct EngineExposureCtl {
    // AE_PARAMS (exporter, 72_scope.py _ae_new): lo, hi, scale, up, down,
    // smoothing, AE_KEY, AE_INITIAL, 10 history weights
    float lo = 0.8f, hi = 1.1f, scale = 1.f, up = 1.f, down = 1.f, smooth = 0.f;
    float key = 0.18f;
    float w[10] = {1.f, .8f, .6f, .4f, .2f, 0.f, .2f, .4f, .6f, .8f};
    float target = 1.f, current = 1.f, L = 0.f;
    float pending_L = 0.f;
    std::vector<float> ring;

    static EngineExposureCtl from_params(const float* p) {
        EngineExposureCtl c;
        c.lo = p[0];
        c.hi = std::max(p[0], p[1]);
        c.scale = p[2]; c.up = p[3]; c.down = p[4]; c.smooth = p[5];
        c.key = p[6];
        c.target = c.current = p[7];
        for (int i = 0; i < 10; i++) c.w[i] = p[8 + i];
        return c;
    }

    static float clampb(float t, float lo, float hi) {
        return (lo <= t && t <= hi) ? t : (t < lo ? lo : hi);
    }

    // step(L, dt): returns float(self.current)
    float step(float Lin, double dt) {
        L = Lin;
        float T = key / L;
        if (!std::isfinite(T)) return current;
        if (ring.size() < 10) {
            ring.push_back(T);
            if (ring.size() < 10) {
                target = clampb(T, lo, hi);
                return adapt(dt);
            }
        } else {
            ring.erase(ring.begin());
            ring.push_back(T);
        }
        const std::vector<float>& r = ring;
        // acc = w6*r6 + w5*r5 + w3*r3 + w2*r2 + w1*r1 + w0*r0 + 0 + w4*r4
        //       + w7*r7 + r8*w8 + r9*w9         (Python left-to-right, float32)
        float acc = w[6] * r[6];
        acc = acc + w[5] * r[5];
        acc = acc + w[3] * r[3];
        acc = acc + w[2] * r[2];
        acc = acc + w[1] * r[1];
        acc = acc + w[0] * r[0];
        acc = acc + 0.0f;
        acc = acc + w[4] * r[4];
        acc = acc + w[7] * r[7];
        acc = acc + r[8] * w[8];
        acc = acc + r[9] * w[9];
        float den = w[1] + w[4];
        den = den + w[1];
        den = den + w[0];
        den = den + w[2];
        den = den + w[3];
        den = den + w[4];
        den = den + w[3];
        den = den + w[2];
        float norm = w[0] / den;
        float sm = acc * norm;
        float t = clampb(sm, lo, hi);
        if (std::isfinite(t)) target = t;
        return adapt(dt);
    }

    float adapt(double dt) {
        if (scale > 0) target = target * scale;
        float tgt = target;
        if (up == 0) { current = tgt; return current; }
        float rate = current > tgt ? down : up;
        float lc = log2f(current);
        float lt = log2f(tgt);
        float d = std::fabs(lt - lc);
        if (d < smooth) rate = std::min(rate, d * 0.5f);
        if (current > tgt) rate = -rate;
        float fdt = std::max((float)dt, 0.0f);
        float arg = fdt * rate;
        arg = arg + lc;
        float nw = exp2f(arg);
        nw = rate < 0 ? std::max(nw, tgt) : std::min(nw, tgt);
        if (std::isfinite(nw)) current = nw;
        return current;
    }
};

}  // namespace vkrn
