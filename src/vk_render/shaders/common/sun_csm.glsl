// common/sun_csm.glsl -- CSM lookup + PCF helpers.
//
// The including shader MUST define, before #include:
//     float csm_depth_fetch(int cascade, int y, int x);   // GT_CSM_DEPTH[c, y, x]
//
// Ports:
//   _gt_shadow_tap     stages/72_scope.py:1480-1485
//   gt_pcf (q0, q1)    stages/72_scope.py:1488-1537
//   cascade_project    passes/lighting.py:352   (x*c0 + y*c1 + z*c2 + w*c3)
//   cascade_inside     passes/lighting.py:387   max(|x|,|y|) < extent
//   cascade_fade       passes/lighting.py:92
//   shadow_compare_ref passes/lighting.py:144   clip01(pz + bias)
#ifndef VKR_COMMON_SUN_CSM_GLSL
#define VKR_COMMON_SUN_CSM_GLSL

// passes/lighting.py:_clip01 -- `(x > 0) * x` then `(lo < 1) * lo + (lo >= 1)`.
// Identical to clamp(x, 0, 1) for every finite x; NaN maps to 0 there
// (NaN > 0 is false) and is reproduced here the same way.
float clip01_t(float x) {
    float lo = (x > 0.0) ? x : 0.0;
    return (lo < 1.0) ? lo : 1.0;
}

// One sampler2DShadow DrefExplicitLod, as the torch writes it:
//   x = round(u * (W - 1)).clamp(0, W-1); y likewise;  (ref <= depth[y, x])
// torch.round is round-half-to-EVEN == GLSL roundEven.  The square depth
// page is res x res (gt_build_csm), so W == H == res.
float gt_shadow_tap_t(int c, int res, float u, float v, float ref) {
    precise float fx = u * float(res - 1);
    precise float fy = v * float(res - 1);
    // .long() of a rounded float is exact; clamp after the cast as torch does.
    int x = clamp(int(roundEven(fx)), 0, res - 1);
    int y = clamp(int(roundEven(fy)), 0, res - 1);
    return (ref <= csm_depth_fetch(c, y, x)) ? 1.0 : 0.0;
}

// gt_pcf(depth, u, v, ref, quality).  `sx`/`sy` are 1/max(res-1, 1)
// computed by PYTHON in float64 and rounded to float32 by the tensor op,
// so they are passed in rather than recomputed here.
// w = (wc, we, wk) = args.gt_pcf_weights; early_out = args.gt_pcf_early_out.
float gt_pcf_t(int c, int res, float u, float v, float ref, int quality,
               float sx, float sy, vec3 w, bool early_out) {
    if (quality == 0)
        return gt_shadow_tap_t(c, res, u, v, ref);
    // 4-tap corner group (:634) -- summed left to right as written
    precise float c4 = 0.25 * (((gt_shadow_tap_t(c, res, u - sx, v - sy, ref)
                                + gt_shadow_tap_t(c, res, u + sx, v - sy, ref))
                               + gt_shadow_tap_t(c, res, u - sx, v + sy, ref))
                              + gt_shadow_tap_t(c, res, u + sx, v + sy, ref));
    if (early_out && (c4 == 0.0 || c4 == 1.0))      // :635-648
        return c4;
    // 5-tap group (:649)
    precise float e = ((gt_shadow_tap_t(c, res, u - sx, v, ref)
                        + gt_shadow_tap_t(c, res, u + sx, v, ref))
                       + gt_shadow_tap_t(c, res, u, v + sy, ref))
                      + gt_shadow_tap_t(c, res, u, v - sy, ref);
    precise float full = c4 * (w.x * 4.0) + e * w.y
                         + gt_shadow_tap_t(c, res, u, v, ref) * w.z;
    return full;
}

// cascade_project(wh, _M[0], _M[1], _M[2], _M[3]) with _M = GT_CSM[i][0].t():
// p = x*M[:,0] + y*M[:,1] + z*M[:,2] + 1*M[:,3]  (component-wise, L->R).
// `m` is GT_CSM[i][0] as a GLSL mat4 built from the row-major torch
// matrix, i.e. m[j] (GLSL column j) == torch column j.
vec4 cascade_project_t(vec3 wpos, mat4 m) {
    precise vec4 p = ((wpos.x * m[0] + wpos.y * m[1]) + wpos.z * m[2]) + 1.0 * m[3];
    return p;
}

bool cascade_inside_t(float px, float py, float extent) {
    float a = abs(px), b = abs(py);
    float mx = (a >= b) ? a : b;      // a*(a>=b) + b*(b>a)
    return mx < extent;
}

// cascade_fade(px, py, m17, m18) -- note the call passes (m17, m18) as
// (fade_offset, fade_scale): fx = 1 - clip01(|px| * m18 + m17).
float cascade_fade_t(float px, float py, float fade_offset, float fade_scale) {
    precise float fx = 1.0 - clip01_t(abs(px) * fade_scale + fade_offset);
    precise float fy = 1.0 - clip01_t(abs(py) * fade_scale + fade_offset);
    return clip01_t(fx * fy);
}

#endif
