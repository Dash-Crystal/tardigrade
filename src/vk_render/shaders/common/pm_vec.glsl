// common/pm_vec.glsl -- 3-vector helpers for the playermodel kernels.
//
// torch spellings reproduced (eager CUDA float32, op by op):
//   v.norm(dim=-1, keepdim=True)            -> norm3_t(v)
//   v / v.norm(...).clamp(min=eps)          -> nrm_eps_t(v, eps)
//   v / v.norm(...)  (passes/weapon.py:_norm_last, no clamp) -> nrm_eps_t(v, 0)
//   torch.cross(a, b, dim=-1)               -> cross_t(a, b)
// The norm reduction order is the same assumption as common/ggx.glsl
// (((x0*x0 + x1*x1) + x2*x2), no FMA); tensor/tensor division is IEEE
// correctly rounded in torch, so div_rn (common/fmath.glsl) is used.
#ifndef VKR_COMMON_PM_VEC_GLSL
#define VKR_COMMON_PM_VEC_GLSL
#include "common/fmath.glsl"
#include "common/ggx.glsl"

float norm3_t(vec3 v) {
    precise float n = sqrt(dot3_t(v, v));
    return n;
}

vec3 nrm_eps_t(vec3 v, float eps) {
    float n = max(norm3_t(v), eps);
    return vec3(div_rn(v.x, n), div_rn(v.y, n), div_rn(v.z, n));
}

// ATen linalg_cross CUDA kernel: x1*y2 - x2*y1 etc. in one kernel; nvcc
// contracts it to fma(x1, y2, -(x2*y1)) (assumption, like grid_sample).
vec3 cross_t(vec3 a, vec3 b) {
    precise float c0 = fma(a.y, b.z, -(a.z * b.y));
    precise float c1 = fma(a.z, b.x, -(a.x * b.z));
    precise float c2 = fma(a.x, b.y, -(a.y * b.x));
    return vec3(c0, c1, c2);
}

#endif
