// anim_core.hpp -- the playermodel animation chain of the torch renderer,
// ported for vkr_render so players are posed in-process (no pose stacks in
// the bundle). Header-only; compiled with -ffp-contract=off (CMakeLists) so
// every expression rounds exactly where the reference rounds.
//
//   (keyframe sampling, anim_script.sample_block, is NOT here: torch's CPU
//    acos/sin are MKL VML HA kernels -- 7.5% / 4.7% of float32 values differ
//    from both SLEEF and correctly-rounded results, measured -- so the
//    exporter samples with torch and ships the sampled local (t, q) float32
//    per unique (clip, t); ~2 KB each)
//   compose        skin_anim.compose_model_space (numpy float64)
//   palette        skin_anim.bone_transforms (pose o inverse(bind), joined
//                  by name, orphans copy their nearest posed ancestor)
//   socket         skin_anim-form transform of a weapon part onto a rig
//                  socket (29_part.py pm_weapon_geom)
// The vertex blend itself (skin_anim.lbs) runs on the GPU: shaders/pm_skin.comp.
//
// Exactness vs the numpy functions is checked by tools/anim_ref_check.py
// (compose / palette / socket: 0 mismatched values over 1,144 clips).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vkrn {
namespace anim {

// ---------------------------------------------------------------------------
// numpy float64 quaternion maths (skin_anim.qmul / qinv / qrot), op order kept
// ---------------------------------------------------------------------------
// numpy add.reduce over a 3-element axis (measured order)
inline double nsum3(double a, double b, double c) { return (a + b) + c; }

inline void qmul(const double* a, const double* b, double* o) {
    double ax = a[0], ay = a[1], az = a[2], aw = a[3];
    double bx = b[0], by = b[1], bz = b[2], bw = b[3];
    double r0 = aw * bx; r0 = r0 + ax * bw; r0 = r0 + ay * bz; r0 = r0 - az * by;
    double r1 = aw * by; r1 = r1 - ax * bz; r1 = r1 + ay * bw; r1 = r1 + az * bx;
    double r2 = aw * bz; r2 = r2 + ax * by; r2 = r2 - ay * bx; r2 = r2 + az * bw;
    double r3 = aw * bw; r3 = r3 - ax * bx; r3 = r3 - ay * by; r3 = r3 - az * bz;
    o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3;
}
inline void qinv(const double* q, double* o) { o[0] = -q[0]; o[1] = -q[1]; o[2] = -q[2]; o[3] = q[3]; }
inline void qrot(const double* q, const double* v, double* o) {
    double u0 = q[0], u1 = q[1], u2 = q[2], w = q[3];
    double suu = nsum3(u0 * u0, u1 * u1, u2 * u2);
    double svu = nsum3(v[0] * u0, v[1] * u1, v[2] * u2);
    double ww = w * w, k = ww - suu;
    // np.cross(u, v): cp0 = u1*v2 - u2*v1, cp1 = u2*v0 - u0*v2, cp2 = u0*v1 - u1*v0
    double c0 = u1 * v[2]; c0 = c0 - u2 * v[1];
    double c1 = u2 * v[0]; c1 = c1 - u0 * v[2];
    double c2 = u0 * v[1]; c2 = c2 - u1 * v[0];
    double uu[3] = {u0, u1, u2}, cc[3] = {c0, c1, c2};
    double w2 = 2.0 * w;
    for (int j = 0; j < 3; j++) {
        double A = v[j] * k;
        double B = (2.0 * uu[j]) * svu;
        double C = w2 * cc[j];
        o[j] = (A + B) + C;
    }
}

// skin_anim.compose_model_space (depth order, stable on index)
inline void compose(const std::vector<int32_t>& parents, const float* lt, const float* lq,
                    std::vector<double>& mt, std::vector<double>& mq) {
    int n = (int)parents.size();
    std::vector<int> depth(n), order(n);
    for (int i = 0; i < n; i++) {
        int d = 0, j = parents[i];
        std::vector<char> seen(n, 0);
        while (j >= 0 && !seen[j]) { seen[j] = 1; d++; j = parents[j]; }
        depth[i] = d;
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return depth[a] < depth[b]; });
    mt.assign(size_t(n) * 3, 0.0);
    mq.assign(size_t(n) * 4, 0.0);
    for (int i : order) {
        double l_t[3] = {lt[i * 3], lt[i * 3 + 1], lt[i * 3 + 2]};
        double l_q[4] = {lq[i * 4], lq[i * 4 + 1], lq[i * 4 + 2], lq[i * 4 + 3]};
        int p = parents[i];
        if (p < 0) {
            for (int j = 0; j < 3; j++) mt[i * 3 + j] = l_t[j];
            for (int j = 0; j < 4; j++) mq[i * 4 + j] = l_q[j];
        } else {
            double r[3];
            qrot(&mq[p * 4], l_t, r);
            for (int j = 0; j < 3; j++) mt[i * 3 + j] = mt[p * 3 + j] + r[j];
            qmul(&mq[p * 4], l_q, &mq[i * 4]);
        }
    }
}

// skin_anim.bone_transforms with a precomputed join:
//   map[i] >= 0           palette bone i is rig track map[i] (own inverse bind)
//   map[i] == -1          identity (unsubstituted orphan)
//   map[i] <= -2          orphan: copy palette bone (-map[i] - 2)'s transform
// bind_t / bind_q float32 (the bundle's), cast exactly as numpy .astype(f64).
inline void palette(const std::vector<int32_t>& map, const float* bind_t, const float* bind_q,
                    const std::vector<double>& mt, const std::vector<double>& mq,
                    double* xq, double* xt) {
    int n = (int)map.size();
    for (int i = 0; i < n; i++) {
        xq[i * 4] = 0; xq[i * 4 + 1] = 0; xq[i * 4 + 2] = 0; xq[i * 4 + 3] = 1;
        xt[i * 3] = 0; xt[i * 3 + 1] = 0; xt[i * 3 + 2] = 0;
    }
    for (int i = 0; i < n; i++) {
        int j = map[i];
        if (j < 0) continue;
        double bq[4] = {bind_q[i * 4], bind_q[i * 4 + 1], bind_q[i * 4 + 2], bind_q[i * 4 + 3]};
        double bt[3] = {bind_t[i * 3], bind_t[i * 3 + 1], bind_t[i * 3 + 2]};
        double iq[4], r[3], it[3], rr[3];
        qinv(bq, iq);
        qrot(iq, bt, r);
        for (int k = 0; k < 3; k++) it[k] = -r[k];
        qrot(&mq[j * 4], it, rr);
        for (int k = 0; k < 3; k++) xt[i * 3 + k] = mt[j * 3 + k] + rr[k];
        qmul(&mq[j * 4], iq, &xq[i * 4]);
    }
    for (int i = 0; i < n; i++) {
        if (map[i] > -2) continue;
        int a = -map[i] - 2;
        for (int k = 0; k < 4; k++) xq[i * 4 + k] = xq[a * 4 + k];
        for (int k = 0; k < 3; k++) xt[i * 3 + k] = xt[a * 3 + k];
    }
}

// pm_weapon_geom: x = pose_socket o inverse(bind_root), rigid
inline void socket_xform(const double* mq, const double* mt, const float* root_t, const float* root_q,
                         double* xq, double* xt) {
    double bq[4] = {root_q[0], root_q[1], root_q[2], root_q[3]};
    double bt[3] = {root_t[0], root_t[1], root_t[2]};
    double iq[4], r[3], nr[3], rr[3];
    qinv(bq, iq);
    qmul(mq, iq, xq);
    qrot(iq, bt, r);
    for (int k = 0; k < 3; k++) nr[k] = -r[k];
    qrot(mq, nr, rr);
    for (int k = 0; k < 3; k++) xt[k] = mt[k] + rr[k];
}

}  // namespace anim
}  // namespace vkrn
