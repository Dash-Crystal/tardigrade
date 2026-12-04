// C ABI over native/anim_core.hpp so tools/anim_ref_check.py can compare the
// C++ animation chain against the torch/numpy reference functions.
// Build: g++ -O2 -std=c++17 -ffp-contract=off -shared -fPIC -o anim_ref.so anim_ref_capi.cpp
#include <algorithm>
#include <vector>

#include "../native/anim_core.hpp"

using namespace vkrn::anim;

extern "C" {

void ar_compose(const int* parents, int n, const float* lt, const float* lq, double* mt, double* mq) {
    std::vector<int32_t> p(parents, parents + n);
    std::vector<double> a, b;
    compose(p, lt, lq, a, b);
    std::copy(a.begin(), a.end(), mt);
    std::copy(b.begin(), b.end(), mq);
}

void ar_palette(const int* map, int n, const float* bind_t, const float* bind_q, const double* mt,
                const double* mq, int ntrack, double* xq, double* xt) {
    std::vector<int32_t> m(map, map + n);
    std::vector<double> vt(mt, mt + ntrack * 3), vq(mq, mq + ntrack * 4);
    palette(m, bind_t, bind_q, vt, vq, xq, xt);
}

void ar_socket(const double* mq, const double* mt, const float* rt, const float* rq, double* xq,
               double* xt) {
    socket_xform(mq, mt, rt, rq, xq, xt);
}
}
