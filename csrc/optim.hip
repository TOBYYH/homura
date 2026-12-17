// Full optimizer steps (decision D34, M5 step 1): each element is computed in the computation
// type (f32 for F16, BF16 and F32, f64 for F64) with the operations, the order and the explicit
// FMAs of homura's per-tensor steps (hmr_fused), and each tensor it writes is rounded to the
// dtype once, when it is stored; later operations of the same step use the unrounded value, as
// PyTorch's fused steps (`fused=True`) do. For F32 and F64 that is exactly the per-tensor steps'
// arithmetic, so the results keep the CPU's bits; for F16 and BF16 they are the results of the
// F32 step on the widened values, rounded to the dtype.
//
// Each thread handles kWidth<T> consecutive elements (16 bytes) with one vector access per
// array when all of the step's arrays have the same address modulo 16 bytes: the elements
// before the first 16-byte boundary and those after the last full vector go one per thread.
// Arrays of different alignments are handled one element per thread throughout.
#include <cmath>

#include "elem.hpp"
#include "kernel.hpp"

namespace hmr {
namespace {

__device__ inline float opt_fma(float x, float y, float z) { return fmaf(x, y, z); }
__device__ inline double opt_fma(double x, double y, double z) { return fma(x, y, z); }
__device__ inline float opt_sqrt(float x) { return sqrtf(x); }
__device__ inline double opt_sqrt(double x) { return sqrt(x); }

// Elements per 16-byte vector.
template <class T>
constexpr int kWidth = static_cast<int>(16 / sizeof(T));

template <class T, int W>
struct alignas(sizeof(T) * W) Lanes {
    T v[W];
};

// W elements from i: one vector access when W > 1 (the caller guarantees the alignment).
template <int W, class T>
__device__ inline Lanes<T, W> load_lanes(const T *p, int64_t i) {
    if constexpr (W == 1) {
        return Lanes<T, 1>{{p[i]}};
    } else {
        return *reinterpret_cast<const Lanes<T, W> *>(p + i);
    }
}

template <int W, class T>
__device__ inline void store_lanes(T *p, int64_t i, const Lanes<T, W> &x) {
    if constexpr (W == 1) {
        p[i] = x.v[0];
    } else {
        *reinterpret_cast<Lanes<T, W> *>(p + i) = x;
    }
}

template <int DT>
struct SgdStep {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    T *param;
    const T *grad;
    T *moment;
    hmr_sgd_options o;

    template <int W>
    __device__ void run(int64_t i) const {
        const C rate = static_cast<C>(-o.lr);
        const C decay = static_cast<C>(o.weight_decay);
        const C momentum = static_cast<C>(o.momentum);
        const C dampened = static_cast<C>(1.0 - o.dampening);
        Lanes<T, W> ps = load_lanes<W>(param, i);
        const Lanes<T, W> gs = load_lanes<W>(grad, i);
        Lanes<T, W> ms{};
        if (moment && !o.initialize) ms = load_lanes<W>(moment, i);
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const C p = up<DT>(ps.v[j]);
            C g = up<DT>(gs.v[j]);
            if (o.maximize) g = -g;
            if (o.weight_decay != 0.0) g = opt_fma(p, decay, g);
            C update = g;
            if (moment) {
                C b = g;
                if (!o.initialize) b = opt_fma(update, dampened, up<DT>(ms.v[j]) * momentum);
                ms.v[j] = down<DT>(b);
                update = o.nesterov ? opt_fma(b, momentum, update) : b;
            }
            ps.v[j] = down<DT>(opt_fma(update, rate, p));
        }
        if (moment) store_lanes<W>(moment, i, ms);
        store_lanes<W>(param, i, ps);
    }
};

template <int DT>
struct AdamStep {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    T *param;
    const T *grad;
    T *avg;
    T *avg_sq;
    T *max_avg_sq;
    hmr_adam_options o;

    template <int W>
    __device__ void run(int64_t i) const {
        const C weight = static_cast<C>(1.0 - o.beta1);
        const bool small = weight < static_cast<C>(0.5);
        const C lerp = small ? weight : weight - static_cast<C>(1.0);
        const C beta2 = static_cast<C>(o.beta2);
        const C square_weight = static_cast<C>(1.0 - o.beta2);
        const C eps = static_cast<C>(o.eps);
        const C decay = static_cast<C>(o.weight_decay);
        const C decay_factor = static_cast<C>(o.decay_factor);
        const C correction = static_cast<C>(o.bias_correction2_sqrt);
        const C rate = static_cast<C>(-o.step_size);
        Lanes<T, W> ps = load_lanes<W>(param, i);
        const Lanes<T, W> gs = load_lanes<W>(grad, i);
        Lanes<T, W> ms = load_lanes<W>(avg, i);
        Lanes<T, W> vs = load_lanes<W>(avg_sq, i);
        Lanes<T, W> xs{};
        if (max_avg_sq) xs = load_lanes<W>(max_avg_sq, i);
#pragma unroll
        for (int j = 0; j < W; ++j) {
            C p = up<DT>(ps.v[j]);
            C g = up<DT>(gs.v[j]);
            if (o.maximize) g = -g;
            if (o.weight_decay != 0.0) {
                if (o.decoupled) {
                    p = p * decay_factor;
                } else {
                    g = opt_fma(p, decay, g);
                }
            }
            const C m = up<DT>(ms.v[j]);
            const C first = opt_fma(lerp, g - m, small ? m : g);
            ms.v[j] = down<DT>(first);
            const C second = opt_fma(square_weight * g, g, up<DT>(vs.v[j]) * beta2);
            vs.v[j] = down<DT>(second);
            C variance = second;
            if (max_avg_sq) {
                const C old = up<DT>(xs.v[j]);
                variance = (old != old || old > variance) ? old : variance;
                xs.v[j] = down<DT>(variance);
            }
            const C denom = opt_sqrt(variance) / correction + eps;
            ps.v[j] = down<DT>(p + rate * first / denom);
        }
        store_lanes<W>(avg, i, ms);
        store_lanes<W>(avg_sq, i, vs);
        if (max_avg_sq) store_lanes<W>(max_avg_sq, i, xs);
        store_lanes<W>(param, i, ps);
    }
};

// The elements [0, head) and [head + body * W, n) one per thread, the `body` vectors of W
// elements between them one vector per thread.
template <class S>
__global__ void __launch_bounds__(kThreads) step_kernel(int64_t n, int64_t head, S s) {
    constexpr int W = kWidth<typename S::T>;
    const int64_t body = (n - head) / W;
    const int64_t tail = head + body * W;
    const int64_t units = head + body + (n - tail);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t u = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; u < units;
         u += stride) {
        if (u < head) {
            s.template run<1>(u);
        } else if (u < head + body) {
            s.template run<W>(head + (u - head) * W);
        } else {
            s.template run<1>(tail + (u - head - body));
        }
    }
}

// The elements before the first 16-byte boundary when every non-null array has the same address
// modulo 16 (at most n), else n: no vector accesses.
template <class T>
int64_t vector_head(int64_t n, std::initializer_list<const void *> arrays) {
    int64_t misalignment = -1;
    for (const void *a : arrays) {
        if (a == nullptr) continue;
        int64_t m = static_cast<int64_t>(reinterpret_cast<uintptr_t>(a) % 16);
        if (m % static_cast<int64_t>(sizeof(T)) != 0 || (misalignment >= 0 && m != misalignment)) {
            return n;
        }
        misalignment = m;
    }
    if (misalignment < 0) return n;
    int64_t head = (16 - misalignment) % 16 / static_cast<int64_t>(sizeof(T));
    return head < n ? head : n;
}

template <class S>
void launch_step(int64_t n, int64_t head, const S &s, hipStream_t stream) {
    constexpr int W = kWidth<typename S::T>;
    int64_t units = head + (n - head) / W + (n - head) % W;
    launch(step_kernel<S>, blocks_for(units), dim3(kThreads), 0, stream, n, head, s);
}

}  // namespace
}  // namespace hmr

extern "C" {

hmr_status hmr_sgd_step(hmr_context_t ctx, int32_t dtype, int64_t n, void *param,
                        const void *grad, void *moment, const hmr_sgd_options *o) {
    return hmr::guarded([&] {
        if (!o) return hmr::fail(HMR_INVALID, "null sgd options");
        if (n < 0) return hmr::fail(HMR_INVALID, "negative size");
        if (n == 0) return HMR_OK;
        return hmr::launch_on(ctx, "sgd_step", [&](hipStream_t stream) {
            return hmr::select(dtype, hmr::FloatDtypes{}, [&](auto d) {
                constexpr int DT = decltype(d)::v;
                using T = typename hmr::Elem<DT>::T;
                hmr::SgdStep<DT> s{static_cast<T *>(param), static_cast<const T *>(grad),
                                   static_cast<T *>(moment), *o};
                int64_t head = hmr::vector_head<T>(n, {param, grad, moment});
                hmr::launch_step(n, head, s, stream);
                return true;
            });
        });
    });
}

hmr_status hmr_adam_step(hmr_context_t ctx, int32_t dtype, int64_t n, void *param,
                         const void *grad, void *avg, void *avg_sq, void *max_avg_sq,
                         const hmr_adam_options *o) {
    return hmr::guarded([&] {
        if (!o) return hmr::fail(HMR_INVALID, "null adam options");
        if (n < 0) return hmr::fail(HMR_INVALID, "negative size");
        if (n == 0) return HMR_OK;
        return hmr::launch_on(ctx, "adam_step", [&](hipStream_t stream) {
            return hmr::select(dtype, hmr::FloatDtypes{}, [&](auto d) {
                constexpr int DT = decltype(d)::v;
                using T = typename hmr::Elem<DT>::T;
                hmr::AdamStep<DT> s{static_cast<T *>(param), static_cast<const T *>(grad),
                                    static_cast<T *>(avg),   static_cast<T *>(avg_sq),
                                    static_cast<T *>(max_avg_sq), *o};
                int64_t head = hmr::vector_head<T>(n, {param, grad, avg, avg_sq, max_avg_sq});
                hmr::launch_step(n, head, s, stream);
                return true;
            });
        });
    });
}

}  // extern "C"
