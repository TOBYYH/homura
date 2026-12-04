// Full optimizer steps. Keep each separate tensor operation's rounding, including the
// intermediate half values, and use explicit FMAs only where hmr_fused uses them.
#include <cmath>

#include "elem.hpp"
#include "kernel.hpp"

namespace hmr {
namespace {

__device__ inline float opt_fma(float x, float y, float z) { return fmaf(x, y, z); }
__device__ inline double opt_fma(double x, double y, double z) { return fma(x, y, z); }
__device__ inline float opt_sqrt(float x) { return sqrtf(x); }
__device__ inline double opt_sqrt(double x) { return sqrt(x); }

template <int DT>
__device__ inline typename Comp<DT>::C rounded(typename Comp<DT>::C x) {
    return up<DT>(down<DT>(x));
}

template <int DT>
__global__ void sgd_step_kernel(int64_t n, typename Elem<DT>::T *param,
                                const typename Elem<DT>::T *grad, typename Elem<DT>::T *moment,
                                hmr_sgd_options o) {
    using C = typename Comp<DT>::C;
    const C rate = rounded<DT>(static_cast<C>(-o.lr));
    const C decay = rounded<DT>(static_cast<C>(o.weight_decay));
    const C momentum = static_cast<C>(o.momentum);
    const C dampened = rounded<DT>(static_cast<C>(1.0 - o.dampening));
    const C nesterov = rounded<DT>(momentum);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const C p = up<DT>(param[i]);
        auto g = grad[i];
        if (o.maximize) g = down<DT>(-up<DT>(g));
        if (o.weight_decay != 0.0) g = down<DT>(opt_fma(p, decay, up<DT>(g)));
        C update = up<DT>(g);
        if (moment) {
            auto b = g;
            if (!o.initialize) {
                const C prev = rounded<DT>(up<DT>(moment[i]) * momentum);
                b = down<DT>(opt_fma(update, dampened, prev));
            }
            moment[i] = b;
            update = o.nesterov ? rounded<DT>(opt_fma(up<DT>(b), nesterov, update)) : up<DT>(b);
        }
        param[i] = down<DT>(opt_fma(update, rate, p));
    }
}

template <int DT>
__global__ void adam_step_kernel(int64_t n, typename Elem<DT>::T *param,
                                 const typename Elem<DT>::T *grad, typename Elem<DT>::T *avg,
                                 typename Elem<DT>::T *avg_sq, typename Elem<DT>::T *max_avg_sq,
                                 hmr_adam_options o) {
    using C = typename Comp<DT>::C;
    const C weight = static_cast<C>(1.0 - o.beta1);
    const bool small = weight < static_cast<C>(0.5);
    const C lerp = small ? weight : weight - static_cast<C>(1.0);
    const C beta2 = static_cast<C>(o.beta2);
    const C square_weight = static_cast<C>(1.0 - o.beta2);
    const C eps = rounded<DT>(static_cast<C>(o.eps));
    const C decay = rounded<DT>(static_cast<C>(o.weight_decay));
    const C decay_factor = static_cast<C>(o.decay_factor);
    const C correction = static_cast<C>(o.bias_correction2_sqrt);
    const C rate = static_cast<C>(-o.step_size);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        C p = up<DT>(param[i]);
        C g = up<DT>(grad[i]);
        if (o.maximize) g = rounded<DT>(-g);
        if (o.weight_decay != 0.0) {
            if (o.decoupled) {
                p = rounded<DT>(p * decay_factor);
            } else {
                g = rounded<DT>(opt_fma(p, decay, g));
            }
        }

        const C m = up<DT>(avg[i]);
        const auto first = down<DT>(opt_fma(lerp, g - m, small ? m : g));
        avg[i] = first;
        const C v = rounded<DT>(up<DT>(avg_sq[i]) * beta2);
        const auto second = down<DT>(opt_fma(square_weight * g, g, v));
        avg_sq[i] = second;
        C variance = up<DT>(second);
        if (max_avg_sq) {
            const C old = up<DT>(max_avg_sq[i]);
            variance = (old != old || old > variance) ? old : variance;
            const auto max = down<DT>(variance);
            max_avg_sq[i] = max;
            variance = up<DT>(max);
        }
        C denom = rounded<DT>(opt_sqrt(variance));
        denom = rounded<DT>(denom / correction);
        denom = rounded<DT>(denom + eps);
        param[i] = down<DT>(p + rate * up<DT>(first) / denom);
    }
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
                hmr::launch(hmr::sgd_step_kernel<DT>, hmr::blocks_for(n), dim3(hmr::kThreads), 0,
                            stream, n, static_cast<T *>(param), static_cast<const T *>(grad),
                            static_cast<T *>(moment), *o);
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
                hmr::launch(hmr::adam_step_kernel<DT>, hmr::blocks_for(n), dim3(hmr::kThreads), 0,
                            stream, n, static_cast<T *>(param), static_cast<const T *>(grad),
                            static_cast<T *>(avg), static_cast<T *>(avg_sq),
                            static_cast<T *>(max_avg_sq), *o);
                return true;
            });
        });
    });
}

}  // extern "C"
