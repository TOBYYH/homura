// Batch normalization: the forward pass (training and evaluation) and the gradients of homura's
// batch_norm, with the operations and roundings of its composite implementation
// (src/nn/functional/norm.rs and the backward node in src/autograd/formulas/norm.rs), which runs
// on every device. Each value here is computed by the same sequence of operations in the same
// dtypes, one rounding per operation and no contraction into fused multiply-adds
// (-ffp-contract=off), and the sums use the plans of csrc/reduce.hpp on the layouts the
// composite implementation reduces, so the results have its bits on the same GPU (review/M4.md,
// step 7, decision 7-2), except for the variance of a training pass that reads its input once
// (Shifted below; review/M5.md, step 5, decision 5-2). The sums accumulate in opmath (f32, or
// f64 for F64 inputs; decision D34) where the CPU accumulates in f64, so the results differ from
// the CPU's within rounding.
//
// Training: one reduction for the mean and the variance of each channel, or for F64 inputs and
// means given by the caller one for the mean and one for the sum of the squared deviations from
// it (a single kernel when the plan has no chunks), whose sink computes the saved statistics,
// the update of the running statistics and the coefficients alpha and beta of each channel; then
// one elementwise kernel, y = x * alpha + beta. Evaluation: one thread per
// channel for alpha and beta, then the same elementwise kernel. Backward: one reduction with two
// sums, of g and of (x - mean) * g, whose sink computes the parameters' gradients and the
// coefficients of the input's, then one elementwise kernel for the input's gradient.
#include <cmath>

#include "elem.hpp"
#include "reduce.hpp"

using hmr::guarded;

namespace hmr {
namespace {

// hmr_test_force_batch_norm_composite: 1 if this thread's batch norms run the composite
// implementation, 2 if their training statistics take two passes, with the composite's bits.
thread_local int32_t forced_composite = 0;
// hmr_test_batch_norm_calls: the calls that queued work on this thread, per entry point.
thread_local int64_t bn_calls[5] = {0, 0, 0, 0, 0};

// The dtype a batch norm of a DT input computes in, and the type of its values.
template <int DT>
constexpr int kOpmath = DT == HMR_F16 || DT == HMR_BF16 ? HMR_F32 : DT;
// PyTorch's accumulation type, in which the training statistics take their square root: f64 for
// F32 and F64 inputs, f32 for half precision.
template <int DT>
constexpr int kAcc = DT == HMR_F16 || DT == HMR_BF16 ? HMR_F32 : HMR_F64;
// The dtypes of the running statistics' update: `compute` (f64 for F64 statistics, else f32)
// and `wide`, for the variance (f64 for F32 statistics, else compute).
template <int PD>
constexpr int kCompute = PD == HMR_F64 ? HMR_F64 : HMR_F32;
template <int PD>
constexpr int kWide = PD == HMR_F32 ? HMR_F64 : kCompute<PD>;

template <int DT>
using Val = typename Elem<DT>::T;

// A Rust f64 scalar as the operand of an operation on a tensor of dtype D (an f32 or f64
// computation): `v as f32` rounds to nearest even.
template <int D>
__device__ inline Val<D> scalar(double v) {
    return static_cast<Val<D>>(v);
}

// An element widened to opmath, and an opmath value rounded to the element's dtype, for the
// per-element work: the hardware widening and the integer rounding of the elementwise kernels
// (elem.hpp's up and down). They give the values of `convert` (the copy kernel's conversions,
// which go through f64, slow on these GPUs), except for the payloads of NaNs.
template <int DT>
__device__ inline Val<kOpmath<DT>> load_op(Val<DT> x) {
    if constexpr (DT == HMR_F16 || DT == HMR_BF16) {
        return up<DT>(x);
    } else {
        return x;
    }
}
template <int DT>
__device__ inline Val<DT> store_op(Val<kOpmath<DT>> v) {
    if constexpr (DT == HMR_F16) {
        // Hardware v_cvt_f16_f32: bit-identical to down<HMR_F16> on every non-NaN f32 value;
        // only NaN payloads may differ.
        return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v));
    } else if constexpr (DT == HMR_BF16) {
        return down<DT>(v);
    } else {
        return v;
    }
}

// The square roots of the elementwise kernels (m_sqrt in elementwise.hip).
__device__ inline float root(float x) { return sqrtf(x); }
__device__ inline double root(double x) { return sqrt(x); }

// The source offset of element o of a tensor of any layout (its row-major index decomposed).
__device__ inline int64_t logical_offset(const hmr_tensor_desc &d, int64_t o) {
    int64_t off = d.offset;
    for (int k = d.ndim - 1; k >= 0; --k) {
        int64_t size = d.sizes[k];
        int64_t q = o / size;
        off += (o - q * size) * d.strides[k];
        o = q;
    }
    return off;
}

// The sum of a channel's inputs in opmath, as `mean_dim` sums the opmath copy of the input
// (reduce.hpp's FloatFold of the opmath dtype, whose accumulator is opmath).
template <int DT>
struct InputFold {
    using T = Val<DT>;
    using Acc = Val<kOpmath<DT>>;
    __device__ Acc init() const { return Acc(0); }
    __device__ Acc load(T x, int64_t, int64_t) const { return load_op<DT>(x); }
    __device__ Acc combine(Acc a, Acc b) const { return a + b; }
};

template <int DT>
struct MeanInto {
    Val<kOpmath<DT>> *means;
    __device__ void put(int64_t o, Val<kOpmath<DT>> a, int64_t count) const {
        means[o] = mean_of_sum(a, count);
    }
};

// The squared deviations as the composite implementation computes them: x - mean and its square
// in opmath (the mean is opmath's), then summed in opmath.
template <int DT>
struct Deviations {
    using T = Val<DT>;
    using O = Val<kOpmath<DT>>;
    using Acc = O;
    const O *means;
    O mean;
    __device__ Acc init() const { return Acc(0); }
    __device__ Acc load(T x, int64_t o, int64_t) const {
        O d = load_op<DT>(x) - (means != nullptr ? means[o] : mean);
        return d * d;
    }
    __device__ Acc combine(Acc a, Acc b) const { return a + b; }
};

// The mean and the variance in one pass: Σx in InputFold's order (so the mean has its bits), and
// Σd and Σd² of the differences d = x - shift from a value among the channel's own, from which
// the sum of the squared deviations is Σd² - (Σd)² / count. A difference from a nearby value is
// (almost) exact, so a large mean costs no digits, unlike in Σx² - (Σx)² / count and in the
// deviations from a rounded mean; what cancels is the square of the shift's distance from the
// mean, in units of the variance (target/m5/step5/pre/stats_sim2.py compares the errors).
//
// The shift is the mean of the middle two of eight elements, so that a few outliers among them
// don't move it away from the others. Every chunk and lane of a channel finds the same one. Where
// it is far from the mean of a chunk nevertheless (moments_kernel), the chunk is folded again.
constexpr int kShiftSamples = 8;
constexpr int kCancels = 16;

template <int DT>
struct Shifted {
    using T = Val<DT>;
    using O = Val<kOpmath<DT>>;
    struct Acc {
        O sum;
        O d;
        O d2;
    };
    // The elements' source offsets from the channel's first one.
    int64_t samples[kShiftSamples];
    O shift;
    __device__ void begin(const T *src) {
        O v[kShiftSamples];
#pragma unroll
        for (int k = 0; k < kShiftSamples; ++k) v[k] = load_op<DT>(src[samples[k]]);
        auto order = [&](int i, int j) {
            O lo = v[i] < v[j] ? v[i] : v[j];
            O hi = v[i] < v[j] ? v[j] : v[i];
            v[i] = lo;
            v[j] = hi;
        };
        // Batcher's sorting network of eight.
        order(0, 1), order(2, 3), order(4, 5), order(6, 7);
        order(0, 2), order(1, 3), order(4, 6), order(5, 7);
        order(1, 2), order(5, 6);
        order(0, 4), order(1, 5), order(2, 6), order(3, 7);
        order(2, 4), order(3, 5);
        order(1, 2), order(3, 4), order(5, 6);
        shift = v[3] * O(0.5) + v[4] * O(0.5);
    }
    __device__ Acc init() const { return Acc{O(0), O(0), O(0)}; }
    __device__ Acc load(T x, int64_t, int64_t) const {
        O v = load_op<DT>(x);
        O d = v - shift;
        return Acc{v, d, d * d};
    }
    __device__ Acc combine(Acc a, Acc b) const {
        return Acc{a.sum + b.sum, a.d + b.d, a.d2 + b.d2};
    }
    // The sum of the squared deviations of `n` elements.
    static __device__ O squares(Acc a, O n) {
        O s = a.d2 - a.d * (a.d / n);
        // Squares beyond the dtype stay infinite; rounding can't make the sum negative. A NaN
        // stays one.
        if (__builtin_isinf(a.d2) && __builtin_isfinite(a.d)) s = a.d2;
        return s < O(0) ? O(0) : s;
    }
    // Whether `squares` lost more digits than rounding the elements does: (Σd)² / n, the part
    // that cancels, is over kCancels times the rest, or Σd² is beyond the dtype.
    static __device__ bool cancels(Acc a, O n) {
        if (a.d2 == O(0) || !__builtin_isfinite(a.d)) return false;
        return !(a.d * (a.d / n) <= O(kCancels) * squares(a, n)) || __builtin_isinf(a.d2);
    }
};

// Where Shifted looks: eight elements spread unevenly (multiples of the golden ratio, in
// 1 / 65536 of the elements), so that they don't all fall on the same place of each image.
template <int DT>
Shifted<DT> shifted_fold(const ReduceArgs &a) {
    constexpr int64_t kAt[kShiftSamples] = {20251, 60755, 35722, 10690, 51193, 26161, 1128, 41632};
    const ReducePlan &p = a.plan;
    Shifted<DT> f{};
    for (int k = 0; k < kShiftSamples; ++k) {
        int64_t j = (p.nred >> 16) * kAt[k] + (((p.nred & 65535) * kAt[k]) >> 16);
        f.samples[k] = row_offset(a.red, j / p.row) + (j % p.row) * p.step;
    }
    return f;
}

// What a training pass computes per channel from its mean and sum of squared deviations
// (BatchNorm::saved_stats, update_running_stats and the coefficients of batch_norm).
template <int DT, int PD>
struct Finish {
    static constexpr int OP = kOpmath<DT>;
    using O = Val<OP>;
    using P = Val<PD>;
    O *saved_mean;
    O *saved_invstd;
    O *alpha;
    O *beta;
    const P *weight;
    const P *bias;
    hmr_tensor_desc running_mean;
    hmr_tensor_desc running_var;
    double eps;
    double momentum;
    bool update;

    __device__ void finish(int64_t o, O mean, O var_sum, int64_t count) const {
        constexpr int A = kAcc<DT>;
        // invstd = 1 / sqrt(var_sum / n + eps), divided in opmath, the rest in A.
        O var = var_sum / scalar<OP>(static_cast<double>(count));
        Val<A> v = convert<A, OP>(var) + scalar<A>(eps);
        Val<A> invstd = Val<A>(1) / root(v);
        // Both rounded to param_dtype and back.
        O mean_s = convert<OP, PD>(convert<PD, OP>(mean));
        O invstd_s = convert<OP, PD>(convert<PD, A>(invstd));
        saved_mean[o] = mean_s;
        saved_invstd[o] = invstd_s;
        if (update) update_running(o, mean, var_sum, count);
        O a = weight != nullptr ? invstd_s * convert<OP, PD>(weight[o]) : invstd_s;
        O shift = mean_s * a;
        // Without a bias, -shift + 0, which turns -0 into 0.
        O b = bias != nullptr ? convert<OP, PD>(bias[o]) - shift : -shift + O(0);
        alpha[o] = a;
        beta[o] = b;
    }

    // running = momentum * batch + (1 - momentum) * running, with the unbiased variance, in the
    // dtypes and order of update_running_stats.
    __device__ void update_running(int64_t o, O mean, O var_sum, int64_t count) const {
        constexpr int C = kCompute<PD>;
        constexpr int W = kWide<PD>;
        // The momentum and its complement as the Rust side forms them: f64 for F64 statistics,
        // else `m = momentum as f32` and `1 - m` in f32.
        double m, rest;
        if constexpr (C == HMR_F64) {
            m = momentum;
            rest = 1.0 - momentum;
        } else {
            float mf = static_cast<float>(momentum);
            m = mf;
            rest = 1.0f - mf;
        }
        P *rm = static_cast<P *>(running_mean.data) + logical_offset(running_mean, o);
        P *rv = static_cast<P *>(running_var.data) + logical_offset(running_var, o);
        Val<C> new_mean =
            convert<C, OP>(mean) * scalar<C>(m) + convert<C, PD>(*rm) * scalar<C>(rest);
        Val<C> unbiased = convert<C, OP>(var_sum) / scalar<C>(static_cast<double>(count - 1));
        Val<C> kept = convert<C, PD>(*rv) * scalar<C>(rest);
        Val<W> new_var = convert<W, C>(unbiased) * scalar<W>(m) + convert<W, C>(kept);
        *rm = convert<PD, C>(new_mean);
        *rv = convert<PD, W>(new_var);
    }
};

// Finish as the sink of the deviations' reduction, with the means from the first reduction.
template <int DT, int PD>
struct FinishSink {
    Finish<DT, PD> f;
    const Val<kOpmath<DT>> *means;
    __device__ void put(int64_t o, Val<kOpmath<DT>> sq, int64_t count) const {
        f.finish(o, means[o], sq, count);
    }
};

// The sum, the mean (from the channel's shift), the sum of the squared deviations and the count of
// a chunk, and those of two chunks together (Chan, Golub and LeVeque): the squares only grow, so
// that no digits are lost however far apart the means are. The accumulated mean counts from
// `origin`, the first chunk's: next to a mean far from the shift, the steps by which it moves
// would be lost.
template <int DT>
struct Moments {
    using O = Val<kOpmath<DT>>;
    struct Acc {
        O sum;
        O mean;
        O squares;
        O n;
    };
    O origin;
    __device__ Acc init() const { return Acc{O(0), O(0), O(0), O(0)}; }
    __device__ Acc combine(Acc a, Acc b) const {
        O n = a.n + b.n;
        O d = (b.mean - origin) - a.mean;
        O step = d * (b.n / n);
        return Acc{a.sum + b.sum, a.mean + step, a.squares + b.squares + step * d * a.n, n};
    }
};

// Finish as the sink of the moments.
template <int DT, int PD>
struct MomentsSink {
    Finish<DT, PD> f;
    __device__ void put(int64_t o, typename Moments<DT>::Acc a, int64_t count) const {
        f.finish(o, mean_of_sum(a.sum, count), a.squares, count);
    }
};

// reduce_kernel for the shifted fold: the moments of each channel, or chunk of one. A group whose
// squares cancel folds its elements again, from their mean, which is close to them: what is lost
// then is of second order. That takes another pass over the elements, for the few chunks whose
// mean is over sqrt(kCancels) deviations from the shift; the others of the block wait for it.
template <int G, bool MANY, int DT, int PD>
__global__ void __launch_bounds__(kThreads)
    moments_kernel(ReduceArgs a, Shifted<DT> op, MomentsSink<DT, PD> sink) {
    using O = Val<kOpmath<DT>>;
    using Acc = typename Shifted<DT>::Acc;
    using Part = typename Moments<DT>::Acc;
    constexpr int P = kThreads / G;
    const ReducePlan &p = a.plan;
    int lane = threadIdx.x % G;
    int group = threadIdx.x / G;
    int slot = group;
    int64_t c = blockIdx.y;
    bool used = true;
    if constexpr (MANY) {
        if (c * chunks_per_block<P>(p.nout) >= p.splits) return;  // a padded block
        BlockPart part = block_part<P>(c, slot, p.nout);
        c = part.c;
        slot = part.slot;
        used = part.used && c < p.splits;
    } else {
        if (c >= p.splits) return;
    }
    int64_t j0 = c * p.chunk;
    int64_t j1 = j0 + p.chunk < p.nred ? j0 + p.chunk : p.nred;
    O n = static_cast<O>(j1 - j0);
    // The means of the groups that fold again.
    __shared__ O means[P];
    __shared__ bool again[P];
    for (int64_t tile = blockIdx.x; tile * P < p.nout; tile += gridDim.x) {
        int64_t o = tile * P + slot;
        bool valid = used && o < p.nout;
        int64_t base = valid ? kept_offset(a.kept, o) : 0;
        Acc acc = op.init();
        if (valid) {
            op.begin(static_cast<const Val<DT> *>(a.kept.data) + base);
            acc = fold_range<G>(op, a, o, base, j0, j1, lane);
        }
        acc = group_combine<G>(op, acc);
        bool cancels = lane == 0 && valid && Shifted<DT>::cancels(acc, n);
        Part part{acc.sum, acc.d / n, Shifted<DT>::squares(acc, n), n};
        if (__syncthreads_or(cancels)) {
            if (lane == 0) {
                means[group] = part.mean;
                again[group] = cancels;
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            Acc rest = op.init();
            if (again[group]) {
                op.shift += means[group];
                rest = fold_range<G>(op, a, o, base, j0, j1, lane);
            }
            rest = group_combine<G>(op, rest);
            if (cancels) {
                part.mean += rest.d / n;
                part.squares = Shifted<DT>::squares(rest, n);
            }
        }
        if (lane == 0 && valid) {
            if (p.splits == 1) {
                sink.put(o, part, p.nred);
            } else {
                static_cast<Part *>(a.partials)[c * p.nout + o] = part;
            }
        }
    }
}

// combine_kernel for the moments.
template <int DT, int PD>
__global__ void __launch_bounds__(kThreads)
    moments_combine_kernel(ReduceArgs a, MomentsSink<DT, PD> sink) {
    const ReducePlan &p = a.plan;
    const auto *parts = static_cast<const typename Moments<DT>::Acc *>(a.partials);
    for (int64_t o = blockIdx.x * int64_t{kThreads} + threadIdx.x; o < p.nout;
         o += int64_t{gridDim.x} * kThreads) {
        Moments<DT> op{parts[o].mean};
        sink.put(o, combine_chunks(op, parts, p.nout, p.splits, o), p.nred);
    }
}

// launch_reduce for the moments.
template <int DT, int PD>
void launch_moments(const ReduceArgs &a, const Finish<DT, PD> &f, hipStream_t s) {
    static_assert(sizeof(typename Moments<DT>::Acc) <= kReducePartialBytes);
    const ReducePlan &p = a.plan;
    if (p.nout == 0) return;
    const Shifted<DT> op = shifted_fold<DT>(a);
    const MomentsSink<DT, PD> sink{f};
    with_group(p.group, [&](auto g) {
        constexpr int G = decltype(g)::v;
        if constexpr (kThreads / G > 1) {
            if (p.splits > 1 && chunks_per_block<kThreads / G>(p.nout) > 1) {
                launch(moments_kernel<G, true, DT, PD>, plan_grid<G>(p), dim3(kThreads), 0, s, a,
                       op, sink);
                return;
            }
        }
        launch(moments_kernel<G, false, DT, PD>, plan_grid<G>(p), dim3(kThreads), 0, s, a, op,
               sink);
    });
    if (p.splits > 1) {
        launch(moments_combine_kernel<DT, PD>, blocks_for(p.nout), dim3(kThreads), 0, s, a, sink);
    }
}

// A plan without chunks in one kernel: each group folds its channel's sum, rounds the mean to
// opmath, folds the squared deviations from it, and finishes the channel; the same folds and
// tree as the two passes of launch_reduce, so the bits are the same (as deviations_kernel).
template <int G, int DT, int PD>
__global__ void __launch_bounds__(kThreads) stats_kernel(ReduceArgs a, Finish<DT, PD> f) {
    if (blockIdx.y != 0) return;
    constexpr int P = kThreads / G;
    const ReducePlan &p = a.plan;
    int lane = threadIdx.x % G;
    int slot = threadIdx.x / G;
    using O = Val<kOpmath<DT>>;
    InputFold<DT> fold;
    for (int64_t tile = blockIdx.x; tile * P < p.nout; tile += gridDim.x) {
        int64_t o = tile * P + slot;
        bool valid = o < p.nout;
        int64_t base = valid ? kept_offset(a.kept, o) : 0;
        O sum = valid ? fold_range<G>(fold, a, o, base, 0, p.nred, lane) : fold.init();
        sum = group_combine<G>(fold, sum);
        Deviations<DT> dev{nullptr, mean_of_sum(sum, p.nred)};
        O sq = valid ? fold_range<G>(dev, a, o, base, 0, p.nred, lane) : dev.init();
        sq = group_combine<G>(dev, sq);
        if (lane == 0 && valid) f.finish(o, dev.mean, sq, p.nred);
    }
}

// The training statistics: with `given` (the means of a source of another layout, computed by
// hmr_reduce) only the deviations; else the shifted fold. For F64 inputs, whose moments would be
// larger than a partial result, and in the two-pass test mode: one kernel without chunks, or
// the means into `means` and then the deviations.
template <int DT, int PD>
void launch_stats(const ReduceArgs &a, const Finish<DT, PD> &f, const Val<kOpmath<DT>> *given,
                  Val<kOpmath<DT>> *means, hipStream_t s) {
    const ReducePlan &p = a.plan;
    if (given != nullptr) {
        launch_reduce(a, Deviations<DT>{given, 0}, FinishSink<DT, PD>{f, given}, s);
        return;
    }
    if constexpr (DT != HMR_F64) {
        if (forced_composite != 2) {
            launch_moments(a, f, s);
            return;
        }
    }
    if (p.splits == 1) {
        with_group(p.group, [&](auto g) {
            constexpr int G = decltype(g)::v;
            launch(stats_kernel<G, DT, PD>, plan_grid<G>(p), dim3(kThreads), 0, s, a, f);
        });
    } else {
        launch_reduce(a, InputFold<DT>{}, MeanInto<DT>{means}, s);
        launch_reduce(a, Deviations<DT>{means, 0}, FinishSink<DT, PD>{f, means}, s);
    }
}

// The evaluation statistics of each channel from the running ones. Forward: invstd =
// 1 / sqrt(var + eps) in opmath, then alpha and beta. Backward: the mean in opmath and invstd
// computed in f64 and rounded to opmath, as the backward node does.
template <int DT, int PD, bool BACKWARD>
__global__ void __launch_bounds__(kThreads)
    eval_stats_kernel(hmr_batch_norm_desc d, int64_t channels) {
    constexpr int OP = kOpmath<DT>;
    using O = Val<OP>;
    using P = Val<PD>;
    for (int64_t o = blockIdx.x * int64_t{kThreads} + threadIdx.x; o < channels;
         o += int64_t{gridDim.x} * kThreads) {
        P rm = static_cast<const P *>(d.running_mean.data)[logical_offset(d.running_mean, o)];
        P rv = static_cast<const P *>(d.running_var.data)[logical_offset(d.running_var, o)];
        O mean = convert<OP, PD>(rm);
        if constexpr (BACKWARD) {
            double v = convert<HMR_F64, PD>(rv) + d.eps;
            double invstd = 1.0 / root(v);
            static_cast<O *>(d.saved_mean)[o] = mean;
            static_cast<O *>(d.saved_invstd)[o] = convert<OP, HMR_F64>(invstd);
        } else {
            O v = convert<OP, PD>(rv) + scalar<OP>(d.eps);
            O invstd = O(1) / root(v);
            const P *w = static_cast<const P *>(d.weight);
            const P *b = static_cast<const P *>(d.bias);
            O a = w != nullptr ? invstd * convert<OP, PD>(w[o]) : invstd;
            O shift = mean * a;
            O beta = b != nullptr ? convert<OP, PD>(b[o]) - shift : -shift + O(0);
            static_cast<O *>(d.coef_a)[o] = a;
            static_cast<O *>(d.coef_b)[o] = beta;
        }
    }
}

// The channel (dimension 1) of element i of a row-major [N, C, inner...] tensor; 32-bit
// division where every index fits.
template <bool NARROW>
__device__ inline int64_t channel_of(int64_t i, int64_t inner, int64_t channels) {
    if constexpr (NARROW) {
        uint32_t q = static_cast<uint32_t>(i) / static_cast<uint32_t>(inner);
        return q % static_cast<uint32_t>(channels);
    } else {
        return (i / inner) % channels;
    }
}

// The element offsets of index i in each operand: contiguous ones (FLAT) at offset + i.
template <int N, bool FLAT>
__device__ inline void operand_offsets(const Operands<N> &ops, int64_t i, int64_t (&o)[N]) {
    if constexpr (FLAT) {
        for (int k = 0; k < N; ++k) o[k] = ops.d[k].offset + i;
    } else {
        offsets_n(ops, i, o);
    }
}

// Per-element affine: out = x * alpha + beta (opmath, rounded to the dtype, no FMA contraction).
template <int DT>
__device__ inline Val<DT> apply_elem(Val<DT> x, Val<kOpmath<DT>> a, Val<kOpmath<DT>> b) {
    Val<kOpmath<DT>> scaled = load_op<DT>(x) * a;
    Val<kOpmath<DT>> y = scaled + b;
    return store_op<DT>(y);
}

// out = x * alpha + beta (opmath, rounded to the dtype): batch_norm's `x.mul(alpha).add(beta)`.
template <int DT, bool FLAT, bool NARROW>
__global__ void __launch_bounds__(kThreads)
    apply_kernel(Operands<2> ops, int64_t n, int64_t inner, int64_t channels,
                 const Val<kOpmath<DT>> *alpha, const Val<kOpmath<DT>> *beta) {
    Val<DT> *out = static_cast<Val<DT> *>(ops.d[0].data);
    const Val<DT> *x = static_cast<const Val<DT> *>(ops.d[1].data);
    for (int64_t i = blockIdx.x * int64_t{kThreads} + threadIdx.x; i < n;
         i += int64_t{gridDim.x} * kThreads) {
        int64_t c = channel_of<NARROW>(i, inner, channels);
        int64_t at[2];
        operand_offsets<2, FLAT>(ops, i, at);
        out[at[0]] = apply_elem<DT>(x[at[1]], alpha[c], beta[c]);
    }
}

// Contiguous out = x * alpha + beta mapped per (n, c) slice: G = 32 (8 slices per block, small
// inner >= 32) or G = 256 (bps blocks per slice, inner >= 512). Loads alpha[c] and beta[c] once
// per slice and uses 128-bit vector loads/stores when dst and src share mod-16 alignment.
template <int DT, int G>
__global__ void __launch_bounds__(kThreads)
    apply_slice_kernel(Val<DT> *out_base, const Val<DT> *x_base, int64_t nc_total, int64_t inner,
                       int64_t channels, int64_t bps, int64_t total_blocks,
                       const Val<kOpmath<DT>> *alpha, const Val<kOpmath<DT>> *beta) {
    using T = Val<DT>;
    using O = Val<kOpmath<DT>>;
    constexpr int V = 16 / static_cast<int>(sizeof(T));
    constexpr int kSlices = kThreads / G;
    const int lane = threadIdx.x % G;
    const int slot = threadIdx.x / G;
    const int64_t stride = bps * G;
    for (int64_t bid = blockIdx.x; bid < total_blocks; bid += gridDim.x) {
        int64_t nc, bx;
        if constexpr (G == 32) {
            nc = bid * kSlices + slot;
            bx = 0;
            if (nc >= nc_total) continue;
        } else {
            nc = bid / bps;
            bx = bid - nc * bps;
        }
        int64_t c = nc % channels;
        O a = alpha[c];
        O b = beta[c];
        T *dst = out_base + nc * inner;
        const T *src = x_base + nc * inner;
        int64_t base_tid = bx * G + lane;
        uintptr_t da = reinterpret_cast<uintptr_t>(dst) & 15u;
        uintptr_t sa = reinterpret_cast<uintptr_t>(src) & 15u;
        if (da == sa) {
            int64_t pre = static_cast<int64_t>((16u - da) & 15u) / static_cast<int64_t>(sizeof(T));
            if (pre > inner) pre = inner;
            if (bx == 0 && lane < pre) {
                dst[lane] = apply_elem<DT>(src[lane], a, b);
            }
            int64_t rem = inner - pre;
            int64_t vec_n = rem / V;
            uint4 *dv = reinterpret_cast<uint4 *>(dst + pre);
            const uint4 *sv = reinterpret_cast<const uint4 *>(src + pre);
            for (int64_t vi = base_tid; vi < vec_n; vi += stride) {
                uint4 raw = sv[vi];
                T xv[V], yv[V];
                __builtin_memcpy(xv, &raw, 16);
                #pragma unroll
                for (int k = 0; k < V; ++k) yv[k] = apply_elem<DT>(xv[k], a, b);
                uint4 res;
                __builtin_memcpy(&res, yv, 16);
                dv[vi] = res;
            }
            int64_t tail = pre + vec_n * V;
            if (bx == 0 && tail + lane < inner) {
                dst[tail + lane] = apply_elem<DT>(src[tail + lane], a, b);
            }
        } else {
            for (int64_t i = base_tid; i < inner; i += stride) {
                dst[i] = apply_elem<DT>(src[i], a, b);
            }
        }
    }
}

// The two sums of the backward pass, sum = Σ g and dotp = Σ (x - mean) * g (each term in
// opmath), over the source x and the contiguous gradient g (whose first element aligns with
// x[x_offset]).
// Both summed in opmath, each as its own FloatFold would.
template <class O>
struct SumPair {
    O sum;
    O dotp;
};

template <int DT>
struct GradSums {
    using T = Val<DT>;
    using O = Val<kOpmath<DT>>;
    using Acc = SumPair<O>;
    const T *x;
    const T *g;
    int64_t x_offset;
    const O *mean;
    __device__ Acc init() const { return Acc{O(0), O(0)}; }
    __device__ Acc load_at(int64_t at, int64_t o) const {
        O go = load_op<DT>(g[at - x_offset]);
        O centered = load_op<DT>(x[at]) - mean[o];
        return Acc{go, centered * go};
    }
    __device__ Acc combine(Acc a, Acc b) const { return Acc{a.sum + b.sum, a.dotp + b.dotp}; }
};

// The per-channel results of the backward sums: the parameters' gradients and, in training,
// k = dotp * invstd * invstd / n and grad_mean = sum / n, as NativeBatchNormBackward0.
template <int DT, int PD>
struct GradSink {
    static constexpr int OP = kOpmath<DT>;
    using O = Val<OP>;
    using P = Val<PD>;
    const O *invstd;
    const O *given_sum;
    O *k;
    O *grad_mean;
    P *grad_weight;
    P *grad_bias;
    __device__ void put(int64_t o, SumPair<O> a, int64_t count) const {
        O sum = given_sum != nullptr ? given_sum[o] : a.sum;
        O dotp = a.dotp;
        O inv = invstd[o];
        if (grad_bias != nullptr) grad_bias[o] = convert<PD, OP>(sum);
        if (grad_weight != nullptr) grad_weight[o] = convert<PD, OP>(dotp * inv);
        if (k != nullptr) {
            O n = scalar<OP>(static_cast<double>(count));
            k[o] = dotp * inv * inv / n;
            grad_mean[o] = sum / n;
        }
    }
};

// Per-element input gradient in opmath, rounded to the dtype, preserving operation order.
template <int DT, bool TRAINING>
__device__ inline Val<DT> input_grad_elem(Val<DT> gv, Val<DT> xv, Val<kOpmath<DT>> mean,
                                          Val<kOpmath<DT>> invstd, Val<kOpmath<DT>> kv,
                                          Val<kOpmath<DT>> gm, bool has_w, Val<kOpmath<DT>> w) {
    using O = Val<kOpmath<DT>>;
    O go = load_op<DT>(gv);
    O r;
    if constexpr (TRAINING) {
        O centered = load_op<DT>(xv) - mean;
        O t = go - gm;
        O u = centered * kv;
        r = (t - u) * invstd;
    } else {
        r = go * invstd;
    }
    if (has_w) r = r * w;
    return store_op<DT>(r);
}

// The input's gradient: (g - grad_mean - (x - mean) * k) * invstd in training, g * invstd in
// evaluation, then times the weight, in opmath, rounded to the dtype.
template <int DT, int PD, bool TRAINING, bool FLAT, bool NARROW>
__global__ void __launch_bounds__(kThreads)
    input_grad_kernel(Operands<3> ops, int64_t n, int64_t inner, hmr_batch_norm_desc d) {
    constexpr int OP = kOpmath<DT>;
    using O = Val<OP>;
    using P = Val<PD>;
    Val<DT> *out = static_cast<Val<DT> *>(ops.d[0].data);
    const Val<DT> *g = static_cast<const Val<DT> *>(ops.d[1].data);
    const Val<DT> *x = static_cast<const Val<DT> *>(ops.d[2].data);
    const O *mean = static_cast<const O *>(d.mean);
    const O *invstd = static_cast<const O *>(d.invstd);
    const O *k = static_cast<const O *>(d.coef_a);
    const O *grad_mean = static_cast<const O *>(d.coef_b);
    const P *w = static_cast<const P *>(d.weight);
    for (int64_t i = blockIdx.x * int64_t{kThreads} + threadIdx.x; i < n;
         i += int64_t{gridDim.x} * kThreads) {
        int64_t c = channel_of<NARROW>(i, inner, d.channels);
        int64_t at[3];
        operand_offsets<3, FLAT>(ops, i, at);
        O mc = O(0), kc = O(0), gmc = O(0);
        Val<DT> xv = Val<DT>{};
        if constexpr (TRAINING) {
            mc = mean[c];
            kc = k[c];
            gmc = grad_mean[c];
            xv = x[at[2]];
        }
        bool has_w = w != nullptr;
        O wc = has_w ? load_op<PD>(w[c]) : O(0);
        out[at[0]] = input_grad_elem<DT, TRAINING>(g[at[1]], xv, mc, invstd[c], kc, gmc, has_w, wc);
    }
}

// Contiguous input gradient mapped per (n, c) slice with 128-bit vector loads/stores and
// per-slice channel coefficients cached in registers.
template <int DT, int PD, bool TRAINING, int G>
__global__ void __launch_bounds__(kThreads)
    input_grad_slice_kernel(Val<DT> *out_base, const Val<DT> *g_base, const Val<DT> *x_base,
                            int64_t nc_total, int64_t inner, int64_t bps, int64_t total_blocks,
                            hmr_batch_norm_desc d) {
    using T = Val<DT>;
    using O = Val<kOpmath<DT>>;
    using P = Val<PD>;
    constexpr int V = 16 / static_cast<int>(sizeof(T));
    constexpr int kSlices = kThreads / G;
    const int lane = threadIdx.x % G;
    const int slot = threadIdx.x / G;
    const int64_t stride = bps * G;
    const O *mean_p = static_cast<const O *>(d.mean);
    const O *invstd_p = static_cast<const O *>(d.invstd);
    const O *k_p = static_cast<const O *>(d.coef_a);
    const O *gm_p = static_cast<const O *>(d.coef_b);
    const P *w_p = static_cast<const P *>(d.weight);
    const bool has_w = w_p != nullptr;
    for (int64_t bid = blockIdx.x; bid < total_blocks; bid += gridDim.x) {
        int64_t nc, bx;
        if constexpr (G == 32) {
            nc = bid * kSlices + slot;
            bx = 0;
            if (nc >= nc_total) continue;
        } else {
            nc = bid / bps;
            bx = bid - nc * bps;
        }
        int64_t c = nc % d.channels;
        O iv = invstd_p[c];
        O mc = O(0), kc = O(0), gmc = O(0);
        if constexpr (TRAINING) {
            mc = mean_p[c];
            kc = k_p[c];
            gmc = gm_p[c];
        }
        O wc = has_w ? load_op<PD>(w_p[c]) : O(0);
        T *dst = out_base + nc * inner;
        const T *gs = g_base + nc * inner;
        const T *xs = TRAINING ? (x_base + nc * inner) : nullptr;
        int64_t base_tid = bx * G + lane;
        uintptr_t da = reinterpret_cast<uintptr_t>(dst) & 15u;
        uintptr_t ga = reinterpret_cast<uintptr_t>(gs) & 15u;
        bool aligned_match = (da == ga);
        if constexpr (TRAINING) {
            aligned_match = aligned_match && (da == (reinterpret_cast<uintptr_t>(xs) & 15u));
        }
        if (aligned_match) {
            int64_t pre = static_cast<int64_t>((16u - da) & 15u) / static_cast<int64_t>(sizeof(T));
            if (pre > inner) pre = inner;
            if (bx == 0 && lane < pre) {
                T xv = TRAINING ? xs[lane] : T{};
                dst[lane] = input_grad_elem<DT, TRAINING>(gs[lane], xv, mc, iv, kc, gmc, has_w, wc);
            }
            int64_t rem = inner - pre;
            int64_t vec_n = rem / V;
            uint4 *dv = reinterpret_cast<uint4 *>(dst + pre);
            const uint4 *gv = reinterpret_cast<const uint4 *>(gs + pre);
            const uint4 *xv_ptr = TRAINING ? reinterpret_cast<const uint4 *>(xs + pre) : nullptr;
            for (int64_t vi = base_tid; vi < vec_n; vi += stride) {
                uint4 gr = gv[vi];
                T g_arr[V], x_arr[V], r_arr[V];
                __builtin_memcpy(g_arr, &gr, 16);
                if constexpr (TRAINING) {
                    uint4 xr = xv_ptr[vi];
                    __builtin_memcpy(x_arr, &xr, 16);
                }
                #pragma unroll
                for (int k = 0; k < V; ++k) {
                    T xk = TRAINING ? x_arr[k] : T{};
                    r_arr[k] = input_grad_elem<DT, TRAINING>(g_arr[k], xk, mc, iv, kc, gmc, has_w, wc);
                }
                uint4 res;
                __builtin_memcpy(&res, r_arr, 16);
                dv[vi] = res;
            }
            int64_t tail = pre + vec_n * V;
            if (bx == 0 && tail + lane < inner) {
                T xv = TRAINING ? xs[tail + lane] : T{};
                dst[tail + lane] =
                    input_grad_elem<DT, TRAINING>(gs[tail + lane], xv, mc, iv, kc, gmc, has_w, wc);
            }
        } else {
            for (int64_t i = base_tid; i < inner; i += stride) {
                T xv = TRAINING ? xs[i] : T{};
                dst[i] = input_grad_elem<DT, TRAINING>(gs[i], xv, mc, iv, kc, gmc, has_w, wc);
            }
        }
    }
}

// Calls body(Tag<DT>{}, Tag<PD>{}) for the dtypes of a batch norm: a float input with parameters
// of its dtype, or a half precision input with F32 parameters; false for other pairs.
template <class B>
bool with_dtypes(int dtype, int param_dtype, B &&body) {
    return select(dtype, FloatDtypes{}, [&](auto t) {
        constexpr int DT = decltype(t)::v;
        if (param_dtype == DT) return body(t, t);
        if constexpr (DT == HMR_F16 || DT == HMR_BF16) {
            if (param_dtype == HMR_F32) return body(t, Tag<HMR_F32>{});
        }
        return false;
    });
}

// The elementwise launch over n elements with the operands' layouts: FLAT when all are
// contiguous, NARROW when the indices fit 32 bits.
template <int N, class B>
void with_layout(const Operands<N> &ops, int64_t n, B &&body) {
    bool flat = true;
    for (int k = 0; k < N; ++k) {
        int64_t stride = 1;
        for (int dim = ops.d[k].ndim - 1; dim >= 0; --dim) {
            if (ops.d[k].sizes[dim] != 1 && ops.d[k].strides[dim] != stride) flat = false;
            stride *= ops.d[k].sizes[dim];
        }
    }
    bool narrow = n <= int64_t{UINT32_MAX};
    if (flat) {
        narrow ? body(Tag<1>{}, Tag<1>{}) : body(Tag<1>{}, Tag<0>{});
    } else {
        narrow ? body(Tag<0>{}, Tag<1>{}) : body(Tag<0>{}, Tag<0>{});
    }
}

// The elements per channel and batch (the product of the sizes after the first two) and the
// channels of an [N, C, ...] description; false unless it has at least two dimensions.
bool channel_shape(const hmr_tensor_desc &d, int64_t &inner, int64_t &channels) {
    if (d.ndim < 2) return false;
    channels = d.sizes[1];
    inner = 1;
    for (int k = 2; k < d.ndim; ++k) inner *= d.sizes[k];
    return true;
}

// Checks a batch norm's reduction and builds its arguments, with the workspace (means, then the
// partial results) when it needs one.
hmr_status bn_reduce_args(const hmr_tensor_desc &kept, const hmr_tensor_desc &red, bool backward,
                          ReduceArgs &a, int64_t &means, int64_t &need) {
    int64_t n = 0;
    if (hmr_status s = check_desc(kept, n)) return s;
    if (hmr_status s = check_desc(red, n)) return s;
    if (red.dtype != kept.dtype) return fail(HMR_INVALID, "batch norm descriptions differ");
    a.kept = kept;
    a.red = red;
    a.plan = make_plan(kept, red);
    a.partials = nullptr;
    means = 0;
    if (!backward && a.plan.splits > 1) {
        int64_t mbytes = 0, padded = 0;
        if (!checked_mul(a.plan.nout, 8, mbytes) || !checked_add(mbytes, 15, padded)) {
            return fail(HMR_INVALID, "a batch norm's workspace overflows");
        }
        means = (padded / 16) * 16;
    }
    int64_t pbytes = 0;
    if (a.plan.splits > 1) {
        int64_t sn = 0;
        if (!checked_mul(a.plan.splits, a.plan.nout, sn) ||
            !checked_mul(sn, kReducePartialBytes, pbytes)) {
            return fail(HMR_INVALID, "a batch norm's workspace overflows");
        }
    }
    if (!checked_add(means, pbytes, need)) {
        return fail(HMR_INVALID, "a batch norm's workspace overflows");
    }
    return HMR_OK;
}

hmr_status check_running(const hmr_batch_norm_desc &d, bool check_ptrs) {
    int64_t n = 0;
    if (hmr_status s = check_desc(d.running_mean, n)) return s;
    if (n != d.channels) return fail(HMR_INVALID, "running mean of the wrong size");
    if (hmr_status s = check_desc(d.running_var, n)) return s;
    if (n != d.channels) return fail(HMR_INVALID, "running var of the wrong size");
    if (check_ptrs && d.channels > 0 &&
        (d.running_mean.data == nullptr || d.running_var.data == nullptr)) {
        return fail(HMR_INVALID, "a batch norm's running statistics buffer is null");
    }
    return HMR_OK;
}

hmr_status take(ReduceArgs &a, int64_t means, int64_t need, void *workspace, int64_t bytes) {
    if (need > 0 && (workspace == nullptr || bytes < need)) {
        return fail(HMR_INVALID, "a batch norm's workspace is too small");
    }
    a.partials = need > means ? static_cast<char *>(workspace) + means : nullptr;
    return HMR_OK;
}

template <int DT>
void launch_apply_flat(const Operands<2> &ops, int64_t n, int64_t inner, int64_t c,
                       const Val<kOpmath<DT>> *alpha, const Val<kOpmath<DT>> *beta,
                       bool narrow, hipStream_t s) {
    constexpr int V = 16 / static_cast<int>(sizeof(Val<DT>));
    if (inner >= V * 16) {
        int64_t nc_total = n / inner;
        Val<DT> *out_base = static_cast<Val<DT> *>(ops.d[0].data) + ops.d[0].offset;
        const Val<DT> *x_base = static_cast<const Val<DT> *>(ops.d[1].data) + ops.d[1].offset;
        if (inner < 512) {
            constexpr int kSlices = kThreads / 32;
            int64_t total_blocks = ceil_div(nc_total, kSlices);
            dim3 grid(static_cast<unsigned>(total_blocks < kMaxBlocks ? total_blocks : kMaxBlocks));
            launch(apply_slice_kernel<DT, 32>, grid, dim3(kThreads), 0, s, out_base, x_base,
                   nc_total, inner, c, int64_t{1}, total_blocks, alpha, beta);
            return;
        }
        int64_t vec_elems = ceil_div(inner, V);
        int64_t bps = ceil_div(vec_elems, kThreads);
        int64_t total_blocks = 0;
        if (checked_mul(nc_total, bps, total_blocks)) {
            dim3 grid(static_cast<unsigned>(total_blocks < kMaxBlocks ? total_blocks : kMaxBlocks));
            launch(apply_slice_kernel<DT, 256>, grid, dim3(kThreads), 0, s, out_base, x_base,
                   nc_total, inner, c, bps, total_blocks, alpha, beta);
            return;
        }
    }
    if (narrow) {
        launch(apply_kernel<DT, true, true>, blocks_for(n), dim3(kThreads), 0, s, ops, n, inner, c,
               alpha, beta);
    } else {
        launch(apply_kernel<DT, true, false>, blocks_for(n), dim3(kThreads), 0, s, ops, n, inner, c,
               alpha, beta);
    }
}

template <int DT, int PD, bool TRAINING>
void launch_input_grad_flat(const Operands<3> &ops, int64_t n, int64_t inner,
                            const hmr_batch_norm_desc &e, bool narrow, hipStream_t s) {
    constexpr int V = 16 / static_cast<int>(sizeof(Val<DT>));
    if (inner >= V * 16) {
        int64_t nc_total = n / inner;
        Val<DT> *out_base = static_cast<Val<DT> *>(ops.d[0].data) + ops.d[0].offset;
        const Val<DT> *g_base = static_cast<const Val<DT> *>(ops.d[1].data) + ops.d[1].offset;
        const Val<DT> *x_base = static_cast<const Val<DT> *>(ops.d[2].data) + ops.d[2].offset;
        if (inner < 512) {
            constexpr int kSlices = kThreads / 32;
            int64_t total_blocks = ceil_div(nc_total, kSlices);
            dim3 grid(static_cast<unsigned>(total_blocks < kMaxBlocks ? total_blocks : kMaxBlocks));
            launch(input_grad_slice_kernel<DT, PD, TRAINING, 32>, grid, dim3(kThreads), 0, s,
                   out_base, g_base, x_base, nc_total, inner, int64_t{1}, total_blocks, e);
            return;
        }
        int64_t vec_elems = ceil_div(inner, V);
        int64_t bps = ceil_div(vec_elems, kThreads);
        int64_t total_blocks = 0;
        if (checked_mul(nc_total, bps, total_blocks)) {
            dim3 grid(static_cast<unsigned>(total_blocks < kMaxBlocks ? total_blocks : kMaxBlocks));
            launch(input_grad_slice_kernel<DT, PD, TRAINING, 256>, grid, dim3(kThreads), 0, s,
                   out_base, g_base, x_base, nc_total, inner, bps, total_blocks, e);
            return;
        }
    }
    if (narrow) {
        launch(input_grad_kernel<DT, PD, TRAINING, true, true>, blocks_for(n), dim3(kThreads), 0, s,
               ops, n, inner, e);
    } else {
        launch(input_grad_kernel<DT, PD, TRAINING, true, false>, blocks_for(n), dim3(kThreads), 0,
               s, ops, n, inner, e);
    }
}

}  // namespace
}  // namespace hmr

extern "C" {

hmr_status hmr_batch_norm_workspace(const hmr_tensor_desc *kept, const hmr_tensor_desc *red,
                                    int32_t backward, int64_t *bytes) {
    return guarded([&] {
        if (kept == nullptr || red == nullptr || bytes == nullptr) {
            return hmr::fail(HMR_INVALID, "a batch norm's workspace argument is null");
        }
        hmr::ReduceArgs a;
        int64_t means = 0, need = 0;
        if (hmr_status s = hmr::bn_reduce_args(*kept, *red, backward != 0, a, means, need)) {
            return s;
        }
        *bytes = need;
        return HMR_OK;
    });
}

hmr_status hmr_batch_norm_stats(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                void *workspace, int64_t workspace_bytes) {
    return guarded([&] {
        if (desc == nullptr) return hmr::fail(HMR_INVALID, "batch norm description is null");
        const hmr_batch_norm_desc &d = *desc;
        hmr::ReduceArgs a;
        int64_t means = 0, need = 0;
        if (hmr_status s = hmr::bn_reduce_args(d.kept, d.red, false, a, means, need)) return s;
        if (hmr_status s = hmr::take(a, means, need, workspace, workspace_bytes)) return s;
        if (a.plan.nout != d.channels || a.plan.nred != d.count || d.count < 2) {
            return hmr::fail(HMR_INVALID,
                             "a batch norm's statistics need two elements a channel");
        }
        const bool update = (d.flags & HMR_BN_UPDATE) != 0;
        if (update) {
            if (hmr_status s = hmr::check_running(d, true)) return s;
        }
        if (a.plan.nout == 0) return HMR_OK;
        if (d.kept.data == nullptr || d.saved_mean == nullptr || d.saved_invstd == nullptr ||
            d.coef_a == nullptr || d.coef_b == nullptr ||
            ((d.flags & HMR_BN_HAS_WEIGHT) && d.weight == nullptr) ||
            ((d.flags & HMR_BN_HAS_BIAS) && d.bias == nullptr)) {
            return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
        }
        if (hmr_status s = hmr::launch_on(ctx, "batch_norm_stats", [&](hipStream_t s) {
                if (d.kept.dtype != d.dtype) return false;
                if (update && (d.running_mean.dtype != d.param_dtype ||
                               d.running_var.dtype != d.param_dtype)) {
                    return false;
                }
                return hmr::with_dtypes(d.dtype, d.param_dtype, [&](auto t, auto p) {
                    constexpr int DT = decltype(t)::v;
                    constexpr int PD = decltype(p)::v;
                    using O = hmr::Val<hmr::kOpmath<DT>>;
                    using P = hmr::Val<PD>;
                    const P *w = static_cast<const P *>(d.weight);
                    const P *b = static_cast<const P *>(d.bias);
                    hmr::Finish<DT, PD> f{static_cast<O *>(d.saved_mean),
                                          static_cast<O *>(d.saved_invstd),
                                          static_cast<O *>(d.coef_a),
                                          static_cast<O *>(d.coef_b),
                                          (d.flags & HMR_BN_HAS_WEIGHT) ? w : nullptr,
                                          (d.flags & HMR_BN_HAS_BIAS) ? b : nullptr,
                                          d.running_mean,
                                          d.running_var,
                                          d.eps,
                                          d.momentum,
                                          update};
                    hmr::launch_stats<DT, PD>(a, f, static_cast<const O *>(d.mean),
                                              static_cast<O *>(workspace), s);
                    return true;
                });
            })) {
            return s;
        }
        ++hmr::bn_calls[0];
        return HMR_OK;
    });
}

hmr_status hmr_batch_norm_eval_stats(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                     int32_t backward) {
    return guarded([&] {
        if (desc == nullptr) return hmr::fail(HMR_INVALID, "batch norm description is null");
        const hmr_batch_norm_desc &d = *desc;
        if (hmr_status s = hmr::check_running(d, true)) return s;
        if (d.channels == 0) return HMR_OK;
        if (backward != 0) {
            if (d.saved_mean == nullptr || d.saved_invstd == nullptr) {
                return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
            }
        } else {
            if (d.coef_a == nullptr || d.coef_b == nullptr ||
                ((d.flags & HMR_BN_HAS_WEIGHT) && d.weight == nullptr) ||
                ((d.flags & HMR_BN_HAS_BIAS) && d.bias == nullptr)) {
                return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
            }
        }
        if (hmr_status s = hmr::launch_on(ctx, "batch_norm_eval_stats", [&](hipStream_t s) {
                if (d.running_mean.dtype != d.param_dtype ||
                    d.running_var.dtype != d.param_dtype) {
                    return false;
                }
                return hmr::with_dtypes(d.dtype, d.param_dtype, [&](auto t, auto p) {
                    constexpr int DT = decltype(t)::v;
                    constexpr int PD = decltype(p)::v;
                    hmr_batch_norm_desc e = d;
                    if (!(d.flags & HMR_BN_HAS_WEIGHT)) e.weight = nullptr;
                    if (!(d.flags & HMR_BN_HAS_BIAS)) e.bias = nullptr;
                    dim3 grid = hmr::blocks_for(d.channels);
                    if (backward != 0) {
                        hmr::launch(hmr::eval_stats_kernel<DT, PD, true>, grid,
                                    dim3(hmr::kThreads), 0, s, e, d.channels);
                    } else {
                        hmr::launch(hmr::eval_stats_kernel<DT, PD, false>, grid,
                                    dim3(hmr::kThreads), 0, s, e, d.channels);
                    }
                    return true;
                });
            })) {
            return s;
        }
        ++hmr::bn_calls[1];
        return HMR_OK;
    });
}

hmr_status hmr_batch_norm_apply(hmr_context_t ctx, const hmr_tensor_desc *out,
                                const hmr_tensor_desc *x, const void *alpha, const void *beta,
                                int64_t channels) {
    return guarded([&] {
        if (out == nullptr || x == nullptr) {
            return hmr::fail(HMR_INVALID, "batch norm operand is null");
        }
        hmr::Operands<2> ops{{*out, *x}};
        int64_t n = 0, inner = 0, c = 0;
        if (hmr_status s = hmr::check_operands(ops, n)) return s;
        if (!hmr::channel_shape(*out, inner, c) || c != channels) {
            return hmr::fail(HMR_INVALID, "a batch norm's output isn't [N, C, ...]");
        }
        if (n == 0) return HMR_OK;
        if (out->data == nullptr || x->data == nullptr || alpha == nullptr || beta == nullptr) {
            return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
        }
        if (hmr_status s = hmr::launch_on(ctx, "batch_norm_apply", [&](hipStream_t s) {
                if (out->dtype != x->dtype) return false;
                return hmr::select(out->dtype, hmr::FloatDtypes{}, [&](auto t) {
                    constexpr int DT = decltype(t)::v;
                    using O = hmr::Val<hmr::kOpmath<DT>>;
                    const O *ap = static_cast<const O *>(alpha);
                    const O *bp = static_cast<const O *>(beta);
                    hmr::with_layout(ops, n, [&](auto flat, auto narrow) {
                        constexpr bool F = decltype(flat)::v != 0;
                        constexpr bool W = decltype(narrow)::v != 0;
                        if constexpr (F) {
                            hmr::launch_apply_flat<DT>(ops, n, inner, c, ap, bp, W, s);
                        } else {
                            hmr::launch(hmr::apply_kernel<DT, false, W>, hmr::blocks_for(n),
                                        dim3(hmr::kThreads), 0, s, ops, n, inner, c, ap, bp);
                        }
                    });
                    return true;
                });
            })) {
            return s;
        }
        ++hmr::bn_calls[2];
        return HMR_OK;
    });
}

hmr_status hmr_batch_norm_backward_reduce(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                          void *workspace, int64_t workspace_bytes) {
    return guarded([&] {
        if (desc == nullptr) return hmr::fail(HMR_INVALID, "batch norm description is null");
        const hmr_batch_norm_desc &d = *desc;
        hmr::ReduceArgs a;
        int64_t means = 0, need = 0;
        if (hmr_status s = hmr::bn_reduce_args(d.kept, d.red, true, a, means, need)) return s;
        if (hmr_status s = hmr::take(a, means, need, workspace, workspace_bytes)) return s;
        if (a.plan.nout != d.channels || a.plan.nred != d.count || d.count < 1) {
            return hmr::fail(HMR_INVALID, "a batch norm's gradient sums need elements");
        }
        if (a.plan.nout == 0) return HMR_OK;
        const bool input = (d.flags & HMR_BN_GRAD_INPUT) && (d.flags & HMR_BN_TRAINING);
        if (d.kept.data == nullptr || d.grad == nullptr || d.mean == nullptr ||
            d.invstd == nullptr || ((d.flags & HMR_BN_GRAD_WEIGHT) && d.grad_weight == nullptr) ||
            ((d.flags & HMR_BN_GRAD_BIAS) && d.grad_bias == nullptr) ||
            (input && (d.coef_a == nullptr || d.coef_b == nullptr))) {
            return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
        }
        if (hmr_status s = hmr::launch_on(ctx, "batch_norm_backward_reduce", [&](hipStream_t s) {
                if (d.kept.dtype != d.dtype) return false;
                return hmr::with_dtypes(d.dtype, d.param_dtype, [&](auto t, auto p) {
                    constexpr int DT = decltype(t)::v;
                    constexpr int PD = decltype(p)::v;
                    using T = hmr::Val<DT>;
                    using O = hmr::Val<hmr::kOpmath<DT>>;
                    using P = hmr::Val<PD>;
                    const T *x = static_cast<const T *>(d.kept.data);
                    const T *g = static_cast<const T *>(d.grad);
                    hmr::GradSums<DT> op{x, g, d.kept.offset, static_cast<const O *>(d.mean)};
                    hmr::GradSink<DT, PD> sink{
                        static_cast<const O *>(d.invstd),
                        static_cast<const O *>(d.sum),
                        input ? static_cast<O *>(d.coef_a) : nullptr,
                        input ? static_cast<O *>(d.coef_b) : nullptr,
                        (d.flags & HMR_BN_GRAD_WEIGHT) ? static_cast<P *>(d.grad_weight)
                                                       : nullptr,
                        (d.flags & HMR_BN_GRAD_BIAS) ? static_cast<P *>(d.grad_bias) : nullptr};
                    hmr::launch_reduce(a, op, sink, s);
                    return true;
                });
            })) {
            return s;
        }
        ++hmr::bn_calls[3];
        return HMR_OK;
    });
}

hmr_status hmr_batch_norm_backward_input(hmr_context_t ctx, const hmr_tensor_desc *out,
                                         const hmr_tensor_desc *grad, const hmr_tensor_desc *x,
                                         const hmr_batch_norm_desc *desc) {
    return guarded([&] {
        if (out == nullptr || grad == nullptr || x == nullptr || desc == nullptr) {
            return hmr::fail(HMR_INVALID, "batch norm operand is null");
        }
        const hmr_batch_norm_desc &d = *desc;
        hmr::Operands<3> ops{{*out, *grad, *x}};
        int64_t n = 0, inner = 0, c = 0;
        if (hmr_status s = hmr::check_operands(ops, n)) return s;
        if (!hmr::channel_shape(*out, inner, c) || c != d.channels) {
            return hmr::fail(HMR_INVALID, "a batch norm's gradient isn't [N, C, ...]");
        }
        if (n == 0) return HMR_OK;
        const bool training = (d.flags & HMR_BN_TRAINING) != 0;
        if (out->data == nullptr || grad->data == nullptr || d.invstd == nullptr ||
            (training && (x->data == nullptr || d.mean == nullptr || d.coef_a == nullptr ||
                          d.coef_b == nullptr)) ||
            ((d.flags & HMR_BN_HAS_WEIGHT) && d.weight == nullptr)) {
            return hmr::fail(HMR_INVALID, "a batch norm's buffer pointer is null");
        }
        if (hmr_status s = hmr::launch_on(ctx, "batch_norm_backward_input", [&](hipStream_t s) {
                if (out->dtype != d.dtype || grad->dtype != d.dtype || x->dtype != d.dtype) {
                    return false;
                }
                return hmr::with_dtypes(d.dtype, d.param_dtype, [&](auto t, auto p) {
                    constexpr int DT = decltype(t)::v;
                    constexpr int PD = decltype(p)::v;
                    hmr_batch_norm_desc e = d;
                    if (!(d.flags & HMR_BN_HAS_WEIGHT)) e.weight = nullptr;
                    hmr::with_layout(ops, n, [&](auto flat, auto narrow) {
                        constexpr bool F = decltype(flat)::v != 0;
                        constexpr bool W = decltype(narrow)::v != 0;
                        if constexpr (F) {
                            if (training) {
                                hmr::launch_input_grad_flat<DT, PD, true>(ops, n, inner, e, W, s);
                            } else {
                                hmr::launch_input_grad_flat<DT, PD, false>(ops, n, inner, e, W, s);
                            }
                        } else if (training) {
                            hmr::launch(hmr::input_grad_kernel<DT, PD, true, false, W>,
                                        hmr::blocks_for(n), dim3(hmr::kThreads), 0, s, ops, n,
                                        inner, e);
                        } else {
                            hmr::launch(hmr::input_grad_kernel<DT, PD, false, false, W>,
                                        hmr::blocks_for(n), dim3(hmr::kThreads), 0, s, ops, n,
                                        inner, e);
                        }
                    });
                    return true;
                });
            })) {
            return s;
        }
        ++hmr::bn_calls[4];
        return HMR_OK;
    });
}

int32_t hmr_batch_norm_composite_forced(void) { return hmr::forced_composite == 1; }

void hmr_test_force_batch_norm_composite(int32_t on) { hmr::forced_composite = on; }

void hmr_test_batch_norm_calls(int64_t *counts) {
    for (int k = 0; k < 5; ++k) counts[k] = hmr::bn_calls[k];
}

}  // extern "C"
