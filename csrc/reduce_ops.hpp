// The device side of the reductions, shared by the precompiled kernels (reduce.hpp, reduce.hip,
// norm.hip) and the fused reduction kernels that src/backend/rocm/fusion/reduce.rs generates for hipRTC
// (M5 step 4, review/M5.md §24.2): the group combine tree, the lane fold order, the folding ops,
// the finishing of each result and the softmax row passes. Both sides use these definitions, so
// a fused reduction adds, compares and rounds exactly as the precompiled kernel of the same plan
// (make_plan in reduce.hpp, which only the host side computes).
//
// Under hipRTC (__HIPCC_RTC__) no header is included: the generated source embeds elem.hpp
// first and supplies the integer types.
#pragma once

#ifndef __HIPCC_RTC__
#include "elem.hpp"
#include "kernel.hpp"
#endif

namespace hmr {
namespace {

#ifdef __HIPCC_RTC__
// kernel.hpp's block size, which every reduction kernel uses.
constexpr int kThreads = 256;
#endif

// How many elements a lane reads ahead unless told: as many as fit in about 32 registers, at most
// 8. A generated kernel, which may keep an address per element for each of many tensors, says how
// many (read_ahead in src/backend/rocm/fusion/reduce.rs).
template <class In>
constexpr int kReadAhead = sizeof(In) <= 16 ? 8 : sizeof(In) <= 32 ? 4 : 2;

// Calls use(read(i), i) for i = first, first + G, ... below `end`, in that order. The reads of a
// batch are all issued before the first of its uses: a lane that waits for each element before it
// asks for the next spends nearly all its time on memory latency. `use` may store its own
// element, but no element that another i reads. A batch is AHEAD elements (0: kReadAhead).
template <int G, int AHEAD = 0, class Read, class Use>
__device__ inline void each_element(int64_t first, int64_t end, Read read, Use use) {
    using In = decltype(read(first));
    constexpr int U = AHEAD > 0 ? AHEAD : kReadAhead<In>;
    int64_t i = first;
    for (; i + int64_t{U - 1} * G < end; i += int64_t{U} * G) {
        In in[U];
#pragma unroll
        for (int u = 0; u < U; ++u) in[u] = read(i + int64_t{u} * G);
#pragma unroll
        for (int u = 0; u < U; ++u) use(in[u], i + int64_t{u} * G);
    }
    for (; i < end; i += G) use(read(i), i);
}

// Folds the elements [j0, j1) of one output for lane `lane` of a group of G: row by row (rows of
// `row` elements, the last reduced dimension), and within a row the elements lane, lane + G,
// lane + 2G, ... in that order. `row_at(q)` gives what `read` needs of row q (its source offset,
// say), `read(r, i)` what element i of that row reads, and `at(in, j)` the accumulator of that
// element from it, whose logical index among the output's elements is j. Every fold of
// reduce.hpp's plans goes through here.
template <int G, int AHEAD = 0, class Op, class RowAt, class Read, class At>
__device__ inline typename Op::Acc fold_lane(const Op &op, int64_t row, int64_t j0, int64_t j1,
                                             int lane, RowAt row_at, Read read, At at) {
    typename Op::Acc acc = op.init();
    for (int64_t q = j0 / row; q * row < j1; ++q) {
        int64_t first = q * row;
        int64_t lo = j0 > first ? j0 - first : 0;
        int64_t hi = j1 - first < row ? j1 - first : row;
        auto r = row_at(q);
        each_element<G, AHEAD>(
            lo + lane, hi, [&](int64_t i) { return read(r, i); },
            [&](const auto &in, int64_t i) { acc = op.combine(acc, at(in, first + i)); });
    }
    return acc;
}

// Combines the accumulators of each group of G lanes of the block (all threads call it) and
// returns the group's result in its lane 0.
// Its barriers order the block's shared memory only: no lane reads global memory that another
// one of the block wrote.
template <int G, class Op>
__device__ inline typename Op::Acc group_combine(const Op &op, typename Op::Acc acc) {
    if constexpr (G == 1) {
        return acc;
    } else {
        using Acc = typename Op::Acc;
        __shared__ Acc buf[kThreads];
        int t = threadIdx.x;
        int lane = t % G;
        buf[t] = acc;
        __barrier(__CLK_LOCAL_MEM_FENCE);
        for (int s = G / 2; s > 0; s >>= 1) {
            if (lane < s) buf[t] = op.combine(buf[t], buf[t + s]);
            __barrier(__CLK_LOCAL_MEM_FENCE);
        }
        Acc result = buf[t - lane];
        __barrier(__CLK_LOCAL_MEM_FENCE);
        return result;
    }
}

// How many chunks of a split plan one block of the chunk kernel folds, for P outputs per block: as
// many as fit when there are few outputs, whose lanes would otherwise leave most of the block's
// threads without work (8 of 256 for the 8 columns of a tall matrix), else 1. The host sizes the
// grid with it, here and in src/backend/rocm/fusion/reduce.rs (chunks_per_block).
template <int P>
__host__ __device__ inline int chunks_per_block(int64_t nout) {
    return nout > 0 && 2 * nout <= P ? P / static_cast<int>(nout) : 1;
}

// What group `slot` of block `block` folds when a block holds several chunks: chunk `c` of output
// `slot` (such a plan has one tile). `used` is false for the groups left over when the outputs
// don't divide the block.
struct BlockPart {
    int64_t c;
    int slot;
    bool used;
};

template <int P>
__device__ inline BlockPart block_part(int64_t block, int slot, int64_t nout) {
    int per = chunks_per_block<P>(nout);
    int n = static_cast<int>(nout);
    return BlockPart{block * per + slot / n, slot % n, slot / n < per};
}

// Combines the partial results of output `o` (chunk-major, `nout` per chunk) in chunk order. The
// partials are read ahead as each_element does: one read at a time, thousands of chunks would
// take longer to combine than to fold.
template <class Op>
__device__ inline typename Op::Acc combine_chunks(const Op &op, const typename Op::Acc *partials,
                                                  int64_t nout, int64_t splits, int64_t o) {
    using Acc = typename Op::Acc;
    Acc acc = op.init();
    each_element<1, (sizeof(Acc) <= 8 ? 16 : 8)>(
        0, splits, [&](int64_t c) { return partials[c * nout + o]; },
        [&](const Acc &part, int64_t) { acc = op.combine(acc, part); });
    return acc;
}

// The value an element compares by: its computation type for floats (exact), the element itself
// otherwise.
template <int DT>
__device__ inline auto key(typename Elem<DT>::T x) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return up<DT>(x);
    } else {
        return x;
    }
}

// The mean of a float fold's sum `a` of `count` elements, divided in the accumulator's type.
template <class A>
__device__ inline A mean_of_sum(A a, int64_t count) {
    return a / static_cast<A>(count);
}

// The accumulator's exp, log and square root: the correctly rounded-to-within-1-ulp library
// functions of its precision (expf and logf for f32, never the fast approximations).
__device__ inline float acc_exp(float x) { return expf(x); }
__device__ inline double acc_exp(double x) { return exp(x); }
__device__ inline float acc_log(float x) { return logf(x); }
__device__ inline double acc_log(double x) { return log(x); }
__device__ inline float acc_sqrt(float x) { return sqrtf(x); }
__device__ inline double acc_sqrt(double x) { return sqrt(x); }

// Sum (or product) of float elements in their computation type (D34; the CPU folds in f64).
template <int DT, bool PROD>
struct FloatFold {
    using T = typename Elem<DT>::T;
    using Acc = typename Comp<DT>::C;
    __device__ Acc init() const { return PROD ? Acc(1) : Acc(0); }
    __device__ Acc load(T x, int64_t, int64_t) const { return up<DT>(x); }
    __device__ Acc combine(Acc a, Acc b) const { return PROD ? a * b : a + b; }
};

// Wrapping sum (or product) in i64 of integer and bool elements.
template <int DT, bool PROD>
struct IntFold {
    using T = typename Elem<DT>::T;
    using Acc = int64_t;
    __device__ Acc init() const { return PROD ? 1 : 0; }
    __device__ Acc load(T x, int64_t, int64_t) const { return static_cast<int64_t>(x); }
    __device__ Acc combine(Acc a, Acc b) const {
        uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
        return static_cast<int64_t>(PROD ? ua * ub : ua + ub);
    }
};

// all / any of the elements' truth values (a float NaN is true).
template <int DT, bool ALL>
struct Truth {
    using T = typename Elem<DT>::T;
    using Acc = uint32_t;
    __device__ Acc init() const { return ALL ? 1 : 0; }
    __device__ Acc load(T x, int64_t, int64_t) const {
        if constexpr (DT == HMR_F16 || DT == HMR_BF16) {
            return (x & 0x7FFF) != 0;
        } else {
            return x != 0;
        }
    }
    __device__ Acc combine(Acc a, Acc b) const { return ALL ? (a & b) : (a | b); }
};

// The maximum (or minimum) and its index: the larger (smaller) value wins, the first NaN wins
// over everything, and of equal values (+0 and -0 included) the first wins, as the CPU's
// `replaces`. An index below 0 marks the empty fold.
template <int DT>
struct Best {
    typename Elem<DT>::T v;
    int64_t i;
};

template <int DT, bool MAX>
struct Extreme {
    using T = typename Elem<DT>::T;
    using Acc = Best<DT>;
    __device__ static bool is_nan(T x) {
        if constexpr (Elem<DT>::kind == kFloat) {
            auto k = up<DT>(x);
            return k != k;
        } else {
            return false;
        }
    }
    __device__ Acc init() const { return Acc{T{}, -1}; }
    __device__ Acc load(T x, int64_t, int64_t j) const { return Acc{x, j}; }
    __device__ Acc combine(Acc a, Acc b) const {
        if (a.i < 0) return b;
        if (b.i < 0) return a;
        bool an = is_nan(a.v), bn = is_nan(b.v);
        if (an || bn) return an && (!bn || a.i < b.i) ? a : b;
        auto ka = key<DT>(a.v), kb = key<DT>(b.v);
        if (MAX ? kb > ka : kb < ka) return b;
        if (MAX ? ka > kb : ka < kb) return a;
        return a.i < b.i ? a : b;
    }
};

// Two folds in one pass over the elements, each into its own accumulator, with the additions and
// comparisons it would do alone; nested for more. A fused kernel folds with it the reductions
// that don't depend on each other.
template <class A, class B>
struct Both {
    A a;
    B b;
    struct Acc {
        typename A::Acc a;
        typename B::Acc b;
    };
    __device__ Acc init() const { return Acc{a.init(), b.init()}; }
    __device__ Acc combine(Acc x, Acc y) const {
        return Acc{a.combine(x.a, y.a), b.combine(x.b, y.b)};
    }
};

// The squared deviations of the elements from the mean of their output, `means[o]`, or `mean`
// when `means` is null: (x - mean)^2 in the computation type.
template <int DT>
struct SquaredDeviations {
    using T = typename Elem<DT>::T;
    using Acc = typename Comp<DT>::C;
    const Acc *means;
    Acc mean;
    __device__ Acc init() const { return Acc(0); }
    __device__ Acc load(T x, int64_t o, int64_t) const {
        Acc d = up<DT>(x) - (means != nullptr ? means[o] : mean);
        return d * d;
    }
    __device__ Acc combine(Acc a, Acc b) const { return a + b; }
};

// The variance (or standard deviation) from the sum of squared deviations `sq` of `count`
// elements, in the computation type: sq / divisor, the divisor (count - correction, at least 0)
// rounded to that type by the host. An empty reduction has no mean, whatever the correction.
template <class C>
__device__ inline C var_value(C sq, int64_t count, C divisor, bool take_sqrt) {
    C v = count == 0 ? C(__builtin_nanf("")) : sq / divisor;
    return take_sqrt ? acc_sqrt(v) : v;
}

// Rounds a float fold's result (in the computation type) to the dtype; with MEAN, divides it by
// the count first.
template <int DT, bool MEAN>
struct RoundAcc {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    __device__ T operator()(C a, int64_t count) const {
        return down<DT>(MEAN ? mean_of_sum(a, count) : a);
    }
};

struct I64Result {
    using T = int64_t;
    __device__ T operator()(int64_t a, int64_t) const { return a; }
};

struct TruthResult {
    using T = uint8_t;
    __device__ T operator()(uint32_t a, int64_t) const { return a != 0; }
};

template <int DT>
struct BestValue {
    using T = typename Elem<DT>::T;
    __device__ T operator()(Best<DT> a, int64_t) const { return a.v; }
};

// The variance (or standard deviation) from the sum of squared deviations, in the computation
// type: sq / divisor, the divisor (count - correction, at least 0) rounded to that type.
template <int DT>
struct VarResult {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    C divisor;
    bool take_sqrt;
    __device__ T operator()(C sq, int64_t count) const {
        return down<DT>(var_value(sq, count, divisor, take_sqrt));
    }
};

// The combines of softmax's row maximum (NaN ignored) and row sum.
template <class A>
struct RowMaxOp {
    using Acc = A;
    __device__ Acc combine(Acc a, Acc b) const { return b > a ? b : a; }
};
template <class A>
struct RowSumOp {
    using Acc = A;
    __device__ Acc combine(Acc a, Acc b) const { return a + b; }
};

// One softmax (or log-softmax) row of `len` elements for lane `lane` of a group of G lanes, in
// the computation type C: the maximum (NaN ignored), the sum of exp(x - max), then out(k, y) for
// each of the lane's elements k = lane, lane + G, ..., with y = exp(x - max) / sum or
// x - max - log(sum). `x(k)` gives element k. Every lane of the block calls it (group_combine
// synchronizes the block); a lane without a row passes len = 0. With CACHE > 0 (at most CACHE
// elements per lane) the lane keeps its elements and then their exponentials in registers, so
// the source is read once and exp runs once per element, with the same operations in the same
// order (the same bits) as without.
template <int G, int CACHE, bool LOG, class C, int AHEAD = 0, class X, class Out>
__device__ inline void softmax_row(int64_t len, int lane, X x, Out out) {
    C max = -__builtin_huge_valf();
    C sum = 0;
    if constexpr (CACHE > 0) {
        C v[CACHE];
#pragma unroll
        for (int j = 0; j < CACHE; ++j) {
            int64_t k = lane + int64_t{j} * G;
            v[j] = k < len ? x(k) : C(-__builtin_huge_valf());
            if (k < len) max = v[j] > max ? v[j] : max;
        }
        max = group_combine<G>(RowMaxOp<C>{}, max);
#pragma unroll
        for (int j = 0; j < CACHE; ++j) {
            int64_t k = lane + int64_t{j} * G;
            if (k < len) {
                C e = acc_exp(v[j] - max);
                sum += e;
                if constexpr (!LOG) v[j] = e;
            }
        }
        sum = group_combine<G>(RowSumOp<C>{}, sum);
        C log_sum = acc_log(sum);
#pragma unroll
        for (int j = 0; j < CACHE; ++j) {
            int64_t k = lane + int64_t{j} * G;
            if (k < len) out(k, LOG ? v[j] - max - log_sum : v[j] / sum);
        }
    } else {
        each_element<G, AHEAD>(lane, len, x, [&](C v, int64_t) { max = v > max ? v : max; });
        max = group_combine<G>(RowMaxOp<C>{}, max);
        each_element<G, AHEAD>(lane, len, x, [&](C v, int64_t) { sum += acc_exp(v - max); });
        sum = group_combine<G>(RowSumOp<C>{}, sum);
        C log_sum = acc_log(sum);
        each_element<G, AHEAD>(lane, len, x, [&](C v, int64_t k) {
            out(k, LOG ? v - max - log_sum : acc_exp(v - max) / sum);
        });
    }
}

}  // namespace
}  // namespace hmr
