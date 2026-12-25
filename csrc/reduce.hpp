// The reduction machinery shared by every kernel that folds the elements of a tensor into fewer
// outputs: sum, mean, prod, max, min, all, any, var and std, the arg reductions, and BatchNorm's
// sums (csrc/norm.hip), which must give the bits of the sums and means of homura's composite
// BatchNorm on the same layout.
//
// A reduction is described by three tensor descriptions (built by src/backend/rocm/reduce.rs):
// - `out`: the kept dimensions with the output's contiguous strides;
// - `kept`: the same dimensions with the source's strides, and the source's data and offset;
// - `red`: the reduced dimensions with the source's strides.
// Neighbouring dimensions are merged first. The reduced elements of an output are visited in
// their logical (row-major) order j = 0 .. nred - 1, which the arg reductions report.
//
// The plan (make_plan) depends only on these sizes and strides, never on the device, so a given
// reduction always adds in the same order: the result is reproducible across runs, processes
// and GPUs of the supported architectures.
//
// - Each output is folded by a group of G lanes (G = 1, 32 or 256): lane l of the group takes
//   the elements l, l + G, l + 2G, ... of each row (the last reduced dimension) of its range, in
//   that order, into its accumulator; the group's accumulators are then combined as a binary
//   tree in shared memory (lane l with lane l + s, for s = G/2, G/4, ..., 1).
// - When the outputs alone give too few lanes, the range 0 .. nred - 1 is cut into `splits`
//   chunks of `chunk` elements, each folded by its own group into a partial result in the
//   workspace; a second kernel combines the partials of each output in chunk order.
//
// An op folds elements into an accumulator (Op::Acc, at most 16 bytes):
//   Acc init() const;                              the empty fold
//   Acc load(T x, int64_t o, int64_t j) const;     element j of output o
// or, for an op that reads more than the source (BatchNorm's backward sums read the output
// gradient at the source's positions), instead of load:
//   Acc load_at(int64_t at, int64_t o) const;   `at`: the element's source offset
//   Acc combine(Acc a, Acc b) const;               a's elements come before b's
// and a sink writes the result of output o:
//   void put(int64_t o, Acc a, int64_t count) const;   count = nred
// Integer sums and products wrap, and max / min / the arg reductions carry the element's index,
// so these results don't depend on the order of the combinations at all; floating point sums and
// products are accumulated in their computation type (Comp<DT>::C: f32 for F16, BF16 and F32,
// f64 for F64; decision D34), and only those depend on the plan.
#pragma once

#include <algorithm>
#include <type_traits>

#include "elem.hpp"
#include "kernel.hpp"
#include "reduce_ops.hpp"

namespace hmr {
namespace {

// Lanes in flight that make a reduction worth splitting further, and the elements each lane
// folds at least before a split pays off.
constexpr int64_t kReduceTargetLanes = int64_t{1} << 17;
constexpr int64_t kReduceMinPerLane = 16;
constexpr int64_t kReduceMaxSplits = 4096;
// The workspace bytes of one partial result (every Acc fits).
constexpr int64_t kReducePartialBytes = 16;

struct ReducePlan {
    int64_t nout;    // outputs
    int64_t nred;    // elements folded into each output
    int64_t row;     // the size of the last reduced dimension (1 without reduced dimensions)
    int64_t step;    // its source stride
    int group;       // lanes per output: 1, 32 or 256
    int64_t splits;  // chunks of the reduced range
    int64_t chunk;   // elements per chunk
};

inline int64_t product(const hmr_tensor_desc &d) {
    int64_t n = 1;
    for (int k = 0; k < d.ndim; ++k) n *= d.sizes[k];
    return n;
}

// The plan of a reduction; `out` and `kept` have the same sizes (checked by the entries).
inline ReducePlan make_plan(const hmr_tensor_desc &kept, const hmr_tensor_desc &red) {
    ReducePlan p{};
    p.nout = product(kept);
    p.nred = product(red);
    p.row = red.ndim > 0 ? red.sizes[red.ndim - 1] : 1;
    p.step = red.ndim > 0 ? red.strides[red.ndim - 1] : 0;
    if (p.row == 0) p.row = 1;  // nothing to fold
    // Groups read contiguous rows together; other layouts fold one output per lane, which reads
    // neighbouring outputs together when the kept dimensions are the contiguous ones.
    p.group = p.step == 1 && p.row >= 256 ? 256 : p.step == 1 && p.row >= 32 ? 32 : 1;
    p.splits = 1;
    if (p.nout > 0 && p.nred > 0) {
        int64_t lanes = 0;
        if (checked_mul(p.nout, p.group, lanes) && lanes < kReduceTargetLanes) {
            int64_t want = ceil_div(kReduceTargetLanes, lanes);
            int64_t worth = p.nred / (p.group * kReduceMinPerLane);
            p.splits = std::max<int64_t>(1, std::min({want, worth, kReduceMaxSplits}));
        }
    }
    p.chunk = p.splits > 1 ? ceil_div(p.nred, p.splits) : p.nred;
    if (p.splits > 1) p.splits = ceil_div(p.nred, p.chunk);
    return p;
}

// The workspace bytes of a plan: one partial result per output and chunk when it splits.
inline int64_t plan_workspace(const ReducePlan &p) {
    return p.splits > 1 ? p.splits * p.nout * kReducePartialBytes : 0;
}

struct ReduceArgs {
    hmr_tensor_desc kept;
    hmr_tensor_desc red;
    ReducePlan plan;
    void *partials;
};

// The source offset of output o (its kept index decomposed over the kept dimensions).
__device__ inline int64_t kept_offset(const hmr_tensor_desc &kept, int64_t o) {
    int64_t off = kept.offset;
    for (int d = kept.ndim - 1; d >= 0; --d) {
        int64_t size = kept.sizes[d];
        int64_t q = o / size;
        off += (o - q * size) * kept.strides[d];
        o = q;
    }
    return off;
}

// The source offset of row q: q decomposed over the reduced dimensions but the last.
__host__ __device__ inline int64_t row_offset(const hmr_tensor_desc &red, int64_t q) {
    int64_t off = 0;
    for (int d = red.ndim - 2; d >= 0; --d) {
        int64_t size = red.sizes[d];
        int64_t r = q / size;
        off += (q - r * size) * red.strides[d];
        q = r;
    }
    return off;
}

// Whether Op reads its elements with load_at (from the source offset) rather than load.
template <class Op, class = void>
struct LoadsAt : std::false_type {};
template <class Op>
struct LoadsAt<Op, std::void_t<decltype(&Op::load_at)>> : std::true_type {};

// Folds the elements [j0, j1) of output o (at source offset `base`) for lane `lane` of a group
// of G, in fold_lane's order. When G > 1, make_plan guarantees step == 1.
template <int G, class Op>
__device__ inline typename Op::Acc fold_range(const Op &op, const ReduceArgs &a, int64_t o,
                                              int64_t base, int64_t j0, int64_t j1, int lane) {
    using T = typename Op::T;
    using Acc = typename Op::Acc;
    const T *src = static_cast<const T *>(a.kept.data);
    const bool simple_1d = a.red.ndim <= 1;
    const bool simple_2d = a.red.ndim == 2;
    const int64_t s0 = simple_2d ? a.red.strides[0] : 0;
    const int64_t step = G > 1 ? 1 : a.plan.step;
    auto row_at = [&](int64_t q) {
        return base + (simple_1d ? 0 : (simple_2d ? q * s0 : row_offset(a.red, q)));
    };
    if constexpr (LoadsAt<Op>::value) {
        return fold_lane<G>(
            op, a.plan.row, j0, j1, lane, row_at,
            [&](int64_t r, int64_t i) { return op.load_at(r + i * step, o); },
            [&](Acc acc, int64_t) { return acc; });
    } else {
        return fold_lane<G>(
            op, a.plan.row, j0, j1, lane, row_at,
            [&](int64_t r, int64_t i) { return src[r + i * step]; },
            [&](T x, int64_t j) { return op.load(x, o, j); });
    }
}

// One block holds kThreads / G groups, one output each; blockIdx.y is the chunk, or with MANY
// (only for few outputs) selects several chunks (block_part). Without a split the sink gets the
// result, else it goes to the partials (chunk-major). MANY is a kernel of its own because the
// chunk then differs between threads, and the fold's index arithmetic takes vector registers:
// 10 to 19 % slower for the plans that don't need it.
template <int G, bool MANY, class Op, class Sink>
__global__ void __launch_bounds__(kThreads) reduce_kernel(ReduceArgs a, Op op, Sink sink) {
    using Acc = typename Op::Acc;
    constexpr int P = kThreads / G;
    const ReducePlan &p = a.plan;
    int lane = threadIdx.x % G;
    int slot = threadIdx.x / G;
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
    for (int64_t tile = blockIdx.x; tile * P < p.nout; tile += gridDim.x) {
        int64_t o = tile * P + slot;
        bool valid = used && o < p.nout;
        Acc acc = op.init();
        if (valid) acc = fold_range<G>(op, a, o, kept_offset(a.kept, o), j0, j1, lane);
        acc = group_combine<G>(op, acc);
        if (lane == 0 && valid) {
            if (p.splits == 1) {
                sink.put(o, acc, p.nred);
            } else {
                static_cast<Acc *>(a.partials)[c * p.nout + o] = acc;
            }
        }
    }
}

// Combines the partials of each output in chunk order.
template <class Op, class Sink>
__global__ void __launch_bounds__(kThreads) combine_kernel(ReduceArgs a, Op op, Sink sink) {
    using Acc = typename Op::Acc;
    const ReducePlan &p = a.plan;
    const Acc *partials = static_cast<const Acc *>(a.partials);
    for (int64_t o = blockIdx.x * int64_t{kThreads} + threadIdx.x; o < p.nout;
         o += int64_t{gridDim.x} * kThreads) {
        sink.put(o, combine_chunks(op, partials, p.nout, p.splits, o), p.nred);
    }
}

// Calls body(Tag<G>{}) for the plan's lanes per output.
template <class B>
void with_group(int group, B &&body) {
    if (group == 256) {
        body(Tag<256>{});
    } else if (group == 32) {
        body(Tag<32>{});
    } else {
        body(Tag<1>{});
    }
}

// The grid of reduce_kernel<G>: tiles of kThreads / G outputs (at most kMaxBlocks, the kernel
// loops over the rest), times the blocks of the chunks.
template <int G>
dim3 plan_grid(const ReducePlan &p) {
    constexpr int P = kThreads / G;
    int64_t tiles = (p.nout + P - 1) / P;
    int64_t chunks = p.splits > 1 ? ceil_div(p.splits, chunks_per_block<P>(p.nout)) : 1;
    return dim3(static_cast<unsigned>(tiles < kMaxBlocks ? tiles : kMaxBlocks),
                static_cast<unsigned>(chunks));
}

// Queues the reduction `a` (with a.plan set and a.partials holding plan_workspace bytes) on `s`.
template <class Op, class Sink>
void launch_reduce(const ReduceArgs &a, const Op &op, const Sink &sink, hipStream_t s) {
    static_assert(sizeof(typename Op::Acc) <= kReducePartialBytes, "accumulator too large");
    const ReducePlan &p = a.plan;
    if (p.nout == 0) return;
    with_group(p.group, [&](auto g) {
        constexpr int G = decltype(g)::v;
        if constexpr (kThreads / G > 1) {
            if (p.splits > 1 && chunks_per_block<kThreads / G>(p.nout) > 1) {
                launch(reduce_kernel<G, true, Op, Sink>, plan_grid<G>(p), dim3(kThreads), 0, s, a,
                       op, sink);
                return;
            }
        }
        launch(reduce_kernel<G, false, Op, Sink>, plan_grid<G>(p), dim3(kThreads), 0, s, a, op,
               sink);
    });
    if (p.splits > 1) {
        launch(combine_kernel<Op, Sink>, blocks_for(p.nout), dim3(kThreads), 0, s, a, op, sink);
    }
}

// Exact widening of a float element to f64 (a NaN stays a NaN; its payload doesn't matter to a
// sum).
template <int DT>
__device__ inline double widen(typename Elem<DT>::T x) {
    if constexpr (DT == HMR_F16) {
        return static_cast<double>(static_cast<float>(__builtin_bit_cast(_Float16, x)));
    } else if constexpr (DT == HMR_BF16) {
        return static_cast<double>(__uint_as_float(static_cast<uint32_t>(x) << 16));
    } else {
        return static_cast<double>(x);
    }
}

// The mean of each output in the accumulator's type (its sum divided by the count), into
// `means`: the first pass of var.
template <class A>
struct MeanSink {
    A *means;
    __device__ void put(int64_t o, A a, int64_t count) const { means[o] = mean_of_sum(a, count); }
};

// A plan without chunks in one kernel: each group folds its output's sum, divides it into the
// mean, and folds the squared deviations from that mean, with the same folds and tree as the
// two reduce_kernel passes of launch_deviations, so the bits are the same; the sink gets the
// sum of squares.
template <int G, int DT, class Sink>
__global__ void __launch_bounds__(kThreads) deviations_kernel(ReduceArgs a, Sink sink) {
    if (blockIdx.y != 0) return;
    constexpr int P = kThreads / G;
    const ReducePlan &p = a.plan;
    int lane = threadIdx.x % G;
    int slot = threadIdx.x / G;
    using Acc = typename Comp<DT>::C;
    FloatFold<DT, false> fold;
    for (int64_t tile = blockIdx.x; tile * P < p.nout; tile += gridDim.x) {
        int64_t o = tile * P + slot;
        bool valid = o < p.nout;
        int64_t base = valid ? kept_offset(a.kept, o) : 0;
        Acc sum = valid ? fold_range<G>(fold, a, o, base, 0, p.nred, lane) : fold.init();
        sum = group_combine<G>(fold, sum);
        SquaredDeviations<DT> dev{nullptr, mean_of_sum(sum, p.nred)};
        Acc sq = valid ? fold_range<G>(dev, a, o, base, 0, p.nred, lane) : dev.init();
        sq = group_combine<G>(dev, sq);
        if (lane == 0 && valid) sink.put(o, sq, p.nred);
    }
}

// The sum of squared deviations of each output from its mean (var), into `sink`: one kernel
// without chunks, else the means into `means` (nout values of the computation type in device
// memory) and then the deviations, as two reductions.
template <int DT, class Sink>
void launch_deviations(const ReduceArgs &a, const Sink &sink, typename Comp<DT>::C *means,
                       hipStream_t s) {
    const ReducePlan &p = a.plan;
    if (p.nout == 0) return;
    if (p.splits == 1) {
        with_group(p.group, [&](auto g) {
            constexpr int G = decltype(g)::v;
            launch(deviations_kernel<G, DT, Sink>, plan_grid<G>(p), dim3(kThreads), 0, s, a, sink);
        });
    } else {
        launch_reduce(a, FloatFold<DT, false>{}, MeanSink<typename Comp<DT>::C>{means}, s);
        launch_reduce(a, SquaredDeviations<DT>{means, 0}, sink, s);
    }
}

// Writes F(acc, count) of each output to the contiguous `out` (F::T elements).
template <class F>
struct OutSink {
    hmr_tensor_desc out;
    F f;
    template <class Acc>
    __device__ void put(int64_t o, Acc a, int64_t count) const {
        static_cast<typename F::T *>(out.data)[out.offset + o] = f(a, count);
    }
};

}  // namespace
}  // namespace hmr
