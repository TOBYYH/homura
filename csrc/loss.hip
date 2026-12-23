// nll_loss and its gradient, one kernel each (the sum or mean of 8192 positions or more is folded
// in chunks, which a second kernel combines): the values of the composite that the other devices
// compute (src/nn/functional/loss.rs and src/autograd/formulas/loss.rs), which on a GPU would
// take a gather, a mask and two sums, and a sort for the gradient's scatter.
//
// A position is an element of the target: a sample, or a pixel of a spatial input. Position p
// loses -input[p, t] * weight[t] for its target class t, and nothing if t is the ignored index.
//
// The sums are those of the composite too: the terms are folded in the plan that reduce.hpp
// makes for a contiguous tensor with one element per position, so F32 and F64 results have the
// bits of the composite. F16 and BF16 stay in f32 from the input to the result (D34), the total
// weight included, which overflows F16 beyond 65504 positions.
//
// The targets of the forward kernels were checked (hmr_index_check, in the same execution lock).
// The gradient's kernel compares targets with class numbers and never addresses memory with them,
// so it is safe for any target.
#include "elem.hpp"
#include "reduce.hpp"

using hmr::guarded;

namespace hmr {
namespace {

// Where position p's target and its element of a second tensor (the input at class 0, or the
// upstream gradient) are. FLAT: at multiples of one stride each, else walked over the dimensions.
template <bool FLAT>
struct Positions {
    Operands<2> ops;
    __device__ void at(int64_t p, int64_t (&o)[2]) const { offsets_n(ops, p, o); }
};
template <>
struct Positions<true> {
    int64_t offset[2];
    int64_t stride[2];
    __device__ void at(int64_t p, int64_t (&o)[2]) const {
        o[0] = offset[0] + p * stride[0];
        o[1] = offset[1] + p * stride[1];
    }
};

bool is_line(const Operands<2> &ops) { return ops.d[0].ndim <= 1; }

template <bool FLAT>
Positions<FLAT> positions(const Operands<2> &ops) {
    Positions<FLAT> p{};
    if constexpr (FLAT) {
        for (int k = 0; k < 2; ++k) {
            p.offset[k] = ops.d[k].offset;
            p.stride[k] = ops.d[k].ndim == 1 ? ops.d[k].strides[0] : 0;
        }
    } else {
        p.ops = ops;
    }
    return p;
}

// The targets, U8 or I64.
struct Targets {
    const void *data;
    int64_t ignore;
    bool bytes;
    __device__ int64_t at(int64_t offset) const {
        return bytes ? static_cast<const uint8_t *>(data)[offset]
                     : static_cast<const int64_t *>(data)[offset];
    }
};

// A weight per class, `stride` elements apart; no weights if `data` is null.
template <class T>
struct ClassWeights {
    const T *data;
    int64_t stride;
};

// The loss of a position and what it adds to the divisor of the mean: its weight (W = C), or
// one (W = int64_t, exact) without weights.
template <class C, class W>
struct Term {
    C loss;
    W weight;
};

template <int DT, class WEIGHT, bool FLAT>
struct NllTerms {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    using W = WEIGHT;
    using Acc = Term<C, W>;
    Positions<FLAT> positions;
    Targets targets;
    const T *input;
    int64_t class_stride;
    ClassWeights<T> weights;

    __device__ Acc init() const { return Acc{C(0), W(0)}; }
    __device__ Acc term(int64_t p) const {
        int64_t o[2];
        positions.at(p, o);
        int64_t t = targets.at(o[0]);
        if (t == targets.ignore) return init();
        C loss = -up<DT>(input[o[1] + t * class_stride]);
        if constexpr (std::is_same_v<W, C>) {
            C w = up<DT>(weights.data[t * weights.stride]);
            return Acc{loss * w, w};
        } else {
            return Acc{loss, 1};
        }
    }
    __device__ Acc combine(Acc a, Acc b) const {
        return Acc{a.loss + b.loss, a.weight + b.weight};
    }
};

// The loss of each position.
template <int DT, class Terms>
__global__ void __launch_bounds__(kThreads)
    nll_none_kernel(Terms terms, int64_t n, typename Elem<DT>::T *out) {
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; p < n;
         p += static_cast<int64_t>(gridDim.x) * kThreads) {
        out[p] = down<DT>(terms.term(p).loss);
    }
}

// Where the sum goes: the loss (divided by the total weight for the mean) and that weight.
template <int DT>
struct NllResult {
    using C = typename Comp<DT>::C;
    typename Elem<DT>::T *out;
    C *total;  // null for the sum
    template <class Acc>
    __device__ void put(const Acc &a) const {
        if (total == nullptr) {
            *out = down<DT>(a.loss);
            return;
        }
        C weight = static_cast<C>(a.weight);
        *total = weight;
        *out = down<DT>(a.loss / weight);
    }
};

// Folds the n terms as reduce_kernel folds the only output of a contiguous row (see fold_lane):
// chunk blockIdx.x of `splits`, G lanes. Without chunks the result is written, else the partial.
template <int G, class Terms, class Result>
__global__ void __launch_bounds__(kThreads)
    nll_fold_kernel(Terms terms, Result result, int64_t n, int64_t splits, int64_t chunk,
                    typename Terms::Acc *partials) {
    int64_t c = blockIdx.x;
    if (c >= splits) return;  // a padded block
    int t = threadIdx.x;
    auto acc = terms.init();
    if (t < G) {
        int64_t j0 = c * chunk;
        int64_t j1 = j0 + chunk < n ? j0 + chunk : n;
        each_element<G>(
            j0 + t, j1, [&](int64_t p) { return terms.term(p); },
            [&](const auto &in, int64_t) { acc = terms.combine(acc, in); });
    }
    acc = group_combine<G>(terms, acc);
    if (t != 0) return;
    if (splits == 1) {
        result.put(acc);
    } else {
        partials[c] = acc;
    }
}

template <class Terms, class Result>
__global__ void nll_combine_kernel(Terms terms, Result result, int64_t splits,
                                   const typename Terms::Acc *partials) {
    if (blockIdx.x != 0) return;
    result.put(combine_chunks(terms, partials, 1, splits, 0));
}

// The plan of a sum over n contiguous elements.
ReducePlan nll_plan(int64_t n) {
    hmr_tensor_desc kept{};
    hmr_tensor_desc red{};
    red.ndim = 1;
    red.sizes[0] = n;
    red.strides[0] = 1;
    return make_plan(kept, red);
}

template <int DT, class W, bool FLAT>
void launch_nll(const Operands<2> &ops, const Targets &targets, int64_t class_stride,
                const hmr_tensor_desc *weight, int64_t n, int reduction,
                const hmr_tensor_desc &out, void *total, void *workspace, hipStream_t s) {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    using Terms = NllTerms<DT, W, FLAT>;
    Terms terms{positions<FLAT>(ops), targets, static_cast<const T *>(ops.d[1].data), class_stride,
                ClassWeights<T>{}};
    if (weight != nullptr) {
        terms.weights = {static_cast<const T *>(weight->data) + weight->offset,
                         weight->ndim == 1 ? weight->strides[0] : 0};
    }
    T *to = static_cast<T *>(out.data) + out.offset;
    if (reduction == HMR_NLL_NONE) {
        launch(nll_none_kernel<DT, Terms>, blocks_for(n), dim3(kThreads), 0, s, terms, n, to);
        return;
    }
    static_assert(sizeof(typename Terms::Acc) <= kReducePartialBytes, "accumulator too large");
    NllResult<DT> result{to, reduction == HMR_NLL_MEAN ? static_cast<C *>(total) : nullptr};
    auto *partials = static_cast<typename Terms::Acc *>(workspace);
    ReducePlan p = nll_plan(n);
    with_group(p.group, [&](auto g) {
        constexpr int G = decltype(g)::v;
        launch(nll_fold_kernel<G, Terms, NllResult<DT>>, dim3(static_cast<unsigned>(p.splits)),
               dim3(kThreads), 0, s, terms, result, n, p.splits, p.chunk, partials);
    });
    if (p.splits > 1) {
        launch(nll_combine_kernel<Terms, NllResult<DT>>, dim3(1), dim3(1), 0, s, terms, result,
               p.splits, partials);
    }
}

// x / d for 0 <= x < `end` and 0 < d <= `end`. Up to 2^31 (`small`) it multiplies by the rounded up
// reciprocal of d, mul = ceil(2^(32 + l) / d) - 2^32 with l = ceil(log2(d)), as compilers divide by
// constants; the 64-bit division would take most of the time of the gradient's kernel.
struct Divisor {
    int64_t d;
    uint32_t mul;
    uint32_t shift;
    bool small;
    Divisor(int64_t divisor, int64_t end)
        : d(divisor), mul(0), shift(0), small(end <= int64_t{1} << 31) {
        if (!small || d == 1) return;
        uint32_t l = 32 - __builtin_clz(static_cast<uint32_t>(d - 1));
        mul = static_cast<uint32_t>(((uint64_t{1} << (32 + l)) + d - 1) / d);
        shift = l - 1;
    }
    __device__ int64_t divide(int64_t x) const {
        if (!small) return x / d;
        if (d == 1) return x;
        uint32_t n = static_cast<uint32_t>(x);
        uint32_t t = __umulhi(mul, n);
        return (t + ((n - t) >> 1)) >> shift;
    }
};

// The gradient: the contiguous output [outer, classes, inner] gets, at the target class of each
// position (outer, inner), -g * weight (g / total for the mean) and zero elsewhere. A thread
// writes V neighbouring elements at once. LINE: inner is 1, so neighbours are the classes of one
// position, and a vector without its target is zero whatever the class.
template <int V, int DT, bool FLAT, bool LINE>
__global__ void __launch_bounds__(kThreads)
    nll_backward_kernel(Positions<FLAT> positions, Targets targets,
                        const typename Elem<DT>::T *grad, ClassWeights<typename Elem<DT>::T> weights,
                        const typename Comp<DT>::C *total, int64_t n, Divisor classes,
                        Divisor inner, typename Elem<DT>::T *out) {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    struct alignas(V * sizeof(T)) Vec {
        T v[V];
    };
    // The gradient at class t of the position whose upstream gradient is at `offset`.
    auto value_at = [&](int64_t t, int64_t offset) {
        C g = up<DT>(grad[offset]);
        if (total != nullptr) g = g / *total;
        g = -g;
        if (weights.data != nullptr) g = up<DT>(weights.data[t * weights.stride]) * g;
        // As added to a zero: never -0.
        return C(0) + g;
    };
    const int64_t groups = ceil_div(n, V);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < groups;
         i += static_cast<int64_t>(gridDim.x) * kThreads) {
        const int64_t e = i * V;
        // Element e is class j of position (row, k).
        int64_t line = LINE ? e : inner.divide(e);
        int64_t k = e - line * inner.d;
        int64_t row = classes.divide(line);
        int64_t j = line - row * classes.d;
        int64_t t = -1;
        int64_t o[2] = {0, 0};
        Vec r{};
        if (LINE && j + V <= classes.d) {
            // The whole vector belongs to position `row` (and lies inside the output).
            positions.at(row, o);
            t = targets.at(o[0]);
            if (t >= j && t < j + V && t != targets.ignore) {
                T value = down<DT>(value_at(t, o[1]));
#pragma unroll
                for (int u = 0; u < V; ++u) {
                    if (j + u == t) r.v[u] = value;
                }
            }
            *reinterpret_cast<Vec *>(out + e) = r;
            continue;
        }
        int64_t last = -1;
#pragma unroll
        for (int u = 0; u < V; ++u) {
            if (e + u < n) {
                int64_t p = row * inner.d + k;
                if (p != last) {
                    positions.at(p, o);
                    t = targets.at(o[0]);
                    last = p;
                }
                if (t == j && t != targets.ignore) r.v[u] = down<DT>(value_at(t, o[1]));
            }
            if (++k == inner.d) {
                k = 0;
                if (++j == classes.d) {
                    j = 0;
                    ++row;
                }
            }
        }
        if (e + V <= n) {
            *reinterpret_cast<Vec *>(out + e) = r;
        } else {
            // Unrolled: a variable index into r would move it to shared memory, on every path.
#pragma unroll
            for (int u = 0; u < V; ++u) {
                if (e + u < n) out[e + u] = r.v[u];
            }
        }
    }
}

// Checks what both directions share: the targets with a second tensor over the positions, and
// the weights, one per class, of the dtype `dtype`.
hmr_status check_nll(const Operands<2> &ops, const hmr_tensor_desc *weight, int64_t classes,
                     int dtype, int64_t &n) {
    if (hmr_status s = check_operands(ops, n)) return s;
    if (ops.d[0].dtype != HMR_I64 && ops.d[0].dtype != HMR_U8) {
        return fail(HMR_INVALID, "nll_loss targets must be I64 or U8");
    }
    if (classes < 1) return fail(HMR_INVALID, "nll_loss without classes");
    if (weight != nullptr) {
        int64_t m = 0;
        if (hmr_status s = check_desc(*weight, m)) return s;
        if (weight->ndim > 1 || m != classes || weight->dtype != dtype) {
            return fail(HMR_INVALID, "nll_loss needs one weight per class, of the input's dtype");
        }
    }
    return HMR_OK;
}

}  // namespace
}  // namespace hmr

extern "C" {

hmr_status hmr_nll_loss_workspace(int64_t n, int64_t *bytes) {
    return guarded([&] {
        if (n < 0) return hmr::fail(HMR_INVALID, "a negative number of targets");
        *bytes = hmr::plan_workspace(hmr::nll_plan(n));
        return HMR_OK;
    });
}

hmr_status hmr_nll_loss(hmr_context_t ctx, const hmr_tensor_desc *out, void *total,
                        const hmr_tensor_desc *input, int64_t classes, int64_t class_stride,
                        const hmr_tensor_desc *target, const hmr_tensor_desc *weight,
                        int64_t ignore_index, int32_t reduction, void *workspace,
                        int64_t workspace_bytes) {
    return guarded([&] {
        hmr::Operands<2> ops{{*target, *input}};
        int64_t n = 0;
        if (hmr_status s = hmr::check_nll(ops, weight, classes, input->dtype, n)) return s;
        int64_t m = 0;
        if (hmr_status s = hmr::check_desc(*out, m)) return s;
        bool none = reduction == HMR_NLL_NONE;
        if (!none && reduction != HMR_NLL_SUM && reduction != HMR_NLL_MEAN) {
            return hmr::fail(HMR_INVALID, "invalid nll_loss reduction");
        }
        if (class_stride < 0 || out->dtype != input->dtype || !hmr::is_flat(*out) ||
            m != (none ? n : 1) || (reduction == HMR_NLL_MEAN && total == nullptr)) {
            return hmr::fail(HMR_INVALID, "invalid nll_loss output");
        }
        if (n == 0) return hmr::fail(HMR_INVALID, "nll_loss without targets");
        int64_t need = none ? 0 : hmr::plan_workspace(hmr::nll_plan(n));
        if (need > 0 && (workspace == nullptr || workspace_bytes < need)) {
            return hmr::fail(HMR_INVALID, "an nll_loss's workspace is too small");
        }
        hmr::Targets targets{target->data, ignore_index, target->dtype == HMR_U8};
        return hmr::launch_on(ctx, "nll_loss", [&](hipStream_t s) {
            return hmr::select(input->dtype, hmr::FloatDtypes{}, [&](auto t) {
                constexpr int DT = decltype(t)::v;
                using C = typename hmr::Comp<DT>::C;
                auto run = [&](auto w, auto flat) {
                    hmr::launch_nll<DT, decltype(w), decltype(flat)::v != 0>(
                        ops, targets, class_stride, weight, n, reduction, *out, total, workspace,
                        s);
                };
                auto weighted = [&](auto flat) {
                    if (weight != nullptr) {
                        run(C{}, flat);
                    } else {
                        run(int64_t{}, flat);
                    }
                };
                if (hmr::is_line(ops)) {
                    weighted(hmr::Tag<1>{});
                } else {
                    weighted(hmr::Tag<0>{});
                }
                return true;
            });
        });
    });
}

hmr_status hmr_nll_loss_backward(hmr_context_t ctx, const hmr_tensor_desc *out, int64_t classes,
                                 int64_t inner, const hmr_tensor_desc *grad, const void *total,
                                 const hmr_tensor_desc *target, const hmr_tensor_desc *weight,
                                 int64_t ignore_index) {
    return guarded([&] {
        hmr::Operands<2> ops{{*target, *grad}};
        int64_t n = 0;
        if (hmr_status s = hmr::check_nll(ops, weight, classes, out->dtype, n)) return s;
        int64_t m = 0;
        if (hmr_status s = hmr::check_desc(*out, m)) return s;
        int64_t elements = 0;
        if (grad->dtype != out->dtype || !hmr::is_flat(*out) || inner < 1 || n % inner != 0 ||
            !hmr::checked_mul(n, classes, elements) || m != elements) {
            return hmr::fail(HMR_INVALID, "invalid nll_loss gradient");
        }
        if (m == 0) return HMR_OK;
        hmr::Targets targets{target->data, ignore_index, target->dtype == HMR_U8};
        return hmr::launch_on(ctx, "nll_loss_backward", [&](hipStream_t s) {
            return hmr::select(out->dtype, hmr::FloatDtypes{}, [&](auto t) {
                constexpr int DT = decltype(t)::v;
                using T = typename hmr::Elem<DT>::T;
                using C = typename hmr::Comp<DT>::C;
                T *to = static_cast<T *>(out->data) + out->offset;
                hmr::ClassWeights<T> weights{};
                if (weight != nullptr) {
                    weights = {static_cast<const T *>(weight->data) + weight->offset,
                               weight->ndim == 1 ? weight->strides[0] : 0};
                }
                auto run = [&](auto flat, auto v, auto is_line) {
                    constexpr bool FLAT = decltype(flat)::v != 0;
                    constexpr int V = decltype(v)::v;
                    constexpr bool LINE = decltype(is_line)::v != 0;
                    hmr::launch(hmr::nll_backward_kernel<V, DT, FLAT, LINE>,
                                hmr::blocks_for(hmr::ceil_div(m, V)), dim3(hmr::kThreads), 0, s,
                                hmr::positions<FLAT>(ops), targets,
                                static_cast<const T *>(grad->data), weights,
                                static_cast<const C *>(total), m, hmr::Divisor(classes, m),
                                hmr::Divisor(inner, m), to);
                };
                auto vector = [&](auto flat) {
                    constexpr int V = sizeof(T) == 2 ? 8 : 4;
                    if (reinterpret_cast<uintptr_t>(to) % (V * sizeof(T)) != 0) {
                        run(flat, hmr::Tag<1>{}, hmr::Tag<0>{});
                    } else if (inner == 1) {
                        run(flat, hmr::Tag<V>{}, hmr::Tag<1>{});
                    } else {
                        run(flat, hmr::Tag<V>{}, hmr::Tag<0>{});
                    }
                };
                if (hmr::is_line(ops)) {
                    vector(hmr::Tag<1>{});
                } else {
                    vector(hmr::Tag<0>{});
                }
                return true;
            });
        });
    });
}

}  // extern "C"
