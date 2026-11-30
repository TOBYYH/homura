// 2-D convolutions (hmr_conv_* in homura_rocm.h): the path selection and the generic paths,
// which take every description of the float and integer dtypes.
//
// The forward pass F, the gradient of the input D and the gradient of the weight W are the three
// partial derivatives of one trilinear form <F(x, w), dy> = <x, D(dy, w)> = <w, W(x, dy)>, with
// the same geometry, so every derivative of a convolution, of any order, is made of them
// (review/M4.md, step 6).
//
// The generic path (rocm-exp's C7-0 fallback, conv/c7x.hip, for every dtype): one thread per
// output element, a grid-stride loop, 64-bit coordinates throughout. Each thread sums its terms
// in a fixed order with the fused multiply-add of the accumulator (the computation type of a
// float dtype, wrapping 64 bits for integers) and rounds once. The split path of W cuts the sum
// over (n, i, j) into chunks of a length that only the shape fixes, writes each chunk's sum to a
// workspace and adds the chunks in order: the same result in every process, no atomics.
//
// The selection is a fixed function of the description, as for the matrix products; the fast
// paths of M4 steps 8 to 10 are added to it, each with a predicate of what it takes. Step 8: the
// half-precision paths (csrc/conv_h.hpp), chosen by rocm-exp's K9 rules (conv/k9b_rules.py,
// half_rule_k9b) where their conditions hold, the generic path otherwise.
#include <algorithm>
#include <cstring>
#include <string>

#include "conv_h.hpp"
#include "elem.hpp"
#include "kernel.hpp"

namespace hmr {
namespace {

// hmr_test_force_conv_path: the path hmr_conv_select chooses on this thread, or -1.
thread_local int32_t forced_conv_path = -1;
// hmr_test_conv_extra_blocks: blocks added along x to the half-precision paths' launches.
thread_local unsigned extra_blocks = 0;
// hmr_test_conv_calls: the hmr_conv calls that queued work on this thread, per direction.
thread_local int64_t conv_calls[3] = {0, 0, 0};

static_assert(HMR_CONV_HALF_FIRST == 2 &&
                  HMR_CONV_STEP9_FIRST ==
                      HMR_CONV_HALF_FIRST + kHalfForwardPaths + kHalfBackwardDataPaths +
                          kHalfBackwardWeightPaths &&
                  HMR_CONV_STEP10_FIRST ==
                      HMR_CONV_STEP9_FIRST + kF32S9Paths + kF32DirectPaths + kDwPaths +
                          kK8gPaths + kK8vPaths &&
                  HMR_CONV_PATHS ==
                      HMR_CONV_STEP10_FIRST + kWinoFusedPaths + kWinoWrwPaths + kWinoS9Paths,
              "the path numbers of homura_rocm.h and the tables of csrc/conv_h.hpp");

// The fast path of a number (nullptr for the generic paths): Step 8 half-precision dense paths
// (fwd, bwd, wrw), followed by Step 9 paths (F32 S9v2, F32 direct, depthwise c7d, grouped k8g/k8v).
const HalfConvPath *fast_path(int32_t path) {
    if (path < HMR_CONV_HALF_FIRST || path >= HMR_CONV_PATHS) return nullptr;
    int32_t i = path - HMR_CONV_HALF_FIRST;
    if (i < kHalfForwardPaths) return &half_forward_paths()[i];
    i -= kHalfForwardPaths;
    if (i < kHalfBackwardDataPaths) return &half_backward_data_paths()[i];
    i -= kHalfBackwardDataPaths;
    if (i < kHalfBackwardWeightPaths) return &half_backward_weight_paths()[i];
    i -= kHalfBackwardWeightPaths;
    if (i < kF32S9Paths) return &f32_s9_paths()[i];
    i -= kF32S9Paths;
    if (i < kF32DirectPaths) return &f32_direct_paths()[i];
    i -= kF32DirectPaths;
    if (i < kDwPaths) return &dw_paths()[i];
    i -= kDwPaths;
    if (i < kK8gPaths) return &k8g_paths()[i];
    i -= kK8gPaths;
    if (i < kK8vPaths) return &k8v_paths()[i];
    i -= kK8vPaths;
    if (i < kWinoFusedPaths) return &wino_fused_paths()[i];
    i -= kWinoFusedPaths;
    if (i < kWinoWrwPaths) return &wino_wrw_paths()[i];
    return &wino_s9_paths()[i - kWinoWrwPaths];
}

const char *path_name(int32_t path) {
    if (path == HMR_CONV_C7X) return "c7x";
    if (path == HMR_CONV_C7X_SPLIT) return "c7x_split";
    return fast_path(path)->name;
}

// The number of the fast path `name` of `direction`, or -1.
int32_t fast_path_number(const char *name, int direction) {
    if (name == nullptr) return -1;
    for (int32_t p = HMR_CONV_HALF_FIRST; p < HMR_CONV_PATHS; ++p) {
        const HalfConvPath *h = fast_path(p);
        if (h->direction == direction && std::strcmp(h->name, name) == 0) return p;
    }
    return -1;
}

// The split of W, for weight gradients of fewer than kFillThreads elements (one thread each
// can't fill the GPU): chunks of at least kMinChunk terms, as many as bring the threads
// (elements times chunks) up to about kSplitThreads. Measured on ResNet layers at N = 8
// (review/M4.md, step 6 delivery): 3x faster for the 7 x 7 stem (9408 elements), 30% slower for
// 16k to 37k elements in 15 to 32 chunks, so the split is kept to the underfilled ones.
constexpr int64_t kMinChunk = 256;
constexpr int64_t kSplitThreads = int64_t{1} << 19;
constexpr int64_t kFillThreads = int64_t{1} << 14;

// The accumulator of a dtype: the computation type of a float, 64 wrapping bits for integers.
template <int DT>
struct ConvAcc {
    using A = uint64_t;
};
template <>
struct ConvAcc<HMR_F16> {
    using A = float;
};
template <>
struct ConvAcc<HMR_BF16> {
    using A = float;
};
template <>
struct ConvAcc<HMR_F32> {
    using A = float;
};
template <>
struct ConvAcc<HMR_F64> {
    using A = double;
};

template <int DT>
using T_ = typename Elem<DT>::T;
template <int DT>
using A_ = typename ConvAcc<DT>::A;

// Element i of p in the accumulator: exact (integers sign- or zero-extended).
template <int DT>
__device__ inline A_<DT> load(const T_<DT> *p, int64_t i) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return up<DT>(p[i]);
    } else {
        return static_cast<uint64_t>(static_cast<int64_t>(p[i]));
    }
}

template <class A>
__device__ inline A mac(A x, A y, A acc) {
    if constexpr (std::is_same_v<A, float>) {
        return __builtin_fmaf(x, y, acc);
    } else if constexpr (std::is_same_v<A, double>) {
        return __builtin_fma(x, y, acc);
    } else {
        return acc + x * y;
    }
}

// The accumulator rounded to the dtype once (integers truncated).
template <int DT>
__device__ inline T_<DT> store(A_<DT> a) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return down<DT>(a);
    } else {
        return wrap<T_<DT>>(static_cast<int64_t>(a));
    }
}

// The geometry, from a checked description: cg input channels and kg output channels per group;
// the padding of the top and the left.
struct Geo {
    int64_t n, c, h, w, k, kh, kw, oh, ow, cg, kg;
    int64_t sh, sw, dh, dw, pt, pl;
};

Geo geo_of(const hmr_conv_desc &d) {
    return Geo{d.n,         d.c,         d.h,           d.w,           d.k,         d.kh,
               d.kw,        d.oh,        d.ow,          d.c / d.groups, d.k / d.groups,
               d.stride[0], d.stride[1], d.dilation[0], d.dilation[1], d.padding[0], d.padding[2]};
}

// F: thread t computes y[t], t = ((n * k + o) * oh + i) * ow + j. The terms in the order of
// (channel of the group, r, s), the padding's zeros included; then the bias.
// Pointwise (kh == 1 && kw == 1) hoists the single bounds check out of the channel loop, keeping
// 24 VGPRs and removing the per-element load/convert serialization in F16/BF16 while preserving
// the exact summation order and 0 * inf = NaN padding semantics.
template <int DT, bool Pointwise>
__global__ __launch_bounds__(kThreads) void conv_forward(const T_<DT> *__restrict__ x,
                                                         const T_<DT> *__restrict__ w,
                                                         const T_<DT> *__restrict__ bias,
                                                         T_<DT> *__restrict__ y, Geo g,
                                                         int64_t total) {
    using A = A_<DT>;
    const int64_t hw = g.h * g.w;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; t < total;
         t += static_cast<int64_t>(gridDim.x) * kThreads) {
        int64_t q = t;
        const int64_t j = q % g.ow;
        q /= g.ow;
        const int64_t i = q % g.oh;
        q /= g.oh;
        const int64_t o = q % g.k, n = q / g.k;
        const int64_t group = o / g.kg;
        const T_<DT> *xb = x + (n * g.c + group * g.cg) * hw;
        const T_<DT> *wb = w + o * g.cg * g.kh * g.kw;
        A acc = A(0);
        if constexpr (Pointwise) {
            const int64_t ih = i * g.sh - g.pt;
            const int64_t iw = j * g.sw - g.pl;
            if (ih >= 0 && ih < g.h && iw >= 0 && iw < g.w) {
                const T_<DT> *xp = xb + ih * g.w + iw;
                for (int64_t cc = 0; cc < g.cg; ++cc) {
                    acc = mac(load<DT>(xp, cc * hw), load<DT>(wb, cc), acc);
                }
            } else {
                for (int64_t cc = 0; cc < g.cg; ++cc) {
                    acc = mac(A(0), load<DT>(wb, cc), acc);
                }
            }
        } else {
            for (int64_t cc = 0; cc < g.cg; ++cc) {
                for (int64_t r = 0; r < g.kh; ++r) {
                    const int64_t ih = i * g.sh - g.pt + r * g.dh;
                    const bool row = ih >= 0 && ih < g.h;
                    for (int64_t s = 0; s < g.kw; ++s) {
                        const int64_t iw = j * g.sw - g.pl + s * g.dw;
                        const bool in = row && iw >= 0 && iw < g.w;
                        const A xv = in ? load<DT>(xb, (cc * g.h + ih) * g.w + iw) : A(0);
                        acc = mac(xv, load<DT>(wb, (cc * g.kh + r) * g.kw + s), acc);
                    }
                }
            }
        }
        if (bias != nullptr) acc += load<DT>(bias, o);
        y[t] = store<DT>(acc);
    }
}

// The output position o with o * stride = t, if t >= 0 is a multiple of the stride and o is
// inside the output.
__device__ inline bool output_of(int64_t t, int64_t stride, int64_t out, int64_t &o) {
    if (t < 0) return false;
    if (stride == 1) {
        o = t;
    } else if (stride == 2) {
        if ((t & 1) != 0) return false;
        o = t >> 1;
    } else {
        const uint64_t u = static_cast<uint64_t>(t), s = static_cast<uint64_t>(stride);
        const uint64_t q = u / s;
        if (q * s != u) return false;
        o = static_cast<int64_t>(q);
    }
    return o < out;
}

// D: thread t computes dx[t], t = ((n * c + ch) * h + ih) * w + iw. The terms that exist, in the
// order of (r, s, output channel of the group): output position (i, j) with
// i * stride_h - pad_top + r * dilation_h = ih, and the same for the width.
template <int DT>
__global__ __launch_bounds__(kThreads) void conv_backward_data(const T_<DT> *__restrict__ dy,
                                                               const T_<DT> *__restrict__ w,
                                                               T_<DT> *__restrict__ dx, Geo g,
                                                               int64_t total) {
    using A = A_<DT>;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; t < total;
         t += static_cast<int64_t>(gridDim.x) * kThreads) {
        int64_t q = t;
        const int64_t iw = q % g.w;
        q /= g.w;
        const int64_t ih = q % g.h;
        q /= g.h;
        const int64_t ch = q % g.c, n = q / g.c;
        const int64_t group = ch / g.cg, cc = ch - group * g.cg;
        const T_<DT> *yb = dy + (n * g.k + group * g.kg) * g.oh * g.ow;
        const T_<DT> *wb = w + (group * g.kg * g.cg + cc) * g.kh * g.kw;
        const int64_t y_channel = g.oh * g.ow, w_channel = g.cg * g.kh * g.kw;
        A acc = A(0);
        for (int64_t r = 0; r < g.kh; ++r) {
            int64_t i = 0;
            if (!output_of(ih + g.pt - r * g.dh, g.sh, g.oh, i)) continue;
            for (int64_t s = 0; s < g.kw; ++s) {
                int64_t j = 0;
                if (!output_of(iw + g.pl - s * g.dw, g.sw, g.ow, j)) continue;
                const T_<DT> *yp = yb + i * g.ow + j;
                const T_<DT> *wp = wb + r * g.kw + s;
                for (int64_t kk = 0; kk < g.kg; ++kk) {
                    acc = mac(load<DT>(yp, kk * y_channel), load<DT>(wp, kk * w_channel), acc);
                }
            }
        }
        dx[t] = store<DT>(acc);
    }
}

// Phase-grouped D for strided convolutions (sh > 1 || sw > 1): maps neighbouring threads to the
// same (ih % sh, iw % sw) phase so a wave shares its active (r, s) positions instead of diverging
// across stride phases. Exact same per-element summation order as `conv_backward_data`.
template <int DT>
__global__ __launch_bounds__(kThreads) void conv_backward_data_phase(const T_<DT> *__restrict__ dy,
                                                                     const T_<DT> *__restrict__ w,
                                                                     T_<DT> *__restrict__ dx, Geo g,
                                                                     int64_t ph, int64_t pw,
                                                                     int64_t total_phase) {
    using A = A_<DT>;
    const int64_t y_channel = g.oh * g.ow, w_channel = g.cg * g.kh * g.kw;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; t < total_phase;
         t += static_cast<int64_t>(gridDim.x) * kThreads) {
        int64_t q = t;
        const int64_t qw = q % pw;
        q /= pw;
        const int64_t qh = q % ph;
        q /= ph;
        const int64_t ch = q % g.c;
        q /= g.c;
        const int64_t rw = q % g.sw;
        q /= g.sw;
        const int64_t rh = q % g.sh, n = q / g.sh;
        const int64_t iw = qw * g.sw + rw;
        const int64_t ih = qh * g.sh + rh;
        if (iw >= g.w || ih >= g.h) continue;
        const int64_t group = ch / g.cg, cc = ch - group * g.cg;
        const T_<DT> *yb = dy + (n * g.k + group * g.kg) * y_channel;
        const T_<DT> *wb = w + (group * g.kg * g.cg + cc) * g.kh * g.kw;
        A acc = A(0);
        for (int64_t r = 0; r < g.kh; ++r) {
            int64_t i = 0;
            if (!output_of(ih + g.pt - r * g.dh, g.sh, g.oh, i)) continue;
            for (int64_t s = 0; s < g.kw; ++s) {
                int64_t j = 0;
                if (!output_of(iw + g.pl - s * g.dw, g.sw, g.ow, j)) continue;
                const T_<DT> *yp = yb + i * g.ow + j;
                const T_<DT> *wp = wb + r * g.kw + s;
                for (int64_t kk = 0; kk < g.kg; ++kk) {
                    acc = mac(load<DT>(yp, kk * y_channel), load<DT>(wp, kk * w_channel), acc);
                }
            }
        }
        dx[((n * g.c + ch) * g.h + ih) * g.w + iw] = store<DT>(acc);
    }
}

// W: thread t computes the sum of chunk t / m_total of weight element m = t % m_total, m =
// ((o * cg + cc) * kh + r) * kw + s: the terms of (n, i, j) in row-major order from
// chunk * len to the end of the chunk, the padding's zeros included. With Partial the sum goes to
// part[t]; else (one chunk) it is rounded into dw[m].
// Each output row is split into left padding, branchless interior [mid_lo, mid_hi) and right
// padding, preserving the exact term order and 0 * inf = NaN padding semantics.
template <int DT, bool Partial>
__global__ __launch_bounds__(kThreads) void conv_backward_weight(
    const T_<DT> *__restrict__ x, const T_<DT> *__restrict__ dy, T_<DT> *__restrict__ dw,
    A_<DT> *__restrict__ part, Geo g, int64_t m_total, int64_t len, int64_t total) {
    using A = A_<DT>;
    const int64_t terms = g.n * g.oh * g.ow, x_image = g.c * g.h * g.w, y_image = g.k * g.oh * g.ow;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; t < total;
         t += static_cast<int64_t>(gridDim.x) * kThreads) {
        const int64_t m = Partial ? (t % m_total) : t;
        const int64_t chunk = Partial ? (t / m_total) : 0;
        if (terms == 0) {
            if constexpr (Partial) {
                part[t] = A(0);
            } else {
                dw[m] = store<DT>(A(0));
            }
            continue;
        }
        int64_t q = m;
        const int64_t s = q % g.kw;
        q /= g.kw;
        const int64_t r = q % g.kh;
        q /= g.kh;
        const int64_t cc = q % g.cg, o = q / g.cg;
        const int64_t ch = (o / g.kg) * g.cg + cc;
        const int64_t first = Partial ? chunk * len : 0;
        const int64_t end = Partial ? (terms - first < len ? terms : first + len) : terms;
        int64_t l = first;
        int64_t j = 0, i = 0, n = 0;
        if constexpr (Partial) {
            j = l % g.ow;
            int64_t rest = l / g.ow;
            i = rest % g.oh;
            n = rest / g.oh;
        }
        const T_<DT> *xc = x + ch * g.h * g.w;
        const T_<DT> *yc = dy + o * g.oh * g.ow;
        // Columns j in [j_lo, j_hi) satisfy 0 <= j * sw + iw_bias < g.w.
        const int64_t iw_bias = s * g.dw - g.pl;
        const int64_t j_lo = iw_bias < 0 ? ceil_div(-iw_bias, g.sw) : 0;
        const int64_t j_hi_raw = g.w - iw_bias > 0 ? ceil_div(g.w - iw_bias, g.sw) : 0;
        const int64_t j_hi = j_hi_raw < g.ow ? j_hi_raw : g.ow;
        A acc = A(0);
        while (l < end) {
            const int64_t ih = i * g.sh - g.pt + r * g.dh;
            const T_<DT> *yn = yc + n * y_image + i * g.ow;
            // The rest of this output row, or of the chunk.
            const int64_t stop = j + (end - l) < g.ow ? j + (end - l) : g.ow;
            const int64_t count = stop - j;
            if (g.w > 0 && ih >= 0 && ih < g.h) {
                const T_<DT> *xrow = xc + n * x_image + ih * g.w;
                const int64_t mid_lo = j > j_lo ? j : j_lo;
                const int64_t mid_hi = stop < j_hi ? stop : j_hi;
                if (mid_lo < mid_hi) {
                    for (int64_t jj = j; jj < mid_lo; ++jj) {
                        acc = mac(load<DT>(yn, jj), A(0), acc);
                    }
                    for (int64_t jj = mid_lo; jj < mid_hi; ++jj) {
                        acc = mac(load<DT>(yn, jj), load<DT>(xrow, jj * g.sw + iw_bias), acc);
                    }
                    for (int64_t jj = mid_hi; jj < stop; ++jj) {
                        acc = mac(load<DT>(yn, jj), A(0), acc);
                    }
                } else {
                    for (int64_t jj = j; jj < stop; ++jj) {
                        acc = mac(load<DT>(yn, jj), A(0), acc);
                    }
                }
            } else {
                for (int64_t jj = j; jj < stop; ++jj) {
                    acc = mac(load<DT>(yn, jj), A(0), acc);
                }
            }
            l += count;
            j = stop;
            if (j == g.ow) {
                j = 0;
                if (++i == g.oh) {
                    i = 0;
                    ++n;
                }
            }
        }
        if constexpr (Partial) {
            part[t] = acc;
        } else {
            dw[m] = store<DT>(acc);
        }
    }
}

// The split W's second pass: dw[m] is the sum of the chunks' sums of element m, in chunk order.
template <int DT>
__global__ __launch_bounds__(kThreads) void conv_weight_chunks(const A_<DT> *__restrict__ part,
                                                               T_<DT> *__restrict__ dw,
                                                               int64_t m_total, int64_t chunks) {
    for (int64_t m = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; m < m_total;
         m += static_cast<int64_t>(gridDim.x) * kThreads) {
        A_<DT> acc = part[m];
        for (int64_t c = 1; c < chunks; ++c) acc += part[c * m_total + m];
        dw[m] = store<DT>(acc);
    }
}

bool is_float(int dtype) {
    return dtype == HMR_F16 || dtype == HMR_BF16 || dtype == HMR_F32 || dtype == HMR_F64;
}
bool is_int(int dtype) { return dtype >= HMR_U8 && dtype <= HMR_I64; }

int accumulator_size(int dtype) {
    return dtype == HMR_F16 || dtype == HMR_BF16 || dtype == HMR_F32 ? 4 : 8;
}

// The numbers of elements of the input, the weight and the output; false if one overflows.
// Per-image sizes (c * h * w and k * oh * ow) are checked before multiplying by n so that n == 0
// can't hide an overflow in the kernels' image strides (review round 149, R178).
bool counts(const hmr_conv_desc &d, int64_t &xs, int64_t &ws, int64_t &ys) {
    int64_t a = 0, b = 0, x_img = 0, y_img = 0;
    return checked_mul(d.c, d.h, a) && checked_mul(a, d.w, x_img) && checked_mul(d.n, x_img, xs) &&
           checked_mul(d.k, d.c / d.groups, a) && checked_mul(a, d.kh, b) &&
           checked_mul(b, d.kw, ws) && checked_mul(d.k, d.oh, a) &&
           checked_mul(a, d.ow, y_img) && checked_mul(d.n, y_img, ys);
}

// The output size along one dimension: (in + before + after - dilation * (kernel - 1) - 1) /
// stride + 1, or -1 if the kernel doesn't fit or a step overflows.
int64_t output_size(int64_t in, int64_t before, int64_t after, int64_t kernel, int64_t dilation,
                    int64_t stride) {
    int64_t padded = 0, span = 0;
    if (!checked_add(in, before, padded) || !checked_add(padded, after, padded) ||
        !checked_mul(dilation, kernel - 1, span) || padded <= span) {
        return -1;
    }
    return (padded - span - 1) / stride + 1;
}

hmr_status check(const hmr_conv_desc &d) {
    if (d.dtype == HMR_BOOL) return fail(HMR_INVALID, "conv2d is not supported for Bool tensors");
    if (!is_float(d.dtype) && !is_int(d.dtype)) {
        return fail(HMR_INVALID, "no ROCm convolution path for dtype " + std::to_string(d.dtype));
    }
    if (d.direction < HMR_CONV_FORWARD || d.direction > HMR_CONV_BACKWARD_WEIGHT) {
        return fail(HMR_INVALID, "unknown convolution direction " + std::to_string(d.direction));
    }
    if (d.has_bias && d.direction != HMR_CONV_FORWARD) {
        return fail(HMR_INVALID, "only the forward convolution adds a bias");
    }
    if (d.n < 0 || d.c < 1 || d.h < 0 || d.w < 0 || d.k < 1 || d.kh < 1 || d.kw < 1 ||
        d.groups < 1 || d.c % d.groups != 0 || d.k % d.groups != 0) {
        return fail(HMR_INVALID, "invalid convolution sizes");
    }
    for (int a = 0; a < 2; ++a) {
        if (d.stride[a] < 1 || d.dilation[a] < 1 || d.padding[2 * a] < 0 ||
            d.padding[2 * a + 1] < 0) {
            return fail(HMR_INVALID, "invalid convolution geometry");
        }
    }
    const int64_t expected_oh =
        output_size(d.h, d.padding[0], d.padding[1], d.kh, d.dilation[0], d.stride[0]);
    const int64_t expected_ow =
        output_size(d.w, d.padding[2], d.padding[3], d.kw, d.dilation[1], d.stride[1]);
    if (expected_oh < 1 || expected_ow < 1 || d.oh != expected_oh || d.ow != expected_ow) {
        return fail(HMR_INVALID, "the output size doesn't match the convolution's geometry");
    }
    int64_t xs = 0, ws = 0, ys = 0;
    if (!counts(d, xs, ws, ys)) return fail(HMR_INVALID, "too many convolution elements");
    // The products of coordinates the kernels form stay below the largest of these (and the
    // positions inside the padding, below in + padding + (kernel - 1) * dilation per dimension).
    for (int a = 0; a < 2; ++a) {
        int64_t reach = 0, span = 0;
        const int64_t in = a == 0 ? d.h : d.w, out = a == 0 ? d.oh : d.ow;
        if (!checked_mul(out, d.stride[a], reach) ||
            !checked_mul(d.dilation[a], (a == 0 ? d.kh : d.kw), span) ||
            !checked_add(reach, span, reach) || !checked_add(reach, in, reach) ||
            !checked_add(reach, d.padding[2 * a], reach)) {
            return fail(HMR_INVALID, "convolution coordinates overflow");
        }
    }
    return HMR_OK;
}

// The addresses hmr_conv reads and writes (the selection reads none).
hmr_status check_addresses(const hmr_conv_desc &d) {
    int64_t xs = 0, ws = 0, ys = 0;
    counts(d, xs, ws, ys);
    const void *needed[3] = {d.x, d.weight, d.y};
    const int64_t sizes[3] = {xs, ws, ys};
    for (int k = 0; k < 3; ++k) {
        if (sizes[k] > 0 && needed[k] == nullptr) return fail(HMR_INVALID, "a null tensor");
    }
    if (d.has_bias && d.bias == nullptr) return fail(HMR_INVALID, "a null bias");
    return HMR_OK;
}

// The elements W computes, and the terms of each.
void weight_sizes(const hmr_conv_desc &d, int64_t &m, int64_t &terms) {
    m = d.k * (d.c / d.groups) * d.kh * d.kw;
    terms = d.n * d.oh * d.ow;
}

// The chunks of the split path: as many as bring outputs times chunks up to kSplitThreads, with
// at least kMinChunk terms each; at least two (for a forced path). `len` is their length.
void split_plan(const hmr_conv_desc &d, int64_t &chunks, int64_t &len) {
    int64_t m = 0, terms = 0;
    weight_sizes(d, m, terms);
    chunks = std::min(ceil_div(kSplitThreads, m), ceil_div(terms, kMinChunk));
    if (chunks < 2) chunks = 2;
    len = ceil_div(terms, chunks);
    chunks = ceil_div(terms, len);
}

// Why `path` doesn't take `d` (empty: it does).
// The conditions every half-precision path shares (rocm-exp's C series): F16 / BF16, groups 1,
// dilation 1, square kernels, one stride and one padding for both dimensions; every tensor below
// kHalfOob / 2 elements (32-bit element offsets, the buffer ranges of 2 * n bytes and the
// out-of-range offset kHalfOob that reads zero); tensors at 16-byte aligned addresses (the
// 128-bit loads and stores; review/M4.md step 8, decision 8-3).
std::string half_common_refusal(const hmr_conv_desc &d) {
    if (d.dtype != HMR_F16 && d.dtype != HMR_BF16) return "it computes F16 and BF16 only";
    if (d.n == 0) return "empty batch";
    if (d.groups != 1) return "groups must be 1";
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return "dilation must be 1";
    if (d.kh != d.kw || d.stride[0] != d.stride[1]) return "square kernels and strides only";
    if (d.padding[1] != d.padding[0] || d.padding[2] != d.padding[0] || d.padding[3] != d.padding[0]) {
        return "the same padding on all four sides only";
    }
    int64_t xs = 0, ws = 0, ys = 0;
    counts(d, xs, ws, ys);
    // kHalfOob / 2 = 2^29 - 8: leaves room for the OOB sentinel offset.
    const int64_t limit = kHalfOob / 2;
    if (xs >= limit || ws >= limit || ys >= limit) return "a tensor has 2^29 elements or more";
    for (const void *p : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                          static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(p) % 16 != 0) return "a tensor is not 16-byte aligned";
    }
    return "";
}

std::string refusal(int32_t path, const hmr_conv_desc &d) {
    if (const HalfConvPath *h = fast_path(path)) {
        if (d.direction != h->direction) return "it computes another direction";
        if (path < HMR_CONV_STEP9_FIRST) {
            std::string why = half_common_refusal(d);
            return why.empty() ? h->refusal(d) : why;
        }
        return h->refusal(d);
    }
    if (path == HMR_CONV_C7X) return "";
    if (path == HMR_CONV_C7X_SPLIT) {
        if (d.direction != HMR_CONV_BACKWARD_WEIGHT) return "it computes weight gradients only";
        int64_t m = 0, terms = 0;
        weight_sizes(d, m, terms);
        if (terms < 2) return "fewer than two terms per element";
        return "";
    }
    return "unknown path " + std::to_string(path);
}

// rocm-exp's forward rule (conv/fwd_rules.py with K9a's R1a2, conv/k9b_rules.py), for the
// kernels it covers: 1 x 1 without padding, 3 x 3 with padding 1 (stride 1 or 2), the 7 x 7
// stride 2 stem with padding 3. "small" is the N = 1 regime (few work-groups), N <= 4. Measured
// on ResNet-18 / -50 at N = 1 and 32 (and N = 4 / 8 / 16 held out); elsewhere it extrapolates
// (review/M4.md step 8, decision 8-2).
const char *half_forward_rule(const hmr_conv_desc &d) {
    const int64_t n = d.n, c = d.c, k = d.k, kh = d.kh, s = d.stride[0], ow = d.ow, P = d.oh * d.ow;
    const bool small = n <= 4;
    if (small && kh == 3 && s == 1 && c <= 128 && c % 32 == 0 && ow % 4 == 0) return "c2:rp:64x64v4hp";
    if (kh == 7) return small ? "c2:c:64x64v4hp" : "c2:c:64x128v4hp";
    if (kh == 3) {
        if (small) {
            if (c * 9 >= 2304 && P <= 49) return "c2:c:64x64v4hos8p";
            return c >= 256 ? "c3:n:64x64s4pk2" : "c3:n:64x64pk2";
        }
        if (c < 128) return k == 64 ? "c2:r:64x64v4h" : "c2:r:128x64v4hp";
        if (c == 128 && k > c) return "c3:n:256x64pi";
        return "c3:n:128x64pi";
    }
    if (s == 2) {
        if (small) {
            if (ow % 2) return c >= 1024 ? "c1a:u:32x64v4w2p2" : "c1a:16x64v1r";
            if (c >= 512 || (c >= 128 && P <= 196)) return "c1a:64x64v2rp1";
            return c <= 64 ? "c1a:64x64v2r" : "c1a:128x64v2r";
        }
        if (ow % 2) return c >= 1024 ? "c3:n:128x128pi" : "c1a:u:128x64v4p1";
        if (c <= 64) return "c1a:64x64v2r";
        if (c >= 512) return "c1a:256x64v2rp1";
        return P >= 784 && c >= 256 ? "c1a:256x64v1r" : "c1a:128x64v2r";
    }
    if (small) {
        if (c >= 2048) return "c1a:128x64v4s8p1k2";
        if (c >= 512) return c == 512 && k == 256 ? "c1a:32x64v4w2p2" : "c1a:32x64v4w2p2k2";
        if (c <= 64 && k >= 256) return "c1a:128x64v4";
        if (c == 128) return "c1a:64x64v4";
        if (P >= 3136 && k <= 64) return "c1a:32x64v4w2p1";
        return "c1a:32x64v4w2";
    }
    // Large tiles only with enough work-groups (held out N = 8 / 16: the narrow tiles win below).
    if (k == 64) {
        if (c == 64) return "c1a:64x64v4";
        return n * ceil_div(P, 256) >= 256 ? "c1a:64x256" : "c1a:32x64v4w2p1";
    }
    if (P <= 196 && k >= 1024) return "c3:n:128x128pi";
    if (49 < P && P <= 196 && c >= 1024) return "c1a:128x256p1";
    if (P <= 49) return "c1a:128x64v4p1";
    if (c >= 512) return k <= 128 ? "c1a:128x64v4p1" : "c1a:256x64v4p1";
    if (c == 64 && n * ceil_div(P, 64) * ceil_div(k, 256) >= 1024) return "c1a:256x64v4";
    return "c1a:128x64v4";
}

// rocm-exp's backward-data rule (conv/bwd_rules.py), for 1 x 1 padding 0 and 3 x 3 padding 1 at
// stride 1 or 2 (the stem's input needs no gradient: no rule, the generic path). c: the channels
// of the input's gradient, k: those of the output gradient (the GEMM is M = c, K = k * taps), P:
// the output gradient's pixels per image.
const char *half_backward_data_rule(const hmr_conv_desc &d) {
    const int64_t n = d.n, c = d.c, k = d.k, kh = d.kh, s = d.stride[0], ow = d.ow, P = d.oh * d.ow;
    const bool small = n <= 4;
    if (kh == 7) return nullptr;
    if (kh == 1 && s == 1) {
        if (small) {
            if (k >= 2048 && c <= 512) return "c5n:t:32x64v1a2s4p2k2";
            if (c >= 256 && k <= 256 && P >= 784) return "c5n:t:64x64v1a4p";
            return "c5n:t:32x64v1a2p2k2";
        }
        if (P <= 196) {
            if (c >= 1024 || k >= 2048) return c >= 1024 ? "c5:b:128x128pi" : "c5:b:128x64pi";
            return "c5n:t:128x256v8a4p";
        }
        if (P <= 784) return c >= 512 ? "c5n:t:256x64v1a4p" : "c5n:t:128x128v1a4p";
        return c <= 64 ? "c5n:t:64x256v8a4p" : "c5n:t:128x64v1a4p";
    }
    if (kh == 1) {
        if (small) {
            if (c >= 512 && P == 196) return "c5:b:64x64pk2r";
            if (P <= 49) return "c5n:t:64x64v1a4s4pk2";
            return "c5n:t:32x64v4a2pk2";
        }
        if (c >= 512 && P >= 196) return "c5n:t:256x64v4a4p";
        if (c <= 64) return "c5n:t:32x64v4a2pk2";
        return ow % 4 == 0 ? "c5n:t:128x64v4a4p" : "c5n:t:128x64v2a4p";
    }
    if (s == 1) {
        if (small) {
            if (P <= 49) return "c5n:t:128x64v1a4p2";
            return c >= 256 ? "c5:b:64x64s4pk2" : "c5:b:64x64pk2";
        }
        if (c <= 64) return "c5r:rb:64x64v4h";
        return "c5:b:128x64pi";
    }
    if (small) {
        if (P <= 49) return c >= 512 ? "c5n:t:128x64v1a4p2" : "c5n:t:32x64v1a2p2k2";
        return P >= 784 ? "c5:b:64x64pk2r" : "c5:b:64x64pk2";
    }
    if (c <= 64) return "c5:b:64x64pk2r";
    if (c == 256 && k == 256) return "c5:b:256x64pir";
    return "c5:b:128x64pir";
}

int64_t pow2_floor(int64_t x) {
    int64_t p = 1;
    while (p * 2 <= x) p *= 2;
    return p;
}

// A weight-gradient rule's choice: path name (without "/sS") and runtime reduction split S.
struct WeightChoice {
    const char *name;
    int64_t split;
};

// rocm-exp's weight-gradient rule for one batch regime (conv/wrw_rules.py, rule): a
// configuration with its split of the reduction (F32 partial sums).
WeightChoice weight_rule_at(const hmr_conv_desc &d, int64_t n) {
    const int64_t c = d.c, k = d.k, kh = d.kh, s = d.stride[0], P = d.oh * d.ow;
    const bool small = n <= 4;
    if (kh == 7) return small ? WeightChoice{"c6t:t:32x160p", 32} : WeightChoice{"c6t:t:64x160p/g2", 64};
    if (kh == 1) {
        if (small) {
            if (P <= 49) return {c >= 1024 ? "c6n:n:128x128pu1" : "c6n:n:64x64pu1", 1};
            if (P <= 196) return {"c6n:n:64x64pu4", 1};
            if (P <= 784) {
                if (s == 2) return {"c6n:n:64x64p", c * k <= 8192 ? 4 : 2};
                if (std::min(c, k) >= 256) return {"c6n:n:64x64p", 2};
                return {k > c ? "c6n:n:128x64p" : "c6n:n:64x128p", 4};
            }
            if (c >= 256) return k <= 64 ? WeightChoice{"c6n:n:64x128p", 16} : WeightChoice{"c6n:n:64x64p", 8};
            return {"c6n:n:64x64p", 16};
        }
        const int64_t ck = c * k;
        if (P <= 49) return s == 2 && ck <= 131072 ? WeightChoice{"c6n:n:64x64pu1", 4} : WeightChoice{"c6n:n:128x128pu1", 1};
        if (P <= 196) {
            if (s == 2) return ck <= 32768 ? WeightChoice{"c6n:n:64x64pu4", 8} : WeightChoice{"c6n:n:128x128pu4", 2};
            return {"c6n:n:128x128pu4", ck <= 262144 ? 4 : 2};
        }
        if (P <= 784) {
            if (s == 2) return ck <= 8192 ? WeightChoice{"c6n:n:64x64p", 32} : WeightChoice{"c6n:n:256x128p", 16};
            return {"c6n:n:128x128p", std::min(c, k) <= 128 ? 16 : 8};
        }
        if (ck <= 4096) return {"c6n:n:64x64p", 64};
        if (ck <= 16384) return {k > c ? "c6n:n:128x64p" : "c6n:n:64x128p", 64};
        return {"c6n:n:64x128p", 16};
    }
    if (small) {
        if (P <= 49) return {s == 1 ? "c6t:t:128x192p" : "c6t:t:64x192p", 1};
        if (P <= 196) return {"c6t:t:64x96p", 1};
        if (P <= 784) return {c <= 64 ? "c6t:t:64x48p/g4" : "c6t:t:64x96p/g4", 1};
        return {"c6t:t:64x48p", 8};
    }
    if (P <= 49) {
        if (c >= 512 && n * P < 16 * 49) return {s == 1 ? "c6t:t:128x192p" : "c6t:t:64x192p", 1};
        return {c >= 512 ? "c6g:g:128x256" : "c6t:t:64x192p/g2", 1};
    }
    if (P <= 196) return {"c6t:t:128x192p", c >= 256 ? 4 : 8};
    if (P <= 784) return {"c6t:t:128x192p", c <= 64 ? 32 : 16};
    return {"c6t:t:64x192p/g2", 32};
}

// rocm-exp's weight-gradient rule (conv/k9b_rules.py half_rule_k9b with K9a's R1e for 1 x 1
// stride 2, and conv/wrw_rules.py rule_k6: between the two batch regimes (4 < N < 32) the
// N = 32 configuration with the split scaled by N / 32, c6g only from N * P >= 16 * 49).
WeightChoice half_weight_rule(const hmr_conv_desc &d) {
    const int64_t n = d.n, c = d.c, k = d.k, P = d.oh * d.ow;
    if (d.kh == 1 && d.stride[0] == 2) {
        if (n <= 4 && P <= 49) return {c >= 1024 ? "c6n:n:128x128pu1/r" : "c6n:n:64x64pu1/r", 1};
        if (n >= 32 && P >= 784) {
            const int64_t ck = c * k;
            return {ck <= 8192 ? "c6n:n:64x64pu4/r" : "c6n:n:128x128pu4/r", ck <= 8192 ? 32 : 16};
        }
    }
    if (n <= 4 || n >= 32) return weight_rule_at(d, n);
    WeightChoice cfg = weight_rule_at(d, 32);
    if (std::strncmp(cfg.name, "c6g:", 4) == 0 && n * P < 16 * 49) return weight_rule_at(d, 1);
    if (cfg.split > 1) cfg.split = pow2_floor(std::max<int64_t>(1, cfg.split * n / 32));
    return cfg;
}

// Whether a c6n path's load-width condition fails for `d` (used so the c6n U = 1 fallback can
// keep the primary rule's split without calling refusal recursively).
bool c6n_load_width_refused(const hmr_conv_desc &d, const char *name) {
    if (std::strncmp(name, "c6n:", 4) != 0) return false;
    const bool rs = std::strstr(name, "/r") != nullptr;
    const int u = std::strstr(name, "pu1") != nullptr ? 1 : std::strstr(name, "pu4") != nullptr ? 4 : 8;
    return (d.oh * d.ow) % u != 0 || (rs && d.stride[0] == 2 && d.ow % u != 0);
}

// Secondary WMMA paths tried when the primary K9 rule choice refuses an extrapolated shape
// (for example odd widths where OW % 4 != 0, C > 512 where c6g's LDS row is too small, P % 8 != 0
// for c6n, or a tile whose grid.y/z exceeds HIP's 65535 limit; review/M4.md step 8, round 151).
int half_fallbacks(const hmr_conv_desc &d, const char *(&out)[4]) {
    const int64_t kh = d.kh, s = d.stride[0];
    if (d.direction == HMR_CONV_FORWARD) {
        if (kh == 1 && s == 1) {
            out[0] = "c1a:128x64v4";
            out[1] = "c1a:256x64v4";
            return 2;
        }
        if (kh == 1) {
            out[0] = "c1a:u:128x64v4p1";
            out[1] = "c1a:u:32x64v4w2p2";
            out[2] = "c3:n:128x128pi";
            return 3;
        }
        if (kh == 3) {
            out[0] = "c3:n:128x64pi";
            out[1] = "c3:n:256x64pi";
            out[2] = "c2:c:64x64v4hos8p";
            return 3;
        }
        out[0] = "c2:c:64x128v4hp";
        out[1] = "c2:c:64x64v4hp";
        return 2;
    }
    if (d.direction == HMR_CONV_BACKWARD_DATA) {
        if (kh == 1 && s == 1) {
            out[0] = "c5n:t:128x64v1a4p";
            out[1] = "c5n:t:256x64v1a4p";
            out[2] = "c5:b:128x64pi";
            return 3;
        }
        if (kh == 1) {
            out[0] = "c5n:t:128x64v2a4p";
            out[1] = "c5n:t:64x64v1a4s4pk2";
            out[2] = "c5:b:64x64pk2r";
            return 3;
        }
        if (s == 1) {
            out[0] = "c5:b:128x64pi";
            out[1] = "c5n:t:128x64v1a4p2";
            return 2;
        }
        out[0] = "c5:b:128x64pir";
        out[1] = "c5:b:256x64pir";
        out[2] = "c5n:t:128x64v1a4p2";
        return 3;
    }
    if (kh == 1) {
        out[0] = "c6n:n:128x128pu1";
        out[1] = "c6n:n:64x64pu1";
        out[2] = "c6n:n:256x128p";
        return 3;
    }
    if (kh == 3) {
        out[0] = "c6t:t:128x192p";
        out[1] = "c6t:t:64x192p";
        return 2;
    }
    out[0] = "c6t:t:64x160p/g2";
    out[1] = "c6t:t:32x160p";
    return 2;
}

// The half-precision path the rules choose for `d`, or -1 (outside the rules' kernels, or no
// candidate's conditions hold).
int32_t half_choice(const hmr_conv_desc &d) {
    if (!half_common_refusal(d).empty()) return -1;
    const int64_t kh = d.kh, s = d.stride[0], pad = d.padding[0];
    const bool covered = (kh == 1 && pad == 0 && (s == 1 || s == 2)) ||
                         (kh == 3 && pad == 1 && (s == 1 || s == 2)) || (kh == 7 && pad == 3 && s == 2);
    if (!covered) return -1;
    const char *name = d.direction == HMR_CONV_FORWARD         ? half_forward_rule(d)
                       : d.direction == HMR_CONV_BACKWARD_DATA ? half_backward_data_rule(d)
                                                               : half_weight_rule(d).name;
    if (name == nullptr) return -1;
    const int32_t p = fast_path_number(name, d.direction);
    if (p >= 0 && refusal(p, d).empty()) return p;
    const char *alts[4] = {};
    const int n = half_fallbacks(d, alts);
    for (int i = 0; i < n; ++i) {
        if (std::strcmp(alts[i], name) == 0) continue;
        const int32_t q = fast_path_number(alts[i], d.direction);
        if (q >= 0 && refusal(q, d).empty()) return q;
    }
    return -1;
}

// ---- Step 9 selection rules: F32 direct, depthwise c7d, grouped k8g / k8v -------------------

// Physics-based split-K for c8s9_wrw (rocm-exp conv/f32_rules.py wrw_split_v4):
// target ~128 blocks, capped by reduction length N * P and 64.
int64_t f32_wrw_split_v4(int64_t n, int64_t P, int64_t c, int64_t k, int64_t s, int64_t bm,
                         int64_t bn) {
    int64_t n_blks = 0;
    if (!checked_mul(ceil_div(k, bm), ceil_div(c, bn), n_blks) || n_blks < 1) n_blks = 128;
    int64_t nP = 0;
    if (!checked_mul(n, P, nP)) nP = INT64_MAX;
    if (s == 1 && n_blks >= 64 && nP <= 2048) return 1;
    const int64_t max_by_k = pow2_floor(std::max<int64_t>(1, nP / (s == 2 ? 196 : 384)));
    const int64_t target = 128 / std::max<int64_t>(1, n_blks);
    return std::min<int64_t>({64, max_by_k, pow2_floor(std::max<int64_t>(1, target))});
}

int64_t f32_scaled_split(int64_t base_s, int64_t n, int64_t cap) {
    int64_t scaled = 0;
    if (!checked_mul(base_s, n, scaled)) return cap;
    const int64_t s = pow2_floor(std::max<int64_t>(1, scaled / 32));
    return std::min(s, cap);
}

// rocm-exp conv/f32_rules.py, the direct paths; on the shapes where the rules choose a Winograd
// path (wino_rule), the direct path a refused Winograd path falls back to (review/M4.md step 9
// decision 9-2).
WeightChoice f32_direct_rule(const hmr_conv_desc &d) {
    const int64_t n = d.n, c = d.c, k = d.k, h = d.h, kh = d.kh, s = d.stride[0];
    const int64_t P = d.oh * d.ow;
    const bool small = n <= 4;
    const int dir = d.direction;

    // 7 x 7 stride-2 stem
    if (kh == 7) {
        if (dir == HMR_CONV_FORWARD) {
            return {small ? "c8i:f:64x64t4x4k16.W" : "c8i:f:64x128t8x8k16.W", 1};
        }
        if (dir == HMR_CONV_BACKWARD_WEIGHT) {
            if (n <= 16) return {"c8w:w:64x64t4x4k16", 32};
            return {"c8w:w:64x64t8x8k16", f32_scaled_split(128, n, kLaunchMaxGridYZ)};
        }
        return {nullptr, 1};
    }

    // 1 x 1 (pad 0, stride 1 / 2)
    if (kh == 1) {
        if (dir == HMR_CONV_FORWARD) {
            if (!small) {
                if (s == 2) {
                    return {(c <= 128 && k >= 256) ? "c8s9_fwds2:f:256x128.S"
                                                   : "c8s9_fwds2:f:128x128.S",
                            1};
                }
                if (k <= 64) return {"c8s9:f:64x256", 1};
                if (c <= 64 && k >= 256) return {"c8s9:f:256x128", 1};
                return {"c8s9:f:128x128", 1};
            }
            if (s == 2) {
                if (c <= 64) return {"c8n:f:64x64t4x4k16", 1};
                if (c <= 128) return {"c8n:f:32x64t4x4k16", 1};
                if (c <= 256) {
                    return P >= 784 ? WeightChoice{"c8n:f:128x128t8x8k16", 1}
                                    : WeightChoice{"c8n:f:64x64t4x4k16", 4};
                }
                if (c <= 512) return {"c8n:f:128x64t8x8k8", 4};
                return {"c8n:f:64x64t8x8k16", 8};
            }
            if (P >= 3136) {
                if (k <= 64) {
                    return {c <= 64 ? "c8n:f:64x64t4x4k16" : "c8n:f:32x64t4x4k16", 1};
                }
                return {"c8n:f:128x128t8x8k16", 1};
            }
            if (c <= 128) return {"c8n:f:128x128t8x8k16", 1};
            if (c <= 256) return {"c8n:f:128x64t8x4k16", 1};
            if (c == 512) return {"c8n:f:128x64t8x8k8", 4};
            if (c == 1024) {
                return k <= 256 ? WeightChoice{"c8n:f:64x64t4x4k16", 4}
                                : WeightChoice{"c8n:f:64x64t8x8k16", 8};
            }
            return {"c8n:f:64x64t4x4k16", 8};
        }

        if (dir == HMR_CONV_BACKWARD_DATA) {
            if (!small) {
                const int64_t bm = c <= 64 ? 64 : 128;
                const int64_t bn = c <= 64 ? 256 : 128;
                int64_t nP = 0, n_blks = 0;
                const bool ok_mul =
                    checked_mul(n, P, nP) && checked_mul(ceil_div(c, bm), ceil_div(nP, bn), n_blks);
                if (!ok_mul || n_blks >= 24 || k < 256) {
                    return {c <= 64 ? "c8s9_bwd:b:64x256" : "c8s9_bwd:b:128x128", 1};
                }
            }
            const int64_t sp_cap = pow2_floor(std::max<int64_t>(1, kLaunchMaxGridYZ / std::max<int64_t>(1, n)));
            if (s == 2) {
                if (c >= 256 && P >= 196) {
                    return {"c8n:b:64x64t8x8k16", std::min<int64_t>(P >= 784 ? 4 : 8, sp_cap)};
                }
                return {"c8n:b:64x64t4x4k16", std::min<int64_t>(P >= 196 ? 4 : 8, sp_cap)};
            }
            if (P >= 3136) {
                return {c <= 64 ? "c8n:b:64x64t4x4k16" : "c8n:b:128x128t8x8k16", 1};
            }
            if (k >= 1024) return {"c8n:b:64x64t4x4k16", std::min<int64_t>(8, sp_cap)};
            if (k == 512) {
                if (c <= 128) return {"c8n:b:32x64t4x4k16", std::min<int64_t>(4, sp_cap)};
                return {c == 1024 ? "c8n:b:64x64t8x8k16" : "c8n:b:64x64t4x4k16",
                        std::min<int64_t>(4, sp_cap)};
            }
            if (c >= 1024) return {"c8n:b:64x64t4x4k16", 1};
            return {"c8n:b:128x64t8x4k16", 1};
        }

        // 1 x 1 wrw
        if (!small) {
            if (s == 1 && c <= 64 && k <= 64) {
                if (n <= 8) return {"c8n:w:64x64t4x4k16", 32};
                return {"c8n:w:64x64t8x8k16", f32_scaled_split(128, n, kLaunchMaxGridYZ)};
            }
            int64_t bm = 128, bn = 128;
            const char *name = "c8s9_wrw:w:128x128";
            if (s == 2) {
                if (c <= 64 && k <= 128) {
                    bm = 128;
                    bn = 128;
                    name = "c8s9_wrw:w:128x128";
                } else {
                    bm = 256;
                    bn = 128;
                    name = "c8s9_wrw:w:256x128";
                }
            } else if (k <= 64) {
                bm = 64;
                bn = 256;
                name = "c8s9_wrw:w:64x256";
            } else if (c <= 64) {
                bm = 256;
                bn = 64;
                name = "c8s9_wrw:w:256x64";
            }
            return {name, f32_wrw_split_v4(n, P, c, k, s, bm, bn)};
        }
        if (P >= 3136) {
            if (c <= 64 && k >= 256) return {"c8n:w:128x64t8x4k16", 32};
            if (c >= 256 && k == 128) return {"c8n:w:64x64t8x8k16", 32};
            return {"c8n:w:64x64t4x4k16", 32};
        }
        if (P >= 784) {
            if (s == 2 && c <= 64) return {"c8n:w:32x64t4x4k16", 32};
            if (c >= 512 && k == 256) return {"c8n:w:64x64t8x8k16", 8};
            return {"c8n:w:128x64t8x4k16", 8};
        }
        if (P >= 196) {
            if (s == 2 && c <= 128) return {"c8n:w:32x64t4x4k16", 8};
            return {"c8n:w:128x64t8x4k16", 1};
        }
        if (s == 2 && c <= 256) return {"c8n:w:64x64t4x4k16", 1};
        return {"c8n:w:128x64t8x4k16", 1};
    }

    // 3 x 3 (pad 1, stride 1 / 2)
    if (s == 1) {
        if (dir == HMR_CONV_FORWARD) {
            // 3 x 3 stride-1 forward: Winograd (wino_rule); rocm-exp has no direct F32 path for
            // it, so a refused Winograd path falls back to c7x.
            return {nullptr, 1};
        }
        if (dir == HMR_CONV_BACKWARD_DATA) {
            // The direct fallback of the Winograd paths (wino_rule).
            return {"c8n:c:32x64t4x4k16", 1};
        }
        // 3 x 3 stride-1 wrw
        if (small || (P >= 784 && n <= 8)) {
            if (P >= 784) return {"c8w:w:128x64t8x4k16", 8};
            return {"c8w:w:128x64t8x4k16", 1};
        }
        if (P >= 3136) {
            return {"c8w:w:64x64t8x8k16", f32_scaled_split(128, n, kLaunchMaxGridYZ)};
        }
        return {"c8w:w:128x128t8x8k16", f32_scaled_split(P >= 784 ? 32 : 8, n, kLaunchMaxGridYZ)};
    }

    // 3 x 3 stride 2
    if (dir == HMR_CONV_FORWARD) {
        if (small) {
            if (h >= 56) return {"c8i:f:64x64t4x4k16.W", 1};  // the direct fallback of k5w
            return {"c8i:f:64x64t4x4k16", 8};
        }
        return {"c8i:f:128x64t8x8k16.W", 1};
    }
    if (dir == HMR_CONV_BACKWARD_DATA) {
        if (small && c < k && h <= 14) return {"c8n:c:32x64t4x4k16", 4};
        return {"c8n:c:32x64t4x4k16", 1};
    }
    if (small) {
        if (P >= 784) return {"c8w:w:128x64t8x4k16", 8};
        if (P >= 196) return {c <= 128 ? "c8w:w:64x64t4x4k16" : "c8w:w:128x64t8x4k16", 1};
        return {c < k ? "c8w:w:64x64t8x8k16" : "c8w:w:128x64t8x4k16", 1};
    }
    const int64_t base_s = (P >= 784 || c <= 128) ? 32 : 8;
    return {"c8w:w:128x128t8x8k16", f32_scaled_split(base_s, n, kLaunchMaxGridYZ)};
}

// rocm-exp conv/f32_rules.py, the 3 x 3 (padding 1) branches that choose a transform-class path
// (M4 step 10): the Winograd path and its split, or nullptr where the rules choose a direct path
// (f32_direct_rule). A Winograd path that refuses a description falls back to f32_direct_rule's
// choice for it, the paths of step 9 (review/M4.md step 9 decision 9-2, step 10 plan section 4).
WeightChoice wino_rule(const hmr_conv_desc &d) {
    if (d.kh != 3 || d.padding[0] != 1) return {nullptr, 1};
    const int dir = d.direction;
    const int64_t n = d.n, c = d.c, k = d.k, h = d.h, s = d.stride[0];
    const int64_t P = d.oh * d.ow;
    const bool small = n <= 4;  // rocm-exp f32_rules.py small_max
    if (s == 1) {
        if (dir != HMR_CONV_BACKWARD_WEIGHT) {
            const bool fwd = dir == HMR_CONV_FORWARD;
            if (small) {
                if (P >= 3136) return {fwd ? "k2w:f:k32t32" : "k2w:b:k64t32w", 1};
                if (P >= 196) return {fwd ? "k2g:f:k32t16c8g2" : "k2g:b:k32t16c8g2", 1};
                return {fwd ? "k2g:f:k16t16c4g4" : "k2g:b:k16t16c4g4", 1};
            }
            if (P >= 784) return {fwd ? "k2w:f:k64t32w" : "k2w:b:k64t32w", 1};
            if (P <= 49) return {fwd ? "c8s9_wino:g:128x256" : "c8s9_wino:v:128x256", 1};
            return {fwd ? "c8s9_wino:g:128x128" : "c8s9_wino:v:128x128", 1};
        }
        // k3fw /r at P >= 784 needs >= 32 blocks (N >= 16) to beat c8n / c8w; at N <= 8 the
        // small-batch paths.
        if (small || (P >= 784 && n <= 8)) {
            if (P >= 3136) return {"c8n:z:64x64t4x4k16", std::min<int64_t>(4, kLaunchMaxGridYZ / 16)};
            if (P >= 784) return {nullptr, 1};
            if (P >= 196) return {"k3fw:z:k32c32t8", 1};
            return {nullptr, 1};
        }
        if (P >= 784) {
            return {c <= 64 ? "k3fw:z:k32c32t8" : "k3fw:z:k64c32t8",
                    f32_scaled_split(c <= 64 ? 16 : 8, n, kLaunchMaxGridYZ)};
        }
        return {"c8s9_wino:z:128x128", 1};
    }
    if (s != 2) return {nullptr, 1};
    if (dir == HMR_CONV_FORWARD) {
        if (small) return h >= 56 ? WeightChoice{"k5w:f:k32t16c8r4x2", 1} : WeightChoice{nullptr, 1};
        return h >= 56 ? WeightChoice{nullptr, 1} : WeightChoice{"c8s9_wino:s:128x128", 1};
    }
    if (dir == HMR_CONV_BACKWARD_DATA) {
        if (small) {
            if (c == k && h >= 28) return {"k5w:b:k32t16c8r4x2", 1};
            if (c <= 64 && h >= 56) return {"c8n:x:32x64t4x4k16", 1};
            return {nullptr, 1};
        }
        return h >= 56 ? WeightChoice{"k5w:b:k32t16c8r4x2", 1}
                       : WeightChoice{"c8s9_wino:x:128x128", 1};
    }
    return {nullptr, 1};
}

int wino_fallbacks(const hmr_conv_desc &d, const char *(&out)[3]) {
    const int64_t s = d.stride[0];
    if (d.kh != 3 || d.padding[0] != 1) return 0;
    if (s == 1) {
        if (d.direction == HMR_CONV_FORWARD) {
            // Fused 0-workspace fallbacks when c8s9_wino (32-bit plane limit) or k2w (8-byte
            // output alignment) is refused, avoiding the 15-37x slower c7x path.
            out[0] = "k2w:f:k64t32w";
            out[1] = "k2g:f:k32t16c8g2";
            return 2;
        }
        if (d.direction == HMR_CONV_BACKWARD_DATA) {
            out[0] = "k2w:b:k64t32w";
            out[1] = "k2g:b:k32t16c8g2";
            return 2;
        }
        return 0;
    }
    if (s == 2) {
        if (d.direction == HMR_CONV_FORWARD) {
            out[0] = "k5w:f:k32t16c8r4x2";
            return 1;
        }
        if (d.direction == HMR_CONV_BACKWARD_DATA) {
            out[0] = "k5w:b:k32t16c8r4x2";
            return 1;
        }
    }
    return 0;
}

int f32_direct_fallbacks(const hmr_conv_desc &d, const char *(&out)[4]) {
    const int64_t kh = d.kh;
    if (d.direction == HMR_CONV_FORWARD) {
        if (kh == 1) {
            out[0] = "c8n:f:128x128t8x8k16";
            out[1] = "c8n:f:64x64t4x4k16";
            return 2;
        }
        if (d.stride[0] == 2) {
            out[0] = "c8i:f:128x64t8x8k16.W";
            out[1] = "c8i:f:64x128t8x8k16.W";
            out[2] = "c8i:f:64x64t4x4k16.W";
            return 3;
        }
        return 0;
    }
    if (d.direction == HMR_CONV_BACKWARD_DATA) {
        if (kh == 1) {
            out[0] = "c8n:b:128x128t8x8k16";
            out[1] = "c8n:b:64x64t4x4k16";
            return 2;
        }
        return 0;
    }
    if (kh == 1) {
        out[0] = "c8n:w:128x64t8x4k16";
        out[1] = "c8n:w:64x64t4x4k16";
        return 2;
    }
    out[0] = "c8w:w:128x128t8x8k16";
    out[1] = "c8w:w:64x64t4x4k16";
    return 2;
}

int32_t f32_direct_choice(const hmr_conv_desc &d) {
    if (d.dtype != HMR_F32 || d.n <= 0 || d.groups != 1) return -1;
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return -1;
    if (d.kh != d.kw || d.stride[0] != d.stride[1]) return -1;
    if (d.padding[1] != d.padding[0] || d.padding[2] != d.padding[0] ||
        d.padding[3] != d.padding[0]) {
        return -1;
    }
    const int64_t kh = d.kh, s = d.stride[0], pad = d.padding[0];
    const bool covered = (kh == 1 && pad == 0 && (s == 1 || s == 2)) ||
                         (kh == 3 && pad == 1 && (s == 1 || s == 2)) ||
                         (kh == 7 && pad == 3 && s == 2);
    if (!covered) return -1;
    const WeightChoice wino = wino_rule(d);
    if (wino.name != nullptr) {
        const int32_t p = fast_path_number(wino.name, d.direction);
        if (p >= 0 && refusal(p, d).empty()) return p;
        const char *walts[3] = {};
        const int wn = wino_fallbacks(d, walts);
        for (int i = 0; i < wn; ++i) {
            if (std::strcmp(walts[i], wino.name) == 0) continue;
            const int32_t q = fast_path_number(walts[i], d.direction);
            if (q >= 0 && refusal(q, d).empty()) return q;
        }
    }
    const WeightChoice choice = f32_direct_rule(d);
    if (choice.name == nullptr) return -1;
    const int32_t p = fast_path_number(choice.name, d.direction);
    if (p >= 0 && refusal(p, d).empty()) return p;
    const char *alts[4] = {};
    const int n = f32_direct_fallbacks(d, alts);
    for (int i = 0; i < n; ++i) {
        if (std::strcmp(alts[i], choice.name) == 0) continue;
        const int32_t q = fast_path_number(alts[i], d.direction);
        if (q >= 0 && refusal(q, d).empty()) return q;
    }
    return -1;
}

// Depthwise 3 x 3 rule (rocm-exp conv/dw_rules.py, with uninstantiated whole-row and t1024 fixes).
struct DwChoice {
    const char *name;
    int64_t split;
    int threads;
};

const char *dw_name_fb(int dir, int v, int r, bool odd) {
    if (dir == HMR_CONV_FORWARD) {
        if (odd) return v == 4 ? "c7d:f:v4r1o" : v == 2 ? "c7d:f:v2r1o" : "c7d:f:v1r1o";
        switch (v) {
            case 14: return r == 2 ? "c7d:f:v14r2" : "c7d:f:v14r1";
            case 7: return r == 2 ? "c7d:f:v7r2" : "c7d:f:v7r1";
            case 8: return r == 2 ? "c7d:f:v8r2" : "c7d:f:v8r1";
            case 4: return r == 2 ? "c7d:f:v4r2" : "c7d:f:v4r1";
            case 2: return r == 2 ? "c7d:f:v2r2" : "c7d:f:v2r1";
            default: return r == 2 ? "c7d:f:v1r2" : "c7d:f:v1r1";
        }
    }
    if (odd) return v == 4 ? "c7d:b:v4r1o" : v == 2 ? "c7d:b:v2r1o" : "c7d:b:v1r1o";
    switch (v) {
        case 14: return r == 2 ? "c7d:b:v14r2" : "c7d:b:v14r1";
        case 7: return r == 2 ? "c7d:b:v7r2" : "c7d:b:v7r1";
        case 8: return r == 2 ? "c7d:b:v8r2" : "c7d:b:v8r1";
        case 4: return r == 2 ? "c7d:b:v4r2" : "c7d:b:v4r1";
        case 2: return r == 2 ? "c7d:b:v2r2" : "c7d:b:v2r1";
        default: return r == 2 ? "c7d:b:v1r2" : "c7d:b:v1r1";
    }
}

const char *dw_name_w(int v, int r, bool odd, bool t1024) {
    if (odd) return v == 4 ? "c7d:w:v4r1o" : v == 2 ? "c7d:w:v2r1o" : "c7d:w:v1r1o";
    if (t1024) {
        if (v == 8) return r == 2 ? "c7d:w:v8r2t1024" : "c7d:w:v8r1t1024";
        return r == 2 ? "c7d:w:v2r2t1024" : "c7d:w:v2r1t1024";
    }
    switch (v) {
        case 14: return r == 2 ? "c7d:w:v14r2" : "c7d:w:v14r1";
        case 7: return r == 2 ? "c7d:w:v7r2" : "c7d:w:v7r1";
        case 8: return r == 2 ? "c7d:w:v8r2" : "c7d:w:v8r1";
        case 2: return r == 2 ? "c7d:w:v2r2" : "c7d:w:v2r1";
        default: return r == 2 ? "c7d:w:v1r2" : "c7d:w:v1r1";
    }
}

DwChoice dw_rule(const hmr_conv_desc &d) {
    const int64_t n = d.n, c = d.c, oh = d.oh, ow = d.ow, s = d.stride[0];
    if (d.w % s != 0) {
        const int v = (ow % 4 == 0) ? 4 : (ow % 2 == 0) ? 2 : 1;
        const char *name = d.direction == HMR_CONV_BACKWARD_WEIGHT ? dw_name_w(v, 1, true, false)
                                                                   : dw_name_fb(d.direction, v, 1, true);
        return {name, 1, 256};
    }
    // Whole-row HX=2 templates are instantiated only for OW in {7, 14}.
    const bool whole = (ow == 7 || ow == 14);
    if (d.direction != HMR_CONV_BACKWARD_WEIGHT) {
        const int v = whole ? static_cast<int>(ow)
                            : (ow % 8 == 0 ? 8 : ow % 4 == 0 ? 4 : ow % 2 == 0 ? 2 : 1);
        const bool is_bwd = d.direction == HMR_CONV_BACKWARD_DATA;
        const int r = (s == 1 && !(whole && n < 32) && (n >= 4 || is_bwd)) ? 2 : 1;
        return {dw_name_fb(d.direction, v, r, false), 1, 256};
    }
    const int v = whole ? static_cast<int>(ow) : (ow % 8 == 0 ? 8 : ow % 2 == 0 ? 2 : 1);
    const bool small = n < 32;
    int r = 1, threads = 256;
    if (whole) {
        if (small) {
            r = 1;
            threads = 64;
        } else {
            r = 2;
            threads = (s == 1) ? 128 : 64;
        }
    } else if (small) {
        r = (s == 2 && v == 8) ? 2 : 1;
        threads = 256;
    } else {
        r = (s == 1 || v != 8) ? 2 : 1;
        threads = (v == 2) ? 256 : 128;
    }
    if (!small) {
        int64_t terms_s = 0;
        int64_t lim = std::min<int64_t>(64, 1152 / std::max<int64_t>(1, c));
        if (checked_mul(n, oh, terms_s) && checked_mul(terms_s, ow, terms_s) &&
            checked_mul(terms_s, s, terms_s)) {
            lim = std::min(lim, terms_s / 12544);
        }
        int64_t S = 1;
        while (S * 2 <= lim) S *= 2;
        return {dw_name_w(v, r, false, false), S, threads};
    }
    // t1024 templates are instantiated only for V in {2, 8}.
    if (c < 64 && s == 1 && (v == 2 || v == 8)) {
        return {dw_name_w(v, r, false, true), 1, 1024};
    }
    return {dw_name_w(v, r, false, false), 1, threads};
}

int32_t dw_choice(const hmr_conv_desc &d) {
    if (d.dtype != HMR_F16 && d.dtype != HMR_BF16 && d.dtype != HMR_F32) return -1;
    if (d.n <= 0 || d.groups <= 1 || d.groups != d.c || d.groups != d.k) return -1;
    if (d.kh != 3 || d.kw != 3 || d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 ||
        d.padding[3] != 1 || d.dilation[0] != 1 || d.dilation[1] != 1 ||
        (d.stride[0] != 1 && d.stride[0] != 2) || d.stride[1] != d.stride[0]) {
        return -1;
    }
    const DwChoice ch = dw_rule(d);
    const int32_t p = fast_path_number(ch.name, d.direction);
    return (p >= 0 && refusal(p, d).empty()) ? p : -1;
}

// Grouped 3 x 3 rule (rocm-exp conv/k9b_rules.py gconv_rule_k9b + conv/gconv_rules.py).
struct GconvTableEntry {
    int th;
    int ni;
    int nw;
    int v;
    bool wl;
    int splits;  // -1 means "u" (all units)
};

int gconv_bucket(int64_t x) { return x >= 42 ? 56 : x >= 21 ? 28 : x >= 10 ? 14 : 7; }

int gconv_batch_thresh(bool f32, int dir, int64_t h) {
    if (!f32) {
        if (dir == HMR_CONV_BACKWARD_WEIGHT) return 16;
        return h <= 7 ? 8 : 4;
    }
    if (dir == HMR_CONV_BACKWARD_WEIGHT) return 4;
    return h <= 7 ? 16 : 8;
}

bool gconv_lookup_exact(bool f32, int dir, int plane, int s, bool large, GconvTableEntry &e) {
    if (!f32) {
        if (dir == HMR_CONV_FORWARD) {
            if (plane == 56 && s == 1) { e = large ? GconvTableEntry{8, 1, 8, 0, false, 1} : GconvTableEntry{4, 1, 8, 0, false, 1}; return true; }
            if (plane == 28 && s == 2) { e = {4, 1, 8, 0, false, 1}; return true; }
            if (plane == 28 && s == 1) { e = {4, 1, 4, 0, false, 1}; return true; }
            if (plane == 14 && s == 2) { e = large ? GconvTableEntry{14, 1, 8, 0, false, 1} : GconvTableEntry{4, 1, 4, 0, false, 1}; return true; }
            if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 2, 8, 0, false, 1} : GconvTableEntry{4, 1, 4, 0, false, 1}; return true; }
            if (plane == 7 && s == 2) { e = large ? GconvTableEntry{7, 2, 8, 0, false, 1} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
            if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 4, 8, 0, false, 1} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
            return false;
        }
        if (dir == HMR_CONV_BACKWARD_DATA) {
            if (plane == 56) { e = {8, 1, 8, 0, false, 1}; return true; }
            if (plane == 28 && s == 1) { e = large ? GconvTableEntry{4, 1, 4, 0, false, 1} : GconvTableEntry{4, 1, 8, 0, false, 1}; return true; }
            if (plane == 28 && s == 2) { e = large ? GconvTableEntry{8, 1, 4, 0, false, 1} : GconvTableEntry{8, 1, 8, 0, false, 1}; return true; }
            if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 2, 8, 0, false, 1} : GconvTableEntry{4, 1, 4, 0, false, 1}; return true; }
            if (plane == 14 && s == 2) { e = {14, 1, 8, 0, false, 1}; return true; }
            if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 4, 8, 0, false, 1} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
            return false;
        }
        if (plane == 56 && s == 1) { e = large ? GconvTableEntry{4, 1, 4, 0, false, 32} : GconvTableEntry{4, 1, 4, 0, false, -1}; return true; }
        if (plane == 28 && s == 1) { e = large ? GconvTableEntry{4, 1, 4, 0, false, 32} : GconvTableEntry{4, 1, 4, 0, false, -1}; return true; }
        if (plane == 28 && s == 2) { e = large ? GconvTableEntry{4, 1, 4, 0, false, 16} : GconvTableEntry{4, 1, 4, 0, false, -1}; return true; }
        if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 1, 4, 0, false, 8} : GconvTableEntry{14, 1, 8, 0, false, 1}; return true; }
        if (plane == 14 && s == 2) { e = large ? GconvTableEntry{14, 1, 8, 0, false, 8} : GconvTableEntry{14, 1, 8, 0, false, 1}; return true; }
        if (plane == 7 && s == 2) { e = large ? GconvTableEntry{7, 1, 4, 0, false, 8} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
        if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 1, 4, 0, false, 8} : GconvTableEntry{7, 1, 4, 0, false, 1}; return true; }
        return false;
    }
    if (dir == HMR_CONV_FORWARD) {
        if (plane == 56 && s == 1) { e = {2, 1, 8, 2, false, 1}; return true; }
        if (plane == 28 && s == 2) { e = {4, 1, 8, 2, false, 1}; return true; }
        if (plane == 28 && s == 1) { e = {8, 1, 8, 2, false, 1}; return true; }
        if (plane == 14 && s == 2) { e = large ? GconvTableEntry{4, 2, 8, 2, false, 1} : GconvTableEntry{4, 1, 4, 2, true, 1}; return true; }
        if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 2, 8, 4, false, 1} : GconvTableEntry{14, 1, 8, 2, false, 1}; return true; }
        if (plane == 7 && s == 2) { e = {7, 1, 8, 2, false, 1}; return true; }
        if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 2, 8, 4, false, 1} : GconvTableEntry{7, 1, 8, 2, true, 1}; return true; }
        return false;
    }
    if (dir == HMR_CONV_BACKWARD_DATA) {
        if (plane == 56 && s == 1) { e = large ? GconvTableEntry{2, 1, 8, 2, false, 1} : GconvTableEntry{4, 1, 8, 4, false, 1}; return true; }
        if (plane == 56 && s == 2) { e = {8, 1, 8, 2, false, 1}; return true; }
        if (plane == 28 && s == 1) { e = {8, 1, 8, 2, false, 1}; return true; }
        if (plane == 28 && s == 2) { e = {8, 1, 4, 2, true, 1}; return true; }
        if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 2, 8, 2, false, 1} : GconvTableEntry{14, 1, 8, 2, false, 1}; return true; }
        if (plane == 14 && s == 2) { e = large ? GconvTableEntry{14, 4, 8, 4, false, 1} : GconvTableEntry{14, 1, 8, 2, true, 1}; return true; }
        if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 4, 8, 4, false, 1} : GconvTableEntry{7, 1, 8, 2, true, 1}; return true; }
        return false;
    }
    if (plane == 56 && s == 1) { e = large ? GconvTableEntry{2, 1, 8, 0, false, 32} : GconvTableEntry{4, 1, 8, 0, false, -1}; return true; }
    if (plane == 28 && s == 1) { e = large ? GconvTableEntry{2, 1, 4, 0, false, 32} : GconvTableEntry{4, 1, 4, 0, false, -1}; return true; }
    if (plane == 28 && s == 2) { e = large ? GconvTableEntry{2, 1, 8, 0, false, 16} : GconvTableEntry{4, 1, 8, 0, false, -1}; return true; }
    if (plane == 14 && s == 1) { e = large ? GconvTableEntry{14, 1, 8, 0, false, 8} : GconvTableEntry{14, 1, 8, 0, false, 1}; return true; }
    if (plane == 14 && s == 2) { e = large ? GconvTableEntry{2, 1, 4, 0, false, 16} : GconvTableEntry{2, 1, 4, 0, false, -1}; return true; }
    if (plane == 7 && s == 2) { e = large ? GconvTableEntry{7, 1, 8, 0, false, 8} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
    if (plane == 7 && s == 1) { e = large ? GconvTableEntry{7, 1, 8, 0, false, 8} : GconvTableEntry{7, 1, 8, 0, false, 1}; return true; }
    return false;
}

GconvTableEntry gconv_lookup(bool f32, int dir, int plane, int s, bool large) {
    GconvTableEntry e{};
    if (gconv_lookup_exact(f32, dir, plane, s, large, e)) return e;
    if (gconv_lookup_exact(f32, dir, plane, 3 - s, large, e)) return e;
    const int planes[4] = {56, 28, 14, 7};
    int best_p = 56, best_d = 1000;
    for (int p : planes) {
        const int dist = p > plane ? p - plane : plane - p;
        if (dist < best_d &&
            (gconv_lookup_exact(f32, dir, p, s, large, e) ||
             gconv_lookup_exact(f32, dir, p, 3 - s, large, e))) {
            best_d = dist;
            best_p = p;
        }
    }
    if (!gconv_lookup_exact(f32, dir, best_p, s, large, e)) {
        gconv_lookup_exact(f32, dir, best_p, 3 - s, large, e);
    }
    return e;
}

// Overflow-safe LDS bytes for k8g / k8v (matches conv_k8g.hip and conv_k8v.hip).
int64_t gconv_lds_bytes(bool f32, const hmr_conv_desc &d, int64_t cg, int th_req, int ni_req,
                        int nw, bool wl, bool mc) {
    const int64_t cb = cg < 16 ? 16 : cg;
    const int64_t s = d.stride[0];
    const int dir = d.direction;
    int64_t th = 0, ni = std::min<int64_t>(ni_req, d.n), ic = 0, ich = 0, icw = 0, ir = 0;
    if (dir == HMR_CONV_FORWARD || dir == HMR_CONV_BACKWARD_WEIGHT) {
        th = std::min<int64_t>(th_req, d.oh);
        ic = (d.ow - 1) * s + 3;
        ich = (ic + 1) / 2;
        icw = s == 1 ? ic : 2 * ich;
        ir = (th - 1) * s + 3;
    } else {
        th = std::min<int64_t>(th_req, d.h);
        if (s == 2) th += th & 1;
        ic = s == 1 ? d.ow + 2 : d.ow + 1;
        ich = (ic + 1) / 2;
        icw = ic;
        ir = s == 1 ? th + 2 : th / 2 + 1;
    }
    if (dir == HMR_CONV_BACKWARD_WEIGHT) {
        int64_t zb = 0, xp = 0, y_el = 0, x_el = 0, sum_el = 0, tile_b = 0;
        if (!checked_mul(ir, icw, zb) || !checked_add(zb, 2 * icw + ich + 3, xp)) return INT64_MAX;
        xp |= 1;
        if (!f32) {
            int64_t tho = 0;
            if (!checked_mul(th, d.ow, tho) || !checked_add(tho, int64_t{15}, tho)) return INT64_MAX;
            const int64_t yp = (tho / 16) * 16 + 8;
            if (!checked_mul(cb, yp, y_el) || !checked_mul(cb, xp, x_el) ||
                !checked_add(y_el, x_el, sum_el) || !checked_mul(sum_el, int64_t{2}, tile_b)) {
                return INT64_MAX;
            }
            const int64_t roles = (cb / 16) * (cb / 16);
            const int64_t ns = nw / roles;
            return std::max(tile_b, (ns / 2) * roles * 9 * 256 * 4);
        }
        int64_t tho = 0;
        if (!checked_mul(th, d.ow, tho)) return INT64_MAX;
        const int64_t yp = tho | 1;
        if (!checked_mul(cb, yp, y_el) || !checked_mul(cb, xp, x_el) ||
            !checked_add(y_el, x_el, sum_el) || !checked_mul(sum_el, int64_t{4}, tile_b)) {
            return INT64_MAX;
        }
        const int64_t ko = cg < 8 ? cg : 8;
        const int64_t roles = (cb / ko) * cg;
        const int64_t ns = (nw * 32) / roles;
        return std::max(tile_b, (ns / 2) * ko * 9 * roles * 4);
    }
    int64_t tile = 0;
    if (!checked_mul(ni, ir, tile) || !checked_mul(tile, icw, tile)) return INT64_MAX;
    if (!f32) {
        int64_t x_el = 0, e = 0, stg_el = 0, tot_el = 0, tot_b = 0, dyn = 0, lds = 0;
        if (!checked_mul(tile, cb + 8, x_el) || !checked_add(x_el, int64_t{9} * cb * (cb + 8), e)) {
            return INT64_MAX;
        }
        if (dir == HMR_CONV_FORWARD) {
            return (checked_mul(e, int64_t{2}, dyn) && checked_add(dyn, kK8gStaticLds, lds))
                       ? lds
                       : INT64_MAX;
        }
        if (s == 2 && !mc) {
            if (!checked_mul(ni, cb, stg_el) || !checked_mul(stg_el, th, stg_el) ||
                !checked_mul(stg_el, d.w, stg_el)) {
                return INT64_MAX;
            }
        }
        if (!checked_add(e, stg_el, tot_el) || !checked_mul(tot_el, int64_t{2}, tot_b) ||
            !checked_add(tot_b, cb * 4, dyn) || !checked_add(dyn, kK8gStaticLds, lds)) {
            return INT64_MAX;
        }
        return lds;
    }
    int64_t x_el = 0, x_b = 0, lds = 0;
    const int64_t extra = cb * 4 + (wl ? cb * cg * 9 * 4 : 0);
    if (!checked_mul(tile, cb + 4, x_el) || !checked_mul(x_el, int64_t{4}, x_b) ||
        !checked_add(x_b, extra, lds)) {
        return INT64_MAX;
    }
    return lds;
}

struct GconvChoice {
    const char *name;
    int th;
    int ni;
    int splits;
};

const char *gconv_path_name(bool f32, int dir, int nw, int v, bool wl, bool mc) {
    if (!f32) {
        if (dir == HMR_CONV_FORWARD) return nw == 4 ? "k8g:f:w4" : "k8g:f:w8";
        if (dir == HMR_CONV_BACKWARD_DATA) {
            if (mc) return "k8g:b:w8m";
            return nw == 4 ? "k8g:b:w4" : "k8g:b:w8";
        }
        return nw == 4 ? "k8g:w:w4" : "k8g:w:w8";
    }
    if (dir == HMR_CONV_FORWARD) {
        if (nw == 4) return wl ? "k8v:f:w4v2l" : "k8v:f:w4v2";
        if (v == 4) return "k8v:f:w8v4";
        return wl ? "k8v:f:w8v2l" : "k8v:f:w8v2";
    }
    if (dir == HMR_CONV_BACKWARD_DATA) {
        if (nw == 4) return wl ? "k8v:b:w4v2l" : "k8v:b:w4v2";
        if (v == 4) return "k8v:b:w8v4";
        return wl ? "k8v:b:w8v2l" : "k8v:b:w8v2";
    }
    if (nw == 4) return v == 4 ? "k8v:w:w4v4" : v == 2 ? "k8v:w:w4v2" : "k8v:w:w4v1";
    return v == 4 ? "k8v:w:w8v4" : v == 2 ? "k8v:w:w8v2" : "k8v:w:w8v1";
}

GconvChoice gconv_rule(const hmr_conv_desc &d) {
    const bool f32 = d.dtype == HMR_F32;
    const int dir = d.direction;
    const int s = static_cast<int>(d.stride[0]);
    const int64_t cg = d.c / d.groups;
    const int thresh = gconv_batch_thresh(f32, dir, d.h);
    const bool large = d.n >= thresh;
    const int64_t orig_n = large ? 32 : 1;
    const int plane = gconv_bucket(dir == HMR_CONV_BACKWARD_DATA ? d.h : d.oh);
    GconvTableEntry e = gconv_lookup(f32, dir, plane, s, large);

    int th = e.th, ni = e.ni, nw = e.nw, v = e.v;
    bool wl = e.wl, mc = false;
    int64_t splits = 1;

    if (dir == HMR_CONV_BACKWARD_WEIGHT) {
        ni = 1;
        const int64_t tiles_orig = ceil_div(d.oh, std::min<int64_t>(th, d.oh));
        const int64_t units_orig = orig_n * tiles_orig;
        const int64_t s_orig = e.splits < 0 ? units_orig : std::min<int64_t>(e.splits, units_orig);
        int64_t units_actual = 0;
        if (!checked_mul(d.n, tiles_orig, units_actual)) units_actual = INT64_MAX;
        splits = std::min(s_orig, units_actual);
        if (f32) v = (d.ow % 4 == 0) ? 4 : (d.ow % 2 == 0) ? 2 : 1;
    }

    // R4e (K9a s6): apply b:...m override before the 64 KiB LDS halving loop.
    if (!f32 && dir == HMR_CONV_BACKWARD_DATA && s == 2) {
        const int h_plane = gconv_bucket(d.h);
        if (!large) {
            th = h_plane >= 28 ? 14 : 16;
            ni = 1;
            nw = 8;
            mc = true;
        } else if (h_plane >= 56) {
            th = 8;
            ni = 1;
            nw = 8;
            mc = true;
        }
    }

    const int min_th = (dir == HMR_CONV_BACKWARD_DATA && s == 2) ? 2 : 1;
    while (gconv_lds_bytes(f32, d, cg, th, ni, nw, wl, mc) > 65536) {
        if (f32 && wl) {
            wl = false;
        } else if (ni > 1) {
            ni /= 2;
        } else if (th > min_th) {
            th = std::max(min_th, th / 2);
        } else {
            break;
        }
    }
    if (dir == HMR_CONV_BACKWARD_WEIGHT) {
        const int64_t tiles_final = ceil_div(d.oh, std::min<int64_t>(th, d.oh));
        int64_t units_final = 0;
        if (!checked_mul(d.n, tiles_final, units_final)) units_final = INT64_MAX;
        splits = std::min(splits, units_final);
    }

    return {gconv_path_name(f32, dir, nw, v, wl, mc), th, ni,
            static_cast<int>(std::max<int64_t>(1, splits))};
}

int32_t gconv_choice(const hmr_conv_desc &d) {
    if (d.dtype != HMR_F16 && d.dtype != HMR_BF16 && d.dtype != HMR_F32) return -1;
    if (d.n <= 0 || d.groups <= 1 || d.c != d.k) return -1;
    if (d.kh != 3 || d.kw != 3 || d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 ||
        d.padding[3] != 1 || d.dilation[0] != 1 || d.dilation[1] != 1 ||
        (d.stride[0] != 1 && d.stride[0] != 2) || d.stride[1] != d.stride[0]) {
        return -1;
    }
    const int64_t cg = d.c / d.groups;
    if (cg != 4 && cg != 8 && cg != 16 && cg != 32) return -1;
    const GconvChoice ch = gconv_rule(d);
    const int32_t p = fast_path_number(ch.name, d.direction);
    return (p >= 0 && refusal(p, d).empty()) ? p : -1;
}

// The path the rules choose: dedicated Step 8 / Step 9 paths where their conditions hold; else the
// generic path, split for a weight gradient whose elements are too few to fill the GPU while
// each has many terms.
int32_t choose(const hmr_conv_desc &d) {
    if (d.groups > 1) {
        const int32_t gp = (d.groups == d.c && d.groups == d.k) ? dw_choice(d) : gconv_choice(d);
        if (gp >= 0) return gp;
    } else if (d.dtype == HMR_F16 || d.dtype == HMR_BF16) {
        const int32_t half = half_choice(d);
        if (half >= 0) return half;
    } else if (d.dtype == HMR_F32) {
        const int32_t f32 = f32_direct_choice(d);
        if (f32 >= 0) return f32;
    }
    if (d.direction != HMR_CONV_BACKWARD_WEIGHT) return HMR_CONV_C7X;
    int64_t m = 0, terms = 0;
    weight_sizes(d, m, terms);
    if (m >= kFillThreads) return HMR_CONV_C7X;
    const int64_t chunks = std::min(ceil_div(kSplitThreads, m), ceil_div(terms, kMinChunk));
    return chunks >= 2 ? HMR_CONV_C7X_SPLIT : HMR_CONV_C7X;
}

hmr_status workspace_of(int32_t path, const hmr_conv_desc &d, int64_t &bytes) {
    bytes = 0;
    if (const HalfConvPath *h = fast_path(path)) {
        if (!h->workspace(d, bytes)) return fail(HMR_INVALID, "the workspace is too large");
        return HMR_OK;
    }
    if (path != HMR_CONV_C7X_SPLIT) return HMR_OK;
    int64_t chunks = 0, len = 0, m = 0, terms = 0, words = 0;
    split_plan(d, chunks, len);
    weight_sizes(d, m, terms);
    if (!checked_mul(chunks, m, words) || !checked_mul(words, accumulator_size(d.dtype), bytes)) {
        return fail(HMR_INVALID, "the workspace is too large");
    }
    return HMR_OK;
}

template <int DT>
void launch_conv(const hmr_conv_desc &d, int32_t path, void *workspace, hipStream_t s) {
    using T = T_<DT>;
    const Geo g = geo_of(d);
    T *x = static_cast<T *>(d.x), *w = static_cast<T *>(d.weight), *y = static_cast<T *>(d.y);
    int64_t xs = 0, ws = 0, ys = 0;
    counts(d, xs, ws, ys);
    if (d.direction == HMR_CONV_FORWARD) {
        const T *bias = static_cast<const T *>(d.has_bias ? d.bias : nullptr);
        if (g.kh == 1 && g.kw == 1) {
            launch(conv_forward<DT, true>, blocks_for(ys), dim3(kThreads), 0, s, x, w, bias, y, g,
                   ys);
        } else {
            launch(conv_forward<DT, false>, blocks_for(ys), dim3(kThreads), 0, s, x, w, bias, y, g,
                   ys);
        }
    } else if (d.direction == HMR_CONV_BACKWARD_DATA) {
        int64_t total_phase = 0;
        const int64_t ph = ceil_div(g.h, g.sh), pw = ceil_div(g.w, g.sw);
        int64_t t1 = 0, t2 = 0, t3 = 0, t4 = 0;
        const bool use_phase = (g.sh > 1 || g.sw > 1) && g.h >= g.sh && g.w >= g.sw &&
                               checked_mul(g.n, g.c, t1) && checked_mul(t1, g.sh, t2) &&
                               checked_mul(t2, g.sw, t3) && checked_mul(t3, ph, t4) &&
                               checked_mul(t4, pw, total_phase);
        if (use_phase) {
            launch(conv_backward_data_phase<DT>, blocks_for(total_phase), dim3(kThreads), 0, s, y,
                   w, x, g, ph, pw, total_phase);
        } else {
            launch(conv_backward_data<DT>, blocks_for(xs), dim3(kThreads), 0, s, y, w, x, g, xs);
        }
    } else if (path == HMR_CONV_C7X) {
        launch(conv_backward_weight<DT, false>, blocks_for(ws), dim3(kThreads), 0, s, x, y, w,
               static_cast<A_<DT> *>(nullptr), g, ws, std::max<int64_t>(g.n * g.oh * g.ow, 1),
               ws);
    } else {
        int64_t chunks = 0, len = 0;
        split_plan(d, chunks, len);
        A_<DT> *part = static_cast<A_<DT> *>(workspace);
        launch(conv_backward_weight<DT, true>, blocks_for(chunks * ws), dim3(kThreads), 0, s, x,
               y, w, part, g, ws, len, chunks * ws);
        launch(conv_weight_chunks<DT>, blocks_for(ws), dim3(kThreads), 0, s,
               static_cast<const A_<DT> *>(part), w, ws, chunks);
    }
}

// The elements the operation writes.
int64_t written(const hmr_conv_desc &d) {
    int64_t xs = 0, ws = 0, ys = 0;
    counts(d, xs, ws, ys);
    return d.direction == HMR_CONV_FORWARD ? ys : d.direction == HMR_CONV_BACKWARD_DATA ? xs : ws;
}

}  // namespace

unsigned half_test_extra_blocks() { return extra_blocks; }

// The split of the reduction of weight-gradient path `name` for `d`: the rules' split when they
// choose that path for `d` (or when `c6n:n:128x128pu1` stands in for a c6n path whose load width
// didn't divide the plane), else 1 (a path forced on another description).
int64_t half_weight_split(const hmr_conv_desc &d, const char *name) {
    const WeightChoice chosen = half_weight_rule(d);
    if (std::strcmp(chosen.name, name) == 0) return chosen.split;
    if (d.kh == 1 && std::strcmp(name, "c6n:n:128x128pu1") == 0 && c6n_load_width_refused(d, chosen.name)) {
        return chosen.split;
    }
    return 1;
}

int64_t f32_conv_split(const hmr_conv_desc &d, const char *name) {
    if (d.dtype != HMR_F32 || d.n <= 0 || d.groups != 1 || d.dilation[0] != 1 ||
        d.dilation[1] != 1 || d.kh != d.kw || d.stride[0] != d.stride[1]) {
        return 1;
    }
    const WeightChoice chosen = f32_direct_rule(d);
    if (chosen.name != nullptr && std::strcmp(chosen.name, name) == 0) return chosen.split;
    return 1;
}

int64_t wino_conv_split(const hmr_conv_desc &d, const char *name) {
    if (d.dtype != HMR_F32 || d.n <= 0 || d.groups != 1 || d.kh != 3 || d.kw != 3 ||
        d.stride[0] != d.stride[1]) {
        return 1;
    }
    const WeightChoice chosen = wino_rule(d);
    if (chosen.name != nullptr && std::strcmp(chosen.name, name) == 0) return chosen.split;
    return 1;
}

int64_t dw_wrw_split(const hmr_conv_desc &d, const char *name) {
    if (d.n <= 0 || d.direction != HMR_CONV_BACKWARD_WEIGHT || d.groups <= 1 ||
        d.groups != d.c || d.groups != d.k || d.kh != 3 || d.kw != 3) {
        return 1;
    }
    const DwChoice chosen = dw_rule(d);
    if (std::strcmp(chosen.name, name) == 0) return chosen.split;
    return 1;
}

int dw_wrw_threads(const hmr_conv_desc &d, const char *name) {
    if (std::strstr(name, "t1024") != nullptr) return 1024;
    if (d.n > 0 && d.direction == HMR_CONV_BACKWARD_WEIGHT && d.groups > 1 && d.groups == d.c &&
        d.groups == d.k && d.kh == 3 && d.kw == 3) {
        const DwChoice chosen = dw_rule(d);
        if (std::strcmp(chosen.name, name) == 0) return chosen.threads;
    }
    return 256;
}

void gconv_runtime_params(const hmr_conv_desc &d, const char *name, int &th, int &ni,
                          int &splits) {
    const GconvChoice chosen = gconv_rule(d);
    if (std::strcmp(chosen.name, name) == 0) {
        th = chosen.th;
        ni = chosen.ni;
        splits = chosen.splits;
        return;
    }
    // Path was forced on a shape where the rule picks another k8g / k8v path: start from the
    // rule's tile/split (or R4e's tile when forcing k8g:b:w8m) and halve to fit 64 KiB LDS for
    // the forced path's actual (nw, wl, mc).
    const bool f32 = std::strncmp(name, "k8v:", 4) == 0;
    const size_t nlen = std::strlen(name);
    const bool wl = f32 && nlen > 0 && name[nlen - 1] == 'l';
    const bool mc = !f32 && nlen > 0 && name[nlen - 1] == 'm';
    const int nw = std::strstr(name, ":w4") != nullptr ? 4 : 8;
    const int64_t cg = d.c / d.groups;

    th = chosen.th;
    ni = chosen.ni;
    splits = (d.direction == HMR_CONV_BACKWARD_WEIGHT) ? chosen.splits : 1;
    if (mc) {
        const int thresh = gconv_batch_thresh(false, d.direction, d.h);
        const int h_plane = gconv_bucket(d.h);
        th = (d.n >= thresh && h_plane >= 56) ? 8 : (h_plane >= 28 ? 14 : 16);
        ni = 1;
    }
    const int min_th = (d.direction == HMR_CONV_BACKWARD_DATA && d.stride[0] == 2) ? 2 : 1;
    while (gconv_lds_bytes(f32, d, cg, th, ni, nw, wl, mc) > 65536) {
        if (ni > 1) {
            ni /= 2;
        } else if (th > min_th) {
            th = std::max(min_th, th / 2);
        } else {
            break;
        }
    }
    if (d.direction == HMR_CONV_BACKWARD_WEIGHT) {
        const int64_t tiles = ceil_div(d.oh, std::min<int64_t>(th, d.oh));
        int64_t units = 0;
        if (!checked_mul(d.n, tiles, units)) units = INT64_MAX;
        splits = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(splits, units)));
    }
}

}  // namespace hmr

extern "C" {

hmr_status hmr_conv_select(const hmr_conv_desc *desc, int32_t *path) {
    return hmr::guarded([&] {
        if (desc == nullptr || path == nullptr) return hmr::fail(HMR_INVALID, "null argument");
        const hmr_conv_desc &d = *desc;
        if (hmr_status s = hmr::check(d)) return s;
        const int32_t chosen = hmr::forced_conv_path >= 0 ? hmr::forced_conv_path : hmr::choose(d);
        const std::string why = hmr::refusal(chosen, d);
        if (!why.empty()) {
            return hmr::fail(HMR_INVALID, "convolution path " + std::to_string(chosen) +
                                              " can't take this description: " + why);
        }
        *path = chosen;
        return HMR_OK;
    });
}

hmr_status hmr_conv_path_name(int32_t path, const char **name) {
    return hmr::guarded([&] {
        if (name == nullptr) return hmr::fail(HMR_INVALID, "null argument");
        if (path < 0 || path >= HMR_CONV_PATHS) {
            return hmr::fail(HMR_INVALID, "unknown convolution path " + std::to_string(path));
        }
        *name = hmr::path_name(path);
        return HMR_OK;
    });
}

hmr_status hmr_conv_workspace(const hmr_conv_desc *desc, int32_t path, int64_t *bytes) {
    return hmr::guarded([&] {
        if (desc == nullptr || bytes == nullptr) return hmr::fail(HMR_INVALID, "null argument");
        if (hmr_status s = hmr::check(*desc)) return s;
        const std::string why = hmr::refusal(path, *desc);
        if (!why.empty()) return hmr::fail(HMR_INVALID, "convolution path: " + why);
        return hmr::workspace_of(path, *desc, *bytes);
    });
}

hmr_status hmr_conv(hmr_context_t ctx, const hmr_conv_desc *desc, int32_t path, void *workspace,
                    int64_t workspace_bytes) {
    return hmr::guarded([&] {
        if (ctx == nullptr || desc == nullptr) return hmr::fail(HMR_INVALID, "null argument");
        const hmr_conv_desc &d = *desc;
        if (hmr_status s = hmr::check(d)) return s;
        if (hmr_status s = hmr::check_addresses(d)) return s;
        const std::string why = hmr::refusal(path, d);
        if (!why.empty()) return hmr::fail(HMR_INVALID, "convolution path: " + why);
        int64_t needed = 0;
        if (hmr_status s = hmr::workspace_of(path, d, needed)) return s;
        if (workspace_bytes < needed || (needed > 0 && workspace == nullptr)) {
            return hmr::fail(HMR_INVALID, "the workspace is too small");
        }
        if (hmr::written(d) == 0) {
            return hmr::launch_on(ctx, "hmr_conv", [](hipStream_t) { return true; });
        }
        hmr_status s = hmr::launch_on(ctx, "hmr_conv", [&](hipStream_t stream) {
            if (const hmr::HalfConvPath *h = hmr::fast_path(path)) {
                h->launch(d, workspace, stream);
                return true;
            }
            return hmr::select(d.dtype, hmr::FloatDtypes{}, [&](auto tag) {
                       hmr::launch_conv<decltype(tag)::v>(d, path, workspace, stream);
                       return true;
                   }) ||
                   hmr::select(d.dtype, hmr::IntDtypes{}, [&](auto tag) {
                       hmr::launch_conv<decltype(tag)::v>(d, path, workspace, stream);
                       return true;
                   });
        });
        if (s == HMR_OK) ++hmr::conv_calls[d.direction];
        return s;
    });
}

void hmr_test_force_conv_path(int32_t path) { hmr::forced_conv_path = path; }

void hmr_test_conv_extra_blocks(uint32_t blocks) { hmr::extra_blocks = blocks; }

void hmr_test_conv_calls(int64_t *counts) {
    if (counts == nullptr) return;
    for (int k = 0; k < 3; ++k) counts[k] = hmr::conv_calls[k];
}

}  // extern "C"
