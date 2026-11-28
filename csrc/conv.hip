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
// paths of M4 steps 8 to 10 are added to it, each with a predicate of what it takes.
#include <algorithm>
#include <string>

#include "elem.hpp"
#include "kernel.hpp"

namespace hmr {
namespace {

// hmr_test_force_conv_path: the path hmr_conv_select chooses on this thread, or -1.
thread_local int32_t forced_conv_path = -1;
// hmr_test_conv_calls: the hmr_conv calls that queued work on this thread, per direction.
thread_local int64_t conv_calls[3] = {0, 0, 0};

const char *const kConvPathNames[HMR_CONV_PATHS] = {"c7x", "c7x_split"};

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
std::string refusal(int32_t path, const hmr_conv_desc &d) {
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

// The path the rules choose: the split path for a weight gradient whose elements are too few to
// fill the GPU while each has many terms.
int32_t choose(const hmr_conv_desc &d) {
    if (d.direction != HMR_CONV_BACKWARD_WEIGHT) return HMR_CONV_C7X;
    int64_t m = 0, terms = 0;
    weight_sizes(d, m, terms);
    if (m >= kFillThreads) return HMR_CONV_C7X;
    const int64_t chunks = std::min(ceil_div(kSplitThreads, m), ceil_div(terms, kMinChunk));
    return chunks >= 2 ? HMR_CONV_C7X_SPLIT : HMR_CONV_C7X;
}

hmr_status workspace_of(int32_t path, const hmr_conv_desc &d, int64_t &bytes) {
    bytes = 0;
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
}  // namespace hmr

extern "C" {

hmr_status hmr_conv_select(const hmr_conv_desc *desc, int32_t *path) {
    return hmr::guarded([&] {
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
        if (path < 0 || path >= HMR_CONV_PATHS) {
            return hmr::fail(HMR_INVALID, "unknown convolution path " + std::to_string(path));
        }
        *name = hmr::kConvPathNames[path];
        return HMR_OK;
    });
}

hmr_status hmr_conv_workspace(const hmr_conv_desc *desc, int32_t path, int64_t *bytes) {
    return hmr::guarded([&] {
        if (hmr_status s = hmr::check(*desc)) return s;
        const std::string why = hmr::refusal(path, *desc);
        if (!why.empty()) return hmr::fail(HMR_INVALID, "convolution path: " + why);
        return hmr::workspace_of(path, *desc, *bytes);
    });
}

hmr_status hmr_conv(hmr_context_t ctx, const hmr_conv_desc *desc, int32_t path, void *workspace,
                    int64_t workspace_bytes) {
    return hmr::guarded([&] {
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

void hmr_test_conv_calls(int64_t *counts) {
    for (int k = 0; k < 3; ++k) counts[k] = hmr::conv_calls[k];
}

}  // extern "C"
