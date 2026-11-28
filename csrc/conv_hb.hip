// The half-precision gradients of the input of hmr_conv (M4 step 8, csrc/conv_h.hpp): rocm-exp's
// c5 (internal NHWC copies of W and dY, residue classes at stride 2), c5n (NCHW direct: 1 x 1 as
// a TN GEMM that writes the stride-2 holes, 3 x 3 as a TN GEMM into F32 column gradients and a
// col2im) and c5r (3 x 3 stride 1 through c2's forward kernel on the flipped, transposed weight,
// with a repair dispatch), with the configurations the K9 rules choose (rocm-exp
// conv/bwd_rules.py). Only the terms that exist are summed (R135): where a zero read for a
// missing output position meets a non-finite weight (0 * inf), c5 and c5r recompute the element
// from its existing terms (a per-channel mask of the taps with a non-finite weight); c5n's
// col2im never reads a missing tap, and the stride-2 holes of 1 x 1 are written as zeros.
#include <algorithm>

#include "conv_h.hpp"
#include "conv_h_c2.hpp"
#include "conv_h_c5.hpp"
#include "conv_h_c5n.hpp"

namespace hmr {
namespace {

// Geometry bits of a path: the kernels it is built for.
constexpr int kG1S1 = 1, kG1S2 = 2, kG3S1 = 4, kG3S2 = 8;

int geometry_bit(const hmr_conv_desc &d) {
    if (d.kh == 1 && d.padding[0] == 0) return d.stride[0] == 1 ? kG1S1 : d.stride[0] == 2 ? kG1S2 : 0;
    if (d.kh == 3 && d.padding[0] == 1) return d.stride[0] == 1 ? kG3S1 : d.stride[0] == 2 ? kG3S2 : 0;
    return 0;
}

std::string geometry_text(int geos) {
    std::string s;
    const char *names[4] = {"1 x 1 stride 1", "1 x 1 stride 2", "3 x 3 stride 1", "3 x 3 stride 2"};
    for (int b = 0; b < 4; ++b) {
        if (geos & (1 << b)) s += (s.empty() ? "" : ", ") + std::string(names[b]);
    }
    return s;
}

// rocm-exp's legality of c5, c5n and c5r (d.unsupported): K_out % 32 == 0, C % 8 == 0 (the
// 16-byte loads of the prep and the A units), and the geometries the path is built for.
std::string backward_refusal(const hmr_conv_desc &d, int geos, const char *family) {
    if (!(geometry_bit(d) & geos)) return std::string("this ") + family + " configuration takes " + geometry_text(geos) + " only";
    if (d.k % 32) return "the output gradient's channels must be a multiple of 32";
    if (d.c % 8) return "the input's channels must be a multiple of 8";
    return "";
}

// ---- c5 (rocm-exp conv/c5.hip; csrc/conv_h_c5.hpp) ----------------------------------------

int64_t c5_a_bytes(const hmr_conv_desc &d) { return align256(2 * d.k * d.c * d.kh * d.kw); }
int64_t c5_y_bytes(const hmr_conv_desc &d) { return align256(2 * d.n * d.k * d.oh * d.ow); }
int64_t c5_m_bytes(const hmr_conv_desc &d) { return d.kh > 1 ? align256(2 * d.c) : 0; }

template <class C, class G, int I>
void c5_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c5k;
    char *wsb = static_cast<char *>(ws);
    u16 *A = reinterpret_cast<u16 *>(wsb);
    u16 *dyn = reinterpret_cast<u16 *>(wsb + c5_a_bytes(d));
    u16 *wmask = G::KHW > 1 ? reinterpret_cast<u16 *>(wsb + c5_a_bytes(d) + c5_y_bytes(d)) : nullptr;
    float *part = reinterpret_cast<float *>(wsb + c5_a_bytes(d) + c5_y_bytes(d) + c5_m_bytes(d));
    PrepP q;
    q.K = int(d.k);
    q.C = int(d.c);
    q.KHW = G::KHW;
    q.OH = int(d.oh);
    q.OW = int(d.ow);
    q.nimg = int(d.n);
    q.nwc = (q.K + 31) / 32;
    q.nwp = (q.C * G::KHW + 63) / 64;
    q.nyc = (q.K + 31) / 32;
    q.nyp = (q.OH * q.OW + 63) / 64;
    q.nmb = G::KHW > 1 ? q.C / 8 : 0;
    q.nw = unsigned(d.k * d.c * G::KHW);
    q.ny = unsigned(d.n * d.k * d.oh * d.ow);
    launch_x(c5_prep<I, G::KHW>, dim3(unsigned(q.nwc * q.nwp + q.nimg * q.nyc * q.nyp + q.nmb)), 256, s,
             in16(d.weight), A, in16(d.y), dyn, wmask, q);
    Prob p;
    p.M = int(d.c);
    p.K = int(d.k);
    p.H = int(d.h);
    p.W = int(d.w);
    p.OH = q.OH;
    p.OW = q.OW;
    p.nimg = int(d.n);
    p.imgs = int(d.n);
    p.na = q.nw;
    p.ny = q.ny;
    constexpr bool PR = C::PR && G::S == 2;
    const int hc0 = (p.H + G::S - 1) / G::S, wc0 = (p.W + G::S - 1) / G::S;
    const int nmax = (C::IP ? p.imgs : 1) * hc0 * (PR ? (wc0 + 7) / 8 * 8 : wc0);
    const dim3 grid((nmax + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM,
                    (PR ? G::S : G::NCL) * (C::IP ? 1 : p.imgs) * C::S);
    launch_x(c5<C, G, I>, grid, C::T, s, static_cast<const u16 *>(A), static_cast<const u16 *>(dyn), out16(d.x),
             static_cast<const u16 *>(wmask), part, p);
    if constexpr (C::S > 1) {
        const size_t n = size_t(d.n) * p.M * p.H * p.W;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c5_reduce<G, C::S, I>, dim3(blocks), 256, s, static_cast<const float *>(part), out16(d.x),
                 static_cast<const u16 *>(A), static_cast<const u16 *>(dyn), static_cast<const u16 *>(wmask), p, n, n);
    }
}

template <class C, class G>
void c5_dispatch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    if (d.dtype == HMR_F16) c5_launch4<C, G, F32_F16>(d, ws, s);
    else c5_launch4<C, G, F32_BF16>(d, ws, s);
}

template <class C, int GEOS>
void c5_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c5k;
    const int g = geometry_bit(d);
    if constexpr ((GEOS & kG1S1) != 0) {
        if (g == kG1S1) return c5_dispatch<C, Geo<1, 1, 0>>(d, ws, s);
    }
    if constexpr ((GEOS & kG1S2) != 0) {
        if (g == kG1S2) return c5_dispatch<C, Geo<1, 2, 0>>(d, ws, s);
    }
    if constexpr ((GEOS & kG3S1) != 0) {
        if (g == kG3S1) return c5_dispatch<C, Geo<3, 1, 1>>(d, ws, s);
    }
    if constexpr ((GEOS & kG3S2) != 0) {
        if (g == kG3S2) return c5_dispatch<C, Geo<3, 2, 1>>(d, ws, s);
    }
}

template <class C, int GEOS>
bool c5_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    bytes = c5_a_bytes(d) + c5_y_bytes(d) + c5_m_bytes(d) + (C::S > 1 ? int64_t{4} * C::S * d.n * d.c * d.h * d.w : 0);
    return true;
}

template <class C, int GEOS>
std::string c5_refusal(const hmr_conv_desc &d) {
    std::string why = backward_refusal(d, GEOS, "c5");
    if (!why.empty()) return why;
    const int64_t s = d.stride[0];
    const bool pr = C::PR && s == 2;
    const int64_t hc0 = ceil_div(d.h, s), wc0 = ceil_div(d.w, s);
    const int64_t wr = pr ? ceil_div(wc0, 8) * 8 : wc0;
    const int64_t nmax = (C::IP ? d.n : 1) * hc0 * wr;
    const int64_t gz = (pr ? s : s * s) * (C::IP ? 1 : d.n) * C::S;
    const int64_t pblocks = ceil_div(d.k, 32) * ceil_div(d.c * d.kh * d.kw, 64) +
                            d.n * ceil_div(d.k, 32) * ceil_div(d.oh * d.ow, 64) +
                            (d.kh > 1 ? d.c / 8 : 0);
    if (nmax > INT32_MAX || pblocks > INT32_MAX || !half_grid_ok(pblocks, 1, 1, 256) ||
        !half_grid_ok(ceil_div(nmax, C::BN), ceil_div(d.c, C::BM), gz, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class C, int GEOS>
constexpr HalfConvPath c5_path(const char *name) {
    return {name, HMR_CONV_BACKWARD_DATA, c5_refusal<C, GEOS>, c5_workspace<C, GEOS>, c5_launch<C, GEOS>};
}

// ---- c5n (rocm-exp conv/c5n.hip; csrc/conv_h_c5n.hpp) --------------------------------------
//
// ST: 1 = 1 x 1 stride 1, 2 = 1 x 1 stride 2 (the holes written), 0 = 3 x 3 (F32 column
// gradients dcols[n][c * 9 + tap][oh * ow], then col2im over the existing taps).

template <class C, int ST, int I>
void c5n_launch3(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c5nk;
    P p;
    p.M = ST == 0 ? int(d.c) * 9 : int(d.c);
    p.N = int(d.oh * d.ow);
    p.K = int(d.k);
    p.H = int(d.h);
    p.W = int(d.w);
    p.OW = int(d.ow);
    p.nimg = int(d.n);
    p.na = unsigned(d.k * d.c * d.kh * d.kw);
    p.str = int(d.stride[0]);
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, unsigned(d.n) * C::S);
    float *part = static_cast<float *>(ws);
    launch_x(c5n<C, ST, I>, grid, C::T, s, in16(d.weight), in16(d.y), out16(d.x), part, p);
    if constexpr (ST == 0) {
        const size_t plane = size_t(d.n) * p.M * p.N, n = size_t(d.n) * d.c * d.h * d.w;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c5n_col2im<C::S, I>, dim3(blocks), 256, s, static_cast<const float *>(part), out16(d.x), int(d.c),
                 int(d.h), int(d.w), int(d.oh), int(d.ow), int(d.stride[0]), int(d.padding[0]), plane, n);
    } else if constexpr (C::S > 1) {
        const size_t plane = size_t(d.n) * p.M * p.N, n = size_t(d.n) * p.M * d.h * d.w;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c5n_reduce<C::S, ST, I>, dim3(blocks), 256, s, static_cast<const float *>(part), out16(d.x), p, plane,
                 n);
    }
}

template <class C, int ST>
void c5n_dispatch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    if (d.dtype == HMR_F16) c5n_launch3<C, ST, F32_F16>(d, ws, s);
    else c5n_launch3<C, ST, F32_BF16>(d, ws, s);
}

template <class C, int GEOS>
void c5n_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    const int g = geometry_bit(d);
    if constexpr ((GEOS & kG1S1) != 0) {
        if (g == kG1S1) return c5n_dispatch<C, 1>(d, ws, s);
    }
    if constexpr ((GEOS & kG1S2) != 0) {
        if (g == kG1S2) return c5n_dispatch<C, 2>(d, ws, s);
    }
    if constexpr ((GEOS & (kG3S1 | kG3S2)) != 0) {
        if (g & (kG3S1 | kG3S2)) return c5n_dispatch<C, 0>(d, ws, s);
    }
}

template <class C, int GEOS>
bool c5n_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    if (d.kh == 3) bytes = int64_t{4} * C::S * d.n * d.c * 9 * d.oh * d.ow;
    else bytes = C::S > 1 ? int64_t{4} * C::S * d.n * d.c * d.oh * d.ow : 0;
    return true;
}

template <class C, int GEOS>
std::string c5n_refusal(const hmr_conv_desc &d) {
    std::string why = backward_refusal(d, GEOS, "c5n");
    if (!why.empty()) return why;
    const int64_t m = d.kh == 3 ? d.c * 9 : d.c;
    if (m > INT32_MAX || !half_grid_ok(ceil_div(d.oh * d.ow, C::BN), ceil_div(m, C::BM), d.n * C::S, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class C, int GEOS>
constexpr HalfConvPath c5n_path(const char *name) {
    return {name, HMR_CONV_BACKWARD_DATA, c5n_refusal<C, GEOS>, c5n_workspace<C, GEOS>, c5n_launch<C, GEOS>};
}

// ---- c5r: 3 x 3 stride 1 through c2's RSC kernel (rocm-exp conv/c5r.hip, C5b) --------------
//
// dX = conv(dY, W~) with W~[c][r][s][k] = W[k][c][2-r][2-s] and padding 1, so c2's forward kernel
// computes it as it is: M = C, its input is dY (c2's C = K_out, K = 9 K_out in (r, s, k) order),
// its output dX. Every call:
//   1. prep (one dispatch): W viewed as [K][C*9] is transposed into A[C][9][K] with the taps
//      reversed (row c*9 + tap -> c*9 + 8 - tap), plus c5's per-channel 9-bit non-finite mask;
//   2. c2's kernel (and its fixed-order reduce for a split), reading dY NCHW directly;
//   3. repair (one dispatch, always): one block per input channel; a zero mask returns at once.
//      Otherwise the border elements whose missing taps meet the mask are recomputed exactly in
//      F32 (c2's padding reads zero, so 0 * inf would give NaN where the term doesn't exist).

template <int I>
__device__ __forceinline__ bool r_nonfinite(u16 u) {
    constexpr unsigned e = I == F32_F16 ? 0x7c00u : 0x7f80u;
    return (u & e) == e;
}

struct RPrep {
    int K, C;
    int nwc, nwp;  // transpose tiles: K / 32 x (C*9) / 64
    int nmb;       // mask blocks: C / 8
};

template <int I>
__global__ __launch_bounds__(256) void c5r_prep(const u16 *__restrict__ W, u16 *__restrict__ A,
                                                u16 *__restrict__ wmask, RPrep q) {
    int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nwt = q.nwc * q.nwp;
    if (b < nwt) {
        __shared__ u16 s[32][66];
        const int ct = b / q.nwp, pt = b - ct * q.nwp;
        const int nch = q.K, npix = q.C * 9;
        const unsigned nw = unsigned(nch) * unsigned(npix);
        {
            const int cl = tid / 8, pg = tid % 8, c = ct * 32 + cl, p0 = pt * 64 + pg * 8;
            const rsrc_t rs = rsrc(W, nw);
            u16 L[8];
            const unsigned off = c < nch ? unsigned(c) * npix + p0 : kHalfOob;
            if (off == kHalfOob || off + 8 <= nw) {
                const u32x4 t = __builtin_amdgcn_raw_buffer_load_b128(rs, int(2 * off), 0, 0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    L[2 * j] = u16(t[j]);
                    L[2 * j + 1] = u16(t[j] >> 16);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) L[e] = u16(__builtin_amdgcn_raw_buffer_load_b16(rs, int(2 * (off + e)), 0, 0));
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) s[cl][pg * 8 + e] = L[e];
        }
        __syncthreads();
        const int pl = tid / 4, cg = tid % 4, c = ct * 32 + cg * 8, p = pt * 64 + pl;
        if (p < npix && c < nch) {
            const int ci = p / 9, tap = p - ci * 9;
            const int dp = ci * 9 + 8 - tap;
            u32x4 o;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] = unsigned(s[cg * 8 + 2 * e][pl]) | unsigned(s[cg * 8 + 2 * e + 1][pl]) << 16;
            *reinterpret_cast<u32x4 *>(A + size_t(dp) * nch + c) = o;
        }
        return;
    }
    b -= nwt;
    if (b >= q.nmb) return;  // padding blocks (pad_grid_x)
    // Mask block (c5's): channels c0 .. c0 + 7, 9 16-byte vectors per k, 72-bit OR.
    const int c0 = b * 8;
    unsigned m[3] = {0, 0, 0};
    const unsigned nv = unsigned(q.K) * 9;
    for (unsigned i = tid; i < nv; i += 256) {
        const unsigned k = i / 9, j = i - k * 9;
        const u32x4 v = *reinterpret_cast<const u32x4 *>(W + (size_t(k) * q.C + c0) * 9 + j * 8);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned pos = j * 8 + e;
            m[pos / 32] |= (r_nonfinite<I>(u16(v[e / 2] >> (16 * (e % 2)))) ? 1u : 0u) << (pos % 32);
        }
    }
    __shared__ unsigned red[8][3];
#pragma unroll
    for (int x = 0; x < 3; ++x)
#pragma unroll
        for (int d = 16; d >= 1; d /= 2) m[x] |= unsigned(__shfl_xor(int(m[x]), d, 32));
    if (tid % 32 == 0)
#pragma unroll
        for (int x = 0; x < 3; ++x) red[tid / 32][x] = m[x];
    __syncthreads();
    if (tid < 8) {
        unsigned all[3] = {0, 0, 0};
#pragma unroll
        for (int w = 0; w < 8; ++w)
#pragma unroll
            for (int x = 0; x < 3; ++x) all[x] |= red[w][x];
        unsigned v = 0;
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const unsigned pos = unsigned(tid) * 9 + t;
            v |= ((all[pos / 32] >> (pos % 32)) & 1u) << t;
        }
        wmask[c0 + tid] = u16(v);
    }
}

// Repair: block c; the border of every image (3 x 3, stride 1, padding 1: rows 0 / H-1, columns
// 0 / W-1 hold all missing terms).
template <int I>
__global__ __launch_bounds__(256) void c5r_repair(const u16 *__restrict__ A, const u16 *__restrict__ dY,
                                                  const u16 *__restrict__ wmask, u16 *__restrict__ X, int C, int K, int H,
                                                  int W, int imgs) {
    const int c = blockIdx.x;
    if (c >= C) return;  // padding blocks (pad_grid_x)
    const unsigned m = wmask[c];
    if (!m) return;
    const int per = 2 * W + 2 * (H - 2) > 0 ? 2 * W + 2 * max(H - 2, 0) : W;
    const unsigned hw = unsigned(H) * unsigned(W);
    for (int t = threadIdx.x; t < imgs * per; t += 256) {
        const int img = t / per, e = t - img * per;
        int ih, iw;
        if (e < W) {
            ih = 0;
            iw = e;
        } else if (e < 2 * W) {
            ih = H - 1;
            iw = e - W;
        } else {
            const int e2 = e - 2 * W;
            ih = 1 + e2 / 2;
            iw = e2 % 2 ? W - 1 : 0;
        }
        if (H == 1 && e >= W) continue;
        unsigned miss = 0;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s) {
                const int oh = ih + 1 - r, ow = iw + 1 - s;
                if (oh < 0 || oh >= H || ow < 0 || ow >= W) miss |= 1u << (r * 3 + s);
            }
        if (!(m & miss)) continue;
        float acc = 0.0f;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s) {
                const int oh = ih + 1 - r, ow = iw + 1 - s;
                if (oh < 0 || oh >= H || ow < 0 || ow >= W) continue;
                const u16 *a = A + (size_t(c) * 9 + 8 - (r * 3 + s)) * K;  // A holds the reversed taps
                const u16 *y = dY + size_t(img) * K * hw + unsigned(oh) * W + ow;
                for (int k = 0; k < K; ++k) acc += to_f32<I>(a[k]) * to_f32<I>(y[size_t(k) * hw]);
            }
        X[(size_t(img) * C + c) * hw + unsigned(ih) * W + iw] = WmmaOp<I>::out(wmma_f8(acc))[0];
    }
}

int64_t c5r_a_bytes(const hmr_conv_desc &d) { return align256(2 * d.k * d.c * 9); }
int64_t c5r_m_bytes(const hmr_conv_desc &d) { return align256(2 * d.c); }

template <class Cf, int I>
void c5r_launch3(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c2k;
    using G = Geo<3, 1, 1>;
    char *wsb = static_cast<char *>(ws);
    u16 *A = reinterpret_cast<u16 *>(wsb);
    u16 *wmask = reinterpret_cast<u16 *>(wsb + c5r_a_bytes(d));
    float *part = reinterpret_cast<float *>(wsb + c5r_a_bytes(d) + c5r_m_bytes(d));
    RPrep q;
    q.K = int(d.k);
    q.C = int(d.c);
    q.nwc = (q.K + 31) / 32;
    q.nwp = (q.C * 9 + 63) / 64;
    q.nmb = q.C / 8;
    launch_x(c5r_prep<I>, dim3(unsigned(q.nwc * q.nwp + q.nmb)), 256, s, in16(d.weight), A, wmask, q);
    Prob p;
    p.M = int(d.c);
    p.C = int(d.k);
    p.K = int(d.k) * 9;
    p.H = int(d.oh);
    p.W = int(d.ow);
    p.OW = int(d.w);
    p.OWp = Cf::OP ? (p.OW + Cf::V - 1) / Cf::V * Cf::V : p.OW;
    p.hwi = unsigned(d.oh * d.ow);
    p.hwo = unsigned(d.h * d.w);
    p.OHW = int(d.h) * p.OWp;
    p.nimg = int(d.n);
    p.na = unsigned(p.M) * unsigned(p.K);
    p.N = Cf::IP ? int(d.n) * p.OHW : p.OHW;
    const dim3 grid((p.N + Cf::BN - 1) / Cf::BN, (p.M + Cf::BM - 1) / Cf::BM, (Cf::IP ? 1 : int(d.n)) * Cf::S);
    launch_x(c2<Cf, G, I, false>, grid, Cf::T, s, static_cast<const u16 *>(A), in16(d.y), out16(d.x),
             static_cast<const u16 *>(nullptr), part, p);
    if constexpr (Cf::S > 1) {
        const size_t n = size_t(d.n) * p.M * p.hwo;
        launch_x(c2_reduce<Cf::S, I, false>, dim3(unsigned(std::min<size_t>((n + 255) / 256, 2048))), 256, s,
                 static_cast<const float *>(part), static_cast<const u16 *>(nullptr), out16(d.x), p.M, p.hwo, n, n);
    }
    launch_x(c5r_repair<I>, dim3(unsigned(d.c)), 256, s, static_cast<const u16 *>(A), in16(d.y),
             static_cast<const u16 *>(wmask), out16(d.x), int(d.c), int(d.k), int(d.h), int(d.w), int(d.n));
}

template <class Cf>
void c5r_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    if (d.dtype == HMR_F16) c5r_launch3<Cf, F32_F16>(d, ws, s);
    else c5r_launch3<Cf, F32_BF16>(d, ws, s);
}

template <class Cf>
bool c5r_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    bytes = c5r_a_bytes(d) + c5r_m_bytes(d) + (Cf::S > 1 ? int64_t{4} * Cf::S * d.n * d.c * d.h * d.w : 0);
    return true;
}

// rocm-exp's legality of c5r (conv/c5r.hip): 3 x 3 stride 1 padding 1, K_out % 32, C % 8, and
// c2's V | W (the input's width is c2's output width here).
template <class Cf>
std::string c5r_refusal(const hmr_conv_desc &d) {
    std::string why = backward_refusal(d, kG3S1, "c5r");
    if (!why.empty()) return why;
    if (!Cf::OP && d.w % Cf::V) return "c5r needs the input's width to be a multiple of " + std::to_string(Cf::V);
    const int64_t pblocks = ceil_div(d.k, 32) * ceil_div(d.c * 9, 64) + d.c / 8;
    const int64_t n_col = Cf::IP ? d.n * d.h * d.w : d.h * d.w;
    if (pblocks > INT32_MAX || n_col > INT32_MAX || !half_grid_ok(pblocks, 1, 1, 256) ||
        !half_grid_ok(d.c, 1, 1, 256) ||
        !half_grid_ok(ceil_div(n_col, Cf::BN), ceil_div(d.c, Cf::BM), (Cf::IP ? 1 : d.n) * Cf::S, Cf::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class Cf>
constexpr HalfConvPath c5r_path(const char *name) {
    return {name, HMR_CONV_BACKWARD_DATA, c5r_refusal<Cf>, c5r_workspace<Cf>, c5r_launch<Cf>};
}

}  // namespace

// The paths of the input's gradient, in the order of their numbers (csrc/conv.hip).
const HalfConvPath *half_backward_data_paths() {
    static const HalfConvPath paths[] = {
        // c5 (MR, GW, WM, WN, S, PF, IP, KS, PR) and the geometries the rules choose it for.
        c5_path<c5k::Cfg<2, 4, 4, 2, 1, 1, true>, kG1S1>("c5:b:128x128pi"),
        c5_path<c5k::Cfg<2, 4, 4, 1, 1, 1, true>, kG1S1 | kG3S1>("c5:b:128x64pi"),
        c5_path<c5k::Cfg<2, 4, 4, 1, 1, 1, true, 1, true>, kG3S2>("c5:b:128x64pir"),
        c5_path<c5k::Cfg<2, 4, 8, 1, 1, 1, true, 1, true>, kG3S2>("c5:b:256x64pir"),
        c5_path<c5k::Cfg<1, 4, 4, 1, 1, 1, false, 2>, kG3S1 | kG3S2>("c5:b:64x64pk2"),
        c5_path<c5k::Cfg<1, 4, 4, 1, 1, 1, false, 2, true>, kG1S2 | kG3S2>("c5:b:64x64pk2r"),
        c5_path<c5k::Cfg<1, 4, 4, 1, 4, 1, false, 2>, kG3S1>("c5:b:64x64s4pk2"),
        // c5n (MR, GW, V, VA, WM, WN, S, PF, KS).
        c5n_path<c5nk::Cfg<2, 4, 1, 4, 4, 2>, kG1S1>("c5n:t:128x128v1a4p"),
        c5n_path<c5nk::Cfg<2, 1, 8, 4, 4, 2>, kG1S1>("c5n:t:128x256v8a4p"),
        c5n_path<c5nk::Cfg<2, 4, 1, 4, 4, 1>, kG1S1>("c5n:t:128x64v1a4p"),
        c5n_path<c5nk::Cfg<2, 4, 1, 4, 4, 1, 1, 2>, kG3S1 | kG3S2>("c5n:t:128x64v1a4p2"),
        c5n_path<c5nk::Cfg<2, 2, 2, 4, 4, 1>, kG1S2>("c5n:t:128x64v2a4p"),
        c5n_path<c5nk::Cfg<2, 1, 4, 4, 4, 1>, kG1S2>("c5n:t:128x64v4a4p"),
        c5n_path<c5nk::Cfg<2, 4, 1, 4, 8, 1>, kG1S1>("c5n:t:256x64v1a4p"),
        c5n_path<c5nk::Cfg<2, 1, 4, 4, 8, 1>, kG1S2>("c5n:t:256x64v4a4p"),
        c5n_path<c5nk::Cfg<1, 4, 1, 2, 2, 1, 1, 2, 2>, kG1S1 | kG3S1 | kG3S2>("c5n:t:32x64v1a2p2k2"),
        c5n_path<c5nk::Cfg<1, 4, 1, 2, 2, 1, 4, 2, 2>, kG1S1>("c5n:t:32x64v1a2s4p2k2"),
        c5n_path<c5nk::Cfg<1, 1, 4, 2, 2, 1, 1, 1, 2>, kG1S2>("c5n:t:32x64v4a2pk2"),
        c5n_path<c5nk::Cfg<2, 1, 8, 4, 2, 2>, kG1S1>("c5n:t:64x256v8a4p"),
        c5n_path<c5nk::Cfg<1, 4, 1, 4, 4, 1>, kG1S1>("c5n:t:64x64v1a4p"),
        c5n_path<c5nk::Cfg<1, 4, 1, 4, 4, 1, 4, 1, 2>, kG1S2>("c5n:t:64x64v1a4s4pk2"),
        // c5r (c2's MR, GW, V, WM, WN, ORD, RU).
        c5r_path<c2k::Cfg<1, 1, 4, 4, 1, c2k::RSC, 4>>("c5r:rb:64x64v4h"),
    };
    static_assert(sizeof paths / sizeof paths[0] == kHalfBackwardDataPaths, "kHalfBackwardDataPaths");
    return paths;
}

}  // namespace hmr
