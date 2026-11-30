// The transform and repair kernels of the multi-dispatch F32 Winograd paths (M4 step 10):
// csrc/conv_wino_wrw.hip (c8n x: / z:) and csrc/conv_wino_s9.hip (c8s9_wino g: / v: / s: / x: /
// z:) share them; ported from rocm-exp conv/c8n.hip (K3b, K3e, K3f) and conv/c8s9_wino.hip, which
// copies them verbatim.
//
// Layouts (F32, all contiguous): the weight transform writes U[q][co][ci], the input transform
// V[q][ci][t] (t = the tiles over (n, ty, tx)), the batched GEMMs M[q][co][t] (or M[q][k][c] for
// the weight gradient), and the output transform reads M. q runs over the 16 positions of F(2, 3)
// or the 25 of the stride-2 polyphase transform.
//
// Non-finite values (review/M4.md step 10 plan section 3): a weight transform launched as exactly
// kWinoFlags blocks writes one flag per block, whether a weight of its share is not finite; the
// output transform of a forward or input-gradient path recomputes every output by the direct sum
// when a flag is set, and otherwise the outputs that are not finite. The weight gradient has no
// weights to check: its output transform recomputes the non-finite elements. The direct sums
// count the forward padding as real zero terms (0 * Inf = NaN) and skip the terms of the input
// gradient that don't exist; without a bias the transformed value is written as it is.
#pragma once

#include <climits>
#include <cstdint>
#include <string>

#include "conv_h.hpp"

#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Winograd non-finite repair requires -fno-finite-math-only"
#endif

namespace hmr {
namespace conv_wino {
namespace {

// The blocks of a weight transform, one flag each.
constexpr int kWinoFlags = 64;

// Granlund-Montgomery unsigned division, exact for 0 <= x < 2^31 and 1 <= d <= INT32_MAX.
struct WinoDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t sh;
};

[[maybe_unused]] inline WinoDiv make_wino_div(int d_in) {
    const uint32_t d = static_cast<uint32_t>(d_in);
    if (d <= 1) return WinoDiv{1, 0, 0};
    uint32_t sh = 0;
    while ((uint32_t{1} << sh) < d) ++sh;
    const uint64_t m = ((uint64_t{1} << (32 + sh)) + d - 1) / d;
    return WinoDiv{d, static_cast<uint32_t>(m - (uint64_t{1} << 32)), sh};
}

[[maybe_unused]] __device__ __forceinline__ int wino_div(int x, const WinoDiv &fd) {
    if (fd.d == 1) return x;
    const uint32_t ux = static_cast<uint32_t>(x);
    const uint32_t t = __umulhi(ux, fd.mul);
    return static_cast<int>((t + ((ux - t) >> 1)) >> (fd.sh - 1));
}

// The OR of the kWinoFlags flags, into a shared int every thread of the block reads after the
// barrier.
[[maybe_unused]] __device__ __forceinline__ int any_flag(const int *__restrict__ flags) {
    __shared__ int bad;
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 0; i < kWinoFlags; ++i) b |= flags[i];
        bad = b;
    }
    __barrier(__CLK_LOCAL_MEM_FENCE);
    return bad;
}

// The block's "a weight is not finite" into flags[blockIdx.x].
[[maybe_unused]] __device__ __forceinline__ void write_flag(int *__restrict__ flags, int bad) {
    __shared__ int red;
    if (threadIdx.x == 0) red = 0;
    __barrier(__CLK_LOCAL_MEM_FENCE);
    if (bad) red = 1;
    __barrier(__CLK_LOCAL_MEM_FENCE);
    if (threadIdx.x == 0) flags[blockIdx.x] = red;
}

// ---- F(2, 3), stride 1 (fwd: DIR 0; input gradient: DIR 1, dX = conv(dY, W') with
// W'[c][k][r][s] = W[k][c][2 - r][2 - s]) ------------------------------------------------------

// U[q][co][ci] = G g G^T. Exactly kWinoFlags blocks (a fixed stride, so blocks added along x
// return without changing the share of the others).
template <int DIR>
[[maybe_unused]] __global__ __launch_bounds__(256) void w_wwt(const float *__restrict__ w, float *__restrict__ U,
                                             int *__restrict__ flags, int Co, int Ci) {
    if (blockIdx.x >= kWinoFlags) return;
    const int KC = Co * Ci;
    int bad = 0;
    for (int e = blockIdx.x * 256 + threadIdx.x; e < KC; e += kWinoFlags * 256) {
        float g[3][3];
        const int co = e / Ci, ci = e - co * Ci;
        const float *src = DIR == 0 ? w + size_t(e) * 9 : w + (size_t(ci) * Co + co) * 9;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            g[i / 3][i % 3] = src[DIR == 0 ? i : 8 - i];
            bad |= !__builtin_isfinite(g[i / 3][i % 3]);
        }
        float t[4][3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            t[0][j] = g[0][j];
            t[1][j] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
            t[2][j] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
            t[3][j] = g[2][j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            U[size_t(i * 4 + 0) * KC + e] = t[i][0];
            U[size_t(i * 4 + 1) * KC + e] = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
            U[size_t(i * 4 + 2) * KC + e] = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
            U[size_t(i * 4 + 3) * KC + e] = t[i][2];
        }
    }
    write_flag(flags, bad);
}

// V[q][c][t] = B^T d B of the 4 x 4 patch at (2 ty - 1, 2 tx - 1); padding and rows past it 0.
[[maybe_unused]] __global__ __launch_bounds__(256) void w_win(const float *__restrict__ x,
                                                              float *__restrict__ V, int C, int H,
                                                              int W, int th, int tw, int T,
                                                              WinoDiv div_T, WinoDiv div_tpi,
                                                              WinoDiv div_tw) {
    const size_t CT = size_t(C) * T;
    const bool fast_e = CT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < CT; e += size_t(gridDim.x) * 256) {
        const int c = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(c) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        const float *xc = x + (size_t(n) * C + c) * H * W;
        float d[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int yy = 2 * ty - 1 + i, xx = 2 * tx - 1 + j;
                d[i][j] = (yy >= 0 && yy < H && xx >= 0 && xx < W) ? xc[size_t(yy) * W + xx] : 0.0f;
            }
        }
        float b[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            b[0][j] = d[0][j] - d[2][j];
            b[1][j] = d[1][j] + d[2][j];
            b[2][j] = d[2][j] - d[1][j];
            b[3][j] = d[1][j] - d[3][j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            V[size_t(i * 4 + 0) * CT + e] = b[i][0] - b[i][2];
            V[size_t(i * 4 + 1) * CT + e] = b[i][1] + b[i][2];
            V[size_t(i * 4 + 2) * CT + e] = b[i][2] - b[i][1];
            V[size_t(i * 4 + 3) * CT + e] = b[i][1] - b[i][3];
        }
    }
}

// Output (n, k, oy, ox) of the stride-1 convolution by the direct sum, c then r then s: fwd counts
// the padding as a real term, bwd (W' flipped) skips the dY positions outside dY.
template <int DIR>
[[maybe_unused]] __device__ float wino_direct(const float *__restrict__ x, const float *__restrict__ w,
                             const float *bias, int n, int k, int oy, int ox, int C, int H, int W,
                             int Co) {
    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float *xc = x + (size_t(n) * C + c) * H * W;
        const float *wk = DIR == 0 ? w + (size_t(k) * C + c) * 9 : w + (size_t(c) * Co + k) * 9;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int yy = oy - 1 + r, xx = ox - 1 + q;
                const bool in = yy >= 0 && yy < H && xx >= 0 && xx < W;
                if (DIR == 1 && !in) continue;
                const float v = in ? xc[size_t(yy) * W + xx] : 0.0f;
                acc = __builtin_fmaf(v, wk[DIR == 0 ? r * 3 + q : 8 - (r * 3 + q)], acc);
            }
        }
    }
    return bias ? acc + bias[k] : acc;
}

// y[n][k][oy][ox] = A^T M A (+ bias), the direct sum for a non-finite weight (any flag) or output.
template <int DIR>
[[maybe_unused]] __global__ __launch_bounds__(256) void w_wout(
    const float *__restrict__ M, const int *__restrict__ flags, const float *__restrict__ x,
    const float *__restrict__ w, const float *__restrict__ bias, float *__restrict__ y, int K,
    int C, int H, int W, int th, int tw, int T, WinoDiv div_T, WinoDiv div_tpi, WinoDiv div_tw) {
    const int bad = any_flag(flags);
    const size_t KT = size_t(K) * T;
    const bool fast_e = KT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < KT; e += size_t(gridDim.x) * 256) {
        const int k = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(k) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        float m[4][4];
#pragma unroll
        for (int q = 0; q < 16; ++q) m[q / 4][q % 4] = M[size_t(q) * KT + e];
        float a[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[0][j] = m[0][j] + m[1][j] + m[2][j];
            a[1][j] = m[1][j] - m[2][j] - m[3][j];
        }
        const float bv = bias ? bias[k] : 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float o[2] = {a[i][0] + a[i][1] + a[i][2], a[i][1] - a[i][2] - a[i][3]};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int oy = 2 * ty + i, ox = 2 * tx + j;
                if (oy >= H || ox >= W) continue;
                float v = bias ? o[j] + bv : o[j];
                if (bad || !__builtin_isfinite(v)) {
                    v = wino_direct<DIR>(x, w, bias, n, k, oy, ox, C, H, W, K);
                }
                y[((size_t(n) * K + k) * H + oy) * W + ox] = v;
            }
        }
    }
}

#ifdef HMR_WINO_HAS_S2_FWD
// ---- the stride-2 polyphase forward (conv/k3s_props.py): per axis V (d1, d3, d0 - d2, d2,
// d4 - d2), U (w1, w1, w0, w0 + w2, w2), y = (m0 + m2 + m3, m1 + m3 + m4) ---------------------

[[maybe_unused]] __device__ __forceinline__ void s2v(const float *d, int st, float *v, int vs) {
    const float d0 = d[0], d1 = d[st], d2 = d[2 * st], d3 = d[3 * st], d4 = d[4 * st];
    v[0] = d1;
    v[vs] = d3;
    v[2 * vs] = d0 - d2;
    v[3 * vs] = d2;
    v[4 * vs] = d4 - d2;
}
[[maybe_unused]] __device__ __forceinline__ void s2u(const float *g, int st, float *u, int us) {
    const float g0 = g[0], g1 = g[st], g2 = g[2 * st];
    u[0] = g1;
    u[us] = g1;
    u[2 * us] = g0;
    u[3 * us] = g0 + g2;
    u[4 * us] = g2;
}
[[maybe_unused]] __device__ __forceinline__ void s2a(const float *m, int st, float *o, int os) {
    o[0] = (m[0] + m[2 * st]) + m[3 * st];
    o[os] = (m[st] + m[3 * st]) + m[4 * st];
}

[[maybe_unused]] __global__ __launch_bounds__(256) void w_wwt5(const float *__restrict__ w, float *__restrict__ U,
                                              int *__restrict__ flags, int Co, int Ci) {
    if (blockIdx.x >= kWinoFlags) return;
    const int KC = Co * Ci;
    int bad = 0;
    for (int e = blockIdx.x * 256 + threadIdx.x; e < KC; e += kWinoFlags * 256) {
        const float *src = w + size_t(e) * 9;
        float g[9], t[15], u[25];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            g[i] = src[i];
            bad |= !__builtin_isfinite(g[i]);
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) s2u(g + j, 3, t + j, 3);
#pragma unroll
        for (int i = 0; i < 5; ++i) s2u(t + 3 * i, 1, u + 5 * i, 1);
#pragma unroll
        for (int q = 0; q < 25; ++q) U[size_t(q) * KC + e] = u[q];
    }
    write_flag(flags, bad);
}

// V[q][c][t] of the 5 x 5 patch at (4 ty - 1, 4 tx - 1) (2 x 2 outputs per tile).
[[maybe_unused]] __global__ __launch_bounds__(256) void w_win5(
    const float *__restrict__ x, float *__restrict__ V, int C, int H, int W, int th, int tw, int T,
    WinoDiv div_T, WinoDiv div_tpi, WinoDiv div_tw) {
    const size_t CT = size_t(C) * T;
    const bool fast_e = CT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < CT; e += size_t(gridDim.x) * 256) {
        const int c = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(c) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        const float *xc = x + (size_t(n) * C + c) * H * W;
        float d[25], b[25], v[25];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int yy = 4 * ty - 1 + i, xx = 4 * tx - 1 + j;
                d[i * 5 + j] = (yy >= 0 && yy < H && xx >= 0 && xx < W) ? xc[size_t(yy) * W + xx] : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < 5; ++j) s2v(d + j, 5, b + j, 5);
#pragma unroll
        for (int i = 0; i < 5; ++i) s2v(b + 5 * i, 1, v + 5 * i, 1);
#pragma unroll
        for (int q = 0; q < 25; ++q) V[size_t(q) * CT + e] = v[q];
    }
}

// Forward stride 2 by the direct sum (c, r, s order, padding real).
[[maybe_unused]] __device__ float s2_direct(const float *__restrict__ x, const float *__restrict__ w,
                           const float *bias, int n, int k, int oy, int ox, int C, int H, int W) {
    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float *xc = x + (size_t(n) * C + c) * H * W;
        const float *wk = w + (size_t(k) * C + c) * 9;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int yy = 2 * oy - 1 + r, xx = 2 * ox - 1 + q;
                const float v = (yy >= 0 && yy < H && xx >= 0 && xx < W) ? xc[size_t(yy) * W + xx] : 0.0f;
                acc = __builtin_fmaf(v, wk[r * 3 + q], acc);
            }
        }
    }
    return bias ? acc + bias[k] : acc;
}

[[maybe_unused]] __global__ __launch_bounds__(256) void w_wout5(
    const float *__restrict__ M, const int *__restrict__ flags, const float *__restrict__ x,
    const float *__restrict__ w, const float *__restrict__ bias, float *__restrict__ y, int K,
    int C, int H, int W, int OH, int OW, int th, int tw, int T, WinoDiv div_T, WinoDiv div_tpi,
    WinoDiv div_tw) {
    const int bad = any_flag(flags);
    const size_t KT = size_t(K) * T;
    const bool fast_e = KT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < KT; e += size_t(gridDim.x) * 256) {
        const int k = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(k) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        float m[25], a[10], o[4];
#pragma unroll
        for (int q = 0; q < 25; ++q) m[q] = M[size_t(q) * KT + e];
#pragma unroll
        for (int j = 0; j < 5; ++j) s2a(m + j, 5, a + j, 5);
#pragma unroll
        for (int i = 0; i < 2; ++i) s2a(a + 5 * i, 1, o + 2 * i, 1);
        const float bv = bias ? bias[k] : 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int oy = 2 * ty + i, ox = 2 * tx + j;
                if (oy >= OH || ox >= OW) continue;
                float v = bias ? o[i * 2 + j] + bv : o[i * 2 + j];
                if (bad || !__builtin_isfinite(v)) v = s2_direct(x, w, bias, n, k, oy, ox, C, H, W);
                y[((size_t(n) * K + k) * OH + oy) * OW + ox] = v;
            }
        }
    }
}
#endif  // HMR_WINO_HAS_S2_FWD

// ---- the stride-2 polyphase input gradient: per axis dY rows 2t .. 2t + 2 give dX rows
// 4t .. 4t + 3: V (e0, e1, e0 - e1, e1, e2 - e1), U (w1, w1, w2, w0 + w2, w0),
// o = (m0, m2 + m3, m1, m3 + m4); dY positions outside dY do not exist (0 in the transform,
// skipped by the direct sum) ---------------------------------------------------------------------

[[maybe_unused]] __device__ __forceinline__ void s2bv(const float *d, int st, float *v, int vs) {
    const float e0 = d[0], e1 = d[st], e2 = d[2 * st];
    v[0] = e0;
    v[vs] = e1;
    v[2 * vs] = e0 - e1;
    v[3 * vs] = e1;
    v[4 * vs] = e2 - e1;
}
[[maybe_unused]] __device__ __forceinline__ void s2bu(const float *g, int st, float *u, int us) {
    const float g0 = g[0], g1 = g[st], g2 = g[2 * st];
    u[0] = g1;
    u[us] = g1;
    u[2 * us] = g2;
    u[3 * us] = g0 + g2;
    u[4 * us] = g0;
}
[[maybe_unused]] __device__ __forceinline__ void s2ba(const float *m, int st, float *o, int os) {
    o[0] = m[0];
    o[os] = m[2 * st] + m[3 * st];
    o[2 * os] = m[st];
    o[3 * os] = m[3 * st] + m[4 * st];
}

// U[q][c][k] (Co = C, Ci = K) from W[k][c].
[[maybe_unused]] __global__ __launch_bounds__(256) void w_wwt5b(const float *__restrict__ w, float *__restrict__ U,
                                               int *__restrict__ flags, int Co, int Ci) {
    if (blockIdx.x >= kWinoFlags) return;
    const int KC = Co * Ci;
    int bad = 0;
    for (int e = blockIdx.x * 256 + threadIdx.x; e < KC; e += kWinoFlags * 256) {
        const int co = e / Ci, ci = e - co * Ci;
        const float *src = w + (size_t(ci) * Co + co) * 9;
        float g[9], t[15], u[25];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            g[i] = src[i];
            bad |= !__builtin_isfinite(g[i]);
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) s2bu(g + j, 3, t + j, 3);
#pragma unroll
        for (int i = 0; i < 5; ++i) s2bu(t + 3 * i, 1, u + 5 * i, 1);
#pragma unroll
        for (int q = 0; q < 25; ++q) U[size_t(q) * KC + e] = u[q];
    }
    write_flag(flags, bad);
}

// V[q][k][t] of the 3 x 3 dY patch at (2 ty, 2 tx) (4 x 4 dX outputs per tile).
[[maybe_unused]] __global__ __launch_bounds__(256) void w_win5b(
    const float *__restrict__ dy, float *__restrict__ V, int K, int OH, int OW, int th, int tw,
    int T, WinoDiv div_T, WinoDiv div_tpi, WinoDiv div_tw) {
    const size_t CT = size_t(K) * T;
    const bool fast_e = CT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < CT; e += size_t(gridDim.x) * 256) {
        const int k = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(k) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        const float *yc = dy + (size_t(n) * K + k) * OH * OW;
        float d[9], b[15], v[25];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int yy = 2 * ty + i, xx = 2 * tx + j;
                d[i * 3 + j] = (yy < OH && xx < OW) ? yc[size_t(yy) * OW + xx] : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) s2bv(d + j, 3, b + j, 3);  // b (5 x 3)
#pragma unroll
        for (int i = 0; i < 5; ++i) s2bv(b + 3 * i, 1, v + 5 * i, 1);
#pragma unroll
        for (int q = 0; q < 25; ++q) V[size_t(q) * CT + e] = v[q];
    }
}

// dX[n][c][iy][ix] by the direct sum over the existing terms (k, then r, then s).
[[maybe_unused]] __device__ float s2b_direct(const float *__restrict__ dy, const float *__restrict__ w, int n, int c,
                            int iy, int ix, int C, int K, int OH, int OW) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float *yc = dy + (size_t(n) * K + k) * OH * OW;
        const float *wk = w + (size_t(k) * C + c) * 9;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int ty = iy + 1 - r, tx = ix + 1 - q;
                if ((ty & 1) || (tx & 1) || ty < 0 || tx < 0 || ty / 2 >= OH || tx / 2 >= OW) {
                    continue;
                }
                acc = __builtin_fmaf(yc[size_t(ty / 2) * OW + tx / 2], wk[r * 3 + q], acc);
            }
        }
    }
    return acc;
}

[[maybe_unused]] __global__ __launch_bounds__(256) void w_wout5b(
    const float *__restrict__ M, const int *__restrict__ flags, const float *__restrict__ dy,
    const float *__restrict__ w, float *__restrict__ dx, int C, int K, int H, int W, int OH, int OW,
    int th, int tw, int T, WinoDiv div_T, WinoDiv div_tpi, WinoDiv div_tw) {
    const int bad = any_flag(flags);
    const size_t CT = size_t(C) * T;
    const bool fast_e = CT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < CT; e += size_t(gridDim.x) * 256) {
        const int c = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(c) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        float m[25], a[20], o[16];
#pragma unroll
        for (int q = 0; q < 25; ++q) m[q] = M[size_t(q) * CT + e];
#pragma unroll
        for (int j = 0; j < 5; ++j) s2ba(m + j, 5, a + j, 5);  // a (4 x 5)
#pragma unroll
        for (int i = 0; i < 4; ++i) s2ba(a + 5 * i, 1, o + 4 * i, 1);  // o (4 x 4)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int iy = 4 * ty + i, ix = 4 * tx + j;
                if (iy >= H || ix >= W) continue;
                float v = o[i * 4 + j];
                if (bad || !__builtin_isfinite(v)) v = s2b_direct(dy, w, n, c, iy, ix, C, K, OH, OW);
                dx[((size_t(n) * C + c) * H + iy) * W + ix] = v;
            }
        }
    }
}

// ---- the F(2, 3) weight gradient: dW = G^T [sum over (n, t) of Y_t o V_t] G, Y_t = A dY_t A^T
// of the 2 x 2 dY tile t, V_t = B^T d_t B of its 4 x 4 input patch (w_win) ----------------------

// Y = A d A^T of the 2 x 2 dY tile d (row-major), Y[q] at y[q stride].
[[maybe_unused]] __device__ __forceinline__ void wrw_dy_transform(const float *d, float *y, size_t stride) {
    float a[4][2];  // A d: (d0, d0 + d1, d0 - d1, -d1) along rows
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        a[0][j] = d[j];
        a[1][j] = d[j] + d[2 + j];
        a[2][j] = d[j] - d[2 + j];
        a[3][j] = -d[2 + j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[(i * 4 + 0) * stride] = a[i][0];
        y[(i * 4 + 1) * stride] = a[i][0] + a[i][1];
        y[(i * 4 + 2) * stride] = a[i][0] - a[i][1];
        y[(i * 4 + 3) * stride] = -a[i][1];
    }
}

// V = B^T d B of the 4 x 4 patch d (row-major), V[q] at v[q stride].
[[maybe_unused]] __device__ __forceinline__ void wrw_x_transform(const float *d, float *v, size_t stride) {
    float b[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        b[0][j] = d[j] - d[8 + j];
        b[1][j] = d[4 + j] + d[8 + j];
        b[2][j] = d[8 + j] - d[4 + j];
        b[3][j] = d[4 + j] - d[12 + j];
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        v[(a * 4 + 0) * stride] = b[a][0] - b[a][2];
        v[(a * 4 + 1) * stride] = b[a][1] + b[a][2];
        v[(a * 4 + 2) * stride] = b[a][2] - b[a][1];
        v[(a * 4 + 3) * stride] = b[a][1] - b[a][3];
    }
}

[[maybe_unused]] __global__ __launch_bounds__(256) void w_wyt(
    const float *__restrict__ dy, float *__restrict__ Y, int K, int H, int W, int th, int tw, int T,
    WinoDiv div_T, WinoDiv div_tpi, WinoDiv div_tw) {
    const size_t KT = size_t(K) * T;
    const bool fast_e = KT <= size_t(INT_MAX);
    const int tpi = th * tw;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < KT; e += size_t(gridDim.x) * 256) {
        const int k = fast_e ? wino_div(int(e), div_T) : int(e / T);
        const int t = int(e - size_t(k) * T);
        const int n = wino_div(t, div_tpi), r = t - n * tpi;
        const int ty = wino_div(r, div_tw), tx = r - ty * tw;
        const float *yc = dy + (size_t(n) * K + k) * H * W;
        float d[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int oy = 2 * ty + i, ox = 2 * tx + j;
                d[i * 2 + j] = oy < H && ox < W ? yc[size_t(oy) * W + ox] : 0.0f;
            }
        }
        wrw_dy_transform(d, Y + e, KT);
    }
}

// The direct sum of dW[k][c][r][s] (n, oy, ox order; the padding a real term).
[[maybe_unused]] __device__ float wrw_direct(const float *__restrict__ x, const float *__restrict__ dy, int N, int k,
                            int c, int r, int s, int C, int K, int H, int W) {
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        const float *xc = x + (size_t(n) * C + c) * H * W;
        const float *yk = dy + (size_t(n) * K + k) * H * W;
        for (int oy = 0; oy < H; ++oy) {
            for (int ox = 0; ox < W; ++ox) {
                const int yy = oy - 1 + r, xx = ox - 1 + s;
                const float v =
                    yy >= 0 && yy < H && xx >= 0 && xx < W ? xc[size_t(yy) * W + xx] : 0.0f;
                acc = __builtin_fmaf(yk[size_t(oy) * W + ox], v, acc);
            }
        }
    }
    return acc;
}

// dW = G^T m G of the 16 sums m, each non-finite element recomputed by the direct sum, into
// dw[(k C + c) 9 ..].
[[maybe_unused]] __device__ __forceinline__ void wrw_output(const float (&m)[4][4], const float *__restrict__ x,
                                           const float *__restrict__ dy, float *__restrict__ dw,
                                           int N, int k, int c, int C, int K, int H, int W) {
    float a[3][4];  // G^T m (rows)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[0][j] = m[0][j] + 0.5f * (m[1][j] + m[2][j]);
        a[1][j] = 0.5f * (m[1][j] - m[2][j]);
        a[2][j] = 0.5f * (m[1][j] + m[2][j]) + m[3][j];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float o[3] = {a[i][0] + 0.5f * (a[i][1] + a[i][2]), 0.5f * (a[i][1] - a[i][2]),
                            0.5f * (a[i][1] + a[i][2]) + a[i][3]};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float v = o[j];
            if (!__builtin_isfinite(v)) v = wrw_direct(x, dy, N, k, c, i, j, C, K, H, W);
            dw[(size_t(k) * C + c) * 9 + i * 3 + j] = v;
        }
    }
}

[[maybe_unused]] __global__ __launch_bounds__(256) void w_wwo(const float *__restrict__ M,
                                                              const float *__restrict__ x,
                                                              const float *__restrict__ dy,
                                                              float *__restrict__ dw, int N, int K,
                                                              int C, int H, int W, WinoDiv div_C) {
    const size_t KC = size_t(K) * C;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < KC; e += size_t(gridDim.x) * 256) {
        const int k = wino_div(int(e), div_C), c = int(e) - k * C;
        float m[4][4];
#pragma unroll
        for (int q = 0; q < 16; ++q) m[q / 4][q % 4] = M[size_t(q) * KC + e];
        wrw_output(m, x, dy, dw, N, k, c, C, K, H, W);
    }
}

// ---- host helpers -------------------------------------------------------------------------

[[maybe_unused]] inline const float *in_f32(const void *p) { return static_cast<const float *>(p); }
[[maybe_unused]] inline float *out_f32(void *p) { return static_cast<float *>(p); }

// A grid-stride launch over `total` elements: at most 4096 blocks of 256, at least one.
[[maybe_unused]] inline unsigned grid1_256(size_t total) {
    const size_t b = (total + 255) / 256;
    return static_cast<unsigned>(b == 0 ? 1 : (b < 4096 ? b : 4096));
}

// The common conditions of the Winograd paths: F32, groups 1, 3 x 3, padding 1 on every side,
// dilation 1, the family's stride, no empty dimension, every tensor below 2^31 elements and
// 4-byte aligned (the bias too).
[[maybe_unused]] inline std::string wino_common_refusal(const hmr_conv_desc &d, int64_t stride) {
    if (d.dtype != HMR_F32) return "F32 only";
    if (d.n <= 0 || d.c <= 0 || d.k <= 0 || d.h <= 0 || d.w <= 0 || d.oh <= 0 || d.ow <= 0) {
        return "empty tensor";
    }
    if (d.groups != 1) return "groups must be 1";
    if (d.kh != 3 || d.kw != 3) return "3 x 3 only";
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return "dilation must be 1";
    if (d.stride[0] != stride || d.stride[1] != stride) {
        return stride == 1 ? "stride 1 only" : "stride 2 only";
    }
    for (int i = 0; i < 4; ++i) {
        if (d.padding[i] != 1) return "padding 1 on every side only";
    }
    int64_t x_el = 0, y_el = 0, w_el = 0;
    if (!checked_mul(d.n, d.c, x_el) || !checked_mul(x_el, d.h, x_el) ||
        !checked_mul(x_el, d.w, x_el) || !checked_mul(d.n, d.k, y_el) ||
        !checked_mul(y_el, d.oh, y_el) || !checked_mul(y_el, d.ow, y_el) ||
        !checked_mul(d.k, d.c, w_el) || !checked_mul(w_el, int64_t{9}, w_el)) {
        return "tensor size overflows";
    }
    constexpr int64_t kMax = int64_t{1} << 31;
    if (x_el >= kMax || y_el >= kMax || w_el >= kMax) return "tensor has 2^31 elements or more";
    // R189: 4 x 4 F(2, 3) patches reach 2 * (th - 1) - 1 + 3 = 2 * th in int32, and stride-2
    // backward direct repair reaches iy + 1; requiring H, W, OH, OW < INT_MAX keeps every device
    // coordinate and tile bound inside int32.
    if (d.h >= INT_MAX || d.w >= INT_MAX || d.oh >= INT_MAX || d.ow >= INT_MAX) {
        return "input coordinates overflow int32";
    }
    for (const void *p : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                          static_cast<const void *>(d.y), d.has_bias ? d.bias : nullptr}) {
        if (reinterpret_cast<uintptr_t>(p) % 4 != 0) return "tensor is not 4-byte aligned";
    }
    return "";
}

// Bytes of `count` [rows x cols] F32 planes rounded up to 256 (false if that overflows).
[[maybe_unused]] inline bool plane_bytes(int64_t rows, int64_t cols, int64_t count, int64_t &bytes) {
    int64_t el = 0;
    if (!checked_mul(rows, cols, el) || !checked_mul(el, count, el) ||
        !checked_mul(el, int64_t{4}, el) || el > INT64_MAX - 255) {
        return false;
    }
    bytes = align256(el);
    return true;
}

}  // namespace
}  // namespace conv_wino
}  // namespace hmr
