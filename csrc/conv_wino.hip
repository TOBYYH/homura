// F32 fused Winograd convolution paths (M4 step 10): one dispatch, no workspace. Ported from
// rocm-exp conv/k2w.hip (F(2, 3), K2 / K3a / K3b / K3d), conv/k2g.hip (F(2, 3) with an in-block
// split of the input channels, K remainder R3b) and conv/k5w.hip (the stride-2 polyphase
// Winograd, K remainder R3d), the configurations of the K9 delivery
// (rocm-exp/results/conv/own/k9c/delivery.md section 2.1).
//
// 9 paths (F32, groups 1, 3 x 3, padding 1 on every side, dilation 1):
//   k2w:f:{k32t32, k64t32w}  k2w:b:k64t32w            (stride 1)
//   k2g:{f,b}:{k32t16c8g2, k16t16c4g4}                 (stride 1)
//   k5w:{f,b}:k32t16c8r4x2                             (stride 2)
//
// Structure (k2w; k2g and k5w the same with their changes): a block owns BK output channels x BT
// tiles (2 x 2 outputs for F(2, 3) and the stride-2 forward, 4 x 4 for the stride-2 backward;
// tiles are packed over (n, ty, tx)) and every transform position q (16, or 25 for k5w). Per
// chunk of BC input channels every thread transforms an input patch V and a weight U into LDS,
// then thread (q, kr, tr) accumulates its register tile of position q: M[q][k][t] += U * V in a
// fixed fmaf order. The epilogue goes through LDS in halves of the block's channels, transforms
// Y = A^T M A, adds the bias in F32 and recomputes by the direct sum every non-finite output, or
// every output of the block when a weight of its channels is not finite (review/M4.md step 10
// plan section 3, decision 10-2: the outputs of the channels that use a non-finite weight).
//
// Numerics (review/M4.md step 10 plan section 3): the transform constants are 0, +-1 and 1/2, so
// small exact data give the exact result; otherwise the difference from the direct sum is bounded
// by the transform class of M4.12. The direct sums count the forward padding as real zero terms
// (0 * Inf = NaN, R135) and skip the terms of the input gradient that do not exist (positions
// outside dY, stride-2 holes); the transforms take those as 0, exact with finite weights, and a
// non-finite weight sends them to the direct sum. Without a bias the transformed value is
// written as it is (-0 kept).
//
// Backward data reuses the forward kernels: dX = conv(dY, W') with W'[c][k][r][s] =
// W[k][c][2 - r][2 - s] (stride 1), and the stride-2 polyphase transforms of dY patches (k5w b:).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

#include "conv_h.hpp"

#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Winograd non-finite repair requires -fno-finite-math-only"
#endif

namespace hmr {
namespace {

constexpr int64_t kMaxWinoElems = int64_t{1} << 31;

struct WinoParams {
    const float *x;     // the transformed input: fwd x (N, C, H, W), bwd dY (N, K, OH, OW)
    const float *w;     // W (K, C, 3, 3)
    const float *bias;  // fwd only, or null
    float *y;           // fwd y (N, K, OH, OW), bwd dX (N, C, H, W)
    int Ci, Co;         // input / output channels of the transform (bwd: Ci = K, Co = C)
    int H, W;           // the patches' grid (the transformed input's plane)
    int OH, OW;         // the outputs' plane
    int th, tw, T;      // tiles per image along y / x, tiles in all
};

inline const float *in_f32(const void *p) { return static_cast<const float *>(p); }
inline float *out_f32(void *p) { return static_cast<float *>(p); }

// ---- the direct sums of the repair ---------------------------------------------------------

// Weight of output channel co, input channel ci of the stride-1 transform: fwd W[co][ci], bwd
// W'[co][ci] = W[ci][co] flipped (tap wtap).
template <int DIR>
__device__ __forceinline__ const float *wptr(const WinoParams &p, int co, int ci) {
    return DIR == 0 ? p.w + (size_t(co) * p.Ci + ci) * 9 : p.w + (size_t(ci) * p.Co + co) * 9;
}
template <int DIR>
__device__ __forceinline__ int wtap(int r, int s) {
    return DIR == 0 ? r * 3 + s : (2 - r) * 3 + (2 - s);
}

// Output (n, co, oy, ox) of the stride-1 convolution by the direct sum, ci then r then s: fwd
// counts the padding as a real term (0 * w), bwd skips the dY positions outside dY.
template <int DIR>
__device__ float s1_direct(const WinoParams &p, int n, int co, int oy, int ox) {
    float acc = 0.0f;
    for (int ci = 0; ci < p.Ci; ++ci) {
        const float *xc = p.x + (size_t(n) * p.Ci + ci) * p.H * p.W;
        const float *wk = wptr<DIR>(p, co, ci);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int yy = oy - 1 + r, xx = ox - 1 + q;
                const bool in = yy >= 0 && yy < p.H && xx >= 0 && xx < p.W;
                if (DIR == 1 && !in) continue;
                const float v = in ? xc[size_t(yy) * p.W + xx] : 0.0f;
                acc = __builtin_fmaf(v, wk[wtap<DIR>(r, q)], acc);
            }
        }
    }
    return (DIR == 0 && p.bias) ? acc + p.bias[co] : acc;
}

// Forward stride 2 (c, r, s order, padding real).
__device__ float s2_direct(const WinoParams &p, int n, int k, int oy, int ox) {
    float acc = 0.0f;
    for (int c = 0; c < p.Ci; ++c) {
        const float *xc = p.x + (size_t(n) * p.Ci + c) * p.H * p.W;
        const float *wk = p.w + (size_t(k) * p.Ci + c) * 9;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int yy = 2 * oy - 1 + r, xx = 2 * ox - 1 + q;
                const float v =
                    (yy >= 0 && yy < p.H && xx >= 0 && xx < p.W) ? xc[size_t(yy) * p.W + xx] : 0.0f;
                acc = __builtin_fmaf(v, wk[r * 3 + q], acc);
            }
        }
    }
    return p.bias ? acc + p.bias[k] : acc;
}

// Backward data stride 2: dX (n, c, iy, ix), the existing terms only (k then r then s).
__device__ float s2b_direct(const WinoParams &p, int n, int c, int iy, int ix) {
    float acc = 0.0f;
    for (int k = 0; k < p.Ci; ++k) {
        const float *yc = p.x + (size_t(n) * p.Ci + k) * p.H * p.W;
        const float *wk = p.w + (size_t(k) * p.Co + c) * 9;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int ty = iy + 1 - r, tx = ix + 1 - q;
                if ((ty & 1) || (tx & 1) || ty < 0 || tx < 0 || ty / 2 >= p.H || tx / 2 >= p.W) {
                    continue;
                }
                acc = __builtin_fmaf(yc[size_t(ty / 2) * p.W + tx / 2], wk[r * 3 + q], acc);
            }
        }
    }
    return acc;
}

// ---- F(2, 3) transforms (k2w / k2g) --------------------------------------------------------

// U = G g G^T of the 3 x 3 weight g (row-major), into Us[q][wc][wk] for q = 4 a + b; `bad` gets
// whether a weight is not finite.
template <class Us>
__device__ __forceinline__ void f23_weight(const float (&g)[9], Us us, int wc, int wk, int &bad) {
    float tt[4][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float g0 = g[j], g1 = g[3 + j], g2 = g[6 + j];
        bad |= !__builtin_isfinite(g0) | !__builtin_isfinite(g1) | !__builtin_isfinite(g2);
        tt[0][j] = g0;
        tt[1][j] = 0.5f * (g0 + g1 + g2);
        tt[2][j] = 0.5f * (g0 - g1 + g2);
        tt[3][j] = g2;
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        us[a * 4 + 0][wc][wk] = tt[a][0];
        us[a * 4 + 1][wc][wk] = 0.5f * (tt[a][0] + tt[a][1] + tt[a][2]);
        us[a * 4 + 2][wc][wk] = 0.5f * (tt[a][0] - tt[a][1] + tt[a][2]);
        us[a * 4 + 3][wc][wk] = tt[a][2];
    }
}

// V = B^T d B of the 4 x 4 patch d, into Vs[q][cl][tl].
template <class Vs>
__device__ __forceinline__ void f23_input(const float (&d)[16], Vs vs, int cl, int tl) {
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
        vs[a * 4 + 0][cl][tl] = b[a][0] - b[a][2];
        vs[a * 4 + 1][cl][tl] = b[a][1] + b[a][2];
        vs[a * 4 + 2][cl][tl] = b[a][2] - b[a][1];
        vs[a * 4 + 3][cl][tl] = b[a][1] - b[a][3];
    }
}

// Y = A^T m A: the 2 x 2 outputs o[i][j] of the 16 accumulators m.
__device__ __forceinline__ void f23_output(const float (&m)[4][4], float (&o)[2][2]) {
    float a2[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a2[0][j] = m[0][j] + m[1][j] + m[2][j];
        a2[1][j] = m[1][j] - m[2][j] - m[3][j];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        o[i][0] = a2[i][0] + a2[i][1] + a2[i][2];
        o[i][1] = a2[i][1] - a2[i][2] - a2[i][3];
    }
}

// The 4 x 4 input patch at (py, px) of channel c of image n: zero outside the plane (padding, the
// rows past it) and for channels past Ci or tiles that don't exist.
// kSel: the channel of a lane whose element doesn't exist is replaced by 0 before the offset;
// without it the offset is computed for every lane and used only where the element exists. The
// two give different load schedules: k2w is faster without the select (as rocm-exp's k2w, which
// forms the pointer unconditionally), k2g with it (measured, review/M4.md step 10 delivery).
template <bool kSel>
__device__ __forceinline__ void load_patch16(const WinoParams &p, bool ok, int n, int c, int py,
                                             int px, float (&d)[16]) {
    const size_t base = (size_t(n) * p.Ci + (kSel ? (ok ? c : 0) : c)) * p.H * p.W;
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int yy = py + a, xx = px + b;
            d[a * 4 + b] = (ok && yy >= 0 && yy < p.H && xx >= 0 && xx < p.W)
                               ? p.x[base + size_t(yy) * p.W + xx]
                               : 0.0f;
        }
    }
}

// The register tile of one transform position: acc[i][j] += Us[q][c][kr TK + i] Vs[q][c][tr TT + j]
// over the chunk's channels, in order.
template <int BC, int TK, int TT, int UP, int BT>
__device__ __forceinline__ void chunk_gemm(float (&acc)[TK][TT], const float (*us)[BC][UP],
                                           const float (*vs)[BC][BT], int q, int kr, int tr) {
#pragma unroll
    for (int c = 0; c < BC; ++c) {
        alignas(16) float a[TK];
        alignas(16) float bb[TT];
#pragma unroll
        for (int i = 0; i < TK; i += 4) {
            *reinterpret_cast<float4 *>(&a[i]) =
                *reinterpret_cast<const float4 *>(&us[q][c][kr * TK + i]);
        }
#pragma unroll
        for (int j = 0; j < TT; j += 4) {
            *reinterpret_cast<float4 *>(&bb[j]) =
                *reinterpret_cast<const float4 *>(&vs[q][c][tr * TT + j]);
        }
#pragma unroll
        for (int i = 0; i < TK; ++i) {
#pragma unroll
            for (int j = 0; j < TT; ++j) acc[i][j] = __builtin_fmaf(a[i], bb[j], acc[i][j]);
        }
    }
}

// ---- k2w: fused F(2, 3), KR x TR threads per position --------------------------------------

template <int BK, int BT, int DIR, int KR, int TR>
__global__ __launch_bounds__(16 * KR * TR) void k2w_kernel(WinoParams p) {
    constexpr int kBC = 8;
    constexpr int kT = 16 * KR * TR;
    constexpr int TK = BK / KR, TT = BT / TR;
    constexpr int NH = KR / 2, PR = BK / NH;  // epilogue passes and their rows
    constexpr int NP = (kBC * BT + kT - 1) / kT, NW = (BK * kBC + kT - 1) / kT;
    constexpr int UP = BK + 4;
    constexpr int LDS = 16 * kBC * (UP + BT) > 16 * PR * BT ? 16 * kBC * (UP + BT) : 16 * PR * BT;
    static_assert(KR % 2 == 0 && BK % KR == 0 && BT % TR == 0, "k2w tiles");
    static_assert(TK % 4 == 0 && TT % 4 == 0 && UP % 4 == 0 && BT % 4 == 0, "float4 LDS reads");
    static_assert(PR == 2 * TK, "an epilogue pass holds two thread rows of channels");
    static_assert(LDS * 4 + 4 <= 65536, "k2w LDS");
    __shared__ __attribute__((aligned(16))) float lds[LDS];
    __shared__ int blk_bad;
    float(*Us)[kBC][UP] = reinterpret_cast<float(*)[kBC][UP]>(lds);
    float(*Vs)[kBC][BT] = reinterpret_cast<float(*)[kBC][BT]>(lds + 16 * kBC * UP);
    const int t = threadIdx.x, q = t / (KR * TR), kr = (t % (KR * TR)) / TR, tr = t % TR;
    const int k0 = blockIdx.y * BK, t0 = blockIdx.x * BT;
    if (t0 >= p.T) return;  // blocks padded along x
    if (t == 0) blk_bad = 0;

    int pn[NP], py[NP], px[NP];
    bool pok[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int e = t + i * kT, tl = e % BT, tg = t0 + tl;
        pok[i] = e < kBC * BT && tg < p.T;
        pn[i] = py[i] = px[i] = 0;
        if (pok[i]) {
            pn[i] = tg / (p.th * p.tw);
            const int r = tg - pn[i] * p.th * p.tw;
            py[i] = 2 * (r / p.tw) - 1;
            px[i] = 2 * (r % p.tw) - 1;
        }
    }
    float dreg[NP][16], greg[NW][9];
    auto load = [&](int c0) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT, c = c0 + e / BT;
            load_patch16<false>(p, pok[i] && c < p.Ci, pn[i], c, py[i], px[i], dreg[i]);
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT, wc = e % kBC, wk = e / kBC, k = k0 + wk, c = c0 + wc;
            const bool ok = e < BK * kBC && k < p.Co && c < p.Ci;
            const float *g = ok ? wptr<DIR>(p, k, c) : p.w;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
#pragma unroll
                for (int s = 0; s < 3; ++s) greg[i][r * 3 + s] = ok ? g[wtap<DIR>(r, s)] : 0.0f;
            }
        }
    };

    float acc[TK][TT] = {};
    int bad = 0;
    load(0);
    for (int c0 = 0; c0 < p.Ci; c0 += kBC) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT;
            if (e < BK * kBC) f23_weight(greg[i], Us, e % kBC, e / kBC, bad);
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT;
            if (e < kBC * BT) f23_input(dreg[i], Vs, e / BT, e % BT);
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (c0 + kBC < p.Ci) load(c0 + kBC);
        chunk_gemm<kBC, TK, TT, UP, BT>(acc, Us, Vs, q, kr, tr);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
    if (bad) blk_bad = 1;  // every writer stores 1
    // Epilogue: NH passes of PR output channels through LDS as X[q][k - pass][t].
    float(*X)[PR][BT] = reinterpret_cast<float(*)[PR][BT]>(lds);
#pragma unroll
    for (int half = 0; half < NH; ++half) {
        if (kr / 2 == half) {
#pragma unroll
            for (int i = 0; i < TK; ++i) {
#pragma unroll
                for (int j = 0; j < TT; ++j) X[q][(kr % 2) * TK + i][tr * TT + j] = acc[i][j];
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        const bool redo_all = blk_bad != 0;
        for (int e = t; e < PR * BT; e += kT) {
            const int kk = e / BT, tt = e % BT, k = k0 + half * PR + kk, tg2 = t0 + tt;
            if (k >= p.Co || tg2 >= p.T) continue;
            const int n = tg2 / (p.th * p.tw), r = tg2 - n * p.th * p.tw, ty = r / p.tw,
                      tx = r % p.tw;
            float m[4][4], o[2][2];
#pragma unroll
            for (int i = 0; i < 16; ++i) m[i / 4][i % 4] = X[i][kk][tt];
            f23_output(m, o);
            const bool hb = DIR == 0 && p.bias;
            const float bv = hb ? p.bias[k] : 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int oy = 2 * ty + i;
                if (oy >= p.OH) continue;
                float v[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ox = 2 * tx + j;
                    v[j] = hb ? o[i][j] + bv : o[i][j];
                    if (ox < p.OW && (redo_all || !__builtin_isfinite(v[j]))) {
                        v[j] = s1_direct<DIR>(p, n, k, oy, ox);
                    }
                }
                // One 8-byte store for the two outputs of a row when OW is even (the refusal
                // checks the output is 8-byte aligned).
                float *dst = p.y + ((size_t(n) * p.Co + k) * p.OH + oy) * p.OW + 2 * tx;
                if ((p.OW & 1) == 0) {
                    *reinterpret_cast<float2 *>(dst) = make_float2(v[0], v[1]);
                } else {
                    dst[0] = v[0];
                    if (2 * tx + 1 < p.OW) dst[1] = v[1];
                }
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
}

// ---- k2g: fused F(2, 3) with KG groups of channel chunks per block --------------------------

template <int BK, int BT, int DIR, int BC, int KR, int TR, int KG>
__global__ __launch_bounds__(16 * KR * TR * KG) void k2g_kernel(WinoParams p) {
    constexpr int TB = 16 * KR * TR, kT = TB, TK = BK / KR, TT = BT / TR, PR = BK / 2;
    constexpr int NP = (BC * BT + kT - 1) / kT, NW = (BK * BC + kT - 1) / kT;
    constexpr int UP = BK + 4;
    constexpr int G1 = 16 * BC * (UP + BT);  // one group's U / V tiles
    constexpr int LDS = KG * G1 > 16 * PR * BT ? KG * G1 : 16 * PR * BT;
    static_assert(KR % 2 == 0 && BK % KR == 0 && BT % TR == 0, "k2g tiles");
    static_assert(TK % 4 == 0 && TT % 4 == 0 && UP % 4 == 0 && BT % 4 == 0, "float4 LDS reads");
    static_assert(KG == 1 || TT * TB <= G1, "the group reduction fits group 1's tiles");
    static_assert(LDS * 4 + 4 <= 65536, "k2g LDS");
    __shared__ __attribute__((aligned(16))) float lds[LDS];
    __shared__ int blk_bad;
    const int tb = threadIdx.x, gk = tb / TB, t = tb % TB;
    float(*Us)[BC][UP] = reinterpret_cast<float(*)[BC][UP]>(lds + gk * G1);
    float(*Vs)[BC][BT] = reinterpret_cast<float(*)[BC][BT]>(lds + gk * G1 + 16 * BC * UP);
    const int q = t / (KR * TR), kr = (t % (KR * TR)) / TR, tr = t % TR;
    const int k0 = blockIdx.y * BK, t0 = blockIdx.x * BT;
    if (t0 >= p.T) return;  // blocks padded along x
    if (tb == 0) blk_bad = 0;
    // Group gk: chunks [cb, ce) of BC channels; every group steps ns times (dead steps on zeros).
    const int nc = (p.Ci + BC - 1) / BC, ns = (nc + KG - 1) / KG;
    const int cb = min(nc, gk * ns), ce = min(nc, cb + ns);

    int pn[NP], py[NP], px[NP];
    bool pok[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int e = t + i * kT, tl = e % BT, tg = t0 + tl;
        pok[i] = e < BC * BT && tg < p.T;
        pn[i] = py[i] = px[i] = 0;
        if (pok[i]) {
            pn[i] = tg / (p.th * p.tw);
            const int r = tg - pn[i] * p.th * p.tw;
            py[i] = 2 * (r / p.tw) - 1;
            px[i] = 2 * (r % p.tw) - 1;
        }
    }
    float dreg[NP][16], greg[NW][9];
    auto load = [&](int c0) {  // c0 < 0: a dead step (zeros)
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT, c = c0 + e / BT;
            load_patch16<true>(p, c0 >= 0 && pok[i] && c < p.Ci, pn[i], c, py[i], px[i], dreg[i]);
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT, wc = e % BC, wk = e / BC, k = k0 + wk, c = c0 + wc;
            const bool ok = c0 >= 0 && e < BK * BC && k < p.Co && c < p.Ci;
            const float *g = ok ? wptr<DIR>(p, k, c) : p.w;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
#pragma unroll
                for (int s = 0; s < 3; ++s) greg[i][r * 3 + s] = ok ? g[wtap<DIR>(r, s)] : 0.0f;
            }
        }
    };

    float acc[TK][TT] = {};
    int bad = 0;
    auto cof = [&](int st) { return cb + st < ce ? (cb + st) * BC : -1; };
    load(cof(0));
    for (int st = 0; st < ns; ++st) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT;
            if (e < BK * BC) f23_weight(greg[i], Us, e % BC, e / BC, bad);
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT;
            if (e < BC * BT) f23_input(dreg[i], Vs, e / BT, e % BT);
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (st + 1 < ns) load(cof(st + 1));
        chunk_gemm<BC, TK, TT, UP, BT>(acc, Us, Vs, q, kr, tr);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
    if (bad) blk_bad = 1;
    if constexpr (KG > 1) {
        // Group 0 adds groups 1 .. KG - 1 in order, one accumulator row per pass (group 1's tiles).
        float *red = lds + G1;
#pragma unroll 1
        for (int gg = 1; gg < KG; ++gg) {
#pragma unroll
            for (int i = 0; i < TK; ++i) {
                if (gk == gg) {
#pragma unroll
                    for (int j = 0; j < TT; ++j) red[j * TB + t] = acc[i][j];
                }
                __barrier(__CLK_LOCAL_MEM_FENCE);
                if (gk == 0) {
#pragma unroll
                    for (int j = 0; j < TT; ++j) acc[i][j] += red[j * TB + t];
                }
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        }
    }
    // Epilogue: two halves of the block's k through LDS as X[q][k - half][t]; group 0 writes X,
    // the whole block transforms.
    float(*X)[PR][BT] = reinterpret_cast<float(*)[PR][BT]>(lds);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (gk == 0 && kr / (KR / 2) == half) {
#pragma unroll
            for (int i = 0; i < TK; ++i) {
#pragma unroll
                for (int j = 0; j < TT; ++j) X[q][(kr % (KR / 2)) * TK + i][tr * TT + j] = acc[i][j];
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        const bool redo_all = blk_bad != 0;
        for (int e = tb; e < PR * BT; e += kT * KG) {
            const int kk = e / BT, tt = e % BT, k = k0 + half * PR + kk, tg2 = t0 + tt;
            if (k >= p.Co || tg2 >= p.T) continue;
            const int n = tg2 / (p.th * p.tw), r = tg2 - n * p.th * p.tw, ty = r / p.tw,
                      tx = r % p.tw;
            float m[4][4], o[2][2];
#pragma unroll
            for (int i = 0; i < 16; ++i) m[i / 4][i % 4] = X[i][kk][tt];
            f23_output(m, o);
            const bool hb = DIR == 0 && p.bias;
            const float bv = hb ? p.bias[k] : 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int oy = 2 * ty + i;
                if (oy >= p.OH) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ox = 2 * tx + j;
                    if (ox >= p.OW) continue;
                    float v = hb ? o[i][j] + bv : o[i][j];
                    if (redo_all || !__builtin_isfinite(v)) v = s1_direct<DIR>(p, n, k, oy, ox);
                    p.y[((size_t(n) * p.Co + k) * p.OH + oy) * p.OW + ox] = v;
                }
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
}

// ---- k5w: fused stride-2 polyphase Winograd --------------------------------------------------
//
// f: a tile is 2 x 2 outputs from the 5 x 5 input patch at (4 ty - 1, 4 tx - 1); per axis
//    V (d1, d3, d0 - d2, d2, d4 - d2), U (w1, w1, w0, w0 + w2, w2), y = (m0 + m2 + m3, m1 + m3 + m4).
// b: a tile is 4 x 4 dX outputs from the 3 x 3 dY patch at (2 ty, 2 tx); per axis
//    V (e0, e1, e0 - e1, e1, e2 - e1), U (w1, w1, w2, w0 + w2, w0), o = (m0, m2 + m3, m1, m3 + m4).

__device__ __forceinline__ void s2v(const float *d, int st, float *v, int vs) {
    const float d0 = d[0], d1 = d[st], d2 = d[2 * st], d3 = d[3 * st], d4 = d[4 * st];
    v[0] = d1;
    v[vs] = d3;
    v[2 * vs] = d0 - d2;
    v[3 * vs] = d2;
    v[4 * vs] = d4 - d2;
}
__device__ __forceinline__ void s2u(const float *g, int st, float *u, int us) {
    const float g0 = g[0], g1 = g[st], g2 = g[2 * st];
    u[0] = g1;
    u[us] = g1;
    u[2 * us] = g0;
    u[3 * us] = g0 + g2;
    u[4 * us] = g2;
}
__device__ __forceinline__ void s2a(const float *m, int st, float *o, int os) {
    o[0] = (m[0] + m[2 * st]) + m[3 * st];
    o[os] = (m[st] + m[3 * st]) + m[4 * st];
}
__device__ __forceinline__ void s2bv(const float *d, int st, float *v, int vs) {
    const float e0 = d[0], e1 = d[st], e2 = d[2 * st];
    v[0] = e0;
    v[vs] = e1;
    v[2 * vs] = e0 - e1;
    v[3 * vs] = e1;
    v[4 * vs] = e2 - e1;
}
__device__ __forceinline__ void s2bu(const float *g, int st, float *u, int us) {
    const float g0 = g[0], g1 = g[st], g2 = g[2 * st];
    u[0] = g1;
    u[us] = g1;
    u[2 * us] = g2;
    u[3 * us] = g0 + g2;
    u[4 * us] = g0;
}
__device__ __forceinline__ void s2ba(const float *m, int st, float *o, int os) {
    o[0] = m[0];
    o[os] = m[2 * st] + m[3 * st];
    o[2 * os] = m[st];
    o[3 * os] = m[3 * st] + m[4 * st];
}

template <int BK, int BT, int DIR, int BC, int KR, int TR>
__global__ __launch_bounds__(25 * KR * TR) void k5w_kernel(WinoParams p) {
    constexpr int Q = 25, PP = DIR == 0 ? 5 : 3, OO = DIR == 0 ? 2 : 4;
    constexpr int kT = Q * KR * TR, TK = BK / KR, TT = BT / TR, PR = BK / 2;
    constexpr int NP = (BC * BT + kT - 1) / kT, NW = (BK * BC + kT - 1) / kT;
    constexpr int UP = BK + 4;
    constexpr int LDS = Q * BC * (UP + BT) > Q * PR * BT ? Q * BC * (UP + BT) : Q * PR * BT;
    static_assert(KR % 2 == 0 && BK % KR == 0 && BT % TR == 0, "k5w tiles");
    static_assert(TK % 4 == 0 && TT % 4 == 0 && UP % 4 == 0 && BT % 4 == 0, "float4 LDS reads");
    static_assert(LDS * 4 + 4 <= 65536, "k5w LDS");
    __shared__ __attribute__((aligned(16))) float lds[LDS];
    __shared__ int blk_bad;
    float(*Us)[BC][UP] = reinterpret_cast<float(*)[BC][UP]>(lds);
    float(*Vs)[BC][BT] = reinterpret_cast<float(*)[BC][BT]>(lds + Q * BC * UP);
    const int t = threadIdx.x, q = t / (KR * TR), kr = (t % (KR * TR)) / TR, tr = t % TR;
    const int k0 = blockIdx.y * BK, t0 = blockIdx.x * BT;
    if (t0 >= p.T) return;  // blocks padded along x
    if (t == 0) blk_bad = 0;

    int pn[NP], py[NP], px[NP];
    bool pok[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        const int e = t + i * kT, tl = e % BT, tg = t0 + tl;
        pok[i] = e < BC * BT && tg < p.T;
        pn[i] = py[i] = px[i] = 0;
        if (pok[i]) {
            pn[i] = tg / (p.th * p.tw);
            const int r = tg - pn[i] * p.th * p.tw;
            py[i] = DIR == 0 ? 4 * (r / p.tw) - 1 : 2 * (r / p.tw);
            px[i] = DIR == 0 ? 4 * (r % p.tw) - 1 : 2 * (r % p.tw);
        }
    }
    float dreg[NP][PP * PP], greg[NW][9];
    auto load = [&](int c0) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT, c = c0 + e / BT;
            const bool ok = pok[i] && c < p.Ci;
            const size_t base = (size_t(pn[i]) * p.Ci + c) * p.H * p.W;
#pragma unroll
            for (int a = 0; a < PP; ++a) {
#pragma unroll
                for (int b = 0; b < PP; ++b) {
                    const int yy = py[i] + a, xx = px[i] + b;
                    dreg[i][a * PP + b] = (ok && yy >= 0 && yy < p.H && xx >= 0 && xx < p.W)
                                              ? p.x[base + size_t(yy) * p.W + xx]
                                              : 0.0f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT, wc = e % BC, wk = e / BC, k = k0 + wk, c = c0 + wc;
            const bool ok = e < BK * BC && k < p.Co && c < p.Ci;
            // fwd W[k][c] (Co = K, Ci = C); bwd W[ci][co] (Ci = K, Co = C), taps as stored
            // (s2bu flips them).
            const float *g = ok ? (DIR == 0 ? p.w + (size_t(k) * p.Ci + c) * 9
                                            : p.w + (size_t(c) * p.Co + k) * 9)
                                : p.w;
#pragma unroll
            for (int r = 0; r < 9; ++r) greg[i][r] = ok ? g[r] : 0.0f;
        }
    };

    float acc[TK][TT] = {};
    int bad = 0;
    load(0);
    for (int c0 = 0; c0 < p.Ci; c0 += BC) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int e = t + i * kT;
            if (e >= BK * BC) continue;
            const int wc = e % BC, wk = e / BC;
            float tt[15], u[25];
#pragma unroll
            for (int k = 0; k < 9; ++k) bad |= !__builtin_isfinite(greg[i][k]);
            if constexpr (DIR == 0) {
#pragma unroll
                for (int j = 0; j < 3; ++j) s2u(greg[i] + j, 3, tt + j, 3);
#pragma unroll
                for (int a = 0; a < 5; ++a) s2u(tt + 3 * a, 1, u + 5 * a, 1);
            } else {
#pragma unroll
                for (int j = 0; j < 3; ++j) s2bu(greg[i] + j, 3, tt + j, 3);
#pragma unroll
                for (int a = 0; a < 5; ++a) s2bu(tt + 3 * a, 1, u + 5 * a, 1);
            }
#pragma unroll
            for (int qq = 0; qq < 25; ++qq) Us[qq][wc][wk] = u[qq];
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int e = t + i * kT;
            if (e >= BC * BT) continue;
            const int cl = e / BT, tl = e % BT;
            float b[25], v[25];
            if constexpr (DIR == 0) {
#pragma unroll
                for (int j = 0; j < 5; ++j) s2v(dreg[i] + j, 5, b + j, 5);
#pragma unroll
                for (int a = 0; a < 5; ++a) s2v(b + 5 * a, 1, v + 5 * a, 1);
            } else {
#pragma unroll
                for (int j = 0; j < 3; ++j) s2bv(dreg[i] + j, 3, b + j, 3);  // b (5 x 3)
#pragma unroll
                for (int a = 0; a < 5; ++a) s2bv(b + 3 * a, 1, v + 5 * a, 1);
            }
#pragma unroll
            for (int qq = 0; qq < 25; ++qq) Vs[qq][cl][tl] = v[qq];
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (c0 + BC < p.Ci) load(c0 + BC);
        chunk_gemm<BC, TK, TT, UP, BT>(acc, Us, Vs, q, kr, tr);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
    if (bad) blk_bad = 1;
    // Epilogue: two halves of the block's k through LDS as X[q][k - half][t].
    float(*X)[PR][BT] = reinterpret_cast<float(*)[PR][BT]>(lds);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (kr / (KR / 2) == half) {
#pragma unroll
            for (int i = 0; i < TK; ++i) {
#pragma unroll
                for (int j = 0; j < TT; ++j) X[q][(kr % (KR / 2)) * TK + i][tr * TT + j] = acc[i][j];
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        const bool redo_all = blk_bad != 0;
        for (int e = t; e < PR * BT; e += kT) {
            const int kk = e / BT, tt = e % BT, k = k0 + half * PR + kk, tg2 = t0 + tt;
            if (k >= p.Co || tg2 >= p.T) continue;
            const int n = tg2 / (p.th * p.tw), r = tg2 - n * p.th * p.tw, ty = r / p.tw,
                      tx = r % p.tw;
            float m[25], a[20], o[16];
#pragma unroll
            for (int qq = 0; qq < 25; ++qq) m[qq] = X[qq][kk][tt];
            if constexpr (DIR == 0) {
#pragma unroll
                for (int j = 0; j < 5; ++j) s2a(m + j, 5, a + j, 5);  // a (2 x 5)
#pragma unroll
                for (int i = 0; i < 2; ++i) s2a(a + 5 * i, 1, o + 2 * i, 1);
            } else {
#pragma unroll
                for (int j = 0; j < 5; ++j) s2ba(m + j, 5, a + j, 5);  // a (4 x 5)
#pragma unroll
                for (int i = 0; i < 4; ++i) s2ba(a + 5 * i, 1, o + 4 * i, 1);
            }
            const bool hb = DIR == 0 && p.bias;
            const float bv = hb ? p.bias[k] : 0.0f;
#pragma unroll
            for (int i = 0; i < OO; ++i) {
                const int oy = OO * ty + i;
                if (oy >= p.OH) continue;
#pragma unroll
                for (int j = 0; j < OO; ++j) {
                    const int ox = OO * tx + j;
                    if (ox >= p.OW) continue;
                    float v = hb ? o[i * OO + j] + bv : o[i * OO + j];
                    if (redo_all || !__builtin_isfinite(v)) {
                        v = DIR == 0 ? s2_direct(p, n, k, oy, ox) : s2b_direct(p, n, k, oy, ox);
                    }
                    p.y[((size_t(n) * p.Co + k) * p.OH + oy) * p.OW + ox] = v;
                }
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
}

// ---- host side ------------------------------------------------------------------------------

// The conditions every fused path shares: F32, groups 1, 3 x 3, padding 1 on every side,
// dilation 1, the stride of the family, no empty dimension, every tensor below 2^31 elements and
// 4-byte aligned. `dir` is the path's direction.
std::string wino_common_refusal(const hmr_conv_desc &d, int64_t stride) {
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
    if (x_el >= kMaxWinoElems || y_el >= kMaxWinoElems || w_el >= kMaxWinoElems) {
        return "tensor has 2^31 elements or more";
    }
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

// The parameters of a fused path of direction `dir` (stride `stride`) for `d`.
WinoParams wino_params(const hmr_conv_desc &d, int dir, int stride) {
    const bool fwd = dir == HMR_CONV_FORWARD;
    WinoParams p{};
    p.x = in_f32(fwd ? d.x : d.y);
    p.w = in_f32(d.weight);
    p.bias = fwd && d.has_bias ? in_f32(d.bias) : nullptr;
    p.y = out_f32(fwd ? d.y : d.x);
    p.Ci = static_cast<int>(fwd ? d.c : d.k);
    p.Co = static_cast<int>(fwd ? d.k : d.c);
    p.H = static_cast<int>(fwd ? d.h : d.oh);
    p.W = static_cast<int>(fwd ? d.w : d.ow);
    p.OH = static_cast<int>(fwd ? d.oh : d.h);
    p.OW = static_cast<int>(fwd ? d.ow : d.w);
    // Tiles: 2 x 2 outputs (stride 1, stride-2 forward), 4 x 4 (stride-2 backward).
    const int64_t edge = (stride == 2 && !fwd) ? 4 : 2;
    const int64_t th = ceil_div(int64_t{p.OH}, edge);
    const int64_t tw = ceil_div(int64_t{p.OW}, edge);
    p.th = static_cast<int>(th);
    p.tw = static_cast<int>(tw);
    p.T = static_cast<int>(d.n * th * tw);  // below the element count, so below 2^31
    return p;
}

// Whether the grid of BK x BT blocks of `threads` threads fits the launch limits for `d`.
bool wino_grid_ok(const hmr_conv_desc &d, int dir, int stride, int bk, int bt, unsigned threads) {
    const WinoParams p = wino_params(d, dir, stride);
    return half_grid_ok(ceil_div(int64_t{p.T}, int64_t{bt}), ceil_div(int64_t{p.Co}, int64_t{bk}), 1,
                        threads);
}

bool no_workspace(const hmr_conv_desc &, int64_t &bytes) {
    bytes = 0;
    return true;
}

template <int BK, int BT, int DIR, int KR, int TR>
std::string k2w_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 1);
    if (!why.empty()) return why;
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    // The paired 8-byte stores of an even output row need the written tensor 8-byte aligned.
    const void *out = DIR == 0 ? d.y : d.x;
    if (reinterpret_cast<uintptr_t>(out) % 8 != 0) return "output is not 8-byte aligned";
    if (!wino_grid_ok(d, hdir, 1, BK, BT, 16 * KR * TR)) return "grid exceeds HIP launch limits";
    return "";
}

template <int BK, int BT, int DIR, int KR, int TR>
void k2w_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    const WinoParams p = wino_params(d, hdir, 1);
    const dim3 grid(static_cast<unsigned>(ceil_div(int64_t{p.T}, int64_t{BT})),
                    static_cast<unsigned>(ceil_div(int64_t{p.Co}, int64_t{BK})));
    launch_x(k2w_kernel<BK, BT, DIR, KR, TR>, grid, 16 * KR * TR, stream, p);
}

template <int BK, int BT, int DIR, int BC, int KR, int TR, int KG>
std::string k2g_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 1);
    if (!why.empty()) return why;
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    if (!wino_grid_ok(d, hdir, 1, BK, BT, 16 * KR * TR * KG)) return "grid exceeds HIP launch limits";
    return "";
}

template <int BK, int BT, int DIR, int BC, int KR, int TR, int KG>
void k2g_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    const WinoParams p = wino_params(d, hdir, 1);
    const dim3 grid(static_cast<unsigned>(ceil_div(int64_t{p.T}, int64_t{BT})),
                    static_cast<unsigned>(ceil_div(int64_t{p.Co}, int64_t{BK})));
    launch_x(k2g_kernel<BK, BT, DIR, BC, KR, TR, KG>, grid, 16 * KR * TR * KG, stream, p);
}

template <int BK, int BT, int DIR, int BC, int KR, int TR>
std::string k5w_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 2);
    if (!why.empty()) return why;
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    if (!wino_grid_ok(d, hdir, 2, BK, BT, 25 * KR * TR)) return "grid exceeds HIP launch limits";
    return "";
}

template <int BK, int BT, int DIR, int BC, int KR, int TR>
void k5w_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    const int hdir = DIR == 0 ? HMR_CONV_FORWARD : HMR_CONV_BACKWARD_DATA;
    const WinoParams p = wino_params(d, hdir, 2);
    const dim3 grid(static_cast<unsigned>(ceil_div(int64_t{p.T}, int64_t{BT})),
                    static_cast<unsigned>(ceil_div(int64_t{p.Co}, int64_t{BK})));
    launch_x(k5w_kernel<BK, BT, DIR, BC, KR, TR>, grid, 25 * KR * TR, stream, p);
}

#define K2W_PATH(NAME, HDIR, BK, BT, DIR, KR, TR)                                          \
    HalfConvPath {                                                                         \
        NAME, HDIR, &k2w_refusal<BK, BT, DIR, KR, TR>, &no_workspace,                     \
            &k2w_launch<BK, BT, DIR, KR, TR>                                               \
    }
#define K2G_PATH(NAME, HDIR, BK, BT, DIR, BC, KR, TR, KG)                                  \
    HalfConvPath {                                                                         \
        NAME, HDIR, &k2g_refusal<BK, BT, DIR, BC, KR, TR, KG>, &no_workspace,             \
            &k2g_launch<BK, BT, DIR, BC, KR, TR, KG>                                       \
    }
#define K5W_PATH(NAME, HDIR, DIR)                                                          \
    HalfConvPath {                                                                         \
        NAME, HDIR, &k5w_refusal<32, 16, DIR, 8, 4, 2>, &no_workspace,                    \
            &k5w_launch<32, 16, DIR, 8, 4, 2>                                              \
    }

}  // namespace

const HalfConvPath *wino_fused_paths() {
    static const HalfConvPath table[] = {
        // k2w: f:k32t32 (KR = TR = 4, 256 threads), f/b:k64t32w (8 x 8 register tiles, 512).
        K2W_PATH("k2w:f:k32t32", HMR_CONV_FORWARD, 32, 32, 0, 4, 4),
        K2W_PATH("k2w:f:k64t32w", HMR_CONV_FORWARD, 64, 32, 0, 8, 4),
        K2W_PATH("k2w:b:k64t32w", HMR_CONV_BACKWARD_DATA, 64, 32, 1, 8, 4),
        // k2g: K2G_CFG(32, 16, 8, 4, 4, 2) and K2G_CFG(16, 16, 4, 2, 4, 4), 512 threads.
        K2G_PATH("k2g:f:k32t16c8g2", HMR_CONV_FORWARD, 32, 16, 0, 8, 4, 4, 2),
        K2G_PATH("k2g:b:k32t16c8g2", HMR_CONV_BACKWARD_DATA, 32, 16, 1, 8, 4, 4, 2),
        K2G_PATH("k2g:f:k16t16c4g4", HMR_CONV_FORWARD, 16, 16, 0, 4, 2, 4, 4),
        K2G_PATH("k2g:b:k16t16c4g4", HMR_CONV_BACKWARD_DATA, 16, 16, 1, 4, 2, 4, 4),
        // k5w: K5W_CFG(32, 16, 8, 4, 2), 200 threads.
        K5W_PATH("k5w:f:k32t16c8r4x2", HMR_CONV_FORWARD, 0),
        K5W_PATH("k5w:b:k32t16c8r4x2", HMR_CONV_BACKWARD_DATA, 1),
    };
    static_assert(sizeof(table) / sizeof(table[0]) == kWinoFusedPaths, "fused Winograd path count");
    return table;
}

#undef K2W_PATH
#undef K2G_PATH
#undef K5W_PATH

}  // namespace hmr
