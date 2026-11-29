// F32 1x1 convolution S9v2 paths (M4 step 9): ported from rocm-exp V4 (conv/c8s9.hip,
// c8s9_fwds2.hip, c8s9_bwd.hip, c8s9_wrw.hip), templated over tile geometry and sharing the
// pinned-VGPR VOPD core of csrc/conv_s9.hpp.
//
// 11 paths (all F32, groups = 1, 1x1, padding = 0, dilation = 1):
//   c8s9:f:{64x256, 128x128, 256x128}           1x1 stride-1 forward (0 ws, 1 dispatch)
//   c8s9_fwds2:f:{128x128.S, 256x128.S}         1x1 stride-2 direct read-skip forward (0 ws, 1 dispatch)
//   c8s9_bwd:b:{64x256, 128x128}                1x1 stride-1/2 backward data (0 ws, 1 dispatch)
//   c8s9_wrw:w:{64x256, 128x128, 256x64, 256x128} 1x1 stride-1/2 backward weight (split-K S <= 64)
//
// Safety fixes over rocm-exp V4 (review/M4.md step 9 plan):
// - Every tensor (x, weight, y) is checked against kMaxF32Elems (bytes <= 0x7ffffff0).
// - Out-of-bounds M/N indices in buffer address init are clamped to valid rows/columns instead of
//   adding offsets to 0x7fffffff (eliminating signed overflow UB and 32-bit wraparound near 2 GiB).
// - b_tail uses 64-bit scalar loads so K < kBkStep never overflows 32-bit soff/step; soff updates
//   are guarded by `q + 1 < kQ`.
// - Every kernel guards all active grid axes and uses unsigned stagger; null bias preserves -0.0f.
#include <algorithm>
#include <cstdint>
#include <string>

#include "conv_s9.hpp"

namespace hmr {
namespace {

using conv_s9::buf_ld1;
using conv_s9::buf_ld2;
using conv_s9::buf_ld4;
using conv_s9::compute_s9;
using conv_s9::f32x4;
using conv_s9::FastDiv;
using conv_s9::fast_div;
using conv_s9::kBk;
using conv_s9::kGroup;
using conv_s9::kMaxF32Elems;
using conv_s9::kNbuf;
using conv_s9::kStagger;
using conv_s9::ld4_u4;
using conv_s9::ld_ok;
using conv_s9::make_fastdiv;
using conv_s9::make_rsrc;
using conv_s9::st4_u4;

inline const float *in_f32(const void *p) { return static_cast<const float *>(p); }
inline float *out_f32(void *p) { return static_cast<float *>(p); }

template <int kRows_, int kCols_, int kTm_, int kTn_, int kTx_, int kTy_>
struct S9Tile {
    static constexpr int kRows = kRows_;
    static constexpr int kCols = kCols_;
    static constexpr int kTm = kTm_;
    static constexpr int kTn = kTn_;
    static constexpr int kTx = kTx_;
    static constexpr int kTy = kTy_;
    static constexpr int kT = kTx * kTy;
    static constexpr int kApitch = kRows;
    static constexpr int kBpitch = kCols;
    static constexpr int kAq = kRows * kBk / (4 * kT);
    static constexpr int kBq = kCols * kBk / (4 * kT);
    // Register-transposed X loader parameters (for K-contiguous operands).
    static constexpr int kAw = kRows * kBk / (4 * kT);  // 2, 4, or 8
    static constexpr int kBw = kCols * kBk / (4 * kT);  // 2, 4, or 8
    static constexpr int kAkq = kBk / kAw;
    static constexpr int kBkq = kBk / kBw;
    // Direct row-contiguous K-step (for B_KN or A_KM).
    static constexpr int kAkStep = kT / (kRows / 4);
    static constexpr int kBkStep = kT / (kCols / 4);

    static_assert(kTm * kTy == kRows && kTn * kTx == kCols, "tile shape mismatch");
    static_assert(kTm * kTn == 128, "S9v2 requires 128 accumulators per thread");
    static_assert((kAw == 2 || kAw == 4 || kAw == 8) && (kBw == 2 || kBw == 4 || kBw == 8),
                  "kAw/kBw must be 2, 4, or 8");

    __device__ __forceinline__ static int row_of(int m, int ty) {
        return 4 * kTy * (m / 4) + 4 * ty + (m % 4);
    }
    __device__ __forceinline__ static int col_of(int n, int tx) {
        return 4 * kTx * (n / 4) + 4 * tx + (n % 4);
    }
    __device__ __forceinline__ static void a_xcoord(int t, int &r, int &c) {
        constexpr int kGrp = 8 * kAkq;
        r = 4 * ((t / kGrp) * 8 + (t % 8));
        c = ((t % kGrp) / 8) * kAw;
    }
    __device__ __forceinline__ static void b_xcoord(int t, int &r, int &c) {
        constexpr int kGrp = 8 * kBkq;
        r = 4 * ((t / kGrp) * 8 + (t % 8));
        c = ((t % kGrp) / 8) * kBw;
    }
};

using Tile64x256 = S9Tile<64, 256, 8, 16, 16, 8>;
using Tile128x128 = S9Tile<128, 128, 8, 16, 8, 16>;
using Tile256x128 = S9Tile<256, 128, 16, 8, 16, 16>;
using Tile256x64 = S9Tile<256, 64, 16, 8, 8, 16>;

// ---- Shared host legality helpers -----------------------------------------------------------

inline std::string s9_common_refusal(const hmr_conv_desc &d, bool allow_s1, bool allow_s2) {
    if (d.dtype != HMR_F32) return "F32 only";
    if (d.n <= 0 || d.c <= 0 || d.k <= 0 || d.h <= 0 || d.w <= 0 || d.oh <= 0 || d.ow <= 0) {
        return "empty tensor";
    }
    if (d.groups != 1) return "groups must be 1";
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return "dilation must be 1";
    if (d.kh != 1 || d.kw != 1) return "1x1 kernel only";
    if (d.padding[0] != 0 || d.padding[1] != 0 || d.padding[2] != 0 || d.padding[3] != 0) {
        return "padding must be 0";
    }
    if (d.stride[0] != d.stride[1]) return "square stride only";
    const int64_t s = d.stride[0];
    if (!((s == 1 && allow_s1) || (s == 2 && allow_s2))) return "unsupported stride";
    int64_t x_el = 0, w_el = 0, y_el = 0;
    if (!checked_mul(d.n, d.c, x_el) || !checked_mul(x_el, d.h, x_el) ||
        !checked_mul(x_el, d.w, x_el) || !checked_mul(d.k, d.c, w_el) ||
        !checked_mul(d.n, d.k, y_el) || !checked_mul(y_el, d.oh, y_el) ||
        !checked_mul(y_el, d.ow, y_el)) {
        return "tensor size overflows";
    }
    if (x_el > kMaxF32Elems || w_el > kMaxF32Elems || y_el > kMaxF32Elems) {
        return "tensor exceeds 32-bit buffer limit";
    }
    for (const void *p : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                          static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(p) % 4 != 0) return "tensor is not 4-byte aligned";
    }
    return "";
}

// ---- Forward 1x1 (c8s9 stride-1 & c8s9_fwds2 stride-2) --------------------------------------

struct FwdArgs {
    const float *A;     // W[M][K]
    const float *B;     // X[nimg][K][HW] (HW == P for s1)
    const float *bias;  // [M] or nullptr
    float *Y;           // Y[nimg][M][P]
    int M, N, K;        // K_out, nimg * P, C
    int P, H, W, OH, OW, HW;
    FastDiv divP, divOW;
    int nimg, tm, tn;
};

template <class T>
struct FwdAAddr {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff[4];
};

template <class T>
__device__ __forceinline__ FwdAAddr<T> fwd_a_init(const FwdArgs &p, int i0, int t) {
    FwdAAddr<T> ad;
    ad.rsrc = make_rsrc(p.A, static_cast<uint32_t>(size_t(p.M) * p.K * 4));
    int r, c;
    T::a_xcoord(t, r, c);
    const int col = min(c, p.K - 1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int rr = min(i0 + r + u, p.M - 1);
        ad.voff[u] = static_cast<int32_t>((size_t(rr) * p.K + col) * 4);
    }
    return ad;
}

template <class T>
__device__ __forceinline__ void fwd_a_full(float4 (&sa)[T::kAq], const FwdAAddr<T> &ad, int k0) {
    const int32_t soff = k0 * 4;
    if constexpr (T::kAw == 2) {
        float2 r0 = buf_ld2(ad.rsrc, ad.voff[0], soff);
        float2 r1 = buf_ld2(ad.rsrc, ad.voff[1], soff);
        float2 r2 = buf_ld2(ad.rsrc, ad.voff[2], soff);
        float2 r3 = buf_ld2(ad.rsrc, ad.voff[3], soff);
        sa[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        sa[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
    } else {
        static_assert(T::kAw == 4, "fwd supports kAw 2 or 4");
        float4 r0 = buf_ld4(ad.rsrc, ad.voff[0], soff);
        float4 r1 = buf_ld4(ad.rsrc, ad.voff[1], soff);
        float4 r2 = buf_ld4(ad.rsrc, ad.voff[2], soff);
        float4 r3 = buf_ld4(ad.rsrc, ad.voff[3], soff);
        sa[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        sa[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
        sa[2] = make_float4(r0.z, r1.z, r2.z, r3.z);
        sa[3] = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}

template <class T>
__device__ __forceinline__ void fwd_a_tail(float4 (&sa)[T::kAq], const float *__restrict__ A,
                                           int i0, int k0, int t, int M, int K) {
    int r, c;
    T::a_xcoord(t, r, c);
    const int k = k0 + c;
    if constexpr (T::kAw == 2) {
        float2 rows[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int rr = i0 + r + u;
            const float *ptr = A + size_t(min(rr, M - 1)) * K + k;
            const bool rok = rr < M;
            rows[u] = make_float2(ld_ok(ptr, rok && k < K), ld_ok(ptr + 1, rok && k + 1 < K));
        }
        sa[0] = make_float4(rows[0].x, rows[1].x, rows[2].x, rows[3].x);
        sa[1] = make_float4(rows[0].y, rows[1].y, rows[2].y, rows[3].y);
    } else {
        float4 rows[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int rr = i0 + r + u;
            const float *ptr = A + size_t(min(rr, M - 1)) * K + k;
            const bool rok = rr < M;
            rows[u] = make_float4(ld_ok(ptr, rok && k < K), ld_ok(ptr + 1, rok && k + 1 < K),
                                  ld_ok(ptr + 2, rok && k + 2 < K),
                                  ld_ok(ptr + 3, rok && k + 3 < K));
        }
        sa[0] = make_float4(rows[0].x, rows[1].x, rows[2].x, rows[3].x);
        sa[1] = make_float4(rows[0].y, rows[1].y, rows[2].y, rows[3].y);
        sa[2] = make_float4(rows[0].z, rows[1].z, rows[2].z, rows[3].z);
        sa[3] = make_float4(rows[0].w, rows[1].w, rows[2].w, rows[3].w);
    }
}

template <class T>
__device__ __forceinline__ void fwd_a_store(float (*as)[T::kApitch], const float4 (&sa)[T::kAq],
                                            int t) {
    int r, c;
    T::a_xcoord(t, r, c);
#pragma unroll
    for (int u = 0; u < T::kAw; ++u) {
        *reinterpret_cast<float4 *>(&as[c + u][r]) = sa[u];
    }
}

template <bool kFast>
struct FwdBAddr;
template <>
struct FwdBAddr<true> {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff0;
};
template <>
struct FwdBAddr<false> {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t boff[4];
    int32_t voff0;
    bool contig;
};

template <class T, bool kFast, bool kS2>
__device__ __forceinline__ FwdBAddr<kFast> fwd_b_init(const FwdArgs &p, int j0, int t) {
    const int k0_t = min(t / (T::kCols / 4), p.K - 1);
    const int c = (t % (T::kCols / 4)) * 4;
    const size_t stride_k = kS2 ? size_t(p.HW) : size_t(p.P);
    const int32_t k0_off = static_cast<int32_t>(size_t(k0_t) * stride_k * 4);
    const uint32_t bytes = static_cast<uint32_t>(size_t(p.nimg) * p.K * stride_k * 4);
    if constexpr (kFast) {
        FwdBAddr<true> ad;
        ad.rsrc = make_rsrc(p.B, bytes);
        const int j = j0 + c;
        const int n = fast_div(j, p.divP);
        const int pp = j - n * p.P;
        if constexpr (kS2) {
            const int oh = fast_div(pp, p.divOW);
            const int ow = pp - oh * p.OW;
            ad.voff0 = static_cast<int32_t>(
                           (size_t(n) * p.K * p.HW + size_t(2 * oh) * p.W + 2 * ow) * 4) +
                       k0_off;
        } else {
            ad.voff0 = static_cast<int32_t>((size_t(n) * p.K * p.P + pp) * 4) + k0_off;
        }
        return ad;
    } else {
        FwdBAddr<false> ad;
        ad.rsrc = make_rsrc(p.B, bytes);
        int cn[4], coh[4], valid = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int jq = j0 + c + u;
            if (jq < p.N) {
                const int n = fast_div(jq, p.divP);
                const int pp = jq - n * p.P;
                cn[u] = n;
                if constexpr (kS2) {
                    const int oh = fast_div(pp, p.divOW);
                    const int ow = pp - oh * p.OW;
                    coh[u] = oh;
                    ad.boff[u] = static_cast<int32_t>(
                                     (size_t(n) * p.K * p.HW + size_t(2 * oh) * p.W + 2 * ow) * 4) +
                                 k0_off;
                } else {
                    coh[u] = 0;
                    ad.boff[u] = static_cast<int32_t>((size_t(n) * p.K * p.P + pp) * 4) + k0_off;
                }
                valid = u + 1;
            } else {
                cn[u] = 0;
                coh[u] = 0;
                ad.boff[u] = 0x7fffffff;
            }
        }
        if constexpr (kS2) {
            ad.contig = (p.W % 2 == 0) && (valid == 4) && (cn[3] == cn[0]) && (coh[3] == coh[0]);
        } else {
            ad.contig = (valid == 4) && (cn[3] == cn[0]);
        }
        ad.voff0 = ad.contig ? ad.boff[0] : 0x7fffffff;
        return ad;
    }
}

template <class T, bool kFast, bool kS2>
__device__ __forceinline__ void fwd_b_full(float4 (&sb)[T::kBq], const FwdBAddr<kFast> &ad, int k0,
                                           int stride_k) {
    // Only called when nfull > 0 (K >= 16), so kBkStep <= 8 < K and step/soff stay within int32.
    const int32_t step = T::kBkStep * stride_k * 4;
    int32_t soff = k0 * stride_k * 4;
    if constexpr (kS2) {
        if constexpr (kFast) {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                float4 v0 = buf_ld4(ad.rsrc, ad.voff0, soff);
                float4 v1 = buf_ld4(ad.rsrc, ad.voff0 + 16, soff);
                sb[q] = make_float4(v0.x, v0.z, v1.x, v1.z);
                if (q + 1 < T::kBq) soff += step;
            }
        } else if (ad.contig) {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                float4 v0 = buf_ld4(ad.rsrc, ad.voff0, soff);
                float4 v1 = buf_ld4(ad.rsrc, ad.voff0 + 16, soff);
                sb[q] = make_float4(v0.x, v0.z, v1.x, v1.z);
                if (q + 1 < T::kBq) soff += step;
            }
        } else {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                sb[q] = make_float4(buf_ld1(ad.rsrc, ad.boff[0], soff),
                                    buf_ld1(ad.rsrc, ad.boff[1], soff),
                                    buf_ld1(ad.rsrc, ad.boff[2], soff),
                                    buf_ld1(ad.rsrc, ad.boff[3], soff));
                if (q + 1 < T::kBq) soff += step;
            }
        }
    } else {
        if constexpr (kFast) {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                sb[q] = buf_ld4(ad.rsrc, ad.voff0, soff);
                if (q + 1 < T::kBq) soff += step;
            }
        } else if (ad.contig) {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                sb[q] = buf_ld4(ad.rsrc, ad.voff0, soff);
                if (q + 1 < T::kBq) soff += step;
            }
        } else {
#pragma unroll
            for (int q = 0; q < T::kBq; ++q) {
                sb[q] = make_float4(buf_ld1(ad.rsrc, ad.boff[0], soff),
                                    buf_ld1(ad.rsrc, ad.boff[1], soff),
                                    buf_ld1(ad.rsrc, ad.boff[2], soff),
                                    buf_ld1(ad.rsrc, ad.boff[3], soff));
                if (q + 1 < T::kBq) soff += step;
            }
        }
    }
}

// 64-bit scalar tail loader: immune to int32 kBkStep * stride_k * 4 overflow when K < kBkStep.
template <class T, bool kS2>
__device__ __forceinline__ void fwd_b_tail(float4 (&sb)[T::kBq], const FwdArgs &p, int j0, int k0,
                                           int t) {
    const int k0_t = t / (T::kCols / 4);
    const int c = (t % (T::kCols / 4)) * 4;
    const size_t stride_k = kS2 ? size_t(p.HW) : size_t(p.P);
    int cn[4], cpos[4], valid = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int jq = j0 + c + u;
        if (jq < p.N) {
            const int n = fast_div(jq, p.divP);
            const int pp = jq - n * p.P;
            cn[u] = n;
            if constexpr (kS2) {
                const int oh = fast_div(pp, p.divOW);
                const int ow = pp - oh * p.OW;
                cpos[u] = 2 * oh * p.W + 2 * ow;
            } else {
                cpos[u] = pp;
            }
            valid = u + 1;
        } else {
            cn[u] = 0;
            cpos[u] = 0;
        }
    }
#pragma unroll
    for (int q = 0; q < T::kBq; ++q) {
        const int kk = k0 + k0_t + q * T::kBkStep;
        if (kk < p.K) {
            float o[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < valid) {
                    o[u] = p.B[(size_t(cn[u]) * p.K + kk) * stride_k + cpos[u]];
                } else {
                    o[u] = 0.0f;
                }
            }
            sb[q] = make_float4(o[0], o[1], o[2], o[3]);
        } else {
            sb[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <class T>
__device__ __forceinline__ void fwd_b_store(float (*bs)[T::kBpitch], const float4 (&sb)[T::kBq],
                                            int t) {
    const int k0_t = t / (T::kCols / 4);
    const int c = (t % (T::kCols / 4)) * 4;
#pragma unroll
    for (int q = 0; q < T::kBq; ++q) {
        *reinterpret_cast<float4 *>(&bs[k0_t + q * T::kBkStep][c]) = sb[q];
    }
}

template <class T, bool kFast>
__device__ __forceinline__ void write_y(const FwdArgs &p, const float (&acc)[T::kTm][T::kTn],
                                        int i0, int j0, int tx, int ty) {
    const size_t sy = size_t(p.M) * p.P;
    if constexpr (kFast) {
        const bool m_full = (i0 + T::kRows <= p.M);
#pragma unroll
        for (int h = 0; h < T::kTn / 4; ++h) {
            const int j = j0 + T::col_of(4 * h, tx);
            const int n = fast_div(j, p.divP);
            const int pp = j - n * p.P;
            float *col_base = p.Y + size_t(n) * sy + pp;
#pragma unroll
            for (int m = 0; m < T::kTm; ++m) {
                const int i = i0 + T::row_of(m, ty);
                if (!m_full && i >= p.M) continue;
                float o0 = acc[m][4 * h], o1 = acc[m][4 * h + 1], o2 = acc[m][4 * h + 2],
                      o3 = acc[m][4 * h + 3];
                if (p.bias) {
                    const float bv = p.bias[i];
                    o0 += bv;
                    o1 += bv;
                    o2 += bv;
                    o3 += bv;
                }
                st4_u4(col_base + size_t(i) * p.P, o0, o1, o2, o3);
            }
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < T::kTn / 4; ++h) {
        const int j = j0 + T::col_of(4 * h, tx);
        int cn[4], cpp[4], valid = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int jq = j + u;
            if (jq < p.N) {
                const int n = fast_div(jq, p.divP);
                cn[u] = n;
                cpp[u] = jq - n * p.P;
                valid = u + 1;
            } else {
                cn[u] = 0;
                cpp[u] = 0;
            }
        }
        if (valid == 0) continue;
        const bool contig = (valid == 4 && cn[3] == cn[0]);
#pragma unroll
        for (int m = 0; m < T::kTm; ++m) {
            const int i = i0 + T::row_of(m, ty);
            if (i >= p.M) continue;
            float o[4] = {acc[m][4 * h], acc[m][4 * h + 1], acc[m][4 * h + 2], acc[m][4 * h + 3]};
            if (p.bias) {
                const float bv = p.bias[i];
#pragma unroll
                for (int u = 0; u < 4; ++u) o[u] += bv;
            }
            if (contig) {
                st4_u4(p.Y + size_t(cn[0]) * sy + size_t(i) * p.P + cpp[0], o[0], o[1], o[2], o[3]);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= valid) break;
                    p.Y[size_t(cn[u]) * sy + size_t(i) * p.P + cpp[u]] = o[u];
                }
            }
        }
    }
}

template <class T, bool kFast, bool kS2>
__global__ __launch_bounds__(T::kT) void s9_fwd_k(FwdArgs p) {
    if (int(blockIdx.x) >= p.tn || int(blockIdx.y) >= p.tm) return;
    alignas(16) __shared__ float As[kNbuf][kBk][T::kApitch];
    alignas(16) __shared__ float Bs[kNbuf][kBk][T::kBpitch];
    const int t = threadIdx.x, tx = t % T::kTx, ty = t / T::kTx;
    const int L = int(blockIdx.y) * p.tn + int(blockIdx.x);
    const int first = L / (kGroup * p.tn) * kGroup;
    const int gs = min(kGroup, p.tm - first);
    const int r = L - first * p.tn;
    const int i0 = (first + r % gs) * T::kRows;
    const int j0 = (r / gs) * T::kCols;

    const FwdAAddr<T> aa = fwd_a_init<T>(p, i0, t);
    const FwdBAddr<kFast> ba = fwd_b_init<T, kFast, kS2>(p, j0, t);

    const int nfull = p.K / kBk;
    const bool has_tail = (!kFast) && ((p.K % kBk) != 0);
    const int kstart = (nfull > 1) ? static_cast<int>((unsigned(L) % kStagger) % nfull) : 0;
    const int stride_k = kS2 ? p.HW : p.P;

    float acc[T::kTm][T::kTn] = {};
    float4 sa[T::kAq], sb[T::kBq];
    int cur_it = kstart;
    if constexpr (kFast) {
        fwd_a_full<T>(sa, aa, cur_it * kBk);
        fwd_b_full<T, kFast, kS2>(sb, ba, cur_it * kBk, stride_k);
    } else if (nfull > 0) {
        fwd_a_full<T>(sa, aa, cur_it * kBk);
        fwd_b_full<T, kFast, kS2>(sb, ba, cur_it * kBk, stride_k);
    } else {
        fwd_a_tail<T>(sa, p.A, i0, 0, t, p.M, p.K);
        fwd_b_tail<T, kS2>(sb, p, j0, 0, t);
    }
    fwd_a_store<T>(As[0], sa, t);
    fwd_b_store<T>(Bs[0], sb, t);
    __barrier(__CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    for (int step = 1; step < nfull; ++step) {
        if (++cur_it == nfull) cur_it = 0;
        fwd_a_full<T>(sa, aa, cur_it * kBk);
        fwd_b_full<T, kFast, kS2>(sb, ba, cur_it * kBk, stride_k);
        compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur], Bs[cur],
                                                                           tx, ty);
        fwd_a_store<T>(As[cur ^ 1], sa, t);
        fwd_b_store<T>(Bs[cur ^ 1], sb, t);
        __barrier(__CLK_LOCAL_MEM_FENCE);
        cur ^= 1;
    }
    if constexpr (!kFast) {
        if (nfull > 0 && has_tail) {
            fwd_a_tail<T>(sa, p.A, i0, nfull * kBk, t, p.M, p.K);
            fwd_b_tail<T, kS2>(sb, p, j0, nfull * kBk, t);
            compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur],
                                                                               Bs[cur], tx, ty);
            fwd_a_store<T>(As[cur ^ 1], sa, t);
            fwd_b_store<T>(Bs[cur ^ 1], sb, t);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            cur ^= 1;
        }
    }
    compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur], Bs[cur], tx,
                                                                       ty);
    write_y<T, kFast>(p, acc, i0, j0, tx, ty);
}

template <class T, bool kS2>
std::string s9_fwd_refusal(const hmr_conv_desc &d) {
    std::string why = s9_common_refusal(d, !kS2, kS2);
    if (!why.empty()) return why;
    const int64_t N = d.n * d.oh * d.ow;
    const int64_t tm = ceil_div(d.k, int64_t{T::kRows});
    const int64_t tn = ceil_div(N, int64_t{T::kCols});
    if (!half_grid_ok(tn, tm, 1, T::kT)) return "grid exceeds HIP launch limits";
    return "";
}

bool ws_zero(const hmr_conv_desc &, int64_t &bytes) {
    bytes = 0;
    return true;
}

template <class T, bool kS2>
void s9_fwd_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow), P = OH * OW;
    FwdArgs p{};
    p.A = in_f32(d.weight);
    p.B = in_f32(d.x);
    p.bias = d.has_bias ? in_f32(d.bias) : nullptr;
    p.Y = out_f32(d.y);
    p.M = static_cast<int>(d.k);
    p.N = static_cast<int>(d.n) * P;
    p.K = static_cast<int>(d.c);
    p.P = P;
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.OH = OH;
    p.OW = OW;
    p.HW = p.H * p.W;
    p.divP = make_fastdiv(P);
    p.divOW = make_fastdiv(OW);
    p.nimg = static_cast<int>(d.n);
    p.tm = static_cast<int>(ceil_div(int64_t{p.M}, int64_t{T::kRows}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.N}, int64_t{T::kCols}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm), 1);
    const bool kmult = (p.K >= kBk) && (p.K % kBk == 0);
    const bool fast = kmult && (kS2 ? ((p.W % 2 == 0) && (OW % 4 == 0) && (p.N % T::kCols == 0))
                                    : ((P % 4 == 0) && (p.N % T::kCols == 0)));
    if (fast) {
        launch_x(s9_fwd_k<T, true, kS2>, grid, T::kT, stream, p);
    } else {
        launch_x(s9_fwd_k<T, false, kS2>, grid, T::kT, stream, p);
    }
}

// ---- Backward data 1x1 (c8s9_bwd, stride-1 and stride-2 TN) ---------------------------------

struct BwdArgs {
    const float *A;  // W[K][M] (K_out x C)
    const float *B;  // dY[nimg][K][P]
    float *Y;        // dX[nimg][M][H*W]
    int M, N, K;     // C, nimg * P, K_out
    int P, H, W, OH, OW, HW, s2;
    FastDiv divP, divOW;
    int nimg, tm, tn;
};

struct BwdAAddr {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff0;
};

template <class T>
__device__ __forceinline__ BwdAAddr bwd_a_init(const BwdArgs &p, int i0, int t) {
    BwdAAddr ad;
    ad.rsrc = make_rsrc(p.A, static_cast<uint32_t>(size_t(p.K) * p.M * 4));
    const int k0_t = min(t / (T::kRows / 4), p.K - 1);
    const int r = (t % (T::kRows / 4)) * 4;
    const int row_i = (i0 + r < p.M) ? (i0 + r) : max(0, p.M - 4);
    ad.voff0 = static_cast<int32_t>((size_t(k0_t) * p.M + row_i) * 4);
    return ad;
}

template <class T, bool kM4>
__device__ __forceinline__ void bwd_a_full(float4 (&sa)[T::kAq], const BwdAAddr &ad,
                                           const float *__restrict__ A, int i0, int k0, int t,
                                           int M) {
    if constexpr (kM4) {
        const int32_t step = T::kAkStep * M * 4;
        int32_t soff = k0 * M * 4;
#pragma unroll
        for (int q = 0; q < T::kAq; ++q) {
            sa[q] = buf_ld4(ad.rsrc, ad.voff0, soff);
            if (q + 1 < T::kAq) soff += step;
        }
        return;
    }
    const int k0_t = t / (T::kRows / 4);
    const int r = (t % (T::kRows / 4)) * 4;
    const int row_i = i0 + r;
#pragma unroll
    for (int q = 0; q < T::kAq; ++q) {
        const float *row = A + size_t(k0 + k0_t + q * T::kAkStep) * M;
        sa[q] = make_float4(ld_ok(row + row_i, row_i < M), ld_ok(row + row_i + 1, row_i + 1 < M),
                            ld_ok(row + row_i + 2, row_i + 2 < M),
                            ld_ok(row + row_i + 3, row_i + 3 < M));
    }
}

template <class T>
__device__ __forceinline__ void bwd_a_tail(float4 (&sa)[T::kAq], const float *__restrict__ A,
                                           int i0, int k0, int t, int M, int K) {
    const int k0_t = t / (T::kRows / 4);
    const int r = (t % (T::kRows / 4)) * 4;
    const int row_i = i0 + r;
#pragma unroll
    for (int q = 0; q < T::kAq; ++q) {
        const int kk = k0 + k0_t + q * T::kAkStep;
        if (kk < K) {
            const float *row = A + size_t(kk) * M;
            sa[q] = make_float4(ld_ok(row + row_i, row_i < M),
                                ld_ok(row + row_i + 1, row_i + 1 < M),
                                ld_ok(row + row_i + 2, row_i + 2 < M),
                                ld_ok(row + row_i + 3, row_i + 3 < M));
        } else {
            sa[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <class T>
__device__ __forceinline__ void bwd_a_store(float (*as)[T::kApitch], const float4 (&sa)[T::kAq],
                                            int t) {
    const int k0_t = t / (T::kRows / 4);
    const int r = (t % (T::kRows / 4)) * 4;
#pragma unroll
    for (int q = 0; q < T::kAq; ++q) {
        *reinterpret_cast<float4 *>(&as[k0_t + q * T::kAkStep][r]) = sa[q];
    }
}

template <class T, bool kFast>
__device__ __forceinline__ FwdBAddr<kFast> bwd_b_init(const BwdArgs &p, int j0, int t) {
    const int k0_t = min(t / (T::kCols / 4), p.K - 1);
    const int c = (t % (T::kCols / 4)) * 4;
    const int32_t k0_off = static_cast<int32_t>(size_t(k0_t) * p.P * 4);
    const uint32_t bytes = static_cast<uint32_t>(size_t(p.nimg) * p.K * p.P * 4);
    if constexpr (kFast) {
        FwdBAddr<true> ad;
        ad.rsrc = make_rsrc(p.B, bytes);
        const int j = j0 + c;
        const int n = fast_div(j, p.divP);
        const int pp = j - n * p.P;
        ad.voff0 = static_cast<int32_t>((size_t(n) * p.K * p.P + pp) * 4) + k0_off;
        return ad;
    } else {
        FwdBAddr<false> ad;
        ad.rsrc = make_rsrc(p.B, bytes);
        int cn[4], valid = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int jq = j0 + c + u;
            if (jq < p.N) {
                const int n = fast_div(jq, p.divP);
                const int pp = jq - n * p.P;
                cn[u] = n;
                ad.boff[u] = static_cast<int32_t>((size_t(n) * p.K * p.P + pp) * 4) + k0_off;
                valid = u + 1;
            } else {
                cn[u] = 0;
                ad.boff[u] = 0x7fffffff;
            }
        }
        ad.contig = (valid == 4) && (cn[3] == cn[0]);
        ad.voff0 = ad.contig ? ad.boff[0] : 0x7fffffff;
        return ad;
    }
}

template <class T>
__device__ __forceinline__ void bwd_b_tail(float4 (&sb)[T::kBq], const BwdArgs &p, int j0, int k0,
                                           int t) {
    const int k0_t = t / (T::kCols / 4);
    const int c = (t % (T::kCols / 4)) * 4;
    int cn[4], cpp[4], valid = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int jq = j0 + c + u;
        if (jq < p.N) {
            const int n = fast_div(jq, p.divP);
            cn[u] = n;
            cpp[u] = jq - n * p.P;
            valid = u + 1;
        } else {
            cn[u] = 0;
            cpp[u] = 0;
        }
    }
#pragma unroll
    for (int q = 0; q < T::kBq; ++q) {
        const int kk = k0 + k0_t + q * T::kBkStep;
        if (kk < p.K) {
            float o[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                o[u] = (u < valid) ? p.B[(size_t(cn[u]) * p.K + kk) * p.P + cpp[u]] : 0.0f;
            }
            sb[q] = make_float4(o[0], o[1], o[2], o[3]);
        } else {
            sb[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <class T, bool kFast, bool kS2>
__device__ __forceinline__ void write_dx(const BwdArgs &p, const float (&acc)[T::kTm][T::kTn],
                                         int i0, int j0, int tx, int ty) {
    const size_t sy = size_t(p.M) * p.HW;
    if constexpr (!kS2) {
        if constexpr (kFast) {
            const bool m_full = (i0 + T::kRows <= p.M);
#pragma unroll
            for (int h = 0; h < T::kTn / 4; ++h) {
                const int j = j0 + T::col_of(4 * h, tx);
                const int n = fast_div(j, p.divP);
                const int pp = j - n * p.P;
                float *col_base = p.Y + size_t(n) * sy + pp;
#pragma unroll
                for (int m = 0; m < T::kTm; ++m) {
                    const int i = i0 + T::row_of(m, ty);
                    if (!m_full && i >= p.M) continue;
                    st4_u4(col_base + size_t(i) * p.P, acc[m][4 * h], acc[m][4 * h + 1],
                           acc[m][4 * h + 2], acc[m][4 * h + 3]);
                }
            }
            return;
        }
#pragma unroll
        for (int h = 0; h < T::kTn / 4; ++h) {
            const int j = j0 + T::col_of(4 * h, tx);
            int cn[4], cpp[4], valid = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jq = j + u;
                if (jq < p.N) {
                    const int n = fast_div(jq, p.divP);
                    cn[u] = n;
                    cpp[u] = jq - n * p.P;
                    valid = u + 1;
                } else {
                    cn[u] = 0;
                    cpp[u] = 0;
                }
            }
            if (valid == 0) continue;
            const bool contig = (valid == 4 && cn[3] == cn[0]);
#pragma unroll
            for (int m = 0; m < T::kTm; ++m) {
                const int i = i0 + T::row_of(m, ty);
                if (i >= p.M) continue;
                if (contig) {
                    st4_u4(p.Y + size_t(cn[0]) * sy + size_t(i) * p.P + cpp[0], acc[m][4 * h],
                           acc[m][4 * h + 1], acc[m][4 * h + 2], acc[m][4 * h + 3]);
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u >= valid) break;
                        p.Y[size_t(cn[u]) * sy + size_t(i) * p.P + cpp[u]] = acc[m][4 * h + u];
                    }
                }
            }
        }
        return;
    }
    // Stride-2 fused 2x2 zero-filled scatter epilogue (literal 0.0f for stride-2 holes).
#pragma unroll
    for (int h = 0; h < T::kTn / 4; ++h) {
        const int j = j0 + T::col_of(4 * h, tx);
        if (j >= p.N) continue;
        const int n0 = fast_div(j, p.divP);
        const int pp0 = j - n0 * p.P;
        const int oh0 = fast_div(pp0, p.divOW);
        const int ow0 = pp0 - oh0 * p.OW;
        const bool vec_row =
            (j + 3 < p.N) && (ow0 + 3 < p.OW) && (2 * oh0 + 1 < p.H) && (2 * ow0 + 7 < p.W);
        if (vec_row) {
            const size_t base_off = size_t(n0) * sy + size_t(2 * oh0) * p.W + 2 * ow0;
#pragma unroll
            for (int m = 0; m < T::kTm; ++m) {
                const int i = i0 + T::row_of(m, ty);
                if (i >= p.M) continue;
                float *r0 = p.Y + base_off + size_t(i) * p.HW;
                float *r1 = r0 + p.W;
                st4_u4(r0, acc[m][4 * h], 0.0f, acc[m][4 * h + 1], 0.0f);
                st4_u4(r0 + 4, acc[m][4 * h + 2], 0.0f, acc[m][4 * h + 3], 0.0f);
                st4_u4(r1, 0.0f, 0.0f, 0.0f, 0.0f);
                st4_u4(r1 + 4, 0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jq = j + u;
                if (jq >= p.N) break;
                const int n = fast_div(jq, p.divP);
                const int pp = jq - n * p.P;
                const int oh = fast_div(pp, p.divOW);
                const int ow = pp - oh * p.OW;
                const int r = 2 * oh, c = 2 * ow;
#pragma unroll
                for (int m = 0; m < T::kTm; ++m) {
                    const int i = i0 + T::row_of(m, ty);
                    if (i >= p.M) continue;
                    float *row = p.Y + size_t(n) * sy + size_t(i) * p.HW + size_t(r) * p.W;
                    row[c] = acc[m][4 * h + u];
                    if (c + 1 < p.W) row[c + 1] = 0.0f;
                    if (r + 1 < p.H) {
                        row[p.W + c] = 0.0f;
                        if (c + 1 < p.W) row[p.W + c + 1] = 0.0f;
                    }
                }
            }
        }
    }
}

template <class T, bool kFast, bool kS2>
__global__ __launch_bounds__(T::kT) void s9_bwd_k(BwdArgs p) {
    if (int(blockIdx.x) >= p.tn || int(blockIdx.y) >= p.tm) return;
    alignas(16) __shared__ float As[kNbuf][kBk][T::kApitch];
    alignas(16) __shared__ float Bs[kNbuf][kBk][T::kBpitch];
    const int t = threadIdx.x, tx = t % T::kTx, ty = t / T::kTx;
    const int L = int(blockIdx.y) * p.tn + int(blockIdx.x);
    const int first = L / (kGroup * p.tn) * kGroup;
    const int gs = min(kGroup, p.tm - first);
    const int r = L - first * p.tn;
    const int i0 = (first + r % gs) * T::kRows;
    const int j0 = (r / gs) * T::kCols;

    const BwdAAddr aa = bwd_a_init<T>(p, i0, t);
    const FwdBAddr<kFast> ba = bwd_b_init<T, kFast>(p, j0, t);

    const int nfull = p.K / kBk;

    float acc[T::kTm][T::kTn] = {};
    float4 sa[T::kAq], sb[T::kBq];
    if constexpr (kFast) {
        bwd_a_full<T, kFast>(sa, aa, p.A, i0, 0, t, p.M);
        fwd_b_full<T, kFast, false>(sb, ba, 0, p.P);
    } else {
        if (nfull > 0) {
            bwd_a_full<T, kFast>(sa, aa, p.A, i0, 0, t, p.M);
            fwd_b_full<T, kFast, false>(sb, ba, 0, p.P);
        } else {
            bwd_a_tail<T>(sa, p.A, i0, 0, t, p.M, p.K);
            bwd_b_tail<T>(sb, p, j0, 0, t);
        }
    }
    bwd_a_store<T>(As[0], sa, t);
    fwd_b_store<T>(Bs[0], sb, t);
    __barrier(__CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    for (int step = 1; step < nfull; ++step) {
        bwd_a_full<T, kFast>(sa, aa, p.A, i0, step * kBk, t, p.M);
        fwd_b_full<T, kFast, false>(sb, ba, step * kBk, p.P);
        compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur], Bs[cur],
                                                                           tx, ty);
        bwd_a_store<T>(As[cur ^ 1], sa, t);
        fwd_b_store<T>(Bs[cur ^ 1], sb, t);
        __barrier(__CLK_LOCAL_MEM_FENCE);
        cur ^= 1;
    }
    if constexpr (!kFast) {
        if (nfull > 0 && (p.K % kBk) != 0) {
            bwd_a_tail<T>(sa, p.A, i0, nfull * kBk, t, p.M, p.K);
            bwd_b_tail<T>(sb, p, j0, nfull * kBk, t);
            compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur],
                                                                               Bs[cur], tx, ty);
            bwd_a_store<T>(As[cur ^ 1], sa, t);
            fwd_b_store<T>(Bs[cur ^ 1], sb, t);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            cur ^= 1;
        }
    }
    compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur], Bs[cur], tx,
                                                                       ty);
    write_dx<T, kFast, kS2>(p, acc, i0, j0, tx, ty);
}

template <class T>
std::string s9_bwd_refusal(const hmr_conv_desc &d) {
    std::string why = s9_common_refusal(d, true, true);
    if (!why.empty()) return why;
    const int64_t N = d.n * d.oh * d.ow;
    const int64_t tm = ceil_div(d.c, int64_t{T::kRows});
    const int64_t tn = ceil_div(N, int64_t{T::kCols});
    if (!half_grid_ok(tn, tm, 1, T::kT)) return "grid exceeds HIP launch limits";
    return "";
}

template <class T>
void s9_bwd_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow), P = OH * OW;
    BwdArgs p{};
    p.A = in_f32(d.weight);
    p.B = in_f32(d.y);
    p.Y = out_f32(d.x);
    p.M = static_cast<int>(d.c);
    p.N = static_cast<int>(d.n) * P;
    p.K = static_cast<int>(d.k);
    p.P = P;
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.OH = OH;
    p.OW = OW;
    p.HW = p.H * p.W;
    p.s2 = (d.stride[0] == 2) ? 1 : 0;
    p.divP = make_fastdiv(P);
    p.divOW = make_fastdiv(OW);
    p.nimg = static_cast<int>(d.n);
    p.tm = static_cast<int>(ceil_div(int64_t{p.M}, int64_t{T::kRows}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.N}, int64_t{T::kCols}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm), 1);
    const bool fast =
        (p.K >= kBk) && (p.K % kBk == 0) && (p.M % 4 == 0) && (P % 4 == 0) && (p.N % T::kCols == 0);
    if (p.s2) {
        if (fast) launch_x(s9_bwd_k<T, true, true>, grid, T::kT, stream, p);
        else launch_x(s9_bwd_k<T, false, true>, grid, T::kT, stream, p);
    } else {
        if (fast) launch_x(s9_bwd_k<T, true, false>, grid, T::kT, stream, p);
        else launch_x(s9_bwd_k<T, false, false>, grid, T::kT, stream, p);
    }
}

// ---- Backward weight 1x1 (c8s9_wrw, stride-1 and stride-2 NT + split-K reduce) --------------

struct WrwArgs {
    const float *A;  // dY[nimg][M][P]
    const float *B;  // X[nimg][N][HW]
    float *Y;        // dW[M][N]
    float *ws;       // [S][M][N] when S > 1
    int M, N;        // K_out, C
    int Ktot;        // nimg * P
    int P, H, W, OH, OW, HW;
    FastDiv divP, divOW;
    int nimg, S, tm, tn, ntiles;
};

__global__ __launch_bounds__(256) void s9_wrw_reduce_v4(const float *__restrict__ ws,
                                                        float *__restrict__ Y, size_t n4, int S) {
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < n4; e += size_t(gridDim.x) * 256) {
        f32x4 s = ld4_u4(ws + e * 4);
        for (int z = 1; z < S; ++z) {
            f32x4 v = ld4_u4(ws + (size_t(z) * n4 + e) * 4);
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
        }
        st4_u4(Y + e * 4, s[0], s[1], s[2], s[3]);
    }
}

__global__ __launch_bounds__(256) void s9_wrw_reduce_s1(const float *__restrict__ ws,
                                                        float *__restrict__ Y, size_t n, int S) {
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < n; e += size_t(gridDim.x) * 256) {
        float s = ws[e];
        for (int z = 1; z < S; ++z) s += ws[size_t(z) * n + e];
        Y[e] = s;
    }
}

template <bool kFast>
struct WrwAAddr {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff[4];
};

template <class T, bool kFast>
__device__ __forceinline__ WrwAAddr<kFast> wrw_a_init(const WrwArgs &p, int i0, int t) {
    WrwAAddr<kFast> ad;
    ad.rsrc = make_rsrc(p.A, static_cast<uint32_t>(size_t(p.nimg) * p.M * p.P * 4));
    int r, c;
    T::a_xcoord(t, r, c);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        // Clamp OOB rows to M - 1: OOB rows of As never affect in-bounds acc[m][n], and clamping
        // eliminates 0x7fffffff + offset signed overflow / 32-bit wraparound near 2 GiB.
        const int rr = min(i0 + r + u, p.M - 1);
        const uint32_t row_b = static_cast<uint32_t>(size_t(rr) * p.P * 4);
        // R188: tail-column threads may point past INT_MAX; they are masked before any load.
        ad.voff[u] = static_cast<int32_t>(row_b + uint32_t(c * 4));
    }
    return ad;
}

template <bool kFast, bool kS2>
struct WrwBAddr;
template <bool kFast>
struct WrwBAddr<kFast, false> {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff[4];
};
template <bool kFast>
struct WrwBAddr<kFast, true> {
    __amdgpu_buffer_rsrc_t rsrc;
    int32_t voff_s2[4];
    int c;
};

template <class T, bool kFast, bool kS2>
__device__ __forceinline__ WrwBAddr<kFast, kS2> wrw_b_init(const WrwArgs &p, int j0, int t) {
    WrwBAddr<kFast, kS2> ad;
    ad.rsrc = make_rsrc(p.B, static_cast<uint32_t>(size_t(p.nimg) * p.N * p.HW * 4));
    int r, c;
    T::b_xcoord(t, r, c);
    if constexpr (kS2) ad.c = c;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int cc = min(j0 + r + u, p.N - 1);
        // R188: unsigned, like the cold-path offsets; tail-column threads may point past INT_MAX
        // and are masked before any load.
        const uint32_t row_b = static_cast<uint32_t>(size_t(cc) * p.HW * 4);
        if constexpr (kS2) {
            ad.voff_s2[u] = static_cast<int32_t>(row_b + uint32_t(2 * c * 4));
        } else {
            ad.voff[u] = static_cast<int32_t>(row_b + uint32_t(c * 4));
        }
    }
    return ad;
}

template <int kW>
__device__ __forceinline__ void wrw_load_contig(__amdgpu_buffer_rsrc_t rsrc,
                                                const int32_t (&voff)[4], int32_t soff,
                                                float4 (&out)[kW]) {
    if constexpr (kW == 2) {
        float2 r0 = buf_ld2(rsrc, voff[0], soff);
        float2 r1 = buf_ld2(rsrc, voff[1], soff);
        float2 r2 = buf_ld2(rsrc, voff[2], soff);
        float2 r3 = buf_ld2(rsrc, voff[3], soff);
        out[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        out[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
    } else if constexpr (kW == 4) {
        float4 r0 = buf_ld4(rsrc, voff[0], soff);
        float4 r1 = buf_ld4(rsrc, voff[1], soff);
        float4 r2 = buf_ld4(rsrc, voff[2], soff);
        float4 r3 = buf_ld4(rsrc, voff[3], soff);
        out[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        out[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
        out[2] = make_float4(r0.z, r1.z, r2.z, r3.z);
        out[3] = make_float4(r0.w, r1.w, r2.w, r3.w);
    } else {
        static_assert(kW == 8, "kW must be 2, 4, or 8");
        const int32_t soff1 = soff + 16;
        float4 r0a = buf_ld4(rsrc, voff[0], soff), r1a = buf_ld4(rsrc, voff[1], soff);
        float4 r2a = buf_ld4(rsrc, voff[2], soff), r3a = buf_ld4(rsrc, voff[3], soff);
        float4 r0b = buf_ld4(rsrc, voff[0], soff1), r1b = buf_ld4(rsrc, voff[1], soff1);
        float4 r2b = buf_ld4(rsrc, voff[2], soff1), r3b = buf_ld4(rsrc, voff[3], soff1);
        out[0] = make_float4(r0a.x, r1a.x, r2a.x, r3a.x);
        out[1] = make_float4(r0a.y, r1a.y, r2a.y, r3a.y);
        out[2] = make_float4(r0a.z, r1a.z, r2a.z, r3a.z);
        out[3] = make_float4(r0a.w, r1a.w, r2a.w, r3a.w);
        out[4] = make_float4(r0b.x, r1b.x, r2b.x, r3b.x);
        out[5] = make_float4(r0b.y, r1b.y, r2b.y, r3b.y);
        out[6] = make_float4(r0b.z, r1b.z, r2b.z, r3b.z);
        out[7] = make_float4(r0b.w, r1b.w, r2b.w, r3b.w);
    }
}

template <int kW>
__device__ __forceinline__ void wrw_load_s2_fast(__amdgpu_buffer_rsrc_t rsrc,
                                                 const int32_t (&voff_s2)[4], int c,
                                                 const WrwArgs &p, int img0, int pp0,
                                                 float4 (&sb)[kW]) {
    const int oh0 = fast_div(pp0, p.divOW);
    const int ow0 = pp0 - oh0 * p.OW;
    const int32_t soff =
        static_cast<int32_t>((size_t(img0) * p.N * p.HW + size_t(2 * oh0) * p.W + 2 * ow0) * 4);
    const int32_t row_wrap = static_cast<int32_t>((2 * p.W - 2 * p.OW) * 4);
    if constexpr (kW == 2) {
        const int32_t wrap = (ow0 + c >= p.OW) ? row_wrap : 0;
        float4 r0 = buf_ld4(rsrc, voff_s2[0] + wrap, soff);
        float4 r1 = buf_ld4(rsrc, voff_s2[1] + wrap, soff);
        float4 r2 = buf_ld4(rsrc, voff_s2[2] + wrap, soff);
        float4 r3 = buf_ld4(rsrc, voff_s2[3] + wrap, soff);
        sb[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        sb[1] = make_float4(r0.z, r1.z, r2.z, r3.z);
    } else if constexpr (kW == 4) {
        const int32_t wrap = (ow0 + c >= p.OW) ? row_wrap : 0;
        float4 r0a = buf_ld4(rsrc, voff_s2[0] + wrap, soff);
        float4 r0b = buf_ld4(rsrc, voff_s2[0] + wrap + 16, soff);
        float4 r1a = buf_ld4(rsrc, voff_s2[1] + wrap, soff);
        float4 r1b = buf_ld4(rsrc, voff_s2[1] + wrap + 16, soff);
        float4 r2a = buf_ld4(rsrc, voff_s2[2] + wrap, soff);
        float4 r2b = buf_ld4(rsrc, voff_s2[2] + wrap + 16, soff);
        float4 r3a = buf_ld4(rsrc, voff_s2[3] + wrap, soff);
        float4 r3b = buf_ld4(rsrc, voff_s2[3] + wrap + 16, soff);
        sb[0] = make_float4(r0a.x, r1a.x, r2a.x, r3a.x);
        sb[1] = make_float4(r0a.z, r1a.z, r2a.z, r3a.z);
        sb[2] = make_float4(r0b.x, r1b.x, r2b.x, r3b.x);
        sb[3] = make_float4(r0b.z, r1b.z, r2b.z, r3b.z);
    } else {
        static_assert(kW == 8, "kW must be 2, 4, or 8");
        const int32_t wrap0 = (ow0 + c >= p.OW) ? row_wrap : 0;
        const int32_t wrap1 = (ow0 + c + 4 >= p.OW) ? row_wrap : 0;
        float4 r0a = buf_ld4(rsrc, voff_s2[0] + wrap0, soff);
        float4 r0b = buf_ld4(rsrc, voff_s2[0] + wrap0 + 16, soff);
        float4 r1a = buf_ld4(rsrc, voff_s2[1] + wrap0, soff);
        float4 r1b = buf_ld4(rsrc, voff_s2[1] + wrap0 + 16, soff);
        float4 r2a = buf_ld4(rsrc, voff_s2[2] + wrap0, soff);
        float4 r2b = buf_ld4(rsrc, voff_s2[2] + wrap0 + 16, soff);
        float4 r3a = buf_ld4(rsrc, voff_s2[3] + wrap0, soff);
        float4 r3b = buf_ld4(rsrc, voff_s2[3] + wrap0 + 16, soff);
        sb[0] = make_float4(r0a.x, r1a.x, r2a.x, r3a.x);
        sb[1] = make_float4(r0a.z, r1a.z, r2a.z, r3a.z);
        sb[2] = make_float4(r0b.x, r1b.x, r2b.x, r3b.x);
        sb[3] = make_float4(r0b.z, r1b.z, r2b.z, r3b.z);
        float4 s0a = buf_ld4(rsrc, voff_s2[0] + wrap1 + 32, soff);
        float4 s0b = buf_ld4(rsrc, voff_s2[0] + wrap1 + 48, soff);
        float4 s1a = buf_ld4(rsrc, voff_s2[1] + wrap1 + 32, soff);
        float4 s1b = buf_ld4(rsrc, voff_s2[1] + wrap1 + 48, soff);
        float4 s2a = buf_ld4(rsrc, voff_s2[2] + wrap1 + 32, soff);
        float4 s2b = buf_ld4(rsrc, voff_s2[2] + wrap1 + 48, soff);
        float4 s3a = buf_ld4(rsrc, voff_s2[3] + wrap1 + 32, soff);
        float4 s3b = buf_ld4(rsrc, voff_s2[3] + wrap1 + 48, soff);
        sb[4] = make_float4(s0a.x, s1a.x, s2a.x, s3a.x);
        sb[5] = make_float4(s0a.z, s1a.z, s2a.z, s3a.z);
        sb[6] = make_float4(s0b.x, s1b.x, s2b.x, s3b.x);
        sb[7] = make_float4(s0b.z, s1b.z, s2b.z, s3b.z);
    }
}

template <class T, bool kFast>
__device__ __forceinline__ void wrw_load_a(float4 (&sa)[T::kAq], const WrwAAddr<kFast> &ad,
                                           const WrwArgs &p, int k0, int img0, int pp0, int t) {
    if constexpr (kFast) {
        const int32_t soff = static_cast<int32_t>((size_t(img0) * p.M * p.P + pp0) * 4);
        wrw_load_contig<T::kAw>(ad.rsrc, ad.voff, soff, sa);
        return;
    } else {
        if (pp0 + kBk <= p.P && k0 + kBk <= p.Ktot) {
            const int32_t soff = static_cast<int32_t>((size_t(img0) * p.M * p.P + pp0) * 4);
            wrw_load_contig<T::kAw>(ad.rsrc, ad.voff, soff, sa);
            return;
        }
        int r, c;
        T::a_xcoord(t, r, c);
        const uint32_t c_bytes = static_cast<uint32_t>(c * 4);
#pragma unroll
        for (int d = 0; d < T::kAw; ++d) {
            const int kk = k0 + c + d;
            if (kk < p.Ktot) {
                const int img = fast_div(kk, p.divP);
                const int pp = kk - img * p.P;
                const uint32_t k_off = static_cast<uint32_t>((size_t(img) * p.M * p.P + pp) * 4);
                const uint32_t delta = k_off - c_bytes;
                sa[d] = make_float4(
                    buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[0]) + delta), 0),
                    buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[1]) + delta), 0),
                    buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[2]) + delta), 0),
                    buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[3]) + delta), 0));
            } else {
                sa[d] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}

template <class T, bool kFast, bool kS2>
__device__ __forceinline__ void wrw_load_b(float4 (&sb)[T::kBq], const WrwBAddr<kFast, kS2> &ad,
                                           const WrwArgs &p, int k0, int img0, int pp0, int t) {
    if constexpr (!kS2) {
        if constexpr (kFast) {
            const int32_t soff = static_cast<int32_t>((size_t(img0) * p.N * p.P + pp0) * 4);
            wrw_load_contig<T::kBw>(ad.rsrc, ad.voff, soff, sb);
            return;
        } else {
            if (pp0 + kBk <= p.P && k0 + kBk <= p.Ktot) {
                const int32_t soff = static_cast<int32_t>((size_t(img0) * p.N * p.P + pp0) * 4);
                wrw_load_contig<T::kBw>(ad.rsrc, ad.voff, soff, sb);
                return;
            }
            int r, c;
            T::b_xcoord(t, r, c);
            const uint32_t c_bytes = static_cast<uint32_t>(c * 4);
#pragma unroll
            for (int d = 0; d < T::kBw; ++d) {
                const int kk = k0 + c + d;
                if (kk < p.Ktot) {
                    const int img = fast_div(kk, p.divP);
                    const int pp = kk - img * p.P;
                    const uint32_t k_off =
                        static_cast<uint32_t>((size_t(img) * p.N * p.P + pp) * 4);
                    const uint32_t delta = k_off - c_bytes;
                    sb[d] = make_float4(
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[0]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[1]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[2]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff[3]) + delta), 0));
                } else {
                    sb[d] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
    } else {
        if constexpr (kFast) {
            wrw_load_s2_fast<T::kBw>(ad.rsrc, ad.voff_s2, ad.c, p, img0, pp0, sb);
            return;
        } else {
            if ((p.W % 2 == 0) && (p.OW % 4 == 0) && (p.OW >= kBk) && pp0 + kBk <= p.P &&
                k0 + kBk <= p.Ktot) {
                wrw_load_s2_fast<T::kBw>(ad.rsrc, ad.voff_s2, ad.c, p, img0, pp0, sb);
                return;
            }
            const uint32_t c_bytes = static_cast<uint32_t>(2 * ad.c * 4);
#pragma unroll
            for (int d = 0; d < T::kBw; ++d) {
                const int kk = k0 + ad.c + d;
                if (kk < p.Ktot) {
                    const int img = fast_div(kk, p.divP);
                    const int pp = kk - img * p.P;
                    const int oh = fast_div(pp, p.divOW);
                    const int ow = pp - oh * p.OW;
                    const uint32_t k_off = static_cast<uint32_t>(
                        (size_t(img) * p.N * p.HW + size_t(2 * oh) * p.W + 2 * ow) * 4);
                    const uint32_t delta = k_off - c_bytes;
                    sb[d] = make_float4(
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff_s2[0]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff_s2[1]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff_s2[2]) + delta), 0),
                        buf_ld1(ad.rsrc, static_cast<int32_t>(uint32_t(ad.voff_s2[3]) + delta), 0));
                } else {
                    sb[d] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
    }
}

template <class T>
__device__ __forceinline__ void wrw_a_store(float (*as)[T::kApitch], const float4 (&sa)[T::kAq],
                                            int t) {
    int r, c;
    T::a_xcoord(t, r, c);
#pragma unroll
    for (int u = 0; u < T::kAw; ++u) *reinterpret_cast<float4 *>(&as[c + u][r]) = sa[u];
}

template <class T>
__device__ __forceinline__ void wrw_b_store(float (*bs)[T::kBpitch], const float4 (&sb)[T::kBq],
                                            int t) {
    int r, c;
    T::b_xcoord(t, r, c);
#pragma unroll
    for (int u = 0; u < T::kBw; ++u) *reinterpret_cast<float4 *>(&bs[c + u][r]) = sb[u];
}

template <class T>
__device__ __forceinline__ void write_dw(const WrwArgs &p, const float (&acc)[T::kTm][T::kTn],
                                         int i0, int j0, int s, int tx, int ty) {
    float *dst_base = (p.S == 1) ? p.Y : (p.ws + size_t(s) * p.M * p.N);
    if (i0 + T::kRows <= p.M && j0 + T::kCols <= p.N && p.N % 4 == 0) {
#pragma unroll
        for (int m = 0; m < T::kTm; ++m) {
            float *row = dst_base + size_t(i0 + T::row_of(m, ty)) * p.N;
#pragma unroll
            for (int h = 0; h < T::kTn / 4; ++h) {
                st4_u4(row + j0 + T::col_of(4 * h, tx), acc[m][4 * h], acc[m][4 * h + 1],
                       acc[m][4 * h + 2], acc[m][4 * h + 3]);
            }
        }
        return;
    }
#pragma unroll
    for (int m = 0; m < T::kTm; ++m) {
        const int i = i0 + T::row_of(m, ty);
        if (i >= p.M) continue;
        float *row = dst_base + size_t(i) * p.N;
#pragma unroll
        for (int n = 0; n < T::kTn; ++n) {
            const int j = j0 + T::col_of(n, tx);
            if (j < p.N) row[j] = acc[m][n];
        }
    }
}

template <class T, bool kFast, bool kS2>
__global__ __launch_bounds__(T::kT) void s9_wrw_k(WrwArgs p) {
    if (int(blockIdx.x) >= p.tn || int(blockIdx.y) >= p.tm || int(blockIdx.z) >= p.S) return;
    alignas(16) __shared__ float As[kNbuf][kBk][T::kApitch];
    alignas(16) __shared__ float Bs[kNbuf][kBk][T::kBpitch];
    const int t = threadIdx.x, tx = t % T::kTx, ty = t / T::kTx;
    const int s = int(blockIdx.z);
    const int L = int(blockIdx.y) * p.tn + int(blockIdx.x);
    const int first = L / (kGroup * p.tn) * kGroup;
    const int gs = min(kGroup, p.tm - first);
    const int r = L - first * p.tn;
    const int i0 = (first + r % gs) * T::kRows;
    const int j0 = (r / gs) * T::kCols;

    const int t0 = static_cast<int>((int64_t(s) * p.ntiles) / p.S);
    const int t1 = static_cast<int>((int64_t(s + 1) * p.ntiles) / p.S);
    const int nslice = t1 - t0;

    float acc[T::kTm][T::kTn] = {};
    if (nslice > 0) {
        const WrwAAddr<kFast> aa = wrw_a_init<T, kFast>(p, i0, t);
        const WrwBAddr<kFast, kS2> ba = wrw_b_init<T, kFast, kS2>(p, j0, t);
        const int kstart =
            (nslice > 1) ? static_cast<int>((unsigned(L + s * 5) % kStagger) % nslice) : 0;
        float4 sa[T::kAq], sb[T::kBq];
        int cur_off = kstart;
        {
            const int k0 = (t0 + cur_off) * kBk;
            const int img0 = fast_div(k0, p.divP);
            const int pp0 = k0 - img0 * p.P;
            wrw_load_a<T, kFast>(sa, aa, p, k0, img0, pp0, t);
            wrw_load_b<T, kFast, kS2>(sb, ba, p, k0, img0, pp0, t);
        }
        wrw_a_store<T>(As[0], sa, t);
        wrw_b_store<T>(Bs[0], sb, t);
        __barrier(__CLK_LOCAL_MEM_FENCE);
        int cur = 0;
        for (int step = 1; step < nslice; ++step) {
            if (++cur_off == nslice) cur_off = 0;
            const int k0 = (t0 + cur_off) * kBk;
            const int img0 = fast_div(k0, p.divP);
            const int pp0 = k0 - img0 * p.P;
            wrw_load_a<T, kFast>(sa, aa, p, k0, img0, pp0, t);
            wrw_load_b<T, kFast, kS2>(sb, ba, p, k0, img0, pp0, t);
            compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur],
                                                                               Bs[cur], tx, ty);
            wrw_a_store<T>(As[cur ^ 1], sa, t);
            wrw_b_store<T>(Bs[cur ^ 1], sb, t);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            cur ^= 1;
        }
        compute_s9<T::kTm, T::kTn, T::kTx, T::kTy, T::kApitch, T::kBpitch>(acc, As[cur], Bs[cur],
                                                                           tx, ty);
    }
    write_dw<T>(p, acc, i0, j0, s, tx, ty);
}

template <class T, const char *Name>
std::string s9_wrw_refusal(const hmr_conv_desc &d) {
    std::string why = s9_common_refusal(d, true, true);
    if (!why.empty()) return why;
    const int64_t S = f32_conv_split(d, Name);
    const int64_t tm = ceil_div(d.k, int64_t{T::kRows});
    const int64_t tn = ceil_div(d.c, int64_t{T::kCols});
    if (!half_grid_ok(tn, tm, S, T::kT)) return "grid exceeds HIP launch limits";
    return "";
}

template <const char *Name>
bool s9_wrw_ws(const hmr_conv_desc &d, int64_t &bytes) {
    const int64_t S = f32_conv_split(d, Name);
    if (S <= 1) {
        bytes = 0;
        return true;
    }
    int64_t el = 0;
    if (!checked_mul(S, d.k, el) || !checked_mul(el, d.c, el) || !checked_mul(el, int64_t{4}, el)) {
        return false;
    }
    bytes = align256(el);
    return bytes >= el;
}

template <class T, const char *Name>
void s9_wrw_launch(const hmr_conv_desc &d, void *ws, hipStream_t stream) {
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow), P = OH * OW;
    const int S = static_cast<int>(f32_conv_split(d, Name));
    WrwArgs p{};
    p.A = in_f32(d.y);
    p.B = in_f32(d.x);
    p.Y = out_f32(d.weight);
    p.ws = out_f32(ws);
    p.M = static_cast<int>(d.k);
    p.N = static_cast<int>(d.c);
    p.Ktot = static_cast<int>(d.n) * P;
    p.P = P;
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.OH = OH;
    p.OW = OW;
    p.HW = p.H * p.W;
    p.divP = make_fastdiv(P);
    p.divOW = make_fastdiv(OW);
    p.nimg = static_cast<int>(d.n);
    p.S = S;
    p.tm = static_cast<int>(ceil_div(int64_t{p.M}, int64_t{T::kRows}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.N}, int64_t{T::kCols}));
    p.ntiles = static_cast<int>(ceil_div(int64_t{p.Ktot}, int64_t{kBk}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm),
                    static_cast<unsigned>(S));
    const bool s2 = (d.stride[0] == 2);
    const bool fast_s1 = (!s2) && (P % kBk == 0);
    const bool fast_s2 = s2 && (p.W % 2 == 0) && (OW % 4 == 0) && (OW >= kBk) && (P % kBk == 0);
    if (s2) {
        if (fast_s2) launch_x(s9_wrw_k<T, true, true>, grid, T::kT, stream, p);
        else launch_x(s9_wrw_k<T, false, true>, grid, T::kT, stream, p);
    } else {
        if (fast_s1) launch_x(s9_wrw_k<T, true, false>, grid, T::kT, stream, p);
        else launch_x(s9_wrw_k<T, false, false>, grid, T::kT, stream, p);
    }
    if (S > 1) {
        const size_t tot = size_t(p.M) * p.N;
        if (tot % 4 == 0) {
            const size_t n4 = tot / 4;
            const unsigned g1 = static_cast<unsigned>(std::min<size_t>((n4 + 255) / 256, 4096));
            launch_x(s9_wrw_reduce_v4, dim3(g1), 256, stream, p.ws, p.Y, n4, S);
        } else {
            const unsigned g1 = static_cast<unsigned>(std::min<size_t>((tot + 255) / 256, 4096));
            launch_x(s9_wrw_reduce_s1, dim3(g1), 256, stream, p.ws, p.Y, tot, S);
        }
    }
}

constexpr char kWrw64x256[] = "c8s9_wrw:w:64x256";
constexpr char kWrw128x128[] = "c8s9_wrw:w:128x128";
constexpr char kWrw256x64[] = "c8s9_wrw:w:256x64";
constexpr char kWrw256x128[] = "c8s9_wrw:w:256x128";

}  // namespace

const HalfConvPath *f32_s9_paths() {
    static const HalfConvPath table[] = {
        {"c8s9:f:64x256", HMR_CONV_FORWARD, &s9_fwd_refusal<Tile64x256, false>, &ws_zero,
         &s9_fwd_launch<Tile64x256, false>},
        {"c8s9:f:128x128", HMR_CONV_FORWARD, &s9_fwd_refusal<Tile128x128, false>, &ws_zero,
         &s9_fwd_launch<Tile128x128, false>},
        {"c8s9:f:256x128", HMR_CONV_FORWARD, &s9_fwd_refusal<Tile256x128, false>, &ws_zero,
         &s9_fwd_launch<Tile256x128, false>},
        {"c8s9_fwds2:f:128x128.S", HMR_CONV_FORWARD, &s9_fwd_refusal<Tile128x128, true>, &ws_zero,
         &s9_fwd_launch<Tile128x128, true>},
        {"c8s9_fwds2:f:256x128.S", HMR_CONV_FORWARD, &s9_fwd_refusal<Tile256x128, true>, &ws_zero,
         &s9_fwd_launch<Tile256x128, true>},
        {"c8s9_bwd:b:64x256", HMR_CONV_BACKWARD_DATA, &s9_bwd_refusal<Tile64x256>, &ws_zero,
         &s9_bwd_launch<Tile64x256>},
        {"c8s9_bwd:b:128x128", HMR_CONV_BACKWARD_DATA, &s9_bwd_refusal<Tile128x128>, &ws_zero,
         &s9_bwd_launch<Tile128x128>},
        {kWrw64x256, HMR_CONV_BACKWARD_WEIGHT, &s9_wrw_refusal<Tile64x256, kWrw64x256>,
         &s9_wrw_ws<kWrw64x256>, &s9_wrw_launch<Tile64x256, kWrw64x256>},
        {kWrw128x128, HMR_CONV_BACKWARD_WEIGHT, &s9_wrw_refusal<Tile128x128, kWrw128x128>,
         &s9_wrw_ws<kWrw128x128>, &s9_wrw_launch<Tile128x128, kWrw128x128>},
        {kWrw256x64, HMR_CONV_BACKWARD_WEIGHT, &s9_wrw_refusal<Tile256x64, kWrw256x64>,
         &s9_wrw_ws<kWrw256x64>, &s9_wrw_launch<Tile256x64, kWrw256x64>},
        {kWrw256x128, HMR_CONV_BACKWARD_WEIGHT, &s9_wrw_refusal<Tile256x128, kWrw256x128>,
         &s9_wrw_ws<kWrw256x128>, &s9_wrw_launch<Tile256x128, kWrw256x128>},
    };
    static_assert(sizeof(table) / sizeof(table[0]) == kF32S9Paths, "f32 s9 path count");
    return table;
}

}  // namespace hmr
