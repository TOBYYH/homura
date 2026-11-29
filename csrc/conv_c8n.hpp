// Shared F32 VALU GEMM core for direct convolutions (c8n, c8i, c8w in M4 step 9) and
// batched Winograd GEMMs (c8n x:/z: in M4 step 10). Ported from rocm-exp conv/c8_common.hpp
// and conv/c8n.hip (direct subset).
#pragma once

#include <cstdint>

#include "conv_h.hpp"

namespace hmr {
namespace conv_c8 {

using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ f32x4 ld4_u4(const float *p) {
    f32x4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void st4_u4(float *p, float a, float b, float c, float d) {
    const f32x4 v = {a, b, c, d};
    __builtin_memcpy(p, &v, sizeof(v));
}

template <int BM_, int BN_, int TM_, int TN_, int KB_>
struct Cfg {
    static constexpr int BM = BM_, BN = BN_, TM = TM_, TN = TN_, KB = KB_;
    static constexpr int TX = BN / TN, TY = BM / TM, T = TX * TY;
    static constexpr int AP = BM + 4, BP = BN + 4;
    static constexpr int AQ = BM * KB / 4 / T, BQ = KB * BN / 4 / T;
    static_assert(TM % 4 == 0 && TN % 4 == 0, "register tile in float4 chunks");
    static_assert(BM * KB % (4 * T) == 0 && KB * BN % (4 * T) == 0, "tiles must divide");
    static_assert(T <= 1024 && T >= 32, "block size");
};

__device__ __forceinline__ float4 ld4(const float *p, int cnt) {
    if (cnt >= 4) {
        const f32x4 v = ld4_u4(p);
        return make_float4(v[0], v[1], v[2], v[3]);
    }
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (cnt > 0) r.x = p[0];
    if (cnt > 1) r.y = p[1];
    if (cnt > 2) r.z = p[2];
    return r;
}

template <class C>
struct Stage {
    float4 a[C::AQ], b[C::BQ];
};

template <class C>
__device__ __forceinline__ void compute(float (&acc)[C::TM][C::TN], const float (*as)[C::AP],
                                        const float (*bs)[C::BP], int tx, int ty) {
#pragma unroll
    for (int kk = 0; kk < C::KB; ++kk) {
        alignas(16) float a[C::TM];
        alignas(16) float b[C::TN];
#pragma unroll
        for (int h = 0; h < C::TM / 4; ++h) {
            *reinterpret_cast<float4 *>(&a[4 * h]) =
                *reinterpret_cast<const float4 *>(&as[kk][h * 4 * C::TY + ty * 4]);
        }
#pragma unroll
        for (int h = 0; h < C::TN / 4; ++h) {
            *reinterpret_cast<float4 *>(&b[4 * h]) =
                *reinterpret_cast<const float4 *>(&bs[kk][h * 4 * C::TX + tx * 4]);
        }
#pragma unroll
        for (int m = 0; m < C::TM; ++m) {
#pragma unroll
            for (int n = 0; n < C::TN; ++n) acc[m][n] = __builtin_fmaf(a[m], b[n], acc[m][n]);
        }
    }
}

enum Dir { FWD = 0, BWD = 1, WRW = 2 };

struct C8nParams {
    const float *a;     // A operand (fwd / bwd: W; wrw: dY)
    const float *b;     // B operand (fwd: X or Xs; bwd: dY; wrw: X or Xs)
    const float *bias;  // fwd only, may be null
    float *y;           // output
    float *ws;          // split partials
    int M, N, K;        // GEMM rows, columns, reduction length per image
    int lda, ldb;
    int64_t sa, sb, sy;
    int nimg, S, tn, tm, tiles;
    int P;
    int s2, OW, H, W;
    // Batched wrw (qn > 1, used by Step 10 Winograd z:).
    int qn;
    int64_t qa, qb;
};

template <int DIR>
__device__ __forceinline__ void c8n_put(const C8nParams &p, int n, int i, int j, const float *v,
                                        int cnt) {
    if constexpr (DIR == FWD) {
        float *y = p.y + n * p.sy + size_t(i) * p.P + j;
        float o[4] = {v[0], v[1], v[2], v[3]};
        if (p.bias) {
            const float bv = p.bias[i];
#pragma unroll
            for (int q = 0; q < 4; ++q) o[q] += bv;
        }
        if (cnt == 4) {
            st4_u4(y, o[0], o[1], o[2], o[3]);
        } else {
#pragma unroll
            for (int q = 0; q < 3; ++q)
                if (q < cnt) y[q] = o[q];
        }
    } else if (DIR == WRW || !p.s2) {
        float *y = (DIR == WRW) ? p.y + (size_t(n) * p.M + i) * p.N + j
                                : p.y + n * p.sy + size_t(i) * p.P + j;
        if (cnt == 4) {
            st4_u4(y, v[0], v[1], v[2], v[3]);
        } else {
#pragma unroll
            for (int q = 0; q < 3; ++q)
                if (q < cnt) y[q] = v[q];
        }
    } else {
        // 1x1 bwd stride 2: output (oh, ow) owns 2x2 block in dX; holes get literal 0.0f.
        float *base = p.y + n * p.sy + size_t(i) * p.H * p.W;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q >= cnt) break;
            const int oh = (j + q) / p.OW, ow = (j + q) % p.OW;
            const int r = 2 * oh, c = 2 * ow;
            float *row = base + size_t(r) * p.W;
            row[c] = v[q];
            if (c + 1 < p.W) row[c + 1] = 0.0f;
            if (r + 1 < p.H) {
                row[p.W + c] = 0.0f;
                if (c + 1 < p.W) row[p.W + c + 1] = 0.0f;
            }
        }
    }
}

template <class C, int DIR>
__global__ __launch_bounds__(C::T) void c8n_gemm(C8nParams p) {
    const int bx = int(blockIdx.x), by = int(blockIdx.y), z = int(blockIdx.z);
    const int zz = (DIR == WRW) ? ((p.qn > 1 ? p.qn : 1) * p.S) : (p.nimg * p.S);
    if (bx >= p.tn || by >= p.tm || z >= zz) return;

    alignas(16) __shared__ float As[C::KB][C::AP];
    alignas(16) __shared__ float Bs[C::KB][C::BP];
    const int t = threadIdx.x, tx = t % C::TX, ty = t / C::TX;
    const int i0 = by * C::BM, j0 = bx * C::BN;

    int n, s, t0, t1;
    if constexpr (DIR == WRW) {
        n = p.qn > 1 ? z / p.S : 0;
        s = p.qn > 1 ? z % p.S : z;
        const int64_t nt = int64_t(p.nimg) * p.tiles;
        t0 = static_cast<int>((int64_t(s) * nt) / p.S);
        t1 = static_cast<int>((int64_t(s + 1) * nt) / p.S);
    } else {
        n = z / p.S;
        s = z % p.S;
        t0 = static_cast<int>((int64_t(s) * p.tiles) / p.S);
        t1 = static_cast<int>((int64_t(s + 1) * p.tiles) / p.S);
    }

    auto load_tile = [&](Stage<C> &st, int tt) {
        int img = n, kt = tt;
        if constexpr (DIR == WRW) {
            img = tt / p.tiles;
            kt = tt - img * p.tiles;
        }
        const float *A = p.a + img * p.sa;
        const float *B = p.b + img * p.sb;
        if constexpr (DIR == WRW) {
            if (p.qn > 1) {
                A += n * p.qa;
                B += n * p.qb;
            }
        }
        const int kb = kt * C::KB;
        const int kv = min(C::KB, p.K - kb);
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T;
            if constexpr (DIR == BWD) {
                const int kk = e / (C::BM / 4), ii = (e % (C::BM / 4)) * 4;
                const int cnt = kk < kv ? p.M - (i0 + ii) : 0;
                st.a[q] = ld4(A + size_t(kb + kk) * p.lda + i0 + ii, cnt);
            } else {
                const int r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
                const int cnt = i0 + r < p.M ? kv - c : 0;
                st.a[q] = ld4(A + size_t(i0 + r) * p.lda + kb + c, cnt);
            }
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T;
            if constexpr (DIR == WRW) {
                const int jj = e / (C::KB / 4), kk = (e % (C::KB / 4)) * 4;
                const int cnt = j0 + jj < p.N ? kv - kk : 0;
                st.b[q] = ld4(B + size_t(j0 + jj) * p.ldb + kb + kk, cnt);
            } else {
                const int kk = e / (C::BN / 4), jj = (e % (C::BN / 4)) * 4;
                const int cnt = kk < kv ? p.N - (j0 + jj) : 0;
                st.b[q] = ld4(B + size_t(kb + kk) * p.ldb + j0 + jj, cnt);
            }
        }
    };

    float acc[C::TM][C::TN] = {};
    Stage<C> st;
    if (t0 < t1) load_tile(st, t0);
    for (int tt = t0; tt < t1; ++tt) {
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T;
            if constexpr (DIR == BWD) {
                const int kk = e / (C::BM / 4), ii = (e % (C::BM / 4)) * 4;
                *reinterpret_cast<float4 *>(&As[kk][ii]) = st.a[q];
            } else {
                const int r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
                As[c][r] = st.a[q].x;
                As[c + 1][r] = st.a[q].y;
                As[c + 2][r] = st.a[q].z;
                As[c + 3][r] = st.a[q].w;
            }
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T;
            if constexpr (DIR == WRW) {
                const int jj = e / (C::KB / 4), kk = (e % (C::KB / 4)) * 4;
                Bs[kk][jj] = st.b[q].x;
                Bs[kk + 1][jj] = st.b[q].y;
                Bs[kk + 2][jj] = st.b[q].z;
                Bs[kk + 3][jj] = st.b[q].w;
            } else {
                const int kk = e / (C::BN / 4), jj = (e % (C::BN / 4)) * 4;
                *reinterpret_cast<float4 *>(&Bs[kk][jj]) = st.b[q];
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (tt + 1 < t1) load_tile(st, tt + 1);
        compute<C>(acc, As, Bs, tx, ty);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }

#pragma unroll
    for (int hm = 0; hm < C::TM / 4; ++hm) {
#pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
            const int i = i0 + hm * 4 * C::TY + ty * 4 + m4;
            if (i >= p.M) continue;
#pragma unroll
            for (int hn = 0; hn < C::TN / 4; ++hn) {
                const int j = j0 + hn * 4 * C::TX + tx * 4;
                const int cnt = min(4, p.N - j);
                if (cnt <= 0) continue;
                const float v[4] = {acc[hm * 4 + m4][hn * 4], acc[hm * 4 + m4][hn * 4 + 1],
                                    acc[hm * 4 + m4][hn * 4 + 2], acc[hm * 4 + m4][hn * 4 + 3]};
                if (p.S == 1) {
                    c8n_put<DIR>(p, n, i, j, v, cnt);
                } else {
                    float *w = p.ws + ((size_t(n) * p.S + s) * p.M + i) * p.N + j;
                    if (cnt == 4) {
                        st4_u4(w, v[0], v[1], v[2], v[3]);
                    } else {
#pragma unroll
                        for (int q = 0; q < 3; ++q)
                            if (q < cnt) w[q] = v[q];
                    }
                }
            }
        }
    }
}

template <int DIR>
__global__ __launch_bounds__(256) void c8n_reduce(C8nParams p, int nz) {
    const size_t plane = size_t(p.M) * p.N;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < size_t(nz) * plane;
         e += size_t(gridDim.x) * 256) {
        const int z = static_cast<int>(e / plane);
        const size_t r = e - size_t(z) * plane;
        const float *w = p.ws + size_t(z) * p.S * plane + r;
        float v = w[0];
        int s = 1;
        for (; s + 8 <= p.S; s += 8) {
            float b[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) b[q] = w[(s + q) * plane];
#pragma unroll
            for (int q = 0; q < 8; ++q) v += b[q];
        }
        for (; s < p.S; ++s) v += w[s * plane];
        const float o[4] = {v, 0.0f, 0.0f, 0.0f};
        c8n_put<DIR>(p, z, static_cast<int>(r / p.N), static_cast<int>(r % p.N), o, 1);
    }
}

}  // namespace conv_c8
}  // namespace hmr
