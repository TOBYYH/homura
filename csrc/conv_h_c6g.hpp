// C6b: 3 x 3 weight gradient through internal NHWC copies (PLAN.md section 6, C6 sub-plan).
//
// One prep dispatch transposes dY to dYt[n*P + p][K_out] and X to Xt[n][h][w][C] (C3's tile
// transpose: 16-byte loads along pixels, 16-byte stores along channels; no padding, no
// subsample). Then dW = sum_kappa dYt[kappa][.]^T B[kappa][.] is a TN GEMM with M = K_out,
// N = 9*C in (r, s, c) order, K = N_img * P (the reduction over output pixels):
//   A = dYt, "K outer": c5n's transposing load (8 K rows x VA consecutive K_out);
//   B[kappa = (n, oh, ow)][j = (r, s, c)] = Xt[n][oh*S + r - 1][ow*S + s - 1][c], 0 outside the
//   input (padding: a real term, read as zero). A unit is 8 K rows x V consecutive channels of
//   one tap (C % V == 0), so each row is one V-element load from Xt.
// The K tail (k >= K, tile padding) reads zero on both operands (A past its range, B explicit).
// Columns j are written back in OIHW order, dW[m][c][r][s] = col (r, s, c), by `reorder` (one
// block per row, through LDS): S = 1 the GEMM stores the rounded row in (r, s, c) order to the
// workspace; S > 1 F32 partial sums [S][M][N], summed in fixed order and rounded once. (The first
// version stored S = 1 directly with stride-9 scalar stores: 59 us for 1 512 512 7 7.) No atomics.
//
// Splits S = gridDim.z (a power of two, 1..128) are a launch parameter.

#pragma once
#include <type_traits>
#include "conv_h.hpp"
#include "conv_h_c5n.hpp"

namespace hmr {
namespace {
namespace c6gk {

using c5nk::Cfg;
using c5nk::OOB;
using c5nk::Raw;
using c5nk::ldraw;
using c5nk::unraw;

// --- prep: two NCHW -> NHWC transposes in one dispatch -----------------------------------------

struct Tr {
    const u16* src;
    u16* dst;
    int Ch, H, W;  // H, W: the planes
    int nct, npt;  // tiles: 32 channels x 64 pixels
    unsigned n;    // src elements
};
struct PrepQ {
    Tr t[2];
    int nimg;
    int nb0;  // blocks of t[0]
};

__global__ __launch_bounds__(256) void prep(PrepQ q) {
    __shared__ u16 s[32][66];
    int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int which = b < q.nb0 ? 0 : 1;
    if (which) b -= q.nb0;
    const Tr& T = q.t[which];
    if (b >= q.nimg * T.nct * T.npt) return;  // padding blocks (pad_grid_x)
    const int img = b / (T.nct * T.npt), rem = b - img * T.nct * T.npt;
    const int ct = rem / T.npt, pt = rem - ct * T.npt;
    const int hw = T.H * T.W;
    const rsrc_t rx = rsrc(T.src, T.n);
    {
        const int cl = tid / 8, pg = tid % 8, c = ct * 32 + cl, p0 = pt * 64 + pg * 8;
        const unsigned off = c < T.Ch ? unsigned((size_t(img) * T.Ch + c) * hw + p0) : OOB;
        u16 L[8];
        if (off == OOB || off + 8 <= T.n) {
            const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rx, int(2 * off), 0, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                L[2 * j] = u16(v[j]);
                L[2 * j + 1] = u16(v[j] >> 16);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) L[e] = u16(__builtin_amdgcn_raw_buffer_load_b16(rx, int(2 * (off + e)), 0, 0));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s[cl][pg * 8 + e] = L[e];
    }
    __syncthreads();
    {
        const int pl = tid / 4, cg = tid % 4, c = ct * 32 + cg * 8;
        int p = pt * 64 + pl;
        if (p < hw && c < T.Ch) {
            u32x4 o;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] = unsigned(s[cg * 8 + 2 * e][pl]) | unsigned(s[cg * 8 + 2 * e + 1][pl]) << 16;
            *reinterpret_cast<u32x4*>(T.dst + (size_t(img) * hw + p) * T.Ch + c) = o;
        }
    }
}

// --- GEMM ----------------------------------------------------------------------------------

struct G {
    int M, N, K;     // K_out, 9*C, N_img*OH*OW
    int C, H, W;     // input
    int OH, OW, P, str;
    unsigned na, nx; // dYt, Xt elements
};

// Split S = gridDim.z (runtime): split s takes K tiles [s*tps, (s+1)*tps).
template <class C, int I>
__global__ __launch_bounds__(C::T) void gemm(const u16* __restrict__ dYt, const u16* __restrict__ Xt, u16* __restrict__ dW,
                                            float* __restrict__ ws, G p) {
    __shared__ wmma_u8 Af[C::NB][2 * C::KS][C::MF][32], Bf[C::NB][2 * C::KS][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int nbn = gridDim.x, nbm = gridDim.y, L = blockIdx.y * nbn + blockIdx.x;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    (void)dW;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    const int S = gridDim.z, split = blockIdx.z;
    const int M = p.M, N = p.N, K = p.K, Cin = p.C;
    const rsrc_t ra = rsrc(dYt, p.na), rb = rsrc(Xt, p.nx);

    typename WmmaOp<I>::Acc acc[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::zero();
    auto compute = [&](int b) {
#pragma unroll
        for (int kt = 0; kt < 2 * C::KS; ++kt) {
            wmma_u8 fa[C::MR], fb[C::NR];
#pragma unroll
            for (int r = 0; r < C::MR; ++r) fa[r] = Af[b][kt][wm * C::MR + r][t];
#pragma unroll
            for (int n = 0; n < C::NR; ++n) fb[n] = Bf[b][kt][wn * C::NR + n][t];
#pragma unroll
            for (int r = 0; r < C::MR; ++r)
#pragma unroll
                for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::run(fb[n], fa[r], acc[r][n]);
        }
    };
    const int nt = (K + 31) / 32;
    const int tps = (nt + S - 1) / S;
    const int tb = min(nt, split * tps), te = min(nt, tb + tps);

    // B units: the lane's column group is fixed for the whole loop (tap and channel).
    int bc[C::BPT], br[C::BPT], bs[C::BPT];
    bool bok[C::BPT];
#pragma unroll
    for (int q = 0; q < C::BPT; ++q) {
        const int u = tid + q * C::T;
        const int l = u % 16, grp = u / 64;
        const unsigned col = j0 + grp * 16 * C::V + l * C::V;
        const unsigned rs = col / unsigned(Cin);
        bok[q] = (C::BU % C::T == 0 || u < C::BU) && col < unsigned(N);
        bc[q] = int(col - rs * unsigned(Cin));
        br[q] = int(rs / 3u) - 1;
        bs[q] = int(rs % 3u) - 1;
    }
    typename Raw<C::V>::T rbv[C::KS][C::BPT][8];
    typename Raw<C::VA>::T rav[C::KS][C::APT][8];
    auto fetch = [&](int ti0) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            const int k0 = (ti0 + ks) * 32;
            const bool live = C::KS == 1 || ti0 + ks < te;
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int gg = (u / 16) % 2, kt = (u / 32) % 2;
                    const int kb = k0 + kt * 16 + gg * 8;
                    int n = kb / p.P, pp = kb - n * p.P, oh = pp / p.OW, ow = pp - oh * p.OW;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        unsigned off = OOB;
                        if (live && bok[q] && kb + e < K) {
                            const int ih = oh * p.str + br[q], iw = ow * p.str + bs[q];
                            if (unsigned(ih) < unsigned(p.H) && unsigned(iw) < unsigned(p.W))
                                off = unsigned(((size_t(n) * p.H + ih) * p.W + iw) * Cin + bc[q]);
                        }
                        rbv[ks][q][e] = ldraw<C::V>(rb, off);
                        if (++ow == p.OW) {
                            ow = 0;
                            if (++oh == p.OH) {
                                oh = 0;
                                ++n;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) {
                    const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
                    const unsigned row = i0 + grp * 16 * C::VA + l * C::VA;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const unsigned k = k0 + kt * 16 + gg * 8 + e;
                        rav[ks][q][e] = ldraw<C::VA>(ra, live && k < unsigned(K) ? k * unsigned(M) + row : OOB);
                    }
                }
            }
        }
    };
    auto stage = [&](int b) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
#pragma unroll
                    for (int n = 0; n < C::V; ++n) {
                        wmma_u8 f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) f[e] = unraw<C::V>(rbv[ks][q][e], n);
                        Bf[b][2 * ks + kt][grp * C::V + n][gg * 16 + l] = f;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) {
                    const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
#pragma unroll
                    for (int n = 0; n < C::VA; ++n) {
                        wmma_u8 f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) f[e] = unraw<C::VA>(rav[ks][q][e], n);
                        Af[b][2 * ks + kt][grp * C::VA + n][gg * 16 + l] = f;
                    }
                }
            }
        }
    };
    if (tb < te) {
        fetch(tb);
        for (int ti = tb; ti < te; ti += C::KS) {
            stage(0);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if (ti + C::KS < te) fetch(ti + C::KS);
            compute(0);
            __barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }

    auto row_of = [&](int r) -> unsigned {
        const int f = wm * C::MR + r;
        return i0 + (f / C::VA) * 16 * C::VA + lane * C::VA + f % C::VA;
    };
    if (S > 1) {
        const size_t plane = size_t(M) * N;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned m = row_of(r);
            if (m >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int n = 0; n < C::V; ++n) {
                        const unsigned j = cg0 + C::V * (g * 8 + e) + n;
                        if (j < unsigned(N)) ws[split * plane + size_t(m) * N + j] = acc[r][gq * C::V + n][e];
                    }
            }
        }
        return;
    }
    // S = 1: the rounded result in GEMM order (r, s, c) to G16 (a workspace plane), V
    // contiguous elements per lane store (N % V == 0); `reorder` writes OIHW.
    wmma_u8 d[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) d[r][n] = WmmaOp<I>::out(acc[r][n]);
    u16* G16 = reinterpret_cast<u16*>(ws);
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned m = row_of(r);
        if (m >= unsigned(M)) continue;
#pragma unroll
        for (int gq = 0; gq < C::GW; ++gq) {
            const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned j = cg0 + C::V * (g * 8 + e);
                if (j >= unsigned(N)) continue;
                u16* dst = G16 + size_t(m) * N + j;
                if constexpr (C::V == 8) {
                    wmma_u8 o;
#pragma unroll
                    for (int n = 0; n < 8; ++n) o[n] = d[r][gq * 8 + n][e];
                    *reinterpret_cast<wmma_u8*>(dst) = o;
                } else {
                    static_assert(C::V == 4, "V 4 or 8");
                    u16x4 o;
#pragma unroll
                    for (int n = 0; n < 4; ++n) o[n] = d[r][gq * 4 + n][e];
                    *reinterpret_cast<u16x4*>(dst) = o;
                }
            }
        }
    }
}

// One block per dW row m (9C <= 4608 elements): the S F32 partial sums in fixed order, rounded
// once (S > 1), or the rounded S = 1 row; columns (r, s, c) -> OIHW (c, r, s) through LDS, so
// both the reads and the dW writes are contiguous.
template <int I>
__global__ __launch_bounds__(256) void reorder(const float* __restrict__ ws, u16* __restrict__ dW, int S, int M, int N,
                                               int Cin) {
    __shared__ u32x4 rowv[576];  // 4608 elements, read back as 16-byte vectors
    u16* row = reinterpret_cast<u16*>(rowv);
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;  // padding blocks (pad_grid_x)
    const size_t plane = size_t(M) * N;
    const int last = S;
    const int n8 = N / 8;  // N = 9C, C % 8 == 0
    for (int q = tid; q < n8; q += 256) {
        const int j = 8 * q;
        wmma_u8 v;
        if (S == 1) {
            v = *reinterpret_cast<const wmma_u8*>(reinterpret_cast<const u16*>(ws) + size_t(m) * N + j);
        } else {
            const float4* src = reinterpret_cast<const float4*>(ws + size_t(m) * N + j);
            float4 a0 = src[0], a1 = src[1];
            for (int s = 1; s < last; ++s) {
                const float4* t = reinterpret_cast<const float4*>(ws + s * plane + size_t(m) * N + j);
                const float4 b0 = t[0], b1 = t[1];
                a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
                a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
            }
            v = WmmaOp<I>::out(wmma_f8{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w});
        }
        const int rs = j / Cin, c = j - rs * Cin;  // the 8 elements share the tap (C % 8 == 0)
#pragma unroll
        for (int e = 0; e < 8; ++e) row[(c + e) * 9 + rs] = v[e];
    }
    __syncthreads();
    u32x4* dst = reinterpret_cast<u32x4*>(dW + size_t(m) * N);
    for (int q = tid; q < n8; q += 256) dst[q] = rowv[q];
}

}  // namespace c6gk
}  // namespace
}  // namespace hmr
