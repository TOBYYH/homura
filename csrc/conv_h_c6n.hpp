// C6a: 1 x 1 weight gradient, NCHW direct (PLAN.md section 6, C6 sub-plan). In NCHW,
// dW[K_out, C] = sum_n dY[n][K_out, P] . X[n][C, P]^T: GEMM M = K_out, N = C, reduction
// R = N_img * P over (n, p) flattened (P = OH * OW). Both operands are "K inner" (NT): a lane's
// half fragment, 8 consecutive reduction elements of one row, is one 16-byte load when P % 8 == 0
// and goes to LDS as it is (no transpose). For P % 8 != 0 a half fragment is 8 / U loads of U
// elements (U divides P, so no load crosses an image); each piece has its own (n, p).
//
// The reduction position of a thread's units depends only on its (kt, gg) (the block has a
// multiple of 64 threads), so (n, p) is found once per K tile per piece and every row adds
// row * P to it.
//
// Stride 2: X is first subsampled into the workspace (x[n][c][2 oh][2 ow] -> Xs[n][c][oh*OW+ow],
// C1b's "subsample first"), then the stride-1 GEMM runs on Xs.
// K remainder R1e (RS): no subsample; a B piece of U consecutive positions of one
// output row (U | OW) reads the 2U consecutive inputs x[n][c][2 oh][2 ow ..] and keeps the even
// ones (C1b / K1e's read-skip). One dispatch less and no subsample workspace.
//
// Reduction tail (R % 32 != 0, or the last split): positions >= R read zero on BOTH operands
// (buffer range); a zero on one side only would meet an out-of-range inf on the other. Rows /
// columns past M / N are not loaded (OOB) and not written.
//
// Split S > 1 (runtime): block z = split s accumulates its contiguous range of
// K tiles into F32 partial sums ws[s][M][N]; c6_reduce adds s = 0..S-1 in this order and rounds
// once. S = 1 writes dW. An empty range (S > K tiles) writes zeros.
//
#pragma once

#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c6nk {

constexpr unsigned OOB = kHalfOob;

// Piece j (U consecutive elements at element offset off, zero past the range) of a half
// fragment held as 4 dwords.
template <int U>
__device__ __forceinline__ void ldpiece(rsrc_t r, unsigned off, unsigned* v, int j) {
    unsigned* dst = v + j * U / 2;
    if constexpr (U == 8) {
        u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        dst[0] = v[0], dst[1] = v[1], dst[2] = v[2], dst[3] = v[3];
    } else if constexpr (U == 4) {
        u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
        dst[0] = v[0], dst[1] = v[1];
    } else if constexpr (U == 2) {
        dst[0] = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    } else {
        const unsigned e = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0);
        if (j % 2 == 0) v[j / 2] = e;
        else v[j / 2] |= e << 16;
    }
}

// MR x NR fragments per wave, WM x WN waves, PF 0 / 1 / 2 (none / register prefetch / two LDS
// buffers), KS K tiles of 32 per step, U elements per load.
template <int MR_, int NR_, int WM_, int WN_, int PF_ = 1, int KS_ = 1, int U_ = 8>
struct Cfg {
    static constexpr int MR = MR_, NR = NR_, WM = WM_, WN = WN_, PF = PF_, KS = KS_, U = U_;
    static_assert(KS == 1 || PF >= 1, "K step > 32 needs the prefetch path");
    static constexpr int NB = PF == 2 ? 2 : 1;
    static constexpr int BM = WM * MR * 16, BN = WN * NR * 16, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static_assert(T % 64 == 0, "the units' (kt, gg) fixed per thread");
    static constexpr int AU = BM * 4, BU = BN * 4;  // half-fragment units per K tile of 32
    static constexpr int APT = (AU + T - 1) / T, BPT = (BU + T - 1) / T;
    static constexpr int NP = 8 / U;  // pieces per unit
};

struct P {
    int M, N;        // K_out, C
    int S;           // split
    unsigned R;      // reduction length N_img * P
    unsigned Pp;     // P
    unsigned na, nb; // elements of dY, X (as read)
    unsigned long long magic;  // ceil(2^40 / P)
    unsigned long long magic_ow;  // RS: ceil(2^40 / OW)
    unsigned OW, W, HW;           // RS: output row, input row, input plane
};

// RS: the U even elements of the 2U consecutive inputs at element offset off. A vector that
// runs past the tensor's end (nb elements) would read the dword holding the last element as zero
// when that element sits at its even position (odd H and W): such a piece is read element by
// element (C2's END case).
template <int U>
__device__ __forceinline__ void ldpiece_rs(rsrc_t r, unsigned off, unsigned* v, int j, unsigned nb) {
    auto ev = [](unsigned a, unsigned b) { return (a & 0xffffu) | (b << 16); };
    unsigned* dst = v + j * U / 2;
    if (U > 1 && off != OOB && off + 2 * U > nb) {
#pragma unroll
        for (int e = 0; e < U; e += 2) {
            const unsigned a = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (off + 2 * e)), 0, 0);
            const unsigned b = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (off + 2 * e + 2)), 0, 0);
            dst[e / 2] = a | b << 16;
        }
        return;
    }
    if constexpr (U == 8) {
        const u32x4 a = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        const u32x4 b = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off + 16), 0, 0);
        dst[0] = ev(a[0], a[1]), dst[1] = ev(a[2], a[3]), dst[2] = ev(b[0], b[1]), dst[3] = ev(b[2], b[3]);
    } else if constexpr (U == 4) {
        const u32x4 a = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        dst[0] = ev(a[0], a[1]), dst[1] = ev(a[2], a[3]);
    } else if constexpr (U == 2) {
        const u32x2 a = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
        dst[0] = ev(a[0], a[1]);
    } else {
        const unsigned e = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0);
        if (j % 2 == 0) v[j / 2] = e;
        else v[j / 2] |= e << 16;
    }
}

template <class C, int I, bool RS = false>
__global__ __launch_bounds__(C::T) void c6n(const u16* __restrict__ dY, const u16* __restrict__ X, u16* __restrict__ dW,
                                            float* __restrict__ ws, P p) {
    __shared__ wmma_u8 Af[C::NB][2 * C::KS][C::MF][32], Bf[C::NB][2 * C::KS][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const unsigned i0 = blockIdx.y * C::BM, j0 = blockIdx.x * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    const int split = int(blockIdx.z);
    const int M = p.M, N = p.N;
    const unsigned Pp = p.Pp;
    const rsrc_t ra = rsrc(dY, p.na), rb = rsrc(X, p.nb);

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
    const int nt = int((p.R + 31) / 32);
    int tb = 0, te = nt;
    if (p.S > 1) {
        const int tps = (nt + p.S - 1) / p.S;
        tb = min(nt, split * tps);
        te = min(nt, tb + tps);
    }
    // Units u = (frag * 2 + kt) * 32 + gg * 16 + l: row frag * 16 + l, reduction positions
    // k0 + kt * 16 + gg * 8 + (0..7). (kt, gg) = ((tid / 32) % 2, (tid / 16) % 2) for every q.
    const int ukt = (tid / 32) % 2, ugg = (tid / 16) % 2, ul = tid % 16;
    unsigned ra_v[C::KS][C::APT][4], rb_v[C::KS][C::BPT][4];
    auto fetch = [&](int ti0) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            const unsigned kd0 = unsigned(ti0 + ks) * 32 + ukt * 16 + ugg * 8;
            const bool live = C::KS == 1 || ti0 + ks < te;
#pragma unroll
            for (int j = 0; j < C::NP; ++j) {
                const unsigned kd = kd0 + j * C::U;
                const unsigned n = unsigned((kd * p.magic) >> 40), pp = kd - n * Pp;
                const bool in = live && kd < p.R;
                const unsigned baseA = (n * unsigned(M)) * Pp + pp;
                const unsigned nB = n;
                unsigned baseB = (nB * unsigned(N)) * Pp + (kd - nB * Pp);
                unsigned cstride = Pp;
                if constexpr (RS) {
                    const unsigned pp2 = kd - nB * Pp, oh = unsigned((pp2 * p.magic_ow) >> 40), ow = pp2 - oh * p.OW;
                    baseB = nB * unsigned(N) * p.HW + 2 * oh * p.W + 2 * ow;
                    cstride = p.HW;
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const unsigned row = i0 + (u / 64) * 16 + ul;
                        const unsigned off = in && row < unsigned(M) ? baseA + row * Pp : OOB;
                        ldpiece<C::U>(ra, off, ra_v[ks][q], j);
                    }
                }
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const unsigned col = j0 + (u / 64) * 16 + ul;
                        const bool bin = in;
                        const unsigned off = bin && col < unsigned(N) ? baseB + col * cstride : OOB;
                        if constexpr (RS) ldpiece_rs<C::U>(rb, off, rb_v[ks][q], j, p.nb);
                        else ldpiece<C::U>(rb, off, rb_v[ks][q], j);
                    }
                }
            }
        }
    };
    auto pack = [](const unsigned* v) {
        u32x4 o;
        o[0] = v[0], o[1] = v[1], o[2] = v[2], o[3] = v[3];
        return __builtin_bit_cast(wmma_u8, o);
    };
    auto stage = [&](int b) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) Af[b][2 * ks + ukt][u / 64][ugg * 16 + ul] = pack(ra_v[ks][q]);
            }
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) Bf[b][2 * ks + ukt][u / 64][ugg * 16 + ul] = pack(rb_v[ks][q]);
            }
        }
    };
    if (tb < te) {
        if constexpr (C::PF == 2) {
            fetch(tb);
            stage(0);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if (tb + C::KS < te) fetch(tb + C::KS);
            int b = 0;
            for (int ti = tb; ti < te; ti += C::KS, b ^= 1) {
                if (ti + C::KS < te) {
                    stage(1 - b);
                    if (ti + 2 * C::KS < te) fetch(ti + 2 * C::KS);
                }
                compute(b);
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        } else if constexpr (C::PF == 1) {
            fetch(tb);
            for (int ti = tb; ti < te; ti += C::KS) {
                stage(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
                if (ti + C::KS < te) fetch(ti + C::KS);
                compute(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        } else {
            for (int ti = tb; ti < te; ++ti) {
                fetch(ti);
                stage(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
                compute(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    // acc[r][n][e] of lane (g, lane): row i0 + (wm*MR + r)*16 + lane, column
    // j0 + (wn*NR + n)*16 + g*8 + e (8 consecutive columns).
    if (p.S > 1) {
        float* wsp = ws + size_t(split) * M * N;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned row = i0 + (wm * C::MR + r) * 16 + lane;
            if (row >= unsigned(M)) continue;
#pragma unroll
            for (int n = 0; n < C::NR; ++n) {
                const unsigned col = j0 + (wn * C::NR + n) * 16 + g * 8;
                float* dst = wsp + size_t(row) * N + col;
                if (col + 8 <= unsigned(N) && N % 4 == 0) {
                    *reinterpret_cast<wmma_f8*>(dst) = acc[r][n];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (col + e < unsigned(N)) dst[e] = acc[r][n][e];
                }
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned row = i0 + (wm * C::MR + r) * 16 + lane;
        if (row >= unsigned(M)) continue;
#pragma unroll
        for (int n = 0; n < C::NR; ++n) {
            const unsigned col = j0 + (wn * C::NR + n) * 16 + g * 8;
            const wmma_u8 o = WmmaOp<I>::out(acc[r][n]);
            u16* dst = dW + size_t(row) * N + col;
            if (col + 8 <= unsigned(N) && N % 8 == 0) {
                *reinterpret_cast<wmma_u8*>(dst) = o;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (col + e < unsigned(N)) dst[e] = o[e];
            }
        }
    }
}

// Fixed-order reduce over the splits; one thread per dW element.
template <int I>
__global__ __launch_bounds__(256) void c6_reduce(const float* __restrict__ ws, u16* __restrict__ dW, size_t plane, int S) {
    const int last = S;
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < plane; t += size_t(gridDim.x) * 256) {
        // s = 0..last-1 in order, one rounding at the end. The loads of 8 splits are issued
        // before their adds (independent), so a thread does not wait S times in a row (C6c:
        // S = 128 on 9408 outputs took 22 us); the order of the additions is unchanged.
        float v = ws[t];
        int s = 1;
        for (; s + 8 <= last; s += 8) {
            float b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = ws[(s + i) * plane + t];
#pragma unroll
            for (int i = 0; i < 8; ++i) v += b[i];
        }
        for (; s < last; ++s) v += ws[s * plane + t];
        dW[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

// Stride 2: Xs[n][c][oh*OW + ow] = x[n][c][2 oh][2 ow].
__global__ __launch_bounds__(256) void c6_subsample(const u16* __restrict__ X, u16* __restrict__ Xs, int H, int W, int OH,
                                                    int OW, size_t n) {
    const unsigned ohw = unsigned(OH) * unsigned(OW);
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        const size_t nc = t / ohw;
        const unsigned pix = unsigned(t - nc * ohw), oh = pix / unsigned(OW), ow = pix - oh * unsigned(OW);
        Xs[t] = X[nc * size_t(H) * W + size_t(2 * oh) * W + 2 * ow];
    }
}

}  // namespace c6nk
}  // namespace
}  // namespace hmr
