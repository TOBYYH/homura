// C6b / C6c: 3 x 3 and stem weight gradient, NCHW direct (PLAN.md section 6, C6 sub-plan).
// dW[k][c][r][s] = sum_{n, oh, ow} dY[n][k][oh][ow] * x_pad[n][c][oh*S + r - PAD][ow*S + s - PAD].
// GEMM M = K_out, N = C*KH*KW (column j = (c*KH + r)*KW + s: OIHW, written back as it is),
// reduction R = N_img * OH * OW over (n, oh, ow) flattened. NT: both operands are read along the
// reduction axis.
//
// A (dY rows) as in conv/c6n.hip: pieces of UA consecutive positions (UA divides OH*OW).
// B: a loader unit is one (c, r) "group" and one half fragment (8 consecutive reduction
// positions), made of 8 / U pieces of U positions inside one output row (U divides OW). A piece
// loads the input-row window x[n][c][ih][ow0*S - PAD .. + S*(U-1) + KW) once -- aligned vectors
// of AL = min(8, U*S) elements for the interior, 16-bit loads at the ends -- and gives all KW
// columns s of the group: element i of column s is window[s + S*i]. Window elements outside the
// row (iw < 0, iw >= W) and rows outside the image are 0: the padding is a real term (0 * inf =
// NaN). Positions past the reduction end are 0 on both operands.
//
// Split S > 1 and the fixed-order reduce as conv/c6n.hip.

#pragma once

#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c6tk {

constexpr unsigned OOB = kHalfOob;

__device__ __forceinline__ rsrc_t rsrc6(const u16* P, size_t n) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<u16*>(P), 0, int(2 * n), 0x31004000);
}

template <int U>
__device__ __forceinline__ void ldpiece(rsrc_t r, unsigned off, unsigned* v, int j) {
    unsigned* dst = v + j * U / 2;
    if constexpr (U == 8) {
        u32x4 x = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        dst[0] = x[0], dst[1] = x[1], dst[2] = x[2], dst[3] = x[3];
    } else if constexpr (U == 4) {
        u32x2 x = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
        dst[0] = x[0], dst[1] = x[1];
    } else if constexpr (U == 2) {
        dst[0] = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    } else {
        const unsigned e = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0);
        if (j % 2 == 0) v[j / 2] = e;
        else v[j / 2] |= e << 16;
    }
}

template <int KH_, int KW_, int S_, int PAD_>
struct Geo {
    static constexpr int KH = KH_, KW = KW_, S = S_, PAD = PAD_;
    static constexpr bool KH7 = KH_ == 7;
};

// MR x NR fragments per wave, WM x WN waves, PF 0 / 1 / 2, KS K tiles of 32 per step, U (B piece,
// divides OW), UA (A piece, divides OH*OW).
template <int MR_, int NR_, int WM_, int WN_, int PF_ = 1, int KS_ = 1>
struct Cfg {
    static constexpr int MR = MR_, NR = NR_, WM = WM_, WN = WN_, PF = PF_, KS = KS_;
    static_assert(KS == 1 || PF >= 1, "K step > 32 needs the prefetch path");
    static constexpr int NB = PF == 2 ? 2 : 1;
    static constexpr int BM = WM * MR * 16, BN = WN * NR * 16, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static_assert(T % 64 == 0, "the units' half fragment fixed per thread");
    static constexpr int AU = BM * 4, APT = (AU + T - 1) / T;
};

struct P {
    int M, N;            // K_out, C*KH*KW
    int S;               // split
    unsigned R;          // reduction length
    unsigned Pp, OW, H, W;
    unsigned C;
    unsigned na, nb;
    unsigned long long magic_p, magic_ow;  // ceil(2^40 / P), ceil(2^40 / OW)
};

__device__ __forceinline__ unsigned divm(unsigned x, unsigned long long m) { return unsigned((x * m) >> 40); }

// KG > 1 (K7c, "/gKG"): KG groups of C::T threads in one block, each with its own LDS buffers,
// run the same tile over consecutive parts of the block's K tiles (in-block split-K); group 0
// then adds groups 1..KG-1 in this order through LDS (one acc[r][n] of every thread per pass) and
// writes the tile: one dispatch and no workspace when S = 1. Every group runs the same number of
// steps (barriers): the steps past its part load zeros on both operands (0 * 0 adds +0 to an
// accumulator that starts at +0: no change).

template <class C, class G, int U, int UA, bool SC, int I, int KG = 1>
__device__ __forceinline__ void c6t_item(const u16* __restrict__ dY, const u16* __restrict__ X, u16* __restrict__ dW,
                                         float* __restrict__ ws, const P& p, unsigned bx, unsigned by, int split_) {
    constexpr int KH = G::KH, KW = G::KW, ST = G::S, PAD = G::PAD;
    constexpr int GR = (C::BN + KW - 1) / KW;                      // groups (c, r) per block
    constexpr int GP = (GR + 15) / 16 * 16, BU = GP * 4, BPT = (BU + C::T - 1) / C::T;
    constexpr int WS = ST * (U - 1) + KW;                          // window elements
    // Alignment of ow0*S; SC: 16-bit loads only (W not a multiple of U*S: the rows are not
    // aligned in memory).
    constexpr int AL = SC ? 1 : U * ST >= 8 ? 8 : U * ST;
    // Window t = 0..WS-1 is input column ow0*S - PAD + t. Aligned vectors cover [ta, tb).
    constexpr int ta = PAD % AL;                                   // first t with aligned iw
    constexpr int nv = ta < WS ? (WS - ta) / AL : 0, tb = ta + nv * AL;
    __shared__ wmma_u8 AfG[KG][C::NB][2 * C::KS][C::MF][32], BfG[KG][C::NB][2 * C::KS][C::NF][32];
    const int tid = int(threadIdx.x) % C::T, kg = int(threadIdx.x) / C::T;
    wmma_u8(&Af)[C::NB][2 * C::KS][C::MF][32] = AfG[kg];
    wmma_u8(&Bf)[C::NB][2 * C::KS][C::NF][32] = BfG[kg];
    const int w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const unsigned i0 = by * C::BM, j0 = bx * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;
    const int split = split_;
    const int M = p.M, N = p.N;
    const unsigned Pp = p.Pp;
    const rsrc_t ra = rsrc6(dY, p.na), rb = rsrc6(X, p.nb);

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
    int tb_ = 0, te = nt;
    if (p.S > 1) {
        const int tps = (nt + p.S - 1) / p.S;
        tb_ = min(nt, split * tps);
        te = min(nt, tb_ + tps);
    }
    // Group kg's part [gb, te) of [tb_, te); every group steps over nloc tiles.
    int nloc = te - tb_, gb = tb_;
    if constexpr (KG > 1) {
        nloc = (te - tb_ + KG - 1) / KG;
        nloc = (nloc + C::KS - 1) / C::KS * C::KS;
        gb = min(te, tb_ + kg * nloc);
        te = min(te, gb + nloc);
    }
    const int ukt = (tid / 32) % 2, ugg = (tid / 16) % 2, ul = tid % 16;
    // Group of B unit q: local g = (q*T + tid) / 64 * 16 + ul.
    unsigned ra_v[C::KS][C::APT][4];
    u16 win[C::KS][BPT][8 / U][WS];
    auto fetch = [&](int ti0) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            const unsigned kd0 = unsigned(ti0 + ks) * 32 + ukt * 16 + ugg * 8;
            const bool live = (KG == 1 && C::KS == 1) || ti0 + ks < te;
            // A pieces.
#pragma unroll
            for (int j = 0; j < 8 / UA; ++j) {
                const unsigned kd = kd0 + j * UA;
                const unsigned n = divm(kd, p.magic_p), pp = kd - n * Pp;
                const bool in = live && kd < p.R;
                const unsigned baseA = (n * unsigned(M)) * Pp + pp;
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const unsigned row = i0 + (u / 64) * 16 + ul;
                        ldpiece<UA>(ra, in && row < unsigned(M) ? baseA + row * Pp : OOB, ra_v[ks][q], j);
                    }
                }
            }
            // B pieces: windows.
#pragma unroll
            for (int j = 0; j < 8 / U; ++j) {
                const unsigned kd = kd0 + j * U;
                const unsigned n = divm(kd, p.magic_p), pp = kd - n * Pp;
                const unsigned oh = divm(pp, p.magic_ow), ow0 = pp - oh * p.OW;
                const bool in = live && kd < p.R;
                const int iw0 = int(ow0) * ST - PAD;
#pragma unroll
                for (int q = 0; q < BPT; ++q) {
                    const int u = tid + q * C::T;
                    const int gl = int(j0 / KW) + (u / 64) * 16 + ul;
                    const int c = gl / KH, r = gl - c * KH;
                    const int ih = int(oh) * ST + r - PAD + 0;
                    const bool rowin = in && (BU % C::T == 0 || u < BU) && c < int(p.C) && ih >= 0 && ih < int(p.H);
                    const unsigned rowbase = ((n * p.C + unsigned(c)) * p.H + unsigned(ih)) * p.W;
                    u16* wv = win[ks][q][j];
                    // Interior: aligned vectors (inside the row whenever the row is: checked
                    // per element below for the right end).
#pragma unroll
                    for (int v = 0; v < nv; ++v) {
                        const int iw = iw0 + ta + v * AL;  // aligned: iw < 0 means the whole vector
                        const unsigned off = rowin && iw >= 0 ? rowbase + unsigned(iw) : OOB;
                        unsigned d[4];
                        ldpiece<AL>(rb, off, d, 0);
#pragma unroll
                        for (int e = 0; e < AL; ++e) wv[ta + v * AL + e] = u16(d[e / 2] >> (16 * (e % 2)));
                    }
#pragma unroll
                    for (int tt = 0; tt < WS; ++tt) {
                        if (tt >= ta && tt < tb) continue;
                        const int iw = iw0 + tt;
                        wv[tt] = u16(__builtin_amdgcn_raw_buffer_load_b16(
                            rb, int(2 * (rowin && iw >= 0 && iw < int(p.W) ? rowbase + unsigned(iw) : OOB)), 0, 0));
                    }
                    // Right end of the row inside an aligned vector (W not a multiple of AL).
#pragma unroll
                    for (int tt = ta; tt < tb; ++tt)
                        if (iw0 + tt >= int(p.W)) wv[tt] = 0;
                }
            }
        }
    };
    auto stage = [&](int b) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) {
                    u32x4 o;
                    o[0] = ra_v[ks][q][0], o[1] = ra_v[ks][q][1], o[2] = ra_v[ks][q][2], o[3] = ra_v[ks][q][3];
                    Af[b][2 * ks + ukt][u / 64][ugg * 16 + ul] = __builtin_bit_cast(wmma_u8, o);
                }
            }
#pragma unroll
            for (int q = 0; q < BPT; ++q) {
                const int u = tid + q * C::T;
                const int gloc = (u / 64) * 16 + ul;
                if (gloc >= GR) continue;
#pragma unroll
                for (int s = 0; s < KW; ++s) {
                    const int jl = gloc * KW + s;
                    if (jl >= C::BN) continue;
                    wmma_u8 f;
#pragma unroll
                    for (int j = 0; j < 8 / U; ++j)
#pragma unroll
                        for (int i = 0; i < U; ++i) {
                            constexpr int sh = 0;
                            const int tt = s + ST * i + sh;
                            f[j * U + i] = tt < WS ? win[ks][q][j][tt] : u16(0);
                        }
                    Bf[b][2 * ks + ukt][jl / 16][ugg * 16 + jl % 16] = f;
                }
            }
        }
    };
    // Loop bounds uniform over the block (KG groups): tiles gb .. gb + nloc; past te load zeros.
    const int ge = gb + nloc;
    if (nloc > 0) {
        if constexpr (C::PF == 2) {
            fetch(gb);
            stage(0);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if (gb + C::KS < ge) fetch(gb + C::KS);
            int b = 0;
            for (int ti = gb; ti < ge; ti += C::KS, b ^= 1) {
                if (ti + C::KS < ge) {
                    stage(1 - b);
                    if (ti + 2 * C::KS < ge) fetch(ti + 2 * C::KS);
                }
                compute(b);
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        } else {
            fetch(gb);
            for (int ti = gb; ti < ge; ti += C::KS) {
                stage(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
                if (ti + C::KS < ge) fetch(ti + C::KS);
                compute(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        }
    }
    if constexpr (KG > 1) {
        // Group 0 adds groups 1..KG-1 in order, one fragment of every thread per pass (the
        // buffer is group 1's A staging, free after the loop's last barrier).
        wmma_f8* red = reinterpret_cast<wmma_f8*>(&AfG[1][0][0][0][0]);
#pragma unroll 1
        for (int gg = 1; gg < KG; ++gg) {
#pragma unroll
            for (int r = 0; r < C::MR; ++r)
#pragma unroll
                for (int n = 0; n < C::NR; ++n) {
                    if (kg == gg) red[tid] = acc[r][n];
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                    if (kg == 0) acc[r][n] += red[tid];
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                }
        }
        if (kg != 0) return;
    }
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

template <class C, class G, int U, int UA, bool SC, int I, int KG = 1>
__global__ __launch_bounds__(C::T * KG) void c6t(const u16* __restrict__ dY, const u16* __restrict__ X, u16* __restrict__ dW,
                                                 float* __restrict__ ws, P p) {
    c6t_item<C, G, U, UA, SC, I, KG>(dY, X, dW, ws, p, blockIdx.x, blockIdx.y, int(blockIdx.z));
}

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

}  // namespace c6tk
}  // namespace
}  // namespace hmr
