// C5a: 1 x 1 backward data, NCHW direct (PLAN.md section 6, C5 sub-plan). In NCHW,
// dX[n][C, H*W] = W^T[C, K_out] . dY[n][K_out, OH*OW]: GEMM M = C, N = OH*OW (per image,
// grid.z), K = K_out (K_out % 32 == 0, so there is no K tail). One dispatch (two with a split),
// no workspace without a split.
//
// Both operands are "K outer" (TN): in W[k][c] and dY[k][p] the GEMM's K is the slow index. Both
// therefore use C1a's B load (H5a-n): a unit is 8 K rows x V consecutive elements, transposed
// in registers into V fragments when staged; fragment n of a 16-lane group holds the elements
// {V*l + n}. For A (rows = c, VA elements per unit, H6b-2's TN) the GEMM row of lane l in
// fragment f is grp*16*VA + l*VA + n (grp = f / VA, n = f % VA), so the write-back row
// follows. Fragment scheme, LDS layout, block order, PF 1 and K step as C1a / C3.
//
// Stride 2 (ST = 2): the GEMM runs on the dY grid and the write-back places column (oh, ow) at
// dX (2 oh, 2 ow); the same kernel writes the zeros of the positions no output covers (2 oh,
// 2 ow + 1), (2 oh + 1, *): a lane's V columns in one dY row become 2V contiguous elements of
// row 2 oh ([v0, 0, v1, 0, ...]) and 2V zeros of row 2 oh + 1. No separate zero fill.
//
// Split S > 1: F32 partial sums in GEMM layout, then a fixed-order reduce that writes dX
// (stride 2: the holes as zeros).
//
// 3 x 3 (ST = 0, C5 round 2, MIOpen's GemmBwdRest under the contract): the same TN GEMM with
// M = C*KH*KW rows (m = c*9 + tap: W[k][m] is OIHW as it is, no prep) gives the column
// gradients dcols[n][m][oh*OW + ow] = sum_k W[k][c][r][s] dY[n][k][oh][ow] in F32 (workspace,
// per split); every product exists. A col2im kernel then sums, for each dX element, the taps
// whose output position exists (stride 1 / 2, padding), in a fixed order, and rounds once:
// missing terms are never formed, the holes of stride 2 come out as 0.

#pragma once

#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c5nk {

constexpr unsigned OOB = kHalfOob;  // element offset past any buffer range: loads read zero

template <int V>
struct Raw { typedef unsigned short T; };
template <> struct Raw<8> { typedef u32x4 T; };
template <> struct Raw<4> { typedef u32x2 T; };
template <> struct Raw<2> { typedef unsigned T; };

template <int V>
__device__ __forceinline__ typename Raw<V>::T ldraw(rsrc_t r, unsigned off) {
    if constexpr (V == 8) return __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
    else if constexpr (V == 4) return __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
    else if constexpr (V == 2) return __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    else return u16(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
}
// A vector that crosses the end n of the range: the dword holding the last element would read
// as zero, so element by element (only the last rows of the last image get here).
template <int V>
__device__ __forceinline__ typename Raw<V>::T ldraw_end(rsrc_t r, unsigned off, unsigned n) {
    if (V == 1 || off + V <= n || off >= n) return ldraw<V>(r, off);
    unsigned e[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < V; ++i) e[i] = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (off + i)), 0, 0);
    typename Raw<V>::T v;
    if constexpr (V == 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = e[2 * j] | e[2 * j + 1] << 16;
    } else if constexpr (V == 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) v[j] = e[2 * j] | e[2 * j + 1] << 16;
    } else if constexpr (V == 2) {
        v = e[0] | e[1] << 16;
    }
    return v;
}
template <int V>
__device__ __forceinline__ u16 unraw(const typename Raw<V>::T& v, int n) {
    if constexpr (V == 1) return v;
    else if constexpr (V == 2) return u16(v >> (16 * n));
    else return u16(v[n / 2] >> (16 * (n % 2)));
}


// MR A fragments per wave (16 rows each), GW column groups of 16 V columns per wave; VA rows
// per A unit; WM x WN waves; S split; PF 0 / 1 (register prefetch); KS K tiles per step.
template <int MR_, int GW_, int V_, int VA_, int WM_, int WN_, int S_ = 1, int PF_ = 1, int KS_ = 1, bool FU_ = false>
struct Cfg {
    static constexpr int MR = MR_, GW = GW_, V = V_, VA = VA_, WM = WM_, WN = WN_, S = S_, PF = PF_, KS = KS_;
    static constexpr bool FU = FU_;
    static_assert(!FU_, "the fused col2im (f) is not ported");
    static_assert(KS == 1 || PF >= 1, "K step > 32 needs the prefetch path");
    static constexpr int NB = PF == 2 ? 2 : 1;  // LDS buffers (PF 2: C1a's / H6e 4x double buffer)
    static constexpr int NR = GW * V, BM = WM * MR * 16, BN = WN * GW * 16 * V, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static_assert(MF % VA == 0, "whole A groups per block");
    static constexpr int BU = 4 * BN / V, AU = 4 * BM / VA;  // units per K tile of 32
    static constexpr int BPT = (BU + T - 1) / T, APT = (AU + T - 1) / T;
};

struct P {
    int M, N, K;   // C, OH*OW, K_out
    int H, W;      // dX grid
    int OW;
    int nimg;
    unsigned na;   // W elements
    int str = 1;
};

template <class C, int ST, int I>
__global__ __launch_bounds__(C::T) void c5n(const u16* __restrict__ Wt, const u16* __restrict__ dY, u16* __restrict__ X,
                                            float* __restrict__ ws, P p) {
    __shared__ wmma_u8 Af[C::NB][2 * C::KS][C::MF][32], Bf[C::NB][2 * C::KS][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int nbn = gridDim.x, nbm = gridDim.y, L = blockIdx.y * nbn + blockIdx.x;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    const int split = C::S > 1 ? int(blockIdx.z) % C::S : 0;
    const size_t z = blockIdx.z / C::S;
    const int M = p.M, N = p.N, K = p.K;
    const unsigned nb = unsigned(K) * unsigned(N);
    const rsrc_t ra = rsrc(Wt, p.na), rb = rsrc(dY + z * nb, nb);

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
    const int nt = (K + 31) / 32;  // C5: K_out % 32 == 0; C6 (conv/c6h.hip) reads a zero K tail
    int tb = 0, te = nt;
    if constexpr (C::S > 1) {
        const int tps = (nt + C::S - 1) / C::S;
        tb = min(nt, split * tps);
        te = min(nt, tb + tps);
    }
    // Units u = ((grp * 2 + kt) * 2 + gg) * 16 + l: rows k0 + kt*16 + gg*8 + e (e < 8) of the
    // elements grp*16*V + l*V + n (n < V); the same for A with VA.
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
                    const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
                    const unsigned col = j0 + grp * 16 * C::V + l * C::V;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const unsigned k = k0 + kt * 16 + gg * 8 + e;
                        rbv[ks][q][e] = ldraw_end<C::V>(rb, live ? k * unsigned(N) + col : OOB, nb);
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
                        rav[ks][q][e] = ldraw<C::VA>(ra, live ? k * unsigned(M) + row : OOB);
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
        if constexpr (C::PF == 2) {
            // Two LDS buffers, one barrier per step: buffer 1 - b is staged with step k + 1
            // while step k is computed from b and step k + 2's loads are in flight.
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

    // Row of the lane in wave fragment r; columns of (gq, e): V consecutive from
    // cg0 + V*(g*8 + e), accumulator gq*V + n holding element n.
    auto row_of = [&](int r) -> unsigned {
        const int f = wm * C::MR + r;
        return i0 + (f / C::VA) * 16 * C::VA + lane * C::VA + f % C::VA;
    };
    if constexpr (C::S > 1 || ST == 0) {
        const size_t plane = size_t(p.nimg) * M * N;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = row_of(r);
            if (c >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int n = 0; n < C::V; ++n) {
                        const unsigned j = cg0 + C::V * (g * 8 + e) + n;
                        if (j < unsigned(N)) ws[split * plane + (z * M + c) * N + j] = acc[r][gq * C::V + n][e];
                    }
            }
        }
        return;
    }
    wmma_u8 d[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) d[r][n] = WmmaOp<I>::out(acc[r][n]);
    const unsigned hw = unsigned(p.H) * unsigned(p.W);
    u16* Xz = X + z * size_t(M) * hw;
    if constexpr (ST == 1) {
        auto store_vec = [&](u16* dst, int r, int gq, int e) {
            if constexpr (C::V == 8) {
                wmma_u8 o;
#pragma unroll
                for (int n = 0; n < 8; ++n) o[n] = d[r][gq * 8 + n][e];
                *reinterpret_cast<wmma_u8a*>(dst) = o;
            } else if constexpr (C::V == 4) {
                u16x4 o;
#pragma unroll
                for (int n = 0; n < 4; ++n) o[n] = d[r][gq * 4 + n][e];
                *reinterpret_cast<u16x4a*>(dst) = o;
            } else if constexpr (C::V == 2) {
                u16x2 o;
                o[0] = d[r][gq * 2][e];
                o[1] = d[r][gq * 2 + 1][e];
                *reinterpret_cast<u16x2a*>(dst) = o;
            } else {
                *dst = d[r][gq][e];
            }
        };
        const bool edge = i0 + C::BM > unsigned(M) || j0 + C::BN > unsigned(N);
        if (!edge) {
#pragma unroll
            for (int r = 0; r < C::MR; ++r) {
                const unsigned c = row_of(r);
#pragma unroll
                for (int gq = 0; gq < C::GW; ++gq) {
                    const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
                    for (int e = 0; e < 8; ++e) store_vec(Xz + size_t(c) * hw + cg0 + C::V * (g * 8 + e), r, gq, e);
                }
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = row_of(r);
            if (c >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned j = cg0 + C::V * (g * 8 + e);
                    if (j + C::V <= unsigned(N)) {
                        store_vec(Xz + size_t(c) * hw + j, r, gq, e);
                    } else {
#pragma unroll
                        for (int n = 0; n < C::V; ++n)
                            if (j + n < unsigned(N)) Xz[size_t(c) * hw + j + n] = d[r][gq * C::V + n][e];
                    }
                }
            }
        }
    } else {
        // Stride 2: V columns of one dY row -> 2V elements of dX row 2 oh and 2V zeros of row
        // 2 oh + 1; otherwise element by element.
        const int W = p.W, OW = p.OW;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = row_of(r);
            if (c >= unsigned(M)) continue;
            u16* Xc = Xz + size_t(c) * hw;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::GW + gq) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned j = cg0 + C::V * (g * 8 + e);
                    if (j >= unsigned(N)) continue;
                    const int oh = int(j / unsigned(OW)), ow = int(j) - oh * OW;
                    const bool odd = 2 * oh + 1 < p.H;
                    u16* dst = Xc + size_t(2 * oh) * W + 2 * ow;
                    if (j + C::V <= unsigned(N) && ow + C::V <= OW && 2 * (ow + C::V) <= W) {
                        if constexpr (C::V == 4) {
                            wmma_u8 o;
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                o[2 * n] = d[r][gq * 4 + n][e];
                                o[2 * n + 1] = 0;
                            }
                            *reinterpret_cast<wmma_u8a*>(dst) = o;
                            if (odd) *reinterpret_cast<wmma_u8a*>(dst + W) = wmma_u8{};
                        } else if constexpr (C::V == 2) {
                            u16x4 o;
                            o[0] = d[r][gq * 2][e];
                            o[1] = 0;
                            o[2] = d[r][gq * 2 + 1][e];
                            o[3] = 0;
                            *reinterpret_cast<u16x4a*>(dst) = o;
                            if (odd) *reinterpret_cast<u16x4a*>(dst + W) = u16x4{0, 0, 0, 0};
                        } else if constexpr (C::V == 1) {
                            u16x2 o;
                            o[0] = d[r][gq][e];
                            o[1] = 0;
                            *reinterpret_cast<u16x2a*>(dst) = o;
                            if (odd) *reinterpret_cast<u16x2a*>(dst + W) = u16x2{0, 0};
                        } else {
#pragma unroll
                            for (int n = 0; n < C::V; ++n) {
                                dst[2 * n] = d[r][gq * C::V + n][e];
                                dst[2 * n + 1] = 0;
                                if (odd) dst[W + 2 * n] = dst[W + 2 * n + 1] = 0;
                            }
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < C::V; ++n) {
                            const unsigned jn = j + n;
                            if (jn >= unsigned(N)) break;
                            const int ohn = int(jn / unsigned(OW)), own = int(jn) - ohn * OW;
                            u16* dn = Xc + size_t(2 * ohn) * W + 2 * own;
                            dn[0] = d[r][gq * C::V + n][e];
                            const bool right = 2 * own + 1 < W, below = 2 * ohn + 1 < p.H;
                            if (right) dn[1] = 0;
                            if (below) {
                                dn[W] = 0;
                                if (right) dn[W + 1] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Fixed-order reduce over the splits; one thread per dX element (stride 2: holes are 0).
template <int S, int ST, int I>
__global__ __launch_bounds__(256) void c5n_reduce(const float* __restrict__ ws, u16* __restrict__ X, P p, size_t plane,
                                                  size_t n) {
    const unsigned hw = unsigned(p.H) * unsigned(p.W);
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        size_t src = t;
        if constexpr (ST == 2) {
            const size_t ic = t / hw;  // image * M + c
            const unsigned pix = unsigned(t - ic * hw), ih = pix / unsigned(p.W), iw = pix - ih * unsigned(p.W);
            if ((ih | iw) & 1u) {
                X[t] = 0;
                continue;
            }
            src = ic * p.N + (ih / 2) * unsigned(p.OW) + iw / 2;
        }
        float v = ws[src];
#pragma unroll
        for (int s = 1; s < S; ++s) v += ws[s * plane + src];
        X[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

// col2im (ST = 0): one thread per dX element; the existing taps of each split in order, F32.
template <int S, int I>
__global__ __launch_bounds__(256) void c5n_col2im(const float* __restrict__ ws, u16* __restrict__ X, int /*C*/, int H, int W,
                                                  int OH, int OW, int str, int pad, size_t plane, size_t n) {
    const unsigned hw = unsigned(H) * unsigned(W), ohw = unsigned(OH) * unsigned(OW);
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        const size_t ic = t / hw;  // image * C + c
        const int pix = int(t - ic * hw), ih = pix / W, iw = pix - ih * W;
        const float* col = ws + ic * 9 * ohw;
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int nh = ih + pad - r;
                if (nh < 0 || nh % str) continue;
                const int oh = nh / str;
                if (oh >= OH) continue;
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const int nw = iw + pad - q;
                    if (nw < 0 || nw % str) continue;
                    const int ow = nw / str;
                    if (ow >= OW) continue;
                    const int tap = r * 3 + q;
                    v += col[s * plane + tap * ohw + unsigned(oh) * OW + ow];
                }
            }
        X[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

}  // namespace c5nk
}  // namespace
}  // namespace hmr
