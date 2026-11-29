// Grouped 3 x 3 convolution on gfx12 WMMA (F16 / BF16, F32 accumulation, one rounding),
// ported from rocm-exp conv/k8g.hip (K8a / K8b / K8c + K9a R4e b:...m).
//
// Legal shapes: 3 x 3, padding 1 on all sides, stride 1 or 2 (square), dilation 1,
// C == K, cg = C / groups in {4, 8, 16, 32}, C % max(16, cg) == 0,
// tensors below kHalfOob / 2 elements, 16-byte aligned output (fwd y / bwd dx),
// dynamic LDS <= 65536 bytes.
//
// Seven forceable path entries (NW in {4, 8}, plus R4e m-variant for stride-2 bwd):
//   k8g:f:w4, k8g:f:w8, k8g:b:w4, k8g:b:w8, k8g:b:w8m, k8g:w:w4, k8g:w:w8
// Runtime tiling (th, ni, splits) comes from gconv_runtime_params() in csrc/conv.hip.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {

// Division by a runtime constant d >= 1 for 0 <= n < 2^31:
// q = (umulhi(n, m) + n) >> s with s = ceil(log2 d), m = floor(2^32 (2^s - d) / d) + 1.
struct K8gDv {
    unsigned m;
    int s;
};

inline K8gDv k8g_mkdv(int d) {
    if (d < 1) return K8gDv{0, 0};
    int s = 0;
    while ((int64_t{1} << s) < d) ++s;
    const uint64_t m =
        ((uint64_t{1} << 32) * ((uint64_t{1} << s) - static_cast<uint64_t>(d))) /
            static_cast<uint64_t>(d) +
        1;
    return K8gDv{static_cast<unsigned>(m), s};
}

__device__ __forceinline__ int k8g_dv(int n, K8gDv d) {
    return static_cast<int>((__umulhi(static_cast<unsigned>(n), d.m) +
                             static_cast<unsigned>(n)) >>
                            d.s);
}

struct K8gParams {
    int n, c, h, w, oh, ow, st;
    int th, ni;
    int tiles, wins, nblk;
    int ic, ich, icw;
    int ir;
    int units, splits;
    int tpp, yp, xp, zb;
    K8gDv d_ow, d_w, d_tho, d_thw, d_jc[2], d_per[2];
};

// Byte offset past every tensor (< 2^29 elements = 2^30 bytes); constant steps up to 2^28 bytes
// stay below INT32_MAX and read 0 from the buffer resource.
constexpr int kK8gOob = 0x60000000;

__device__ __forceinline__ rsrc_t k8g_rsrc(const u16 *q, size_t elems) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<u16 *>(q), 0,
                                             static_cast<int>(2 * elems), 0x31004000);
}

__device__ __forceinline__ unsigned k8g_ld16(rsrc_t r, int voff, int soff) {
    return static_cast<unsigned>(__builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, 0));
}

template <int DT>
__device__ __forceinline__ float k8g_to_f(u16 u) {
    if constexpr (DT == 1) return __uint_as_float(static_cast<unsigned>(u) << 16);
    else return float(__builtin_bit_cast(_Float16, u));
}

template <int DT>
__device__ __forceinline__ unsigned k8g_nf2(unsigned pk) {
    constexpr unsigned m = DT == 1 ? 0x7f807f80u : 0x7c007c00u;
    const unsigned z = ~pk & m;
    return (z - 0x00010001u) & ~z & 0x80008000u;
}

template <int DT>
__device__ __forceinline__ u16 k8g_round1(float v) {
    if constexpr (DT == 1) return bf16_rne(v);
    else return __builtin_bit_cast(u16, _Float16(v));
}

template <int CG>
struct K8gWin {
    static constexpr int CB = CG < 16 ? 16 : CG;
    static constexpr int MT = CB / 16;
    static constexpr int KS = CB / 16;
    static constexpr int CBP = CB + 8;
    static constexpr int WLP = CB + 8;
    static constexpr int WL = 9 * CB * WLP;
};

__host__ __device__ inline int64_t k8g_lds_x_elems64(const K8gParams &p, int cbp) {
    return static_cast<int64_t>(p.ni) * p.ir * p.icw * cbp;
}

// Batched coordinate walk over an na x nb x nc x nd box without divisions in the loop.
template <int NT, int UB, class T, class FL, class FS>
__device__ __forceinline__ void k8g_walk_b(int na, int nb, int nc, int nd, FL &&load, FS &&store) {
    int a = static_cast<int>(threadIdx.x) % na;
    int t = static_cast<int>(threadIdx.x) / na;
    int b = t % nb;
    t /= nb;
    int c = t % nc;
    int d = t / nc;
    const int da = NT % na, db = NT / na;
    while (d < nd) {
        T v[UB];
        int ca[UB], cb[UB], cc[UB], cd[UB];
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            ca[u] = a;
            cb[u] = b;
            cc[u] = c;
            cd[u] = d;
            v[u] = load(a, b, c, d, d < nd);
            a += da;
            b += db;
            if (a >= na) {
                a -= na;
                ++b;
            }
            while (b >= nb) {
                b -= nb;
                if (++c == nc) {
                    c = 0;
                    ++d;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            if (cd[u] < nd) store(v[u], ca[u], cb[u], cc[u], cd[u]);
        }
    }
}

template <int DT, int CG, int NT, bool BWD>
__device__ __forceinline__ void k8g_build_wl(const u16 *__restrict__ w, const K8gParams &p, int c0,
                                             u16 *wl, unsigned *msk) {
    using Wn = K8gWin<CG>;
    constexpr int CB = Wn::CB, WLP = Wn::WLP, K8 = CB / 8, TOT = 9 * CB * K8;
    constexpr int IT = (TOT + NT - 1) / NT;
    const rsrc_t rw = k8g_rsrc(w, static_cast<size_t>(p.c) * CG * 9);
    u32x4 v[IT];
#pragma unroll
    for (int j = 0; j < IT; ++j) {
        const int it = static_cast<int>(threadIdx.x) + j * NT;
        const int k8 = it % K8, i = (it / K8) % CB, t = it / (K8 * CB);
        const int g = i / CG;
        const int k0 = k8 * 8;
        const int base = BWD ? ((c0 + k0) * CG + i - g * CG) * 9 + t
                             : ((c0 + i) * CG + k0 - g * CG) * 9 + t;
        const int vo = it < TOT ? 2 * base : kK8gOob;
        unsigned e8[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned x = k8g_ld16(rw, vo + 2 * e * (BWD ? 9 * CG : 9), 0);
            e8[e] = (CG >= 8 || (k0 + e) / CG == g) ? x : 0u;
        }
        if constexpr (CG >= 8) {
            if ((k0 / CG) != g) {
#pragma unroll
                for (int e = 0; e < 8; ++e) e8[e] = 0u;
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) v[j][e] = e8[2 * e] | (e8[2 * e + 1] << 16);
    }
#pragma unroll
    for (int j = 0; j < IT; ++j) {
        const int it = static_cast<int>(threadIdx.x) + j * NT;
        if (it >= TOT) break;
        const int k8 = it % K8, i = (it / K8) % CB, t = it / (K8 * CB);
        *reinterpret_cast<u32x4 *>(wl + (t * CB + i) * WLP + k8 * 8) = v[j];
        if constexpr (BWD) {
            unsigned f = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) f |= k8g_nf2<DT>(v[j][e]);
            if (f) atomicOr(&msk[i], 1u << t);
        }
    }
}

template <int DT, int CG, int ST, int NW>
__global__ __launch_bounds__(NW * 32) void k8g_fwd(const u16 *__restrict__ x,
                                                   const u16 *__restrict__ w,
                                                   const u16 *__restrict__ bias,
                                                   u16 *__restrict__ y, K8gParams p) {
    using Wn = K8gWin<CG>;
    constexpr int CB = Wn::CB, MT = Wn::MT, KS = Wn::KS, CBP = Wn::CBP, WLP = Wn::WLP;
    constexpr int NT = NW * 32, UB = 4;
    constexpr int WI = DT == 1 ? F32_BF16 : F32_F16;
    using Op = WmmaOp<WI>;
    extern __shared__ __attribute__((aligned(16))) u16 lds[];
    u16 *xs = lds;
    u16 *wl = lds + static_cast<size_t>(k8g_lds_x_elems64(p, CBP));

    unsigned b = blockIdx.x;
    const int tile = static_cast<int>(b % static_cast<unsigned>(p.tiles));
    b /= static_cast<unsigned>(p.tiles);
    const int win = static_cast<int>(b % static_cast<unsigned>(p.wins));
    const unsigned nb_u = b / static_cast<unsigned>(p.wins);
    if (nb_u >= static_cast<unsigned>(p.nblk)) return;
    const int nb = static_cast<int>(nb_u);
    const int n0 = nb * p.ni, oh0 = tile * p.th, c0 = win * CB;
    const int ih0 = oh0 * ST - 1;
    const int tid = static_cast<int>(threadIdx.x);

    k8g_build_wl<DT, CG, NT, false>(w, p, c0, wl, nullptr);

    unsigned nf = 0;
    const int hw = p.h * p.w;
    const int npix = p.ni * p.th * p.ow;
    const int tho = p.th * p.ow;
    const size_t ohw = static_cast<size_t>(p.oh) * static_cast<size_t>(p.ow);

    {
        const rsrc_t rx = k8g_rsrc(x, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * hw);
        const int ps = 2 * hw;
        k8g_walk_b<NT, UB, u32x4>(
            p.ic, p.ir, CB / 8, p.ni,
            [&](int col, int row, int c8, int img, bool ok) {
                const int ih = ih0 + row, iw = col - 1, n = n0 + img;
                const bool in = ok && ih >= 0 && ih < p.h && iw >= 0 && iw < p.w && n < p.n;
                const int vo =
                    in ? 2 * ((n * p.c + c0 + c8 * 8) * hw + ih * p.w + iw) : kK8gOob;
                u32x4 pk;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pk[e] = k8g_ld16(rx, vo, 2 * e * ps) |
                            (k8g_ld16(rx, vo, (2 * e + 1) * ps) << 16);
                }
                return pk;
            },
            [&](const u32x4 &pk, int col, int row, int c8, int img) {
                if constexpr (CG < 16) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) nf |= k8g_nf2<DT>(pk[e]);
                }
                const int pos = ST == 1 ? col : (col & 1) * p.ich + (col >> 1);
                *reinterpret_cast<u32x4 *>(xs + ((img * p.ir + row) * p.icw + pos) * CBP +
                                           c8 * 8) = pk;
            });
    }

    const bool any_bad = __syncthreads_or(nf != 0) != 0;
    if (CG < 16 && any_bad) {
        // Non-finite input in the tile: recompute every output from its own group only so
        // cross-group zero weights never form 0 * inf = NaN.
        for (int idx = tid; idx < CB * npix; idx += NT) {
            const int pix = idx % npix, ol = idx / npix;
            const int img = pix / tho, rem = pix - img * tho;
            const int orow = rem / p.ow, ocol = rem - orow * p.ow;
            const int n = n0 + img, oh = oh0 + orow;
            if (n >= p.n || oh >= p.oh) continue;
            const int g0 = (ol / CG) * CG;
            float acc = 0.f;
            for (int cc = 0; cc < CG; ++cc) {
                for (int r = 0; r < 3; ++r) {
                    for (int s = 0; s < 3; ++s) {
                        const int col = ocol * ST + s;
                        const int pos = ST == 1 ? col : (col & 1) * p.ich + (col >> 1);
                        const float xv = k8g_to_f<DT>(
                            xs[((img * p.ir + orow * ST + r) * p.icw + pos) * CBP + g0 + cc]);
                        acc = __builtin_fmaf(
                            xv, k8g_to_f<DT>(wl[((r * 3 + s) * CB + ol) * WLP + g0 + cc]), acc);
                    }
                }
            }
            if (bias != nullptr) acc += k8g_to_f<DT>(bias[c0 + ol]);
            y[(static_cast<size_t>(n) * p.c + c0 + ol) * ohw + static_cast<size_t>(oh) * p.ow +
              ocol] = k8g_round1<DT>(acc);
        }
        return;
    }

    const int lane = tid & 31, wave = tid >> 5;
    const int mt = wave % MT;
    const int li = lane & 15, kq = (lane >> 4) * 8;
    wmma_u8 A[9][KS];
#pragma unroll
    for (int t = 0; t < 9; ++t) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            A[t][ks] = *reinterpret_cast<const wmma_u8 *>(wl + (t * CB + mt * 16 + li) * WLP +
                                                          ks * 16 + kq);
        }
    }
    const int ngrp = (npix + 15) / 16;
    const int o = c0 + mt * 16 + li;
    const float bv = bias != nullptr ? k8g_to_f<DT>(bias[o]) : 0.f;

    for (int pg = wave / MT; pg < ngrp; pg += NW / MT) {
        int pix = pg * 16 + li;
        if (pix >= npix) pix = npix - 1;
        int img = k8g_dv(pix, p.d_tho), rem = pix - img * tho;
        const int orow = k8g_dv(rem, p.d_ow), ocol = rem - orow * p.ow;
        const int base = (img * p.ir + orow * ST) * p.icw + ocol;
        typename Op::Acc acc = Op::zero();
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int off = r * p.icw + (ST == 1 ? s : (s & 1) * p.ich + (s >> 1));
                const u16 *bp = xs + (base + off) * CBP + kq;
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const wmma_u8 B = *reinterpret_cast<const wmma_u8 *>(bp + ks * 16);
                    acc = Op::run(B, A[r * 3 + s][ks], acc);
                }
            }
        }
        const int p0 = pg * 16 + kq;
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = bias != nullptr ? (acc[e] + bv) : acc[e];
        u16 h[8];
        if constexpr (DT == 1) {
            bf16_each<8>(v, h);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = k8g_round1<DT>(v[e]);
        }
        img = k8g_dv(p0, p.d_tho);
        rem = p0 - img * tho;
        const int n = n0 + img;
        const size_t a0 = (static_cast<size_t>(n) * p.c + o) * ohw +
                          static_cast<size_t>(oh0) * p.ow + static_cast<size_t>(rem);
        const bool whole = p0 + 8 <= npix && k8g_dv(p0 + 7, p.d_tho) == img && n < p.n &&
                           static_cast<size_t>(oh0) * p.ow + static_cast<size_t>(rem) + 8 <= ohw &&
                           (a0 & 7) == 0;
        if (whole) {
            u32x4 pk;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                pk[e] = static_cast<unsigned>(h[2 * e]) |
                        (static_cast<unsigned>(h[2 * e + 1]) << 16);
            }
            *reinterpret_cast<u32x4 *>(y + a0) = pk;
        } else {
            int im = img, rm = rem, orw = k8g_dv(rem, p.d_ow);
            int oc = rem - orw * p.ow;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (p0 + e >= npix) break;
                if (n0 + im < p.n && oh0 + orw < p.oh) {
                    y[(static_cast<size_t>(n0 + im) * p.c + o) * ohw +
                      static_cast<size_t>(oh0) * p.ow + static_cast<size_t>(rm)] = h[e];
                }
                ++rm;
                if (++oc == p.ow) {
                    oc = 0;
                    if (++orw == p.th) {
                        orw = 0;
                        rm = 0;
                        ++im;
                    }
                }
            }
        }
    }
}

template <int DT, int CG, int ST, int NW, bool MC>
__global__ __launch_bounds__(NW * 32) void k8g_bwd(const u16 *__restrict__ dy,
                                                   const u16 *__restrict__ w,
                                                   u16 *__restrict__ dx, K8gParams p) {
    using Wn = K8gWin<CG>;
    constexpr int CB = Wn::CB, MT = Wn::MT, KS = Wn::KS, CBP = Wn::CBP, WLP = Wn::WLP;
    constexpr int NT = NW * 32, UB = 4;
    constexpr int WI = DT == 1 ? F32_BF16 : F32_F16;
    using Op = WmmaOp<WI>;
    extern __shared__ __attribute__((aligned(16))) u16 lds[];
    u16 *ys = lds;
    u16 *wl = ys + static_cast<size_t>(k8g_lds_x_elems64(p, CBP));
    u16 *stg = wl + Wn::WL;
    constexpr bool kUseStg = (ST == 2 && !MC);
    unsigned *msk = reinterpret_cast<unsigned *>(
        stg + (kUseStg ? static_cast<size_t>(p.ni) * CB * p.th * p.w : size_t{0}));

    unsigned b = blockIdx.x;
    const int tile = static_cast<int>(b % static_cast<unsigned>(p.tiles));
    b /= static_cast<unsigned>(p.tiles);
    const int win = static_cast<int>(b % static_cast<unsigned>(p.wins));
    const unsigned nb_u = b / static_cast<unsigned>(p.wins);
    if (nb_u >= static_cast<unsigned>(p.nblk)) return;
    const int nb = static_cast<int>(nb_u);
    const int n0 = nb * p.ni, ih0 = tile * p.th, c0 = win * CB;
    const int rb = ST == 1 ? ih0 - 1 : ih0 / 2;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < CB) msk[tid] = 0;
    __syncthreads();
    k8g_build_wl<DT, CG, NT, true>(w, p, c0, wl, msk);

    unsigned nf = 0;
    const int ohw = p.oh * p.ow;
    {
        const rsrc_t ry = k8g_rsrc(dy, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * ohw);
        const int ps = 2 * ohw;
        k8g_walk_b<NT, UB, u32x4>(
            p.ic, p.ir, CB / 8, p.ni,
            [&](int col, int row, int c8, int img, bool ok) {
                const int oh = rb + row, ow = ST == 1 ? col - 1 : col, n = n0 + img;
                const bool in = ok && oh >= 0 && oh < p.oh && ow >= 0 && ow < p.ow && n < p.n;
                const int vo =
                    in ? 2 * ((n * p.c + c0 + c8 * 8) * ohw + oh * p.ow + ow) : kK8gOob;
                u32x4 pk;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pk[e] = k8g_ld16(ry, vo, 2 * e * ps) |
                            (k8g_ld16(ry, vo, (2 * e + 1) * ps) << 16);
                }
                return pk;
            },
            [&](const u32x4 &pk, int col, int row, int c8, int img) {
                if constexpr (CG < 16) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) nf |= k8g_nf2<DT>(pk[e]);
                }
                *reinterpret_cast<u32x4 *>(ys + ((img * p.ir + row) * p.icw + col) * CBP +
                                           c8 * 8) = pk;
            });
    }
    const bool any_bad = __syncthreads_or(nf != 0) != 0;

    auto direct = [&](int img, int cl, int lr, int iw) -> float {
        const int ih = ih0 + lr, g0 = (cl / CG) * CG;
        float acc = 0.f;
        for (int kk = 0; kk < CG; ++kk) {
            for (int r = 0; r < 3; ++r) {
                for (int s = 0; s < 3; ++s) {
                    const int th = ih + 1 - r, tw = iw + 1 - s;
                    if (th < 0 || tw < 0 || th % ST != 0 || tw % ST != 0 || th / ST >= p.oh ||
                        tw / ST >= p.ow) {
                        continue;
                    }
                    const int row = th / ST - rb, cp = ST == 1 ? tw + 1 : tw / ST;
                    const float yv =
                        k8g_to_f<DT>(ys[((img * p.ir + row) * p.icw + cp) * CBP + g0 + kk]);
                    acc = __builtin_fmaf(
                        yv, k8g_to_f<DT>(wl[((r * 3 + s) * CB + cl) * WLP + g0 + kk]), acc);
                }
            }
        }
        return acc;
    };
    auto missing = [&](int ih, int iw) -> unsigned {
        unsigned m = 0;
        for (int r = 0; r < 3; ++r) {
            for (int s = 0; s < 3; ++s) {
                const int th = ih + 1 - r, tw = iw + 1 - s;
                if (ST == 2 && ((th & 1) || (tw & 1))) continue;
                if (th < 0 || tw < 0 || th / ST >= p.oh || tw / ST >= p.ow) m |= 1u << (r * 3 + s);
            }
        }
        return m;
    };
    const int thw = p.th * p.w;
    const size_t hw = static_cast<size_t>(p.h) * static_cast<size_t>(p.w);

    if (CG < 16 && any_bad) {
        for (int idx = tid; idx < p.ni * CB * thw; idx += NT) {
            const int col = idx % p.w, lr = (idx / p.w) % p.th;
            const int cl = (idx / thw) % CB, img = idx / (thw * CB);
            if (n0 + img >= p.n || ih0 + lr >= p.h) continue;
            const u16 o = k8g_round1<DT>(direct(img, cl, lr, col));
            if constexpr (!kUseStg) {
                dx[(static_cast<size_t>(n0 + img) * p.c + c0 + cl) * hw +
                   static_cast<size_t>(ih0 + lr) * p.w + col] = o;
            } else {
                stg[idx] = o;
            }
        }
        if constexpr (!kUseStg) return;
    } else {
        const int lane = tid & 31, wave = tid >> 5;
        const int mt = wave % MT;
        const int li = lane & 15, kq = (lane >> 4) * 8;
        const int cl = mt * 16 + li;
        wmma_u8 A[9][KS];
#pragma unroll
        for (int t = 0; t < 9; ++t) {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                A[t][ks] = *reinterpret_cast<const wmma_u8 *>(wl + (t * CB + cl) * WLP + ks * 16 +
                                                              kq);
            }
        }
        const unsigned mk = msk[cl];
        auto round8 = [&](const typename Op::Acc &acc, u16 *h) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = acc[e];
            if constexpr (DT == 1) {
                bf16_each<8>(v, h);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = k8g_round1<DT>(v[e]);
            }
        };
        if constexpr (ST == 1) {
            const int npix = p.ni * thw, ngrp = (npix + 15) / 16;
            const int c = c0 + cl;
            for (int pg = wave / MT; pg < ngrp; pg += NW / MT) {
                int pix = pg * 16 + li;
                if (pix >= npix) pix = npix - 1;
                const int img = k8g_dv(pix, p.d_thw), rem = pix - img * thw;
                const int lr = k8g_dv(rem, p.d_w), iw = rem - lr * p.w;
                const int base = (img * p.ir + lr) * p.icw + iw;
                typename Op::Acc acc = Op::zero();
#pragma unroll
                for (int r = 0; r < 3; ++r) {
#pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const u16 *bp = ys + (base + r * p.icw + s) * CBP + kq;
#pragma unroll
                        for (int ks = 0; ks < KS; ++ks) {
                            acc = Op::run(*reinterpret_cast<const wmma_u8 *>(bp + ks * 16),
                                          A[(2 - r) * 3 + 2 - s][ks], acc);
                        }
                    }
                }
                u16 h[8];
                round8(acc, h);
                const int q0 = pg * 16 + kq;
                const int im0 = k8g_dv(q0, p.d_thw), rm0 = q0 - im0 * thw;
                if (__builtin_expect(mk != 0, 0)) {
                    int a = im0, lr2 = k8g_dv(rm0, p.d_w), c2 = rm0 - lr2 * p.w;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (q0 + e < npix && n0 + a < p.n && ih0 + lr2 < p.h &&
                            (missing(ih0 + lr2, c2) & mk)) {
                            h[e] = k8g_round1<DT>(direct(a, cl, lr2, c2));
                        }
                        if (++c2 == p.w) {
                            c2 = 0;
                            if (++lr2 == p.th) {
                                lr2 = 0;
                                ++a;
                            }
                        }
                    }
                }
                const int n = n0 + im0;
                const size_t a0 = (static_cast<size_t>(n) * p.c + c) * hw +
                                  static_cast<size_t>(ih0) * p.w + static_cast<size_t>(rm0);
                const bool whole = q0 + 8 <= npix && k8g_dv(q0 + 7, p.d_thw) == im0 && n < p.n &&
                                   static_cast<size_t>(ih0) * p.w + static_cast<size_t>(rm0) + 8 <=
                                       hw &&
                                   (a0 & 7) == 0;
                if (whole) {
                    u32x4 pk;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        pk[e] = static_cast<unsigned>(h[2 * e]) |
                                (static_cast<unsigned>(h[2 * e + 1]) << 16);
                    }
                    *reinterpret_cast<u32x4 *>(dx + a0) = pk;
                } else {
                    int im = im0, rm = rm0, lrw = k8g_dv(rm0, p.d_w);
                    int ic = rm0 - lrw * p.w;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (q0 + e >= npix) break;
                        if (n0 + im < p.n && ih0 + lrw < p.h) {
                            dx[(static_cast<size_t>(n0 + im) * p.c + c) * hw +
                               static_cast<size_t>(ih0) * p.w + static_cast<size_t>(rm)] = h[e];
                        }
                        ++rm;
                        if (++ic == p.w) {
                            ic = 0;
                            if (++lrw == p.th) {
                                lrw = 0;
                                rm = 0;
                                ++im;
                            }
                        }
                    }
                }
            }
            return;
        } else if constexpr (MC) {
            const int hr = p.th / 2, jc = (p.w + 1) / 2;
            const K8gDv djc = p.d_jc[0], dper = p.d_per[0];
            const int per = hr * jc, npix = p.ni * per, ngrp = (npix + 15) / 16;
            const int c = c0 + cl;
            for (int pg = wave / MT; pg < ngrp; pg += NW / MT) {
                int pix = pg * 16 + li;
                if (pix >= npix) pix = npix - 1;
                const int img = k8g_dv(pix, dper), rem = pix - img * per;
                const int i = k8g_dv(rem, djc), j = rem - i * jc;
                const int base = (img * p.ir + i) * p.icw + j;
                typename Op::Acc a00 = Op::zero(), a01 = Op::zero();
                typename Op::Acc a10 = Op::zero(), a11 = Op::zero();
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const u16 *bp = ys + base * CBP + kq + ks * 16;
                    const wmma_u8 b00 = *reinterpret_cast<const wmma_u8 *>(bp);
                    const wmma_u8 b01 = *reinterpret_cast<const wmma_u8 *>(bp + CBP);
                    const wmma_u8 b10 = *reinterpret_cast<const wmma_u8 *>(bp + p.icw * CBP);
                    const wmma_u8 b11 = *reinterpret_cast<const wmma_u8 *>(bp + (p.icw + 1) * CBP);
                    a00 = Op::run(b00, A[4][ks], a00);
                    a01 = Op::run(b01, A[3][ks], a01);
                    a01 = Op::run(b00, A[5][ks], a01);
                    a10 = Op::run(b10, A[1][ks], a10);
                    a10 = Op::run(b00, A[7][ks], a10);
                    a11 = Op::run(b11, A[0][ks], a11);
                    a11 = Op::run(b10, A[2][ks], a11);
                    a11 = Op::run(b01, A[6][ks], a11);
                    a11 = Op::run(b00, A[8][ks], a11);
                }
                const int q0 = pg * 16 + kq;
                const int m0 = k8g_dv(q0, dper), rm0 = q0 - m0 * per;
                const int ii0 = k8g_dv(rm0, djc), jj0 = rm0 - ii0 * jc;
                const bool run8 = q0 + 8 <= npix && jj0 + 8 <= jc;
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    u16 he[8], ho[8];
                    round8(a ? a10 : a00, he);
                    round8(a ? a11 : a01, ho);
                    const int n = n0 + m0, ih = ih0 + 2 * ii0 + a;
                    const size_t r0 = (static_cast<size_t>(n) * p.c + c) * hw +
                                      static_cast<size_t>(ih) * p.w + 2 * jj0;
                    if (run8 && mk == 0 && n < p.n && ih < p.h && 2 * jj0 + 16 <= p.w &&
                        (r0 & 7) == 0) {
                        u32x4 lo, hi;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            lo[e] = static_cast<unsigned>(he[e]) |
                                    (static_cast<unsigned>(ho[e]) << 16);
                            hi[e] = static_cast<unsigned>(he[4 + e]) |
                                    (static_cast<unsigned>(ho[4 + e]) << 16);
                        }
                        *reinterpret_cast<u32x4 *>(dx + r0) = lo;
                        *reinterpret_cast<u32x4 *>(dx + r0 + 8) = hi;
                    } else {
                        int m = m0, ii = ii0, jj = jj0;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int lr = 2 * ii + a;
                            if (q0 + e < npix && n0 + m < p.n && ih0 + lr < p.h) {
#pragma unroll
                                for (int bb = 0; bb < 2; ++bb) {
                                    const int iw = 2 * jj + bb;
                                    if (iw >= p.w) continue;
                                    u16 o = bb ? ho[e] : he[e];
                                    if (__builtin_expect(mk != 0, 0) &&
                                        (missing(ih0 + lr, iw) & mk)) {
                                        o = k8g_round1<DT>(direct(m, cl, lr, iw));
                                    }
                                    dx[(static_cast<size_t>(n0 + m) * p.c + c) * hw +
                                       static_cast<size_t>(ih0 + lr) * p.w + iw] = o;
                                }
                            }
                            if (++jj == jc) {
                                jj = 0;
                                if (++ii == hr) {
                                    ii = 0;
                                    ++m;
                                }
                            }
                        }
                    }
                }
            }
            return;
        } else {
            const int hr = p.th / 2;
            auto run_class = [&](auto ca, auto cb) {
                constexpr int a = decltype(ca)::value, bb = decltype(cb)::value;
                constexpr int NR = a ? 2 : 1, NC = bb ? 2 : 1;
                const int jc = (p.w - bb + 1) / 2;
                if (jc <= 0) return;
                const K8gDv djc = p.d_jc[bb], dper = p.d_per[bb];
                const int per = hr * jc, npix = p.ni * per, ngrp = (npix + 15) / 16;
                for (int pg = wave / MT; pg < ngrp; pg += NW / MT) {
                    int pix = pg * 16 + li;
                    if (pix >= npix) pix = npix - 1;
                    const int img = k8g_dv(pix, dper), rem = pix - img * per;
                    const int i = k8g_dv(rem, djc), j = rem - i * jc;
                    const int base = (img * p.ir + i) * p.icw + j;
                    typename Op::Acc acc = Op::zero();
#pragma unroll
                    for (int ri = 0; ri < NR; ++ri) {
#pragma unroll
                        for (int si = 0; si < NC; ++si) {
                            const int r = a ? (ri == 0 ? 0 : 2) : 1;
                            const int dr = a && ri == 0 ? 1 : 0;
                            const int s = bb ? (si == 0 ? 0 : 2) : 1;
                            const int dc = bb && si == 0 ? 1 : 0;
                            const u16 *bp = ys + (base + dr * p.icw + dc) * CBP + kq;
#pragma unroll
                            for (int ks = 0; ks < KS; ++ks) {
                                acc = Op::run(*reinterpret_cast<const wmma_u8 *>(bp + ks * 16),
                                              A[r * 3 + s][ks], acc);
                            }
                        }
                    }
                    u16 h[8];
                    round8(acc, h);
                    const int q0 = pg * 16 + kq;
                    int m = k8g_dv(q0, dper), rm = q0 - m * per;
                    int ii = k8g_dv(rm, djc), jj = rm - ii * jc;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int lr = 2 * ii + a, iw = 2 * jj + bb;
                        if (q0 + e < npix && n0 + m < p.n && ih0 + lr < p.h) {
                            u16 o = h[e];
                            if (__builtin_expect(mk != 0, 0) && (missing(ih0 + lr, iw) & mk)) {
                                o = k8g_round1<DT>(direct(m, cl, lr, iw));
                            }
                            stg[((m * CB + cl) * p.th + lr) * p.w + iw] = o;
                        }
                        if (++jj == jc) {
                            jj = 0;
                            if (++ii == hr) {
                                ii = 0;
                                ++m;
                            }
                        }
                    }
                }
            };
            run_class(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            run_class(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            run_class(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
            run_class(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        }
    }

    if constexpr (kUseStg) {
        __syncthreads();
        const int vr = p.h - ih0 < p.th ? p.h - ih0 : p.th, len = vr * p.w;
        const int lane = tid & 31, wave = tid >> 5;
        for (int run = wave; run < p.ni * CB; run += NW) {
            const int img = run / CB, cl = run - img * CB, n = n0 + img;
            if (n >= p.n) break;
            const u16 *src = stg + run * thw;
            u16 *dst = dx + (static_cast<size_t>(n) * p.c + c0 + cl) * hw +
                       static_cast<size_t>(ih0) * p.w;
            const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
            if ((da & 7) == 0 && (thw & 3) == 0) {
                for (int i = 4 * lane; i < len; i += 128) {
                    if (i + 3 < len) {
                        *reinterpret_cast<u32x2 *>(dst + i) =
                            *reinterpret_cast<const u32x2 *>(src + i);
                    } else {
                        for (int e = i; e < len; ++e) dst[e] = src[e];
                    }
                }
            } else if ((da & 3) == 0 && (thw & 1) == 0) {
                for (int i = 2 * lane; i < len; i += 64) {
                    if (i + 1 < len) {
                        *reinterpret_cast<unsigned *>(dst + i) =
                            *reinterpret_cast<const unsigned *>(src + i);
                    } else {
                        dst[i] = src[i];
                    }
                }
            } else {
                for (int i = lane; i < len; i += 32) dst[i] = src[i];
            }
        }
    }
}

template <int DT, int CG, int ST, int NW>
__global__ __launch_bounds__(NW * 32) void k8g_wrw(const u16 *__restrict__ x,
                                                   const u16 *__restrict__ dy,
                                                   u16 *__restrict__ dw, float *__restrict__ ws,
                                                   K8gParams p) {
    using Wn = K8gWin<CG>;
    constexpr int CB = Wn::CB, MT = Wn::MT, KS = Wn::KS, NT = NW * 32, UB = 4;
    constexpr int ROLES = MT * KS, NS = NW / ROLES;
    constexpr int WI = DT == 1 ? F32_BF16 : F32_F16;
    using Op = WmmaOp<WI>;
    if constexpr (NS == 0) return;
    extern __shared__ __attribute__((aligned(16))) u16 lds[];
    u16 *ys = lds;
    u16 *xs = lds + static_cast<size_t>(CB) * p.yp;
    float *red = reinterpret_cast<float *>(lds);

    const unsigned bx = blockIdx.x;
    const int win = static_cast<int>(bx % static_cast<unsigned>(p.wins));
    const unsigned sp_u = bx / static_cast<unsigned>(p.wins);
    if (sp_u >= static_cast<unsigned>(p.splits)) return;
    const int sp = static_cast<int>(sp_u);
    const int c0 = win * CB, tid = static_cast<int>(threadIdx.x);
    const int u0 = static_cast<int>(static_cast<int64_t>(sp) * p.units / p.splits);
    const int u1 = static_cast<int>(static_cast<int64_t>(sp + 1) * p.units / p.splits);
    const int hw = p.h * p.w, ohw = p.oh * p.ow;
    const int xplane = p.ir * p.icw;
    for (int i = tid; i < CB * (p.xp - xplane); i += NT) {
        const int c = i / (p.xp - xplane);
        xs[c * p.xp + xplane + i % (p.xp - xplane)] = 0;
    }
    const rsrc_t rx = k8g_rsrc(x, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * hw);
    const rsrc_t ry = k8g_rsrc(dy, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * ohw);

    const int lane = tid & 31, wave = tid >> 5;
    const int role = wave % ROLES, stream = wave / ROLES;
    const int mt = role / KS, ks = role % KS;
    const int li = lane & 15, kq = (lane >> 4) * 8;
    typename Op::Acc acc[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) acc[t] = Op::zero();
    const int ngrp = p.tpp / 16;
    const int cl = ks * 16 + li;
    const int kl = mt * 16 + li;

    for (int u = u0; u < u1; ++u) {
        const int n = u / p.tiles, oh0 = (u % p.tiles) * p.th;
        const int vpix = (p.oh - oh0 < p.th ? p.oh - oh0 : p.th) * p.ow;
        __syncthreads();
        k8g_walk_b<NT, UB, u32x4>(
            p.tpp, CB / 8, 1, 1,
            [&](int q, int k8, int, int, bool ok) {
                const int vo =
                    ok && q < vpix ? 2 * ((n * p.c + c0 + k8 * 8) * ohw + oh0 * p.ow + q)
                                   : kK8gOob;
                u32x4 pk;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pk[e] = k8g_ld16(ry, vo, 4 * e * ohw) |
                            (k8g_ld16(ry, vo, (4 * e + 2) * ohw) << 16);
                }
                return pk;
            },
            [&](const u32x4 &pk, int q, int k8, int, int) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    ys[(k8 * 8 + e) * p.yp + q] =
                        static_cast<u16>(pk[e >> 1] >> (16 * (e & 1)));
                }
            });
        const int ih0 = oh0 * ST - 1;
        k8g_walk_b<NT, UB, u32x4>(
            p.ic, p.ir, CB / 8, 1,
            [&](int col, int row, int c8, int, bool ok) {
                const int ih = ih0 + row, iw = col - 1;
                const bool in = ok && ih >= 0 && ih < p.h && iw >= 0 && iw < p.w;
                const int vo =
                    in ? 2 * ((n * p.c + c0 + c8 * 8) * hw + ih * p.w + iw) : kK8gOob;
                u32x4 pk;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pk[e] = k8g_ld16(rx, vo, 4 * e * hw) |
                            (k8g_ld16(rx, vo, (4 * e + 2) * hw) << 16);
                }
                return pk;
            },
            [&](const u32x4 &pk, int col, int row, int c8, int) {
                const int pos = row * p.icw + (ST == 1 ? col : (col & 1) * p.ich + (col >> 1));
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    xs[(c8 * 8 + e) * p.xp + pos] =
                        static_cast<u16>(pk[e >> 1] >> (16 * (e & 1)));
                }
            });
        __syncthreads();
        for (int pg = stream; pg < ngrp; pg += NS) {
            const wmma_u8 A = *reinterpret_cast<const wmma_u8 *>(ys + kl * p.yp + pg * 16 + kq);
            int base[8];
            {
                const int q0 = pg * 16 + kq;
                int orow = k8g_dv(q0, p.d_ow), ocol = q0 - orow * p.ow;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    base[e] = q0 + e < vpix ? orow * ST * p.icw + ocol : p.zb;
                    if (++ocol == p.ow) {
                        ocol = 0;
                        ++orow;
                    }
                }
            }
            const u16 *xc = xs + cl * p.xp;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const int off = r * p.icw + (ST == 1 ? s : (s & 1) * p.ich + (s >> 1));
                    wmma_u8 B;
#pragma unroll
                    for (int e = 0; e < 8; ++e) B[e] = xc[base[e] + off];
                    acc[r * 3 + s] = Op::run(B, A, acc[r * 3 + s]);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int h = NS / 2; h >= 1; h /= 2) {
        if (stream >= h && stream < 2 * h) {
            float *d = red + (((stream - h) * ROLES + role) * 9) * 256;
#pragma unroll
            for (int t = 0; t < 9; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) d[(t * 8 + e) * 32 + lane] = acc[t][e];
            }
        }
        __syncthreads();
        if (stream < h) {
            const float *d = red + ((stream * ROLES + role) * 9) * 256;
#pragma unroll
            for (int t = 0; t < 9; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[t][e] += d[(t * 8 + e) * 32 + lane];
            }
        }
        __syncthreads();
    }
    if (stream != 0) return;

    const int k = c0 + kl, g0 = (kl / CG) * CG;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int c = ks * 16 + kq + e;
        if (c / CG != kl / CG) continue;
        const size_t o = (static_cast<size_t>(k) * CG + (c - g0)) * 9;
        if (p.splits == 1) {
#pragma unroll
            for (int t = 0; t < 9; ++t) dw[o + t] = k8g_round1<DT>(acc[t][e]);
        } else {
            float *wp = ws + static_cast<size_t>(sp) * static_cast<size_t>(p.c) * CG * 9 + o;
#pragma unroll
            for (int t = 0; t < 9; ++t) wp[t] = acc[t][e];
        }
    }
}

template <int DT>
__global__ __launch_bounds__(256) void k8g_wrw_reduce(const float *__restrict__ ws,
                                                      u16 *__restrict__ dw, int64_t elems,
                                                      int splits) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= elems) return;
    float acc = 0.f;
    for (int s = 0; s < splits; ++s) acc += ws[static_cast<size_t>(s) * elems + i];
    dw[i] = k8g_round1<DT>(acc);
}

// Host-side checked parameter and LDS calculation (all intermediate products in int64_t).
struct K8gPlan {
    K8gParams p;
    int64_t lds_bytes;
    int64_t blocks;
    int64_t ws_bytes;
    int64_t w_elems;
};

bool k8g_build_plan(const hmr_conv_desc &d, const char *name, int dir, int nw, bool mc,
                    K8gPlan &out, std::string &why) {
    if (d.dtype != HMR_F16 && d.dtype != HMR_BF16) {
        why = "k8g computes F16 and BF16 only";
        return false;
    }
    if (d.n <= 0 || d.h <= 0 || d.w <= 0) {
        why = "empty input";
        return false;
    }
    if (d.kh != 3 || d.kw != 3 || d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 ||
        d.padding[3] != 1 || d.dilation[0] != 1 || d.dilation[1] != 1 ||
        (d.stride[0] != 1 && d.stride[0] != 2) || d.stride[1] != d.stride[0]) {
        why = "k8g requires 3 x 3, padding 1, stride 1 or 2, dilation 1";
        return false;
    }
    if (mc && d.stride[0] != 2) {
        why = "k8g m-variant requires stride 2";
        return false;
    }
    if (d.k != d.c) {
        why = "k8g requires C == K";
        return false;
    }
    const int64_t cg = d.c / d.groups;
    if (cg != 4 && cg != 8 && cg != 16 && cg != 32) {
        why = "k8g requires cg in {4, 8, 16, 32}";
        return false;
    }
    const int64_t cb = cg < 16 ? 16 : cg;
    if (d.c % cb != 0) {
        why = "k8g requires C divisible by max(16, cg)";
        return false;
    }
    if (nw % (cb / 16) != 0) {
        why = "k8g waves must be a multiple of M tiles";
        return false;
    }
    if (dir == HMR_CONV_BACKWARD_WEIGHT && nw % ((cb / 16) * (cb / 16)) != 0) {
        why = "k8g wrw waves must be a multiple of roles";
        return false;
    }
    // Buffer resource size limit (2 * elems < 2^30, well below kK8gOob = 0x60000000).
    int64_t xs = 0, ys = 0, ws_el = 0, tmp = 0;
    if (!checked_mul(d.n, d.c, tmp) || !checked_mul(tmp, d.h, tmp) ||
        !checked_mul(tmp, d.w, xs) || !checked_mul(d.n, d.k, tmp) ||
        !checked_mul(tmp, d.oh, tmp) || !checked_mul(tmp, d.ow, ys) ||
        !checked_mul(d.c, cg, tmp) || !checked_mul(tmp, int64_t{9}, ws_el)) {
        why = "tensor element count overflows";
        return false;
    }
    const int64_t elem_lim = static_cast<int64_t>(kHalfOob / 2);
    if (xs >= elem_lim || ys >= elem_lim || ws_el >= elem_lim) {
        why = "k8g requires every tensor below 2^29 elements";
        return false;
    }
    // 16-byte alignment on vectorized stores (fwd y, bwd dx); 2-byte alignment on all half tensors.
    if (dir == HMR_CONV_FORWARD && reinterpret_cast<uintptr_t>(d.y) % 16 != 0) {
        why = "k8g forward requires 16-byte aligned output";
        return false;
    }
    if (dir == HMR_CONV_BACKWARD_DATA && reinterpret_cast<uintptr_t>(d.x) % 16 != 0) {
        why = "k8g backward data requires 16-byte aligned output";
        return false;
    }
    for (const void *ptr : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                            static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(ptr) % 2 != 0) {
            why = "unaligned half-precision tensor";
            return false;
        }
    }
    if (d.has_bias && reinterpret_cast<uintptr_t>(d.bias) % 2 != 0) {
        why = "unaligned half-precision bias";
        return false;
    }

    int th_req = 2, ni_req = 1, sp_req = 1;
    gconv_runtime_params(d, name, th_req, ni_req, sp_req);
    if (th_req < 1 || ni_req < 1 || sp_req < 1) {
        why = "invalid runtime parameters";
        return false;
    }

    const int64_t s = d.stride[0];
    const int64_t wins = d.c / cb;
    int64_t th = 0, ni = std::min<int64_t>(ni_req, d.n), tiles = 0, nblk = ceil_div(d.n, ni);
    int64_t ic = 0, ich = 0, icw = 0, ir = 0;
    int64_t units = 0, splits = 1, tpp = 0, yp = 0, zb = 0, xp = 0;
    int64_t lds = 0;

    if (dir == HMR_CONV_FORWARD || dir == HMR_CONV_BACKWARD_WEIGHT) {
        th = std::min<int64_t>(th_req, d.oh);
        tiles = ceil_div(d.oh, th);
        ic = (d.ow - 1) * s + 3;
        ich = (ic + 1) / 2;
        icw = s == 1 ? ic : 2 * ich;
        ir = (th - 1) * s + 3;
        if (dir == HMR_CONV_BACKWARD_WEIGHT) {
            ni = 1;
            nblk = 1;
            if (!checked_mul(d.n, tiles, units) || units > INT32_MAX) {
                why = "k8g wrw units overflow";
                return false;
            }
            splits = std::min<int64_t>(sp_req, units);
            int64_t tho = 0;
            if (!checked_mul(th, d.ow, tho) || !checked_add(tho, int64_t{15}, tho)) {
                why = "k8g wrw tile overflows";
                return false;
            }
            tpp = (tho / 16) * 16;
            yp = tpp + 8;
            if (!checked_mul(ir, icw, zb) || !checked_add(zb, 2 * icw + ich + 3, xp)) {
                why = "k8g wrw LDS size overflows";
                return false;
            }
            xp |= 1;
            int64_t y_el = 0, x_el = 0, sum_el = 0, tile_b = 0;
            if (!checked_mul(cb, yp, y_el) || !checked_mul(cb, xp, x_el) ||
                !checked_add(y_el, x_el, sum_el) || !checked_mul(sum_el, int64_t{2}, tile_b)) {
                why = "k8g wrw LDS size overflows";
                return false;
            }
            const int64_t roles = (cb / 16) * (cb / 16);
            const int64_t ns = nw / roles;
            const int64_t red_b = (ns / 2) * roles * 9 * 256 * 4;
            lds = std::max(tile_b, red_b);
        } else {
            int64_t x_el = 0, e = 0;
            if (!checked_mul(ni, ir, x_el) || !checked_mul(x_el, icw, x_el) ||
                !checked_mul(x_el, cb + 8, x_el) ||
                !checked_add(x_el, int64_t{9} * cb * (cb + 8), e) ||
                !checked_mul(e, int64_t{2}, lds)) {
                why = "k8g fwd LDS size overflows";
                return false;
            }
        }
    } else {
        th = std::min<int64_t>(th_req, d.h);
        if (s == 2) th += th & 1;
        tiles = ceil_div(d.h, th);
        ic = s == 1 ? d.ow + 2 : d.ow + 1;
        ich = (ic + 1) / 2;
        icw = ic;
        ir = s == 1 ? th + 2 : th / 2 + 1;
        int64_t x_el = 0, e = 0, stg_el = 0, tot_el = 0, tot_b = 0;
        if (!checked_mul(ni, ir, x_el) || !checked_mul(x_el, icw, x_el) ||
            !checked_mul(x_el, cb + 8, x_el) ||
            !checked_add(x_el, int64_t{9} * cb * (cb + 8), e)) {
            why = "k8g bwd LDS size overflows";
            return false;
        }
        if (s == 2 && !mc) {
            if (!checked_mul(ni, cb, stg_el) || !checked_mul(stg_el, th, stg_el) ||
                !checked_mul(stg_el, d.w, stg_el)) {
                why = "k8g bwd staging LDS size overflows";
                return false;
            }
        }
        if (!checked_add(e, stg_el, tot_el) || !checked_mul(tot_el, int64_t{2}, tot_b) ||
            !checked_add(tot_b, cb * 4, lds)) {
            why = "k8g bwd LDS size overflows";
            return false;
        }
    }

    const int64_t static_lds = (dir == HMR_CONV_BACKWARD_WEIGHT) ? 0 : kK8gStaticLds;
    int64_t total_lds = 0;
    if (!checked_add(lds, static_lds, total_lds) || total_lds > 65536) {
        why = "k8g LDS exceeds 64 KiB";
        return false;
    }

    int64_t blocks = 0;
    if (dir == HMR_CONV_BACKWARD_WEIGHT) {
        if (!checked_mul(wins, splits, blocks) || !half_grid_ok(blocks, 1, 1, nw * 32)) {
            why = "k8g wrw launch grid exceeds hardware limits";
            return false;
        }
        int64_t ws_bytes = 0;
        if (splits > 1) {
            int64_t words = 0;
            if (!checked_mul(splits, ws_el, words) || !checked_mul(words, int64_t{4}, ws_bytes)) {
                why = "k8g wrw workspace overflows";
                return false;
            }
            if (!half_grid_ok(ceil_div(ws_el, 256), 1, 1, 256)) {
                why = "k8g wrw reduce grid exceeds hardware limits";
                return false;
            }
        }
        out.ws_bytes = ws_bytes;
    } else {
        int64_t tw = 0;
        if (!checked_mul(tiles, wins, tw) || !checked_mul(tw, nblk, blocks) ||
            !half_grid_ok(blocks, 1, 1, nw * 32)) {
            why = "k8g launch grid exceeds hardware limits";
            return false;
        }
        out.ws_bytes = 0;
    }

    // Ensure all kernel 32-bit products fit in int32_t.
    int64_t tho = 0, thw = 0, npix = 0;
    if (!checked_mul(th, d.ow, tho) || !checked_mul(th, d.w, thw) ||
        !checked_mul(ni, dir == HMR_CONV_BACKWARD_DATA ? thw : tho, npix) ||
        tho > INT32_MAX || thw > INT32_MAX || npix > INT32_MAX ||
        d.h * d.w > INT32_MAX || d.oh * d.ow > INT32_MAX ||
        icw > INT32_MAX || ir > INT32_MAX || xp > INT32_MAX || yp > INT32_MAX) {
        why = "k8g tile geometry overflows 32-bit index";
        return false;
    }

    K8gParams p{};
    p.n = static_cast<int>(d.n);
    p.c = static_cast<int>(d.c);
    p.h = static_cast<int>(d.h);
    p.w = static_cast<int>(d.w);
    p.oh = static_cast<int>(d.oh);
    p.ow = static_cast<int>(d.ow);
    p.st = static_cast<int>(s);
    p.th = static_cast<int>(th);
    p.ni = static_cast<int>(ni);
    p.tiles = static_cast<int>(tiles);
    p.wins = static_cast<int>(wins);
    p.nblk = static_cast<int>(nblk);
    p.ic = static_cast<int>(ic);
    p.ich = static_cast<int>(ich);
    p.icw = static_cast<int>(icw);
    p.ir = static_cast<int>(ir);
    p.units = static_cast<int>(units);
    p.splits = static_cast<int>(splits);
    p.tpp = static_cast<int>(tpp);
    p.yp = static_cast<int>(yp);
    p.xp = static_cast<int>(xp);
    p.zb = static_cast<int>(zb);
    p.d_ow = k8g_mkdv(p.ow);
    p.d_w = k8g_mkdv(p.w);
    p.d_tho = k8g_mkdv(static_cast<int>(tho));
    p.d_thw = k8g_mkdv(static_cast<int>(thw));
    for (int bb = 0; bb < 2; ++bb) {
        const int jc = (p.w - bb + 1) / 2;
        p.d_jc[bb] = k8g_mkdv(jc);
        p.d_per[bb] = k8g_mkdv((p.th / 2) * jc);
    }

    out.p = p;
    out.lds_bytes = lds;
    out.blocks = blocks;
    out.w_elems = ws_el;
    return true;
}

template <int DIR, int DT, int CG, int ST, int NW, bool MC>
void k8g_launch_typed(const hmr_conv_desc &d, const K8gPlan &plan, void *ws, hipStream_t s) {
    const dim3 grid(static_cast<unsigned>(plan.blocks), 1, 1);
    const unsigned threads = static_cast<unsigned>(NW * 32);
    const size_t lds = static_cast<size_t>(plan.lds_bytes);
    if constexpr (DIR == HMR_CONV_FORWARD) {
        const u16 *bias = d.has_bias ? in16(d.bias) : nullptr;
        launch_x_lds(k8g_fwd<DT, CG, ST, NW>, grid, threads, lds, s, in16(d.x), in16(d.weight),
                     bias, out16(d.y), plan.p);
    } else if constexpr (DIR == HMR_CONV_BACKWARD_DATA) {
        launch_x_lds(k8g_bwd<DT, CG, ST, NW, MC>, grid, threads, lds, s, in16(d.y), in16(d.weight),
                     out16(d.x), plan.p);
    } else {
        float *fws = static_cast<float *>(ws);
        launch_x_lds(k8g_wrw<DT, CG, ST, NW>, grid, threads, lds, s, in16(d.x), in16(d.y),
                     out16(d.weight), fws, plan.p);
        if (plan.p.splits > 1) {
            const dim3 rgrid(static_cast<unsigned>(ceil_div(plan.w_elems, 256)), 1, 1);
            launch_x(k8g_wrw_reduce<DT>, rgrid, 256, s, fws, out16(d.weight), plan.w_elems,
                     plan.p.splits);
        }
    }
}

template <int DIR, int DT, int CG, int NW, bool MC>
void k8g_launch_st(const hmr_conv_desc &d, const K8gPlan &plan, void *ws, hipStream_t s) {
    if (d.stride[0] == 1) {
        if constexpr (!MC) k8g_launch_typed<DIR, DT, CG, 1, NW, false>(d, plan, ws, s);
    } else {
        k8g_launch_typed<DIR, DT, CG, 2, NW, MC>(d, plan, ws, s);
    }
}

template <int DIR, int DT, int NW, bool MC>
void k8g_launch_cg(const hmr_conv_desc &d, const K8gPlan &plan, void *ws, hipStream_t s) {
    switch (d.c / d.groups) {
        case 4: k8g_launch_st<DIR, DT, 4, NW, MC>(d, plan, ws, s); break;
        case 8: k8g_launch_st<DIR, DT, 8, NW, MC>(d, plan, ws, s); break;
        case 16: k8g_launch_st<DIR, DT, 16, NW, MC>(d, plan, ws, s); break;
        default: k8g_launch_st<DIR, DT, 32, NW, MC>(d, plan, ws, s); break;
    }
}

template <int DIR, int NW, bool MC, const char *NAME>
std::string k8g_refusal(const hmr_conv_desc &d) {
    K8gPlan plan{};
    std::string why;
    k8g_build_plan(d, NAME, DIR, NW, MC, plan, why);
    return why;
}

template <int DIR, int NW, bool MC, const char *NAME>
bool k8g_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    K8gPlan plan{};
    std::string why;
    if (!k8g_build_plan(d, NAME, DIR, NW, MC, plan, why)) return false;
    bytes = plan.ws_bytes;
    return true;
}

template <int DIR, int NW, bool MC, const char *NAME>
void k8g_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    K8gPlan plan{};
    std::string why;
    if (!k8g_build_plan(d, NAME, DIR, NW, MC, plan, why)) return;
    if (d.dtype == HMR_F16) k8g_launch_cg<DIR, 0, NW, MC>(d, plan, ws, s);
    else k8g_launch_cg<DIR, 1, NW, MC>(d, plan, ws, s);
}

#define HMR_K8G_ENTRY(ID, STR, DIR, NW, MC) \
    static constexpr char kK8gName_##ID[] = STR;

HMR_K8G_ENTRY(f_w4, "k8g:f:w4", HMR_CONV_FORWARD, 4, false)
HMR_K8G_ENTRY(f_w8, "k8g:f:w8", HMR_CONV_FORWARD, 8, false)
HMR_K8G_ENTRY(b_w4, "k8g:b:w4", HMR_CONV_BACKWARD_DATA, 4, false)
HMR_K8G_ENTRY(b_w8, "k8g:b:w8", HMR_CONV_BACKWARD_DATA, 8, false)
HMR_K8G_ENTRY(b_w8m, "k8g:b:w8m", HMR_CONV_BACKWARD_DATA, 8, true)
HMR_K8G_ENTRY(w_w4, "k8g:w:w4", HMR_CONV_BACKWARD_WEIGHT, 4, false)
HMR_K8G_ENTRY(w_w8, "k8g:w:w8", HMR_CONV_BACKWARD_WEIGHT, 8, false)
#undef HMR_K8G_ENTRY

#define HMR_K8G_PATH(ID, DIR, NW, MC)                                            \
    HalfConvPath{kK8gName_##ID, DIR, k8g_refusal<DIR, NW, MC, kK8gName_##ID>,    \
                 k8g_workspace<DIR, NW, MC, kK8gName_##ID>,                      \
                 k8g_launch<DIR, NW, MC, kK8gName_##ID>}

}  // namespace

const HalfConvPath *k8g_paths() {
    static const HalfConvPath kTable[kK8gPaths] = {
        HMR_K8G_PATH(f_w4, HMR_CONV_FORWARD, 4, false),
        HMR_K8G_PATH(f_w8, HMR_CONV_FORWARD, 8, false),
        HMR_K8G_PATH(b_w4, HMR_CONV_BACKWARD_DATA, 4, false),
        HMR_K8G_PATH(b_w8, HMR_CONV_BACKWARD_DATA, 8, false),
        HMR_K8G_PATH(b_w8m, HMR_CONV_BACKWARD_DATA, 8, true),
        HMR_K8G_PATH(w_w4, HMR_CONV_BACKWARD_WEIGHT, 4, false),
        HMR_K8G_PATH(w_w8, HMR_CONV_BACKWARD_WEIGHT, 8, false),
    };
    return kTable;
}

#undef HMR_K8G_PATH

}  // namespace hmr
