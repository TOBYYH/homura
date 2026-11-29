// Grouped 3 x 3 convolution in F32 on the VALU (FMA accumulation, no intermediate rounding),
// ported from rocm-exp conv/k8v.hip (K8d).
//
// Legal shapes: 3 x 3, padding 1 on all sides, stride 1 or 2 (square), dilation 1,
// C == K, cg = C / groups in {4, 8, 16, 32}, C % max(16, cg) == 0,
// tensors below 2^28 floats (1 GiB), 4-byte aligned F32 pointers,
// dynamic LDS <= 65536 bytes.
//
// Sixteen forceable path entries (runtime th / ni / splits from gconv_runtime_params()):
//   fwd: k8v:f:w4v2, k8v:f:w4v2l, k8v:f:w8v2, k8v:f:w8v2l, k8v:f:w8v4
//   bwd: k8v:b:w4v2, k8v:b:w4v2l, k8v:b:w8v2, k8v:b:w8v2l, k8v:b:w8v4
//   wrw: k8v:w:w4v1, k8v:w:w4v2, k8v:w:w4v4, k8v:w:w8v1, k8v:w:w8v2, k8v:w:w8v4
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {

typedef float k8v_f32x4 __attribute__((ext_vector_type(4)));

struct K8vDv {
    unsigned m;
    int s;
};

inline K8vDv k8v_mkdv(int d) {
    if (d < 1) return K8vDv{0, 0};
    int s = 0;
    while ((int64_t{1} << s) < d) ++s;
    const uint64_t m =
        ((uint64_t{1} << 32) * ((uint64_t{1} << s) - static_cast<uint64_t>(d))) /
            static_cast<uint64_t>(d) +
        1;
    return K8vDv{static_cast<unsigned>(m), s};
}

__device__ __forceinline__ int k8v_dv(int n, K8vDv d) {
    return static_cast<int>((__umulhi(static_cast<unsigned>(n), d.m) +
                             static_cast<unsigned>(n)) >>
                            d.s);
}

struct K8vParams {
    int n, c, h, w, oh, ow;
    int th, ni, tiles, wins, nblk;
    int ic, ich, icw, ir;
    int units, splits, tpp, yp, xp, zb;
    K8vDv d_ow, d_w, d_tho, d_thw, d_jc[2], d_per[2], d_runs;
};

// Byte offset past every tensor (< 2^28 floats = 2^30 bytes); reads 0 from the buffer resource.
constexpr int kK8vOob = 0x60000000;
constexpr int64_t kK8vMaxElems = int64_t{1} << 28;

__device__ __forceinline__ rsrc_t k8v_rsrc(const float *q, size_t elems) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<float *>(q), 0,
                                             static_cast<int>(4 * elems), 0x31004000);
}

__device__ __forceinline__ float k8v_ldf(rsrc_t r, int voff, int soff) {
    return __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0));
}

// 4-byte-aligned 128-bit load of four F32 bits (lowers to align-4 global_load_b128 on gfx1201,
// avoiding 16-byte alignment UB on arbitrary F32 tensor views).
__device__ __forceinline__ u32x4 k8v_ld4_u4(const float *p) {
    u32x4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <int NT, int UB, class T, class FL, class FS>
__device__ __forceinline__ void k8v_walk_b(int na, int nb, int nc, int nd, FL &&load, FS &&store) {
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

template <int CG>
struct K8vWin {
    static constexpr int CB = CG < 16 ? 16 : CG;
    static constexpr int CBP = CB + 4;
    static constexpr int KO = CG < 8 ? CG : 8;
    static constexpr int SETS = CB / KO;
};

__host__ __device__ inline int64_t k8v_lds_x_floats64(const K8vParams &p, int cbp) {
    return static_cast<int64_t>(p.ni) * p.ir * p.icw * cbp;
}

template <int CB, int CBP, int NT, bool SPLIT>
__device__ __forceinline__ void k8v_load_tile(const float *__restrict__ src, float *xs,
                                              const K8vParams &p, int n0, int c0, int rb, int cb,
                                              int hs, int ws) {
    const int hw = hs * ws, ps = 4 * hw;
    const rsrc_t r = k8v_rsrc(src, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * hw);
    k8v_walk_b<NT, 4, k8v_f32x4>(
        p.ic, p.ir, CB / 4, p.ni,
        [&](int col, int row, int c4, int img, bool ok) {
            const int ih = rb + row, iw = cb + col, n = n0 + img;
            const bool in = ok && ih >= 0 && ih < hs && iw >= 0 && iw < ws && n < p.n;
            const int vo =
                in ? 4 * ((n * p.c + c0 + c4 * 4) * hw + ih * ws + iw) : kK8vOob;
            return k8v_f32x4{k8v_ldf(r, vo, 0), k8v_ldf(r, vo, ps), k8v_ldf(r, vo, 2 * ps),
                             k8v_ldf(r, vo, 3 * ps)};
        },
        [&](const k8v_f32x4 &v, int col, int row, int c4, int img) {
            const int pos = SPLIT ? (col & 1) * p.ich + (col >> 1) : col;
            *reinterpret_cast<k8v_f32x4 *>(xs + ((img * p.ir + row) * p.icw + pos) * CBP +
                                           c4 * 4) = v;
        });
}

template <int CG, int NT, bool BWD, int WIT>
__device__ __forceinline__ void k8v_fill_wls(const u32x4 (&v)[WIT], float *wls) {
    using Wn = K8vWin<CG>;
    constexpr int CB = Wn::CB, KO = Wn::KO, W4 = CB * CG * 9 / 4;
#pragma unroll
    for (int j = 0; j < WIT; ++j) {
        const int it = static_cast<int>(threadIdx.x) + j * NT;
        if (it >= W4) break;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = it * 4 + e, kl = i / (CG * 9), cc = (i / 9) % CG, t = i % 9;
            const int ch = BWD ? (kl / CG) * CG + cc : kl;
            const int c = BWD ? kl % CG : cc;
            const unsigned u = v[j][e];
            wls[((ch / KO * 9 + t) * CG + c) * KO + ch % KO] = __builtin_bit_cast(float, u);
        }
    }
}

template <int CG, int ST, int NW, int V, bool WL>
__global__ __launch_bounds__(NW * 32) void k8v_fwd(const float *__restrict__ x,
                                                   const float *__restrict__ w,
                                                   const float *__restrict__ bias,
                                                   float *__restrict__ y, K8vParams p) {
    using Wn = K8vWin<CG>;
    constexpr int CB = Wn::CB, CBP = Wn::CBP, KO = Wn::KO, SETS = Wn::SETS;
    constexpr int NT = NW * 32, PW = NW / SETS;
    extern __shared__ __attribute__((aligned(16))) float lds[];
    unsigned b = blockIdx.x;
    const int tile = static_cast<int>(b % static_cast<unsigned>(p.tiles));
    b /= static_cast<unsigned>(p.tiles);
    const int win = static_cast<int>(b % static_cast<unsigned>(p.wins));
    const unsigned nb_u = b / static_cast<unsigned>(p.wins);
    if (nb_u >= static_cast<unsigned>(p.nblk)) return;
    const int nb = static_cast<int>(nb_u);
    const int n0 = nb * p.ni, oh0 = tile * p.th, c0 = win * CB;
    const int ih0 = oh0 * ST - 1;
    float *wls = lds + static_cast<size_t>(k8v_lds_x_floats64(p, CBP));
    constexpr int W4 = CB * CG * 9 / 4, WIT = WL ? (W4 + NT - 1) / NT : 1;
    u32x4 wv[WIT];
    if constexpr (WL) {
        const float *wbase = w + static_cast<size_t>(c0) * CG * 9;
#pragma unroll
        for (int j = 0; j < WIT; ++j) {
            const int it = static_cast<int>(threadIdx.x) + j * NT;
            const int idx = it < W4 ? it : W4 - 1;
            wv[j] = k8v_ld4_u4(wbase + static_cast<size_t>(idx) * 4);
        }
    }
    k8v_load_tile<CB, CBP, NT, ST == 2>(x, lds, p, n0, c0, ih0, -1, p.h, p.w);
    if constexpr (WL) k8v_fill_wls<CG, NT, false>(wv, wls);
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int set = wave % SETS, pw = wave / SETS;
    const int kl0 = set * KO, g0 = (kl0 / CG) * CG;
    const float *wk = w + static_cast<size_t>(c0 + kl0) * CG * 9;
    const int tho = p.th * p.ow, npix = p.ni * tho;
    const size_t ohw = static_cast<size_t>(p.oh) * static_cast<size_t>(p.ow);

    for (int ch = pw; ch * 32 * V < npix; ch += PW) {
        float acc[KO][V];
        int base[V];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            int q = ch * 32 * V + lane + 32 * j;
            if (q >= npix) q = npix - 1;
            const int img = k8v_dv(q, p.d_tho), rem = q - img * tho;
            const int orow = k8v_dv(rem, p.d_ow), ocol = rem - orow * p.ow;
            base[j] = (img * p.ir + orow * ST) * p.icw + ocol;
#pragma unroll
            for (int ko = 0; ko < KO; ++ko) acc[ko][j] = 0.f;
        }
#pragma unroll 1
        for (int t = 0; t < 9; ++t) {
            const int r = t / 3, s = t - r * 3;
            const int off = r * p.icw + (ST == 1 ? s : (s & 1) * p.ich + (s >> 1));
#pragma unroll 1
            for (int c4 = 0; c4 < CG / 4; ++c4) {
                k8v_f32x4 xv[V];
#pragma unroll
                for (int j = 0; j < V; ++j) {
                    xv[j] = *reinterpret_cast<const k8v_f32x4 *>(lds + (base[j] + off) * CBP + g0 +
                                                                 c4 * 4);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int cc = c4 * 4 + e;
#pragma unroll
                    for (int ko = 0; ko < KO; ++ko) {
                        const float wf = WL ? wls[((set * 9 + t) * CG + cc) * KO + ko]
                                            : wk[(ko * CG + cc) * 9 + t];
#pragma unroll
                        for (int j = 0; j < V; ++j) {
                            acc[ko][j] = __builtin_fmaf(xv[j][e], wf, acc[ko][j]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const int q = ch * 32 * V + lane + 32 * j;
            if (q >= npix) continue;
            const int img = k8v_dv(q, p.d_tho), rem = q - img * tho;
            const int orow = k8v_dv(rem, p.d_ow);
            if (n0 + img >= p.n || oh0 + orow >= p.oh) continue;
#pragma unroll
            for (int ko = 0; ko < KO; ++ko) {
                const int k = c0 + kl0 + ko;
                const float out_v = bias != nullptr ? (acc[ko][j] + bias[k]) : acc[ko][j];
                y[(static_cast<size_t>(n0 + img) * p.c + k) * ohw +
                  static_cast<size_t>(oh0) * p.ow + static_cast<size_t>(rem)] = out_v;
            }
        }
    }
}

template <int CG, int ST, int NW, int V, bool WL>
__global__ __launch_bounds__(NW * 32) void k8v_bwd(const float *__restrict__ dy,
                                                   const float *__restrict__ w,
                                                   float *__restrict__ dx, K8vParams p) {
    using Wn = K8vWin<CG>;
    constexpr int CB = Wn::CB, CBP = Wn::CBP, KO = Wn::KO, SETS = Wn::SETS;
    constexpr int NT = NW * 32, PW = NW / SETS;
    extern __shared__ __attribute__((aligned(16))) float lds[];
    unsigned b = blockIdx.x;
    const int tile = static_cast<int>(b % static_cast<unsigned>(p.tiles));
    b /= static_cast<unsigned>(p.tiles);
    const int win = static_cast<int>(b % static_cast<unsigned>(p.wins));
    const unsigned nb_u = b / static_cast<unsigned>(p.wins);
    if (nb_u >= static_cast<unsigned>(p.nblk)) return;
    const int nb = static_cast<int>(nb_u);
    const int n0 = nb * p.ni, ih0 = tile * p.th, c0 = win * CB;
    const int rb = ST == 1 ? ih0 - 1 : ih0 / 2;
    unsigned *msk = reinterpret_cast<unsigned *>(lds + static_cast<size_t>(k8v_lds_x_floats64(p, CBP)));
    if (static_cast<int>(threadIdx.x) < CB) msk[threadIdx.x] = 0;

    constexpr int W4 = CB * CG * 9 / 4, WIT = (W4 + NT - 1) / NT;
    u32x4 wv[WIT];
    {
        const float *wbase = w + static_cast<size_t>(c0) * CG * 9;
#pragma unroll
        for (int j = 0; j < WIT; ++j) {
            const int it = static_cast<int>(threadIdx.x) + j * NT;
            const int idx = it < W4 ? it : W4 - 1;
            wv[j] = k8v_ld4_u4(wbase + static_cast<size_t>(idx) * 4);
        }
    }
    k8v_load_tile<CB, CBP, NT, false>(dy, lds, p, n0, c0, rb, ST == 1 ? -1 : 0, p.oh, p.ow);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < WIT; ++j) {
        const int it = static_cast<int>(threadIdx.x) + j * NT;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if ((wv[j][e] & 0x7f800000u) == 0x7f800000u && it < W4) {
                const int i = it * 4 + e;
                atomicOr(&msk[(i / (CG * 9)) / CG * CG + (i / 9) % CG], 1u << (i % 9));
            }
        }
    }
    float *wls = reinterpret_cast<float *>(msk + CB);
    if constexpr (WL) k8v_fill_wls<CG, NT, true>(wv, wls);
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int set = wave % SETS, pw = wave / SETS;
    const int cl0 = set * KO, g0 = (cl0 / CG) * CG, cc0 = cl0 - g0;
    const float *wg = w + static_cast<size_t>(c0 + g0) * CG * 9;
    unsigned mw = 0;
#pragma unroll
    for (int co = 0; co < KO; ++co) mw |= msk[cl0 + co];
    mw = __builtin_amdgcn_readfirstlane(mw);
    const bool guarded = mw != 0;
    const size_t hw = static_cast<size_t>(p.h) * static_cast<size_t>(p.w);
    const int thw = p.th * p.w;

    auto body = [&](auto g_c, auto nr_c, auto nc_c, auto a_c, auto b_c, int npix, auto pix_of) {
        constexpr bool G = decltype(g_c)::value;
        constexpr int NR = decltype(nr_c)::value, NC = decltype(nc_c)::value;
        constexpr int A = decltype(a_c)::value, B = decltype(b_c)::value;
        for (int ch = pw; ch * 32 * V < npix; ch += PW) {
            float acc[KO][V];
            int base[V], ih[V], iw[V], im[V];
#pragma unroll
            for (int j = 0; j < V; ++j) {
                int q = ch * 32 * V + lane + 32 * j;
                if (q >= npix) q = npix - 1;
                pix_of(q, im[j], ih[j], iw[j], base[j]);
#pragma unroll
                for (int ko = 0; ko < KO; ++ko) acc[ko][j] = 0.f;
            }
#pragma unroll 1
            for (int ri = 0; ri < NR; ++ri) {
#pragma unroll 1
                for (int si = 0; si < NC; ++si) {
                    const int r = ST == 1 ? 2 - ri : (A ? (ri == 0 ? 0 : 2) : 1);
                    const int s = ST == 1 ? 2 - si : (B ? (si == 0 ? 0 : 2) : 1);
                    const int dr = ST == 1 ? ri : (A && ri == 0 ? 1 : 0);
                    const int dc = ST == 1 ? si : (B && si == 0 ? 1 : 0);
                    const int t = r * 3 + s;
                    float ok[V];
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        ok[j] = 1.f;
                        if constexpr (G) {
                            const int th = ih[j] + 1 - r, tw = iw[j] + 1 - s;
                            const bool ex = th >= 0 && tw >= 0 && th / ST < p.oh && tw / ST < p.ow;
                            ok[j] = ex ? 1.f : 0.f;
                        }
                    }
#pragma unroll 1
                    for (int c4 = 0; c4 < CG / 4; ++c4) {
                        k8v_f32x4 yv[V];
#pragma unroll
                        for (int j = 0; j < V; ++j) {
                            yv[j] = *reinterpret_cast<const k8v_f32x4 *>(
                                lds + (base[j] + dr * p.icw + dc) * CBP + g0 + c4 * 4);
                        }
                        float wbuf[4][KO];
                        if constexpr (!WL) {
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const int kk = c4 * 4 + e;
#pragma unroll
                                for (int ko = 0; ko < KO; ++ko) {
                                    wbuf[e][ko] = wg[(kk * CG + cc0 + ko) * 9 + t];
                                }
                            }
                        }
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int kk = c4 * 4 + e;
#pragma unroll
                            for (int ko = 0; ko < KO; ++ko) {
                                const float wf = WL ? wls[((set * 9 + t) * CG + kk) * KO + ko]
                                                    : wbuf[e][ko];
#pragma unroll
                                for (int j = 0; j < V; ++j) {
                                    if constexpr (G) {
                                        const float wj = ok[j] != 0.f ? wf : 0.f;
                                        acc[ko][j] = __builtin_fmaf(yv[j][e], wj, acc[ko][j]);
                                    } else {
                                        acc[ko][j] = __builtin_fmaf(yv[j][e], wf, acc[ko][j]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < V; ++j) {
                const int q = ch * 32 * V + lane + 32 * j;
                if (q >= npix || n0 + im[j] >= p.n || ih[j] >= p.h) continue;
#pragma unroll
                for (int ko = 0; ko < KO; ++ko) {
                    dx[(static_cast<size_t>(n0 + im[j]) * p.c + c0 + cl0 + ko) * hw +
                       static_cast<size_t>(ih[j]) * p.w + iw[j]] = acc[ko][j];
                }
            }
        }
    };

    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1>;
    using I3 = std::integral_constant<int, 3>;
    auto body2 = [&](auto nr_c, auto nc_c, auto a_c, auto b_c, int npix, auto pix_of) {
        if (guarded) body(std::true_type{}, nr_c, nc_c, a_c, b_c, npix, pix_of);
        else body(std::false_type{}, nr_c, nc_c, a_c, b_c, npix, pix_of);
    };
    if constexpr (ST == 1) {
        body2(I3{}, I3{}, I0{}, I0{}, p.ni * thw,
              [&](int q, int &img, int &ihv, int &iwv, int &base) {
                  img = k8v_dv(q, p.d_thw);
                  const int rem = q - img * thw, lr = k8v_dv(rem, p.d_w);
                  iwv = rem - lr * p.w;
                  ihv = ih0 + lr;
                  base = (img * p.ir + lr) * p.icw + iwv;
              });
    } else {
        const int hr = p.th / 2;
        auto cls = [&](auto a_c, auto b_c) {
            constexpr int A = decltype(a_c)::value, B = decltype(b_c)::value;
            const int jc = (p.w - B + 1) / 2;
            if (jc <= 0) return;
            const int per = hr * jc;
            const K8vDv dper = p.d_per[B], djc = p.d_jc[B];
            body2(std::integral_constant<int, A ? 2 : 1>{},
                  std::integral_constant<int, B ? 2 : 1>{}, a_c, b_c, p.ni * per,
                  [&](int q, int &img, int &ihv, int &iwv, int &base) {
                      img = k8v_dv(q, dper);
                      const int rem = q - img * per, i = k8v_dv(rem, djc), j = rem - i * jc;
                      ihv = ih0 + 2 * i + A;
                      iwv = 2 * j + B;
                      base = (img * p.ir + i) * p.icw + j;
                  });
        };
        cls(I0{}, I0{});
        cls(I0{}, I1{});
        cls(I1{}, I0{});
        cls(I1{}, I1{});
    }
}

template <int CG, int ST, int NW, int V>
__global__ __launch_bounds__(NW * 32) void k8v_wrw(const float *__restrict__ x,
                                                   const float *__restrict__ dy,
                                                   float *__restrict__ dw, float *__restrict__ ws,
                                                   K8vParams p) {
    using Wn = K8vWin<CG>;
    constexpr int CB = Wn::CB, KO = Wn::KO, NT = NW * 32;
    constexpr int ROLES = (CB / KO) * CG, NS = NT / ROLES;
    if constexpr (NS == 0) return;
    extern __shared__ __attribute__((aligned(16))) float lds[];
    float *ys = lds;
    float *xs = lds + static_cast<size_t>(CB) * p.yp;
    float *red = lds;

    const unsigned bx = blockIdx.x;
    const int win = static_cast<int>(bx % static_cast<unsigned>(p.wins));
    const unsigned sp_u = bx / static_cast<unsigned>(p.wins);
    if (sp_u >= static_cast<unsigned>(p.splits)) return;
    const int sp = static_cast<int>(sp_u);
    const int c0 = win * CB, tid = static_cast<int>(threadIdx.x);
    const int u0 = static_cast<int>(static_cast<int64_t>(sp) * p.units / p.splits);
    const int u1 = static_cast<int>(static_cast<int64_t>(sp + 1) * p.units / p.splits);
    const int hw = p.h * p.w, ohw = p.oh * p.ow;
    const rsrc_t rx = k8v_rsrc(x, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * hw);
    const rsrc_t ry = k8v_rsrc(dy, static_cast<size_t>(p.n) * static_cast<size_t>(p.c) * ohw);
    const int xplane = p.ir * p.icw;
    for (int i = tid; i < CB * (p.xp - xplane); i += NT) {
        xs[(i / (p.xp - xplane)) * p.xp + xplane + i % (p.xp - xplane)] = 0.f;
    }

    const int role = tid % ROLES, stream = tid / ROLES;
    const int kset = role / CG, cc = role % CG;
    const int kl0 = kset * KO, g0 = (kl0 / CG) * CG;
    const int cx = g0 + cc;
    float acc[KO][9];
#pragma unroll
    for (int ko = 0; ko < KO; ++ko) {
#pragma unroll
        for (int t = 0; t < 9; ++t) acc[ko][t] = 0.f;
    }
    const int runs = (p.ow + V - 1) / V;

    for (int u = u0; u < u1; ++u) {
        const int n = u / p.tiles, oh0 = (u % p.tiles) * p.th;
        const int vrows = p.oh - oh0 < p.th ? p.oh - oh0 : p.th, vpix = vrows * p.ow;
        __syncthreads();
        k8v_walk_b<NT, 4, k8v_f32x4>(
            p.tpp, CB / 4, 1, 1,
            [&](int q, int k4, int, int, bool ok) {
                const int vo =
                    ok && q < vpix ? 4 * ((n * p.c + c0 + k4 * 4) * ohw + oh0 * p.ow + q)
                                   : kK8vOob;
                return k8v_f32x4{k8v_ldf(ry, vo, 0), k8v_ldf(ry, vo, 4 * ohw),
                                 k8v_ldf(ry, vo, 8 * ohw), k8v_ldf(ry, vo, 12 * ohw)};
            },
            [&](const k8v_f32x4 &v, int q, int k4, int, int) {
#pragma unroll
                for (int e = 0; e < 4; ++e) ys[(k4 * 4 + e) * p.yp + q] = v[e];
            });
        const int ih0 = oh0 * ST - 1;
        k8v_walk_b<NT, 4, k8v_f32x4>(
            p.ic, p.ir, CB / 4, 1,
            [&](int col, int row, int c4, int, bool ok) {
                const int ih = ih0 + row, iw = col - 1;
                const bool in = ok && ih >= 0 && ih < p.h && iw >= 0 && iw < p.w;
                const int vo =
                    in ? 4 * ((n * p.c + c0 + c4 * 4) * hw + ih * p.w + iw) : kK8vOob;
                return k8v_f32x4{k8v_ldf(rx, vo, 0), k8v_ldf(rx, vo, 4 * hw),
                                 k8v_ldf(rx, vo, 8 * hw), k8v_ldf(rx, vo, 12 * hw)};
            },
            [&](const k8v_f32x4 &v, int col, int row, int c4, int) {
                const int pos = row * p.icw + (ST == 1 ? col : (col & 1) * p.ich + (col >> 1));
#pragma unroll
                for (int e = 0; e < 4; ++e) xs[(c4 * 4 + e) * p.xp + pos] = v[e];
            });
        __syncthreads();
        for (int it = stream; it < vrows * runs; it += NS) {
            const int orow = k8v_dv(it, p.d_runs), col0 = (it - orow * runs) * V;
            bool ok[V];
            float d[KO][V];
#pragma unroll
            for (int v = 0; v < V; ++v) {
                ok[v] = col0 + v < p.ow;
                const int q = orow * p.ow + (ok[v] ? col0 + v : 0);
#pragma unroll
                for (int ko = 0; ko < KO; ++ko) {
                    d[ko][v] = ok[v] ? ys[(kl0 + ko) * p.yp + q] : 0.f;
                }
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float *xr = xs + cx * p.xp + (orow * ST + r) * p.icw;
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float xv[V];
#pragma unroll
                    for (int v = 0; v < V; ++v) {
                        const int pos =
                            ST == 1 ? col0 + v + s : (s & 1) * p.ich + col0 + v + (s >> 1);
                        xv[v] = ok[v] ? xr[pos] : 0.f;
                    }
#pragma unroll
                    for (int ko = 0; ko < KO; ++ko) {
#pragma unroll
                        for (int v = 0; v < V; ++v) {
                            acc[ko][r * 3 + s] =
                                __builtin_fmaf(d[ko][v], xv[v], acc[ko][r * 3 + s]);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int h = NS / 2; h >= 1; h /= 2) {
        if (stream >= h && stream < 2 * h) {
            float *dst = red + static_cast<size_t>(stream - h) * KO * 9 * ROLES;
#pragma unroll
            for (int ko = 0; ko < KO; ++ko) {
#pragma unroll
                for (int t = 0; t < 9; ++t) dst[(ko * 9 + t) * ROLES + role] = acc[ko][t];
            }
        }
        __syncthreads();
        if (stream < h) {
            const float *src = red + static_cast<size_t>(stream) * KO * 9 * ROLES;
#pragma unroll
            for (int ko = 0; ko < KO; ++ko) {
#pragma unroll
                for (int t = 0; t < 9; ++t) acc[ko][t] += src[(ko * 9 + t) * ROLES + role];
            }
        }
        __syncthreads();
    }
    if (stream != 0) return;
#pragma unroll
    for (int ko = 0; ko < KO; ++ko) {
        const size_t o = (static_cast<size_t>(c0 + kl0 + ko) * CG + cc) * 9;
        float *dst = p.splits == 1 ? dw + o
                                   : ws + static_cast<size_t>(sp) * static_cast<size_t>(p.c) * CG * 9 + o;
#pragma unroll
        for (int t = 0; t < 9; ++t) dst[t] = acc[ko][t];
    }
}

__global__ __launch_bounds__(256) void k8v_wrw_reduce(const float *__restrict__ ws,
                                                      float *__restrict__ dw, int64_t elems,
                                                      int splits) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= elems) return;
    float acc = 0.f;
    for (int s = 0; s < splits; ++s) acc += ws[static_cast<size_t>(s) * elems + i];
    dw[i] = acc;
}

struct K8vPlan {
    K8vParams p;
    int64_t lds_bytes;
    int64_t blocks;
    int64_t ws_bytes;
    int64_t w_elems;
};

bool k8v_build_plan(const hmr_conv_desc &d, const char *name, int dir, int nw, int v, bool wl,
                    K8vPlan &out, std::string &why) {
    if (d.dtype != HMR_F32) {
        why = "k8v computes F32 only";
        return false;
    }
    if (d.n <= 0 || d.h <= 0 || d.w <= 0) {
        why = "empty input";
        return false;
    }
    if (d.kh != 3 || d.kw != 3 || d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 ||
        d.padding[3] != 1 || d.dilation[0] != 1 || d.dilation[1] != 1 ||
        (d.stride[0] != 1 && d.stride[0] != 2) || d.stride[1] != d.stride[0]) {
        why = "k8v requires 3 x 3, padding 1, stride 1 or 2, dilation 1";
        return false;
    }
    if (d.k != d.c) {
        why = "k8v requires C == K";
        return false;
    }
    const int64_t cg = d.c / d.groups;
    if (cg != 4 && cg != 8 && cg != 16 && cg != 32) {
        why = "k8v requires cg in {4, 8, 16, 32}";
        return false;
    }
    const int64_t cb = cg < 16 ? 16 : cg;
    const int64_t ko = cg < 8 ? cg : 8;
    if (d.c % cb != 0) {
        why = "k8v requires C divisible by max(16, cg)";
        return false;
    }
    if (dir != HMR_CONV_BACKWARD_WEIGHT && nw % (cb / ko) != 0) {
        why = "k8v waves must be a multiple of channel sets";
        return false;
    }
    if (dir == HMR_CONV_BACKWARD_WEIGHT && (nw * 32) % ((cb / ko) * cg) != 0) {
        why = "k8v wrw threads must be a multiple of roles";
        return false;
    }

    int64_t xs = 0, ys = 0, ws_el = 0, tmp = 0;
    if (!checked_mul(d.n, d.c, tmp) || !checked_mul(tmp, d.h, tmp) ||
        !checked_mul(tmp, d.w, xs) || !checked_mul(d.n, d.k, tmp) ||
        !checked_mul(tmp, d.oh, tmp) || !checked_mul(tmp, d.ow, ys) ||
        !checked_mul(d.c, cg, tmp) || !checked_mul(tmp, int64_t{9}, ws_el)) {
        why = "tensor element count overflows";
        return false;
    }
    if (xs >= kK8vMaxElems || ys >= kK8vMaxElems || ws_el >= kK8vMaxElems) {
        why = "k8v requires every tensor below 2^28 elements";
        return false;
    }
    for (const void *ptr : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                            static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(ptr) % 4 != 0) {
            why = "unaligned F32 tensor";
            return false;
        }
    }
    if (d.has_bias && reinterpret_cast<uintptr_t>(d.bias) % 4 != 0) {
        why = "unaligned F32 bias";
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
                why = "k8v wrw units overflow";
                return false;
            }
            splits = std::min<int64_t>(sp_req, units);
            if (!checked_mul(th, d.ow, tpp)) {
                why = "k8v wrw tile overflows";
                return false;
            }
            yp = tpp | 1;
            if (!checked_mul(ir, icw, zb) || !checked_add(zb, 2 * icw + ich + 3, xp)) {
                why = "k8v wrw LDS size overflows";
                return false;
            }
            xp |= 1;
            int64_t y_el = 0, x_el = 0, sum_el = 0, tile_b = 0;
            if (!checked_mul(cb, yp, y_el) || !checked_mul(cb, xp, x_el) ||
                !checked_add(y_el, x_el, sum_el) || !checked_mul(sum_el, int64_t{4}, tile_b)) {
                why = "k8v wrw LDS size overflows";
                return false;
            }
            const int64_t roles = (cb / ko) * cg;
            const int64_t ns = (nw * 32) / roles;
            const int64_t red_b = (ns / 2) * ko * 9 * roles * 4;
            lds = std::max(tile_b, red_b);
        } else {
            int64_t x_el = 0, x_b = 0, extra = cb * 4 + (wl ? cb * cg * 9 * 4 : 0);
            if (!checked_mul(ni, ir, x_el) || !checked_mul(x_el, icw, x_el) ||
                !checked_mul(x_el, cb + 4, x_el) || !checked_mul(x_el, int64_t{4}, x_b) ||
                !checked_add(x_b, extra, lds)) {
                why = "k8v fwd LDS size overflows";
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
        int64_t x_el = 0, x_b = 0, extra = cb * 4 + (wl ? cb * cg * 9 * 4 : 0);
        if (!checked_mul(ni, ir, x_el) || !checked_mul(x_el, icw, x_el) ||
            !checked_mul(x_el, cb + 4, x_el) || !checked_mul(x_el, int64_t{4}, x_b) ||
            !checked_add(x_b, extra, lds)) {
            why = "k8v bwd LDS size overflows";
            return false;
        }
    }

    if (lds > 65536) {
        why = "k8v LDS exceeds 64 KiB";
        return false;
    }

    int64_t blocks = 0;
    if (dir == HMR_CONV_BACKWARD_WEIGHT) {
        if (!checked_mul(wins, splits, blocks) || !half_grid_ok(blocks, 1, 1, nw * 32)) {
            why = "k8v wrw launch grid exceeds hardware limits";
            return false;
        }
        int64_t ws_bytes = 0;
        if (splits > 1) {
            int64_t words = 0;
            if (!checked_mul(splits, ws_el, words) || !checked_mul(words, int64_t{4}, ws_bytes)) {
                why = "k8v wrw workspace overflows";
                return false;
            }
            if (!half_grid_ok(ceil_div(ws_el, 256), 1, 1, 256)) {
                why = "k8v wrw reduce grid exceeds hardware limits";
                return false;
            }
        }
        out.ws_bytes = ws_bytes;
    } else {
        int64_t tw = 0;
        if (!checked_mul(tiles, wins, tw) || !checked_mul(tw, nblk, blocks) ||
            !half_grid_ok(blocks, 1, 1, nw * 32)) {
            why = "k8v launch grid exceeds hardware limits";
            return false;
        }
        out.ws_bytes = 0;
    }

    int64_t tho = 0, thw = 0, npix = 0;
    if (!checked_mul(th, d.ow, tho) || !checked_mul(th, d.w, thw) ||
        !checked_mul(ni, dir == HMR_CONV_BACKWARD_DATA ? thw : tho, npix) ||
        tho > INT32_MAX || thw > INT32_MAX || npix > INT32_MAX ||
        d.h * d.w > INT32_MAX || d.oh * d.ow > INT32_MAX ||
        icw > INT32_MAX || ir > INT32_MAX || xp > INT32_MAX || yp > INT32_MAX) {
        why = "k8v tile geometry overflows 32-bit index";
        return false;
    }

    K8vParams p{};
    p.n = static_cast<int>(d.n);
    p.c = static_cast<int>(d.c);
    p.h = static_cast<int>(d.h);
    p.w = static_cast<int>(d.w);
    p.oh = static_cast<int>(d.oh);
    p.ow = static_cast<int>(d.ow);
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
    p.d_ow = k8v_mkdv(p.ow);
    p.d_w = k8v_mkdv(p.w);
    p.d_tho = k8v_mkdv(static_cast<int>(tho));
    p.d_thw = k8v_mkdv(static_cast<int>(thw));
    for (int bb = 0; bb < 2; ++bb) {
        const int jc = (p.w - bb + 1) / 2;
        p.d_jc[bb] = k8v_mkdv(jc);
        p.d_per[bb] = k8v_mkdv((p.th / 2) * jc);
    }
    p.d_runs = k8v_mkdv(static_cast<int>(ceil_div(int64_t{p.ow}, int64_t{v})));

    out.p = p;
    out.lds_bytes = lds;
    out.blocks = blocks;
    out.w_elems = ws_el;
    return true;
}

template <int DIR, int CG, int ST, int NW, int V, bool WL>
void k8v_launch_typed(const hmr_conv_desc &d, const K8vPlan &plan, void *ws, hipStream_t s) {
    const dim3 grid(static_cast<unsigned>(plan.blocks), 1, 1);
    const unsigned threads = static_cast<unsigned>(NW * 32);
    const size_t lds = static_cast<size_t>(plan.lds_bytes);
    if constexpr (DIR == HMR_CONV_FORWARD) {
        const float *bias = d.has_bias ? static_cast<const float *>(d.bias) : nullptr;
        launch_x_lds(k8v_fwd<CG, ST, NW, V, WL>, grid, threads, lds, s,
                     static_cast<const float *>(d.x), static_cast<const float *>(d.weight), bias,
                     static_cast<float *>(d.y), plan.p);
    } else if constexpr (DIR == HMR_CONV_BACKWARD_DATA) {
        // On gfx1201, k8v_bwd<8, 2, 8, 2, false> compiles to 48 VGPRs (allowing 5 WGs/WGP at
        // 11.7 KiB LDS), which thrashes L1/L2 memory queues (~1.8x slower than 2 WGs/WGP).
        // Floor dynamic LDS at 24 KiB to cap concurrency at 2 WGs/WGP without changing legality.
        const size_t launch_lds =
            (ST == 2 && NW == 8 && CG == 8 && !WL) ? std::max<size_t>(lds, 24576) : lds;
        launch_x_lds(k8v_bwd<CG, ST, NW, V, WL>, grid, threads, launch_lds, s,
                     static_cast<const float *>(d.y), static_cast<const float *>(d.weight),
                     static_cast<float *>(d.x), plan.p);
    } else {
        float *fws = static_cast<float *>(ws);
        launch_x_lds(k8v_wrw<CG, ST, NW, V>, grid, threads, lds, s,
                     static_cast<const float *>(d.x), static_cast<const float *>(d.y),
                     static_cast<float *>(d.weight), fws, plan.p);
        if (plan.p.splits > 1) {
            const dim3 rgrid(static_cast<unsigned>(ceil_div(plan.w_elems, 256)), 1, 1);
            launch_x(k8v_wrw_reduce, rgrid, 256, s, fws, static_cast<float *>(d.weight),
                     plan.w_elems, plan.p.splits);
        }
    }
}

template <int DIR, int CG, int NW, int V, bool WL>
void k8v_launch_st(const hmr_conv_desc &d, const K8vPlan &plan, void *ws, hipStream_t s) {
    if (d.stride[0] == 1) k8v_launch_typed<DIR, CG, 1, NW, V, WL>(d, plan, ws, s);
    else k8v_launch_typed<DIR, CG, 2, NW, V, WL>(d, plan, ws, s);
}

template <int DIR, int NW, int V, bool WL>
void k8v_launch_cg(const hmr_conv_desc &d, const K8vPlan &plan, void *ws, hipStream_t s) {
    switch (d.c / d.groups) {
        case 4: k8v_launch_st<DIR, 4, NW, V, WL>(d, plan, ws, s); break;
        case 8: k8v_launch_st<DIR, 8, NW, V, WL>(d, plan, ws, s); break;
        case 16: k8v_launch_st<DIR, 16, NW, V, WL>(d, plan, ws, s); break;
        default: k8v_launch_st<DIR, 32, NW, V, WL>(d, plan, ws, s); break;
    }
}

template <int DIR, int NW, int V, bool WL, const char *NAME>
std::string k8v_refusal(const hmr_conv_desc &d) {
    K8vPlan plan{};
    std::string why;
    k8v_build_plan(d, NAME, DIR, NW, V, WL, plan, why);
    return why;
}

template <int DIR, int NW, int V, bool WL, const char *NAME>
bool k8v_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    K8vPlan plan{};
    std::string why;
    if (!k8v_build_plan(d, NAME, DIR, NW, V, WL, plan, why)) return false;
    bytes = plan.ws_bytes;
    return true;
}

template <int DIR, int NW, int V, bool WL, const char *NAME>
void k8v_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    K8vPlan plan{};
    std::string why;
    if (!k8v_build_plan(d, NAME, DIR, NW, V, WL, plan, why)) return;
    k8v_launch_cg<DIR, NW, V, WL>(d, plan, ws, s);
}

#define HMR_K8V_ENTRY(ID, STR) static constexpr char kK8vName_##ID[] = STR;

HMR_K8V_ENTRY(f_w4v2, "k8v:f:w4v2")
HMR_K8V_ENTRY(f_w4v2l, "k8v:f:w4v2l")
HMR_K8V_ENTRY(f_w8v2, "k8v:f:w8v2")
HMR_K8V_ENTRY(f_w8v2l, "k8v:f:w8v2l")
HMR_K8V_ENTRY(f_w8v4, "k8v:f:w8v4")
HMR_K8V_ENTRY(b_w4v2, "k8v:b:w4v2")
HMR_K8V_ENTRY(b_w4v2l, "k8v:b:w4v2l")
HMR_K8V_ENTRY(b_w8v2, "k8v:b:w8v2")
HMR_K8V_ENTRY(b_w8v2l, "k8v:b:w8v2l")
HMR_K8V_ENTRY(b_w8v4, "k8v:b:w8v4")
HMR_K8V_ENTRY(w_w4v1, "k8v:w:w4v1")
HMR_K8V_ENTRY(w_w4v2, "k8v:w:w4v2")
HMR_K8V_ENTRY(w_w4v4, "k8v:w:w4v4")
HMR_K8V_ENTRY(w_w8v1, "k8v:w:w8v1")
HMR_K8V_ENTRY(w_w8v2, "k8v:w:w8v2")
HMR_K8V_ENTRY(w_w8v4, "k8v:w:w8v4")
#undef HMR_K8V_ENTRY

#define HMR_K8V_PATH(ID, DIR, NW, V, WL)                                                \
    HalfConvPath{kK8vName_##ID, DIR, k8v_refusal<DIR, NW, V, WL, kK8vName_##ID>,        \
                 k8v_workspace<DIR, NW, V, WL, kK8vName_##ID>,                          \
                 k8v_launch<DIR, NW, V, WL, kK8vName_##ID>}

}  // namespace

const HalfConvPath *k8v_paths() {
    static const HalfConvPath kTable[kK8vPaths] = {
        HMR_K8V_PATH(f_w4v2, HMR_CONV_FORWARD, 4, 2, false),
        HMR_K8V_PATH(f_w4v2l, HMR_CONV_FORWARD, 4, 2, true),
        HMR_K8V_PATH(f_w8v2, HMR_CONV_FORWARD, 8, 2, false),
        HMR_K8V_PATH(f_w8v2l, HMR_CONV_FORWARD, 8, 2, true),
        HMR_K8V_PATH(f_w8v4, HMR_CONV_FORWARD, 8, 4, false),
        HMR_K8V_PATH(b_w4v2, HMR_CONV_BACKWARD_DATA, 4, 2, false),
        HMR_K8V_PATH(b_w4v2l, HMR_CONV_BACKWARD_DATA, 4, 2, true),
        HMR_K8V_PATH(b_w8v2, HMR_CONV_BACKWARD_DATA, 8, 2, false),
        HMR_K8V_PATH(b_w8v2l, HMR_CONV_BACKWARD_DATA, 8, 2, true),
        HMR_K8V_PATH(b_w8v4, HMR_CONV_BACKWARD_DATA, 8, 4, false),
        HMR_K8V_PATH(w_w4v1, HMR_CONV_BACKWARD_WEIGHT, 4, 1, false),
        HMR_K8V_PATH(w_w4v2, HMR_CONV_BACKWARD_WEIGHT, 4, 2, false),
        HMR_K8V_PATH(w_w4v4, HMR_CONV_BACKWARD_WEIGHT, 4, 4, false),
        HMR_K8V_PATH(w_w8v1, HMR_CONV_BACKWARD_WEIGHT, 8, 1, false),
        HMR_K8V_PATH(w_w8v2, HMR_CONV_BACKWARD_WEIGHT, 8, 2, false),
        HMR_K8V_PATH(w_w8v4, HMR_CONV_BACKWARD_WEIGHT, 8, 4, false),
    };
    return kTable;
}

#undef HMR_K8V_PATH

}  // namespace hmr
