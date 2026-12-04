// The HS family (M4-Perf step 2): F16 and BF16 products with few rows (or, swapped, few columns),
// for any N, K and batch, in one launch without a workspace.
//
// A block computes a (16 MR) x 32 tile of C from all of K: its W waves split each K step of
// W x 16 KS into slices of 16 KS, one per wave, and read their fragments straight from memory
// into registers (no LDS in the K loop), the next step's loads issued before this step's products.
// A factor whose k runs along its rows (NN and NT's A, NT's B) is read as fragments directly; one
// whose k runs down its columns (NN and TN's B, TN's A) is read as 8 rows of k of P consecutive
// elements per lane and transposed in registers into P fragments, fragment p holding the elements
// P l + p (lane l): the tile's rows or columns are permuted, and the writeback undoes it. The waves'
// partial tiles are then added in LDS in a fixed tree (wave w + h into wave w, for h = W/2, ..., 1),
// and wave 0 writes the tile back. The order of the sums is a fixed function of the configuration,
// which is a fixed function of the description (hs_config), so the result is the same in every run.
//
// SWAP: the product computed as C^T = B^T A^T, the tile's rows being columns of C (C with few
// columns and many rows): the factors trade places and the output is written transposed.
//
// Loads are buffer loads over each factor's span (zero past it); elements past K are zeroed
// explicitly in the last K step, so rows of C past M and columns past N are the only ones that may
// see other data, and they aren't written.

#include <algorithm>
#include <string>
#include <tuple>

#include "gemm_h.hpp"

namespace hmr {
namespace {
namespace hs {

using namespace h;

// How a factor is read: its k along rows (fragments directly) or down columns (transposed).
constexpr int kDirect = 0, kTrans = 1;

typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

// One K16 step of a factor's R fragments as loaded: the fragments (direct), or a lane's part of
// 8 rows of k, R consecutive elements each, in dwords (transposed; R = 1: one element a dword).
template <int MODE, int R>
struct Op {
    u8 f[R];
};
template <int R>
struct Op<kTrans, R> {
    unsigned v[8][R == 1 ? 1 : R / 2];
};

// A factor as the kernel reads it: its first element, its span (elements, up to its last one)
// and its leading dimension.
struct Factor {
    const uint16_t *p;
    unsigned n;
    int ld;
};

// The buffer over a factor's elements from k = k0 on (wave-uniform: scalar registers): from
// element k0 when k runs along its rows, from row k0 when k runs down its columns. Its range is
// what is left of the factor's span, so reads past the span still read zero, and the lanes'
// offsets into it stay the same in every K step.
template <int MODE>
__device__ __forceinline__ rsrc_t from_k(const Factor &f, int k0, unsigned &left) {
    const unsigned skip = MODE == kDirect ? unsigned(k0) : unsigned(k0) * unsigned(f.ld);
    left = skip < f.n ? f.n - skip : 0u;
    return rsrc(f.p + (skip < f.n ? skip : 0u), left);
}

// The lanes' element offsets of a factor relative to from_k: direct, fragment r's row (row0 + 16 r,
// row0 including the lane) at the lane's half of k (8 g); transposed, row 8 g + e (k) at column
// col0 (including the lane).
template <int MODE, int R>
struct Offs {
    unsigned o[MODE == kDirect ? R : 8];
};
template <int MODE, int R>
__device__ __forceinline__ Offs<MODE, R> offsets(unsigned base0, int ld, int g) {
    Offs<MODE, R> v;
    if constexpr (MODE == kDirect) {
#pragma unroll
        for (int r = 0; r < R; ++r) v.o[r] = (base0 + 16 * r) * unsigned(ld) + 8 * g;
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) v.o[e] = unsigned(8 * g + e) * unsigned(ld) + base0;
    }
    return v;
}

// Direct: the R fragments at k = kc .. kc + 7 (kc = k0 + 8 g, k0 that of the buffer rs, `left` its
// range); in the last step, the matrix's last element read on its own and k past K zeroed.
template <bool LAST, int R>
__device__ __forceinline__ void load(Op<kDirect, R> &o, rsrc_t rs, const Offs<kDirect, R> &v, int kc, int K,
                                     unsigned left, unsigned) {
#pragma unroll
    for (int r = 0; r < R; ++r) o.f[r] = ldk<LAST>(rs, v.o[r], left, kc, K);
}

// Transposed: rows kc .. kc + 7 at R consecutive columns. In the last step a dword that straddles
// the end of the range (read as zero) is replaced by `last`, the matrix's last element, and rows
// past K are zeroed.
template <bool LAST, int R>
__device__ __forceinline__ void load(Op<kTrans, R> &o, rsrc_t rs, const Offs<kTrans, R> &v, int kc, int K,
                                     unsigned left, unsigned last) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned off = v.o[e];
        if constexpr (R == 1) {
            o.v[e][0] = __builtin_amdgcn_raw_buffer_load_b16(rs, int(2 * off), 0, 0);
        } else if constexpr (R == 2) {
            const unsigned x = __builtin_amdgcn_raw_buffer_load_b32(rs, int(2 * off), 0, 0);
            o.v[e][0] = LAST && off == left - 1 ? last : x;
        } else {
            u32x2 x = __builtin_amdgcn_raw_buffer_load_b64(rs, int(2 * off), 0, 0);
#pragma unroll
            for (int j = 0; j < R / 2; ++j) o.v[e][j] = LAST && off + 2 * j == left - 1 ? last : x[j];
        }
        if (LAST && kc + e >= K) {
#pragma unroll
            for (int j = 0; j < (R == 1 ? 1 : R / 2); ++j) o.v[e][j] = 0;
        }
    }
}

template <int R>
__device__ __forceinline__ u8 frag(const Op<kDirect, R> &o, int r) {
    return o.f[r];
}

// Fragment r of the transposed rows: dword j holds rows 2j and 2j + 1 of element r.
template <int R>
__device__ __forceinline__ u8 frag(const Op<kTrans, R> &o, int r) {
    u32x4 f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (R == 1) {
            f[j] = o.v[2 * j][0] | o.v[2 * j + 1][0] << 16;
        } else {
            f[j] = __builtin_amdgcn_perm(o.v[2 * j + 1][r / 2], o.v[2 * j][r / 2], r % 2 ? 0x07060302u : 0x05040100u);
        }
    }
    return __builtin_bit_cast(u8, f);
}

template <int AM, int BM, int MR, int CT, int KS>
struct Step {
    Op<AM, MR> a[KS];
    Op<BM, CT> b[KS];
};

template <int DT, int AM, int BM, int MR, int CT, int KS>
__device__ __forceinline__ void compute(f8 (&acc)[MR][CT], const Step<AM, BM, MR, CT, KS> &s) {
#pragma unroll
    for (int q = 0; q < KS; ++q) {
        u8 fb[CT];
#pragma unroll
        for (int c = 0; c < CT; ++c) fb[c] = frag(s.b[q], c);
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const u8 fa = frag(s.a[q], r);
#pragma unroll
            for (int c = 0; c < CT; ++c) acc[r][c] = mma<DT>(fb[c], fa, acc[r][c]);
        }
    }
}

// Step s's loads of the wave's slice: k from k0 = s W 16 KS + w 16 KS + 16 q, the lane's half
// at + 8 g.
template <bool LAST, int AM, int BM, int MR, int CT, int W, int KS>
__device__ __forceinline__ void fetch(Step<AM, BM, MR, CT, KS> &st, const Factor &fa, const Factor &fb,
                                      const Offs<AM, MR> &va, const Offs<BM, CT> &vb, int s, int w, int g, int K,
                                      unsigned lasta, unsigned lastb) {
#pragma unroll
    for (int q = 0; q < KS; ++q) {
        const int k0 = (s * W + w) * 16 * KS + 16 * q;
        unsigned la = 0, lb = 0;
        const rsrc_t ra = from_k<AM>(fa, k0, la), rb = from_k<BM>(fb, k0, lb);
        load<LAST>(st.a[q], ra, va, k0 + 8 * g, K, la, lasta);
        load<LAST>(st.b[q], rb, vb, k0 + 8 * g, K, lb, lastb);
    }
}

// The row of A (the tile's row) of accumulator lane l in fragment r, and the column of B of
// element x = 8 g + e in fragment c (both relative to the tile).
template <int AM, int MR>
__device__ __forceinline__ int row_of(int r, int l) {
    return AM == kTrans ? MR * l + r : 16 * r + l;
}
template <int BM, int CT>
__device__ __forceinline__ int col_of(int c, int x) {
    return BM == kTrans ? CT * x + c : 16 * c + x;
}

// M, N: the rows of the kernel's A and columns of its B (C's with SWAP false, C^T's with true);
// lda, ldb: their leading dimensions; sa, sb: their batch strides. Block L of the grid takes the
// row tile L % nbm and the column tile L / nbm (the blocks that share columns of B run together).
template <int DT, bool SC, int AM, int BM, bool SWAP, int MR, int CT, int W, int KS>
__global__ __launch_bounds__(32 * W) void kernel(const uint16_t *__restrict__ A_, const uint16_t *__restrict__ B_,
                                                 hmr_gemm_desc d, int M, int N, int K, int lda, int ldb,
                                                 int64_t sa, int64_t sb, int64_t batch0, int nbn, int nbm, int nz) {
    __shared__ f32x4 red[W / 2 > 0 ? W / 2 : 1][MR][CT][2][32];
    const Out<DT, SC> out{d, batch0 + blockIdx.z};
    const uint16_t *__restrict__ A = A_ + out.ob * sa;
    const uint16_t *__restrict__ B = B_ + out.ob * sb;
    const int t = threadIdx.x, w = __builtin_amdgcn_readfirstlane(threadIdx.y), lane = t % 16, g = t / 16;
    if (past_grid(unsigned(nbn) * unsigned(nbm), 1, nz, A, B, M, N, K, lda, ldb)) return;
    const unsigned L = blockIdx.x, i0 = L % unsigned(nbm) * 16 * MR, j0 = L / unsigned(nbm) * 16 * CT;
    const Factor fa{A, AM == kTrans ? span(K, M, lda) : span(M, K, lda), lda};
    const Factor fb{B, BM == kTrans ? span(K, N, ldb) : span(N, K, ldb), ldb};
    const Offs<AM, MR> va = offsets<AM, MR>(AM == kTrans ? i0 + MR * lane : i0 + lane, lda, g);
    const Offs<BM, CT> vb = offsets<BM, CT>(BM == kTrans ? j0 + CT * lane : j0 + lane, ldb, g);
    f8 acc[MR][CT];
#pragma unroll
    for (int r = 0; r < MR; ++r)
#pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = f8(0.0f);
    // The steps: 0 .. S - 2 whole, S - 1 the last (k past K possible).
    const int S = (K + W * 16 * KS - 1) / (W * 16 * KS);
    Step<AM, BM, MR, CT, KS> s0, s1;
    unsigned lasta = 0, lastb = 0;
    auto last_elements = [&] {
        if constexpr (AM == kTrans && MR > 1) lasta = fa.p[fa.n - 1];
        if constexpr (BM == kTrans) lastb = fb.p[fb.n - 1];
    };
    if (S == 1) {
        last_elements();
        fetch<true, AM, BM, MR, CT, W, KS>(s0, fa, fb, va, vb, 0, w, g, K, lasta, lastb);
        compute<DT>(acc, s0);
    } else {
        fetch<false, AM, BM, MR, CT, W, KS>(s0, fa, fb, va, vb, 0, w, g, K, lasta, lastb);
        int s = 0;
        // s0 holds step s on entry; each step's loads are issued before the previous step's
        // products (the scheduling barriers keep the compiler from interleaving them).
        for (; s + 2 < S; s += 2) {
            fetch<false, AM, BM, MR, CT, W, KS>(s1, fa, fb, va, vb, s + 1, w, g, K, lasta, lastb);
            __builtin_amdgcn_sched_barrier(0);
            compute<DT>(acc, s0);
            if (s + 2 < S - 1) {
                fetch<false, AM, BM, MR, CT, W, KS>(s0, fa, fb, va, vb, s + 2, w, g, K, lasta, lastb);
            } else {
                last_elements();
                fetch<true, AM, BM, MR, CT, W, KS>(s0, fa, fb, va, vb, s + 2, w, g, K, lasta, lastb);
            }
            __builtin_amdgcn_sched_barrier(0);
            compute<DT>(acc, s1);
        }
        if (s + 1 < S) {
            last_elements();
            fetch<true, AM, BM, MR, CT, W, KS>(s1, fa, fb, va, vb, s + 1, w, g, K, lasta, lastb);
            __builtin_amdgcn_sched_barrier(0);
            compute<DT>(acc, s0);
            compute<DT>(acc, s1);
        } else {
            compute<DT>(acc, s0);
        }
    }
    // The waves' partial tiles: wave w + h added into wave w, h = W/2 .. 1.
#pragma unroll
    for (int h = W / 2; h >= 1; h /= 2) {
        if (w >= h && w < 2 * h) {
#pragma unroll
            for (int r = 0; r < MR; ++r)
#pragma unroll
                for (int c = 0; c < CT; ++c) {
                    red[w - h][r][c][0][t] = f32x4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]};
                    red[w - h][r][c][1][t] = f32x4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
                }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (w < h) {
#pragma unroll
            for (int r = 0; r < MR; ++r)
#pragma unroll
                for (int c = 0; c < CT; ++c) {
                    const f32x4 lo = red[w][r][c][0][t], hi = red[w][r][c][1][t];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[r][c][e] += lo[e];
                        acc[r][c][4 + e] += hi[e];
                    }
                }
        }
        if (h > 1) __barrier(__CLK_LOCAL_MEM_FENCE);
    }
    if (w != 0) return;
    if constexpr (!SWAP) {
        out.form(i0, j0, 16 * MR, 16 * CT, [&](auto form) {
            using F = decltype(form);
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                const int64_t i = i0 + row_of<AM, MR>(r, lane);
                if constexpr (BM == kDirect) {
#pragma unroll
                    for (int c = 0; c < CT; ++c) out.template put8<F>(i, j0 + 16 * c + 8 * g, acc[r][c]);
                } else {
                    // Columns CT x + c (x = 8 g + e): the 8 from 8 CT g + 8 h are, for k < 8,
                    // column 8 h + k of the lane's 8 CT, element (8 h + k) / CT of fragment
                    // (8 h + k) % CT.
#pragma unroll
                    for (int h = 0; h < CT; ++h) {
                        f8 v;
#pragma unroll
                        for (int k = 0; k < 8; ++k) v[k] = acc[r][(8 * h + k) % CT][(8 * h + k) / CT];
                        out.template put8<F>(i, j0 + 8 * CT * g + 8 * h, v);
                    }
                }
            }
        });
    } else {
        // The tile's rows are columns of C, its columns rows of C.
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const int64_t j = i0 + row_of<AM, MR>(r, lane);
            if (j >= d.n) continue;
#pragma unroll
            for (int c = 0; c < CT; ++c)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int64_t i = j0 + col_of<BM, CT>(c, 8 * g + e);
                    if (i < d.m) out.put1(i, j, acc[r][c][e]);
                }
        }
    }
}

// A configuration: rows (MR) and columns (CT) of the tile in 16s, waves (W), K16 steps per wave
// and step (KS).
struct Config {
    int mr, ct, w, ks;
};
template <int MR, int CT, int W, int KS>
struct C4 {
    static constexpr int mr = MR, ct = CT, w = W, ks = KS;
};
// The configurations compiled: KS = 8 only when both factors are read along k (NT and its swap),
// CT = 4 (64 columns a block) only for NN (M of 33-64 and wide N), and no MR = 2 with KS = 4 when
// both are read transposed (TN and its swap; it spills and KS = 2 is as fast).
using Compiled = std::tuple<C4<1, 2, 2, 4>, C4<1, 2, 4, 2>, C4<1, 2, 4, 4>, C4<1, 2, 4, 8>, C4<1, 2, 8, 2>,
                            C4<1, 2, 8, 4>, C4<1, 2, 8, 8>, C4<2, 2, 2, 4>, C4<2, 2, 4, 1>, C4<2, 2, 4, 2>,
                            C4<2, 2, 4, 4>, C4<2, 2, 8, 2>, C4<2, 2, 8, 4>, C4<4, 2, 2, 2>, C4<4, 2, 4, 1>,
                            C4<4, 2, 4, 2>, C4<4, 2, 8, 1>, C4<4, 2, 8, 2>, C4<2, 4, 4, 1>, C4<2, 4, 4, 2>,
                            C4<2, 4, 8, 1>>;
template <int AM, int BM, class C>
constexpr bool has() {
    if constexpr (C::ct == 4) return AM == kDirect && BM == kTrans;
    if constexpr (C::ks == 8) return AM == kDirect && BM == kDirect;
    return !(AM == kTrans && BM == kTrans && C::mr == 2 && C::ks == 4);
}
bool compiled(int am, int bm, const Config &c) {
    auto one = [&](auto x) {
        using X = decltype(x);
        const bool reads = am == kDirect ? (bm == kDirect ? has<kDirect, kDirect, X>() : has<kDirect, kTrans, X>())
                                         : (bm == kDirect ? has<kTrans, kDirect, X>() : has<kTrans, kTrans, X>());
        return c.mr == X::mr && c.ct == X::ct && c.w == X::w && c.ks == X::ks && reads;
    };
    return std::apply([&](auto... x) { return (one(x) || ...); }, Compiled{});
}

// hmr_test_force_gemm_hs_config: the configuration on this thread (mr 0: the rules').
thread_local Config forced{0, 0, 0, 0};

// The kernel's view of `d` for `path`: which factor is its A, and how both are read.
struct HsView {
    const uint16_t *a, *b;
    int am, bm;
    bool swap;
    int64_t m, n, lda, ldb, sa, sb;
};

HsView view(int32_t path, const hmr_gemm_desc &d) {
    const uint16_t *a = static_cast<const uint16_t *>(d.a), *b = static_cast<const uint16_t *>(d.b);
    // A dimension of size 1 has any stride: its leading dimension is then its row length.
    auto ld = [](int64_t rows, int64_t cols, int64_t stride) { return rows <= 1 ? cols : stride; };
    switch (path) {
        case HMR_GEMM_HS_NN:
            return {a, b, hs::kDirect, hs::kTrans, false, d.m, d.n, ld(d.m, d.k, d.a_strides[1]),
                    ld(d.k, d.n, d.b_strides[1]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_HS_NT:
            return {a, b, hs::kDirect, hs::kDirect, false, d.m, d.n, ld(d.m, d.k, d.a_strides[1]),
                    ld(d.n, d.k, d.b_strides[2]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_HS_TN:
            return {a, b, hs::kTrans, hs::kTrans, false, d.m, d.n, ld(d.k, d.m, d.a_strides[2]),
                    ld(d.k, d.n, d.b_strides[1]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_HS_NN_SWAP:
            // C^T = B^T A^T: B (K x N) read down its columns, A (M x K) along its rows.
            return {b, a, hs::kTrans, hs::kDirect, true, d.n, d.m, ld(d.k, d.n, d.b_strides[1]),
                    ld(d.m, d.k, d.a_strides[1]), d.b_strides[0], d.a_strides[0]};
        case HMR_GEMM_HS_NT_SWAP:
            return {b, a, hs::kDirect, hs::kDirect, true, d.n, d.m, ld(d.n, d.k, d.b_strides[2]),
                    ld(d.m, d.k, d.a_strides[1]), d.b_strides[0], d.a_strides[0]};
        default:  // HMR_GEMM_HS_TN_SWAP
            return {b, a, hs::kTrans, hs::kTrans, true, d.n, d.m, ld(d.k, d.n, d.b_strides[1]),
                    ld(d.k, d.m, d.a_strides[2]), d.b_strides[0], d.a_strides[0]};
    }
}

// The configuration the rules pick for `v` (M4-Perf step 2; review/M4-PERF.md § 8): fitted to
// the measured best configuration of each shape (F16, M of 1-128 with N, K of 768-14336; tall
// products of M 512-8192, N 16-128, K 64-4096), within 3.3% of it on average (geometric).
Config config(const HsView &v, const hmr_gemm_desc &d) {
    if (forced.mr != 0) return forced;
    // `blocks` below is only compared against constants up to 512 (hs_refusal bounds tiles to
    // INT32_MAX), so clamping `batch` avoids signed 64-bit overflow on huge broadcast batches.
    const int64_t m = v.m, n = v.n, k = d.k, batch = std::clamp<int64_t>(d.batch, 1, 512);
    const bool both = v.am == kTrans && v.bm == kTrans;
    if (m > 64) {
        // Tall (few columns): 32 rows a tile for up to 32 columns, else 64; enough waves for
        // about 128 (from K = 4096 on, 256) a product, one K16 step a wave and step below K = 1024.
        const int mr = n <= 32 ? 2 : 4;
        const int64_t blocks = ceil_div(m, 16 * mr) * ceil_div(n, 32) * batch, target = k >= 4096 ? 256 : 128;
        int w = blocks * 4 < target ? 8 : blocks * 2 < target ? 4 : 2, ks = k < 1024 ? 1 : 2;
        if (mr == 2 && w == 8) ks = 2;
        if (w == 2) {
            if (mr == 4) ks = 2;
            else if (both) w = 4, ks = 2;
            else ks = 4;
        }
        return {mr, 2, w, ks};
    }
    if (v.am == kDirect && v.bm == kTrans && m > 32 && n >= 2048) {
        // NN with M of 33-64 and wide N: 32 x 64 tiles (5-15% faster than 32 x 32 or 64 x 32).
        const int64_t blocks = ceil_div(m, 32) * ceil_div(n, 64) * batch;
        const int w = blocks < 32 ? 8 : 4;
        return {2, 4, w, n >= 8192 || w == 8 ? 1 : 2};
    }
    const int mr = m <= 16 ? 1 : m <= 32 || ceil_div(n, 32) < 48 ? 2 : 4;
    const int64_t blocks = ceil_div(m, 16 * mr) * ceil_div(n, 32) * batch;
    int w = blocks < 32 ? 8 : blocks < 512 ? 4 : 2;
    if (k >= 8192 && w < 8) w *= 2;
    // K16 steps a wave and step: longer for longer K, longest for NT (both read along K).
    int ks = v.am == kDirect && v.bm == kDirect ? (k < 1024 ? 2 : k < 4096 ? 4 : 8) : (k < 6000 ? 2 : 4);
    if (mr == 4 || (mr == 2 && both)) ks = 2;
    if (mr == 2 || v.am == kTrans) ks = std::min(ks, 4);
    if (w == 2 && mr != 4) {
        if (both && mr == 2) w = 4;
        else ks = 4;
    }
    return {mr, 2, w, ks};
}

}  // namespace hs
}  // namespace

// The HS path the measurements prefer for `d` (M4-Perf step 2; review/M4-PERF.md § 8), or -1:
// - M <= 64: HS (2-6x as fast as the tile kernels below N, K of about 4096, ties to 15% faster at
//   the FFN shapes), except NT with M <= 16 where the narrow tile takes (up to 20% faster), and NN
//   or TN with N >= 12288 at K <= 4096 (the edge kernel 2-5% faster);
// - M of 65-128, N <= 1024, one batch: HS (1.5-3x);
// - M up to 8192 with N <= 64 (or N <= 128 with one batch and M <= 2048): HS (1.1-6x), swapped
//   (C^T = B^T A^T) for NN and NT at M = 8192 with K >= 4096 (1.4-1.6x as fast as unswapped
//   there, also for NN with N of 128; TN unswapped is as fast or 15% faster). Taller products (M
//   of 16384, 131072) keep the tile kernels: HS is 1.1-2.4x slower there.
int32_t hs_preferred(const hmr_gemm_desc &d, int layout) {
    if (layout != HMR_GEMM_NN && layout != HMR_GEMM_NT && layout != HMR_GEMM_TN) return -1;
    const int32_t plain = layout == HMR_GEMM_NN ? HMR_GEMM_HS_NN : layout == HMR_GEMM_NT ? HMR_GEMM_HS_NT : HMR_GEMM_HS_TN;
    const int32_t swapped = plain + (HMR_GEMM_HS_NN_SWAP - HMR_GEMM_HS_NN);
    if (d.m <= 64) {
        if (layout == HMR_GEMM_NT && d.m <= 16 && d.n % 32 == 0 && d.k % 256 == 0) return -1;
        if (layout != HMR_GEMM_NT && d.n >= 12288 && d.k <= 4096) return -1;
        return plain;
    }
    if (d.batch == 1 && d.m <= 128 && d.n <= 1024) return plain;
    if (d.n <= 128 && d.m <= 8192) {
        if (layout != HMR_GEMM_TN && d.m >= 8192 && d.k >= 4096 && (d.n <= 64 || layout == HMR_GEMM_NN)) {
            return swapped;
        }
        if (d.n <= 64 || (d.batch == 1 && d.m <= 2048)) return plain;
    }
    return -1;
}

std::string hs_refusal(int32_t path, const hmr_gemm_desc &d) {
    const hs::HsView v = hs::view(path, d);
    // One block per tile at most (of C, or of C^T when swapped; 16 rows at least), in grid.x.
    int64_t blocks = 0;
    if (!checked_mul(ceil_div(v.m, 16), ceil_div(v.n, 32), blocks) || blocks > INT32_MAX) {
        return "more tiles than its grid holds";
    }
    if (!hs::compiled(v.am, v.bm, hs::config(v, d))) {
        return hs::forced.mr != 0 ? "a forced configuration it lacks" : "a configuration it lacks";
    }
    return "";
}

void hs_launch(int32_t path, const hmr_gemm_desc &d, hipStream_t stream) {
    const hs::HsView v = hs::view(path, d);
    const hs::Config cfg = hs::config(v, d);
    const int M = static_cast<int>(v.m), N = static_cast<int>(v.n), K = static_cast<int>(d.k);
    const int lda = static_cast<int>(v.lda), ldb = static_cast<int>(v.ldb);
    const int nbm = static_cast<int>(ceil_div(v.m, 16 * cfg.mr)), nbn = static_cast<int>(ceil_div(v.n, 16 * cfg.ct));
    auto go = [&](auto kernel, int waves) {
        for (int64_t z = 0; z < d.batch; z += h::kMaxGridYZ) {
            const int nz = static_cast<int>(std::min(d.batch - z, h::kMaxGridYZ));
            const dim3 grid(unsigned(nbm) * unsigned(nbn), 1, static_cast<unsigned>(nz));
            launch(kernel, grid, dim3(32, waves), 0, stream, v.a, v.b, d, M, N, K, lda, ldb, v.sa, v.sb, z, nbn,
                   nbm, nz);
        }
    };
    auto shaped = [&](auto dt, auto sc, auto am, auto bm, auto swap) {
        constexpr int DT = decltype(dt)::v, AM = decltype(am)::v, BM = decltype(bm)::v;
        constexpr bool SC = decltype(sc)::v != 0, SW = decltype(swap)::v != 0;
        auto pick = [&](auto c) {
            using C = decltype(c);
            if constexpr (hs::has<AM, BM, C>()) {
                if (cfg.mr == C::mr && cfg.ct == C::ct && cfg.w == C::w && cfg.ks == C::ks) {
                    go(hs::kernel<DT, SC, AM, BM, SW, C::mr, C::ct, C::w, C::ks>, C::w);
                    return true;
                }
            }
            return false;
        };
        std::apply([&](auto... c) { (pick(c) || ...); }, hs::Compiled{});
    };
    auto layout = [&](auto dt, auto sc) {
        if (v.am == hs::kDirect && v.bm == hs::kTrans) {
            shaped(dt, sc, Tag<0>{}, Tag<1>{}, Tag<0>{});
        } else if (v.am == hs::kDirect) {
            v.swap ? shaped(dt, sc, Tag<0>{}, Tag<0>{}, Tag<1>{}) : shaped(dt, sc, Tag<0>{}, Tag<0>{}, Tag<0>{});
        } else if (v.bm == hs::kTrans) {
            v.swap ? shaped(dt, sc, Tag<1>{}, Tag<1>{}, Tag<1>{}) : shaped(dt, sc, Tag<1>{}, Tag<1>{}, Tag<0>{});
        } else {
            // A read down its columns, B along its rows: the swapped NN.
            shaped(dt, sc, Tag<1>{}, Tag<0>{}, Tag<1>{});
        }
    };
    if (d.dtype == HMR_F16) {
        d.scaled ? layout(Tag<HMR_F16>{}, Tag<1>{}) : layout(Tag<HMR_F16>{}, Tag<0>{});
    } else {
        d.scaled ? layout(Tag<HMR_BF16>{}, Tag<1>{}) : layout(Tag<HMR_BF16>{}, Tag<0>{});
    }
}

}  // namespace hmr

extern "C" void hmr_test_force_gemm_hs_config(int32_t mr, int32_t ct, int32_t waves, int32_t ks) {
    hmr::hs::forced = {mr, ct, waves, ks};
}
