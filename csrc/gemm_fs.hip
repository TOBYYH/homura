// The FS family (M4-Perf step 2): F32 products with few rows (or, swapped, few columns), for any
// N, K and batch, in one launch without a workspace.
//
// A block computes an R x (32 CPL) tile of C from all of K, lane l owning the CPL consecutive
// columns CPL l ..: its W waves split K into chunks of 16, chunk q going to wave q % W. A wave
// stages its chunk of A (R x 16) in its own LDS region, k-major, and reads it back 4 rows at a
// time (all lanes the same address: a broadcast) against the lane's columns of B, which it reads
// straight from memory. The waves' partial tiles are then added in LDS in a fixed tree (wave
// w + h into wave w, h = W/2 .. 1), and wave 0 writes the tile back. Every element of C is a fixed
// sequence of FMAs over k (ascending within a wave, chunks in order) and of adds over the waves,
// set by the configuration, which the description sets: the result is the same in every run.
//
// SWAP: the product computed as C^T = B^T A^T (C with few columns): the factors trade places and
// the output is written transposed.
//
// Loads are buffer loads over each factor's span (zero past it); elements past K are zeroed
// explicitly, so rows past M and columns past N are the only ones that may see other data, and
// they aren't written.

#include <algorithm>
#include <string>
#include <tuple>

#include "gemm.hpp"

namespace hmr {
namespace {
namespace fs {

// How a factor is read: its k along rows or down columns.
constexpr int kDirect = 0, kTrans = 1;
constexpr int kC = 16;  // k per chunk
constexpr int64_t kMaxGridYZ = 65535;
// Each factor's span below 2^31 bytes: the buffer ranges and byte offsets are 32-bit signed.
constexpr int64_t kMaxSpanBytes = int64_t{1} << 31;

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

__device__ __forceinline__ rsrc_t rsrc(const float *p, unsigned n) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<float *>(p), 0, int(4 * n), 0x31004000);
}
__device__ __forceinline__ f32x4 ld4(rsrc_t r, unsigned off) {
    return __builtin_bit_cast(f32x4, __builtin_amdgcn_raw_buffer_load_b128(r, int(4 * off), 0, 0));
}
template <int V>
__device__ __forceinline__ void ldv(float (&v)[V], rsrc_t r, unsigned off) {
    if constexpr (V == 4) {
        const f32x4 x = ld4(r, off);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = x[i];
    } else if constexpr (V == 2) {
        const f32x2 x = __builtin_bit_cast(f32x2, __builtin_amdgcn_raw_buffer_load_b64(r, int(4 * off), 0, 0));
        v[0] = x[0], v[1] = x[1];
    } else {
        v[0] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(r, int(4 * off), 0, 0));
    }
}

// The elements a factor spans from its first: (rows - 1) ld + cols, 0 if empty (at most 2^32 - 1
// elements: the refusal checks 2^31 bytes per factor).
__host__ __device__ inline unsigned span(int rows, int cols, int ld) {
    return rows <= 0 || cols <= 0 ? 0u : unsigned(rows - 1) * unsigned(ld) + unsigned(cols);
}

// A wave's chunk of A as loaded: R x 16 elements, R / 8 vectors of 4 a lane.
template <int R>
struct AChunk {
    f32x4 v[R / 8];
};

// Loads the chunk at k0 of A rows i0 .. i0 + R - 1 (elements at k >= K zero).
template <int AM, int R>
__device__ __forceinline__ void load_a(AChunk<R> &c, rsrc_t ra, int i0, int k0, int K, int lda, int lane) {
#pragma unroll
    for (int i = 0; i < R / 8; ++i) {
        const int e = lane + 32 * i;
        if constexpr (AM == kDirect) {
            // Row e / 4, k 4 (e % 4) .. + 3.
            const int r = e / 4, k = k0 + 4 * (e % 4);
            f32x4 x = ld4(ra, unsigned(i0 + r) * unsigned(lda) + unsigned(k));
#pragma unroll
            for (int t = 0; t < 4; ++t) x[t] = k + t < K ? x[t] : 0.0f;
            c.v[i] = x;
        } else {
            // k row e / (R / 4), rows 4 (e % (R / 4)) .. + 3.
            const int k = k0 + e / (R / 4), r = 4 * (e % (R / 4));
            const f32x4 x = ld4(ra, unsigned(k) * unsigned(lda) + unsigned(i0 + r));
            c.v[i] = k < K ? x : f32x4(0.0f);
        }
    }
}

// Stores a loaded chunk k-major into the wave's region `at` ([16][R + 4]).
template <int AM, int R>
__device__ __forceinline__ void stage_a(const AChunk<R> &c, float (*at)[R + 4], int lane) {
#pragma unroll
    for (int i = 0; i < R / 8; ++i) {
        const int e = lane + 32 * i;
        if constexpr (AM == kDirect) {
            const int r = e / 4, k = 4 * (e % 4);
#pragma unroll
            for (int t = 0; t < 4; ++t) at[k + t][r] = c.v[i][t];
        } else {
            const int k = e / (R / 4), r = 4 * (e % (R / 4));
            *reinterpret_cast<f32x4 *>(&at[k][r]) = c.v[i];
        }
    }
}

// The lane's columns of B for a chunk: b[k][c], column j + c at k0 + k (zero at k >= K).
template <int BM, int CPL>
__device__ __forceinline__ void load_b(float (&b)[kC][CPL], rsrc_t rb, int j, int k0, int K, int ldb) {
    if constexpr (BM == kTrans) {
#pragma unroll
        for (int k = 0; k < kC; ++k) {
            ldv<CPL>(b[k], rb, unsigned(k0 + k) * unsigned(ldb) + unsigned(j));
            if (k0 + k >= K) {
#pragma unroll
                for (int c = 0; c < CPL; ++c) b[k][c] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < CPL; ++c)
#pragma unroll
            for (int q = 0; q < kC / 4; ++q) {
                const f32x4 x = ld4(rb, unsigned(j + c) * unsigned(ldb) + unsigned(k0 + 4 * q));
#pragma unroll
                for (int t = 0; t < 4; ++t) b[4 * q + t][c] = k0 + 4 * q + t < K ? x[t] : 0.0f;
            }
    }
}

template <int R, int CPL>
__device__ __forceinline__ void compute(float (&acc)[R][CPL], const float (&b)[kC][CPL], const float (*at)[R + 4]) {
#pragma unroll
    for (int k = 0; k < kC; ++k)
#pragma unroll
        for (int q = 0; q < R / 4; ++q) {
            const f32x4 a = *reinterpret_cast<const f32x4 *>(&at[k][4 * q]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < CPL; ++c) acc[4 * q + i][c] = __builtin_fmaf(a[i], b[k][c], acc[4 * q + i][c]);
        }
}

// LDS for the partial tiles: rows in groups of RG so that W/2 groups fit in 32 KiB.
template <int R, int CPL, int W>
constexpr int kRg = std::min(R, 32768 / ((W / 2 > 0 ? W / 2 : 1) * CPL * 32 * 4));

// M, N: the rows of the kernel's A and columns of its B (C's with SWAP false, C^T's with true);
// lda, ldb: their leading dimensions; sa, sb: their batch strides. Block L of the grid takes the
// row tile L % nbm and the column tile L / nbm (the blocks that share columns of B run together).
template <int AM, int BM, bool SWAP, int R, int CPL, int W>
__global__ __launch_bounds__(32 * W) void kernel(const float *__restrict__ A_, const float *__restrict__ B_,
                                                 hmr_gemm_desc d, int M, int N, int K, int lda, int ldb,
                                                 int64_t sa, int64_t sb, int64_t batch0, int nbn, int nbm, int nz) {
    constexpr int RG = kRg<R, CPL, W>;
    constexpr int kStage = W * kC * (R + 4), kRed = (W / 2 > 0 ? W / 2 : 1) * RG * CPL * 32;
    __shared__ __attribute__((aligned(16))) float lds[kStage > kRed ? kStage : kRed];
    const int64_t ob = batch0 + blockIdx.z;
    const float *__restrict__ A = A_ + ob * sa;
    const float *__restrict__ B = B_ + ob * sb;
    const int lane = threadIdx.x, w = __builtin_amdgcn_readfirstlane(threadIdx.y);
    if (past_grid(unsigned(nbn) * unsigned(nbm), 1, nz)) return;
    const int L = blockIdx.x, i0 = L % nbm * R, j0 = L / nbm * 32 * CPL, j = j0 + CPL * lane;
    const rsrc_t ra = rsrc(A, AM == kTrans ? span(K, M, lda) : span(M, K, lda));
    const rsrc_t rb = rsrc(B, BM == kTrans ? span(K, N, ldb) : span(N, K, ldb));
    float(*at)[R + 4] = reinterpret_cast<float(*)[R + 4]>(lds + w * kC * (R + 4));
    float acc[R][CPL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < CPL; ++c) acc[r][c] = 0.0f;
    const int chunks = (K + kC - 1) / kC;
    AChunk<R> a;
    if (w < chunks) load_a<AM, R>(a, ra, i0, w * kC, K, lda, lane);
    for (int q = w; q < chunks; q += W) {
        float b[kC][CPL];
        load_b<BM, CPL>(b, rb, j, q * kC, K, ldb);
        // The chunk of A into the wave's region (its last reads done: in order within the wave).
        __builtin_amdgcn_wave_barrier();
        stage_a<AM, R>(a, at, lane);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        if (q + W < chunks) load_a<AM, R>(a, ra, i0, (q + W) * kC, K, lda, lane);
        compute<R, CPL>(acc, b, at);
    }
    // The waves' partial tiles, RG rows at a time: wave w + h added into wave w, h = W/2 .. 1.
    float(*red)[RG][CPL][32] = reinterpret_cast<float(*)[RG][CPL][32]>(lds);
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += RG) {
        __barrier(__CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int h = W / 2; h >= 1; h /= 2) {
            if (w >= h && w < 2 * h) {
#pragma unroll
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int c = 0; c < CPL; ++c) red[w - h][r][c][lane] = acc[r0 + r][c];
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if (w < h) {
#pragma unroll
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int c = 0; c < CPL; ++c) acc[r0 + r][c] += red[w][r][c][lane];
            }
            if (h > 1) __barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }
    if (w != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = i0 + r;
        if (i >= M) break;
#pragma unroll
        for (int c = 0; c < CPL; ++c) {
            if (j + c >= N) break;
            if constexpr (SWAP) {
                Direct{d, ob}.put(j + c, i, acc[r][c]);
            } else {
                Direct{d, ob}.put(i, j + c, acc[r][c]);
            }
        }
    }
}

// Both factors read along k (NT and its swap), whose rows the lanes above would each read on their
// own: here the lanes split k instead. A block computes an R x (4 CPL) tile; in each chunk of 32 k
// of a wave (chunk q to wave q % W), lane l reads k 4 (l % 8) .. + 3 of the R rows of A and of
// the CPL columns of B of its column group l / 8 (8 lanes read a 128-byte line of a row). The
// waves' partial sums are added in LDS in the fixed tree, then wave 0 adds those of the 8 lanes
// of a group (a butterfly over l % 8) and lane l writes the columns c with c % 8 == l % 8.
template <int R, int CPL, int W>
constexpr int kRgK = std::min(R, 32768 / ((W / 2 > 0 ? W / 2 : 1) * CPL * 32 * 4));

template <bool SWAP, int R, int CPL, int W>
__global__ __launch_bounds__(32 * W) void kernel_k(const float *__restrict__ A_, const float *__restrict__ B_,
                                                   hmr_gemm_desc d, int M, int N, int K, int lda, int ldb,
                                                   int64_t sa, int64_t sb, int64_t batch0, int nbn, int nbm, int nz) {
    constexpr int RG = kRgK<R, CPL, W>;
    __shared__ float lds[(W / 2 > 0 ? W / 2 : 1) * RG * CPL * 32];
    const int64_t ob = batch0 + blockIdx.z;
    const float *__restrict__ A = A_ + ob * sa;
    const float *__restrict__ B = B_ + ob * sb;
    const int lane = threadIdx.x, w = __builtin_amdgcn_readfirstlane(threadIdx.y), kg = lane % 8, cg = lane / 8;
    if (past_grid(unsigned(nbn) * unsigned(nbm), 1, nz)) return;
    const int L = blockIdx.x, i0 = L % nbm * R, j0 = L / nbm * 4 * CPL + cg * CPL;
    const rsrc_t ra = rsrc(A, span(M, K, lda)), rb = rsrc(B, span(N, K, ldb));
    float acc[R][CPL];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < CPL; ++c) acc[r][c] = 0.0f;
    const int chunks = (K + 31) / 32;
    for (int q = w; q < chunks; q += W) {
        const int k = 32 * q + 4 * kg;
        f32x4 a[R], b[CPL];
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] = ld4(ra, unsigned(i0 + r) * unsigned(lda) + unsigned(k));
#pragma unroll
        for (int c = 0; c < CPL; ++c) b[c] = ld4(rb, unsigned(j0 + c) * unsigned(ldb) + unsigned(k));
        if (32 * q + 32 > K) {
            // The last chunk: k past K zeroed (it would read the next row).
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (k + t < K) continue;
#pragma unroll
                for (int r = 0; r < R; ++r) a[r][t] = 0.0f;
#pragma unroll
                for (int c = 0; c < CPL; ++c) b[c][t] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < CPL; ++c) {
                float v = acc[r][c];
#pragma unroll
                for (int t = 0; t < 4; ++t) v = __builtin_fmaf(a[r][t], b[c][t], v);
                acc[r][c] = v;
            }
    }
    float(*red)[RG][CPL][32] = reinterpret_cast<float(*)[RG][CPL][32]>(lds);
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += RG) {
        __barrier(__CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int h = W / 2; h >= 1; h /= 2) {
            if (w >= h && w < 2 * h) {
#pragma unroll
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int c = 0; c < CPL; ++c) red[w - h][r][c][lane] = acc[r0 + r][c];
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if (w < h) {
#pragma unroll
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int c = 0; c < CPL; ++c) acc[r0 + r][c] += red[w][r][c][lane];
            }
            if (h > 1) __barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }
    if (w != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < CPL; ++c)
#pragma unroll
            for (int s = 4; s >= 1; s /= 2) acc[r][c] += __shfl_xor(acc[r][c], s, 8);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = i0 + r;
        if (i >= M) break;
#pragma unroll
        for (int c = 0; c < CPL; ++c) {
            if (c % 8 != kg || j0 + c >= N) continue;
            if constexpr (SWAP) {
                Direct{d, ob}.put(j0 + c, i, acc[r][c]);
            } else {
                Direct{d, ob}.put(i, j0 + c, acc[r][c]);
            }
        }
    }
}

// A configuration: rows of the tile (R), columns a lane (CPL), waves (W). Both factors read along
// k (kernel_k): the tile has 4 CPL columns.
struct Config {
    int r, cpl, w;
};
template <int R_, int CPL_, int W_>
struct C3 {
    static constexpr int r = R_, cpl = CPL_, w = W_;
};
// The configurations compiled: those the rules pick (no spills).
using Compiled = std::tuple<C3<8, 2, 16>, C3<8, 4, 8>, C3<8, 4, 16>, C3<16, 4, 8>, C3<16, 4, 16>, C3<32, 4, 8>>;
using CompiledK = std::tuple<C3<4, 4, 1>, C3<4, 4, 2>, C3<4, 4, 4>, C3<4, 4, 8>, C3<8, 4, 1>, C3<8, 4, 2>, C3<8, 4, 4>,
                             C3<8, 4, 8>, C3<16, 4, 1>, C3<16, 4, 2>, C3<16, 4, 4>, C3<16, 4, 8>>;
template <class List>
bool listed(const Config &c) {
    return std::apply([&](auto... x) { return ((c.r == x.r && c.cpl == x.cpl && c.w == x.w) || ...); }, List{});
}
bool compiled(int am, int bm, const Config &c) {
    return am == kDirect && bm == kDirect ? listed<CompiledK>(c) : listed<Compiled>(c);
}

thread_local Config forced{0, 0, 0};

// The kernel's view of `d` for `path`: which factor is its A, and how both are read.
struct FsView {
    const float *a, *b;
    int am, bm;
    bool swap;
    int64_t m, n, lda, ldb, sa, sb;
};

FsView view(int32_t path, const hmr_gemm_desc &d) {
    const float *a = static_cast<const float *>(d.a), *b = static_cast<const float *>(d.b);
    auto ld = [](int64_t rows, int64_t cols, int64_t stride) { return rows <= 1 ? cols : stride; };
    switch (path) {
        case HMR_GEMM_FS_NN:
            return {a, b, kDirect, kTrans, false, d.m, d.n, ld(d.m, d.k, d.a_strides[1]),
                    ld(d.k, d.n, d.b_strides[1]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_FS_NT:
            return {a, b, kDirect, kDirect, false, d.m, d.n, ld(d.m, d.k, d.a_strides[1]),
                    ld(d.n, d.k, d.b_strides[2]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_FS_TN:
            return {a, b, kTrans, kTrans, false, d.m, d.n, ld(d.k, d.m, d.a_strides[2]),
                    ld(d.k, d.n, d.b_strides[1]), d.a_strides[0], d.b_strides[0]};
        case HMR_GEMM_FS_NN_SWAP:
            return {b, a, kTrans, kDirect, true, d.n, d.m, ld(d.k, d.n, d.b_strides[1]),
                    ld(d.m, d.k, d.a_strides[1]), d.b_strides[0], d.a_strides[0]};
        case HMR_GEMM_FS_NT_SWAP:
            return {b, a, kDirect, kDirect, true, d.n, d.m, ld(d.n, d.k, d.b_strides[2]),
                    ld(d.m, d.k, d.a_strides[1]), d.b_strides[0], d.a_strides[0]};
        default:  // HMR_GEMM_FS_TN_SWAP
            return {b, a, kTrans, kTrans, true, d.n, d.m, ld(d.k, d.n, d.b_strides[1]),
                    ld(d.k, d.m, d.a_strides[2]), d.b_strides[0], d.a_strides[0]};
    }
}

// The configuration the rules pick for `v` (M4-Perf step 2; review/M4-PERF.md § 8): fitted to the
// measured best of each shape (M of 1, 16, 32, 64 with N, K of 768-14336), within 0.5% of it on
// average (geometric), 7% at most. Rows of the tile by M; wider tiles (4 columns a lane) past
// N = 1024, more rows and fewer waves for longer K.
Config config(const FsView &v, const hmr_gemm_desc &d) {
    if (forced.r != 0) return forced;
    const int64_t m = v.m, n = v.n, k = d.k;
    if (v.am == kDirect && v.bm == kDirect) {
        // Waves past the 32-k chunks only add to the reduction: at most 1 a chunk for 4 rows (and
        // 2048 waves in all), else 1 for 4 chunks, or for 8 from 512 blocks on (power-of-two
        // floors, 1 to 8; measured at M = 4-64, N = 64-4096, K = 64-3072, batches of 1-32).
        const auto floor2 = [](int64_t x) {
            int w = 1;
            while (w < 8 && 2 * w <= x) w *= 2;
            return w;
        };
        const int64_t chunks = (k + 31) / 32, batch = d.batch > 1 ? d.batch : 1;
        const int64_t cols = std::max<int64_t>(1, (n + 15) / 16);
        if (m <= 4 && !(n >= 4096 && k >= 4096)) return {4, 4, std::min(floor2(chunks), floor2(2048 / cols / batch))};
        Config c = m <= 16   ? Config{8, 4, n <= 1024 || k < 1024 ? 4 : 8}
                   : m <= 32 ? (n <= 3072 ? Config{8, 4, 4} : Config{16, 4, k >= 1024 ? 8 : 4})
                             : (n <= 1024 ? Config{8, 4, 4} : Config{16, 4, 4});
        const int64_t tiles = std::max<int64_t>(1, (m + c.r - 1) / c.r * cols);
        c.w = std::min(c.w, floor2(chunks / (batch >= (512 + tiles - 1) / tiles ? 8 : 4)));
        // From 2048 blocks on (the swapped tall products), one wave up to 32 chunks.
        if (chunks <= 32 && batch >= (2048 + tiles - 1) / tiles) c.w = 1;
        return c;
    }
    // The swapped NN reads its B (C's A) along its rows, a lane's own: narrower columns from
    // K = 1024 on (1.1-1.15x as fast at N <= 32).
    if (v.am == kTrans && v.bm == kDirect && m <= 32 && k >= 1024) return {8, 2, 16};
    if (m <= 16) return n <= 1024 ? Config{8, 2, 16} : Config{8, 4, k >= 1024 ? 16 : 8};
    if (m <= 32) return n <= 3072 ? Config{8, 4, 16} : k >= 1024 ? Config{16, 4, 16} : Config{8, 4, 8};
    return n <= 1024 ? Config{8, 4, 16} : k >= 8192 ? Config{32, 4, 8} : Config{16, 4, 8};
}

}  // namespace fs
}  // namespace

// The FS path the measurements prefer for `d` (F32), or -1: NN and TN with M <= 64 (1.0-3x as
// fast as the S paths before it, within 0.5-1.16x of hipBLASLt), NT with M of 2-64 except where
// the S paths stay faster: the narrow NT kernel at M = 1 (up to 8% on short K) and at M <= 8 from
// K = 8192 on (6-9% at K = 11008), the tile paths past M = 32 for K <= 128 with N times the
// batches from 4096 on (1.1-1.5x, batched attention-like shapes). Past M = 64, the swapped forms
// for N <= 32, and for N <= 64 from K = 256 on (NT: 1024): measured at M of 96-131072 with K of
// 64-4096 and batched attention-like shapes, 0.52x the time of the S paths on average
// (geometric), 1.06x at most; below these bounds or at N = 128 the S paths are up to 4x faster.
int32_t fs_preferred(const hmr_gemm_desc &d, int layout) {
    if (d.m > 64) {
        // Tall with few columns: the swapped forms (C^T = B^T A^T, its few rows C's columns).
        if (!(d.n <= 32 || (d.n <= 64 && d.k >= (layout == HMR_GEMM_NT ? 1024 : 256)))) return -1;
        switch (layout) {
            case HMR_GEMM_NN: return HMR_GEMM_FS_NN_SWAP;
            case HMR_GEMM_NT: return HMR_GEMM_FS_NT_SWAP;
            case HMR_GEMM_TN: return HMR_GEMM_FS_TN_SWAP;
            default: return -1;
        }
    }
    switch (layout) {
        case HMR_GEMM_NN: return HMR_GEMM_FS_NN;
        case HMR_GEMM_TN: return HMR_GEMM_FS_TN;
        case HMR_GEMM_NT: {
            const int64_t batch = d.batch > 1 ? d.batch : 1;
            if (d.m == 1 || (d.m <= 8 && d.k >= 8192)) return -1;
            if (d.m > 32 && d.k <= 128 && (d.n >= 4096 || batch >= (4096 + d.n - 1) / std::max<int64_t>(d.n, 1))) return -1;
            return HMR_GEMM_FS_NT;
        }
        default: return -1;
    }
}

std::string fs_refusal(int32_t path, const hmr_gemm_desc &d) {
    if (d.m == 0 || d.n == 0) return "an empty product";
    const fs::FsView v = fs::view(path, d);
    auto spans = [](int64_t rows, int64_t cols, int64_t ld) {
        int64_t e = 0;
        return checked_mul(rows - 1, ld, e) && checked_add(e, cols, e) && e < fs::kMaxSpanBytes / 4;
    };
    if (!spans(v.am == fs::kTrans ? d.k : v.m, v.am == fs::kTrans ? v.m : d.k, v.lda) ||
        !spans(v.bm == fs::kTrans ? d.k : v.n, v.bm == fs::kTrans ? v.n : d.k, v.ldb)) {
        return "a factor spanning 2^31 bytes or more";
    }
    const fs::Config c = fs::config(v, d);
    if (!fs::compiled(v.am, v.bm, c)) return fs::forced.r != 0 ? "a forced configuration it lacks" : "a configuration it lacks";
    int64_t blocks = 0;
    const int64_t cols = v.am == fs::kDirect && v.bm == fs::kDirect ? 4 * c.cpl : 32 * c.cpl;
    if (!checked_mul(ceil_div(v.m, c.r), ceil_div(v.n, cols), blocks) || blocks > INT32_MAX) {
        return "more tiles than its grid holds";
    }
    return "";
}

void fs_launch(int32_t path, const hmr_gemm_desc &d, hipStream_t stream) {
    const fs::FsView v = fs::view(path, d);
    const fs::Config cfg = fs::config(v, d);
    const int M = static_cast<int>(v.m), N = static_cast<int>(v.n), K = static_cast<int>(d.k);
    const int lda = static_cast<int>(v.lda), ldb = static_cast<int>(v.ldb);
    const bool along_k = v.am == fs::kDirect && v.bm == fs::kDirect;
    const int nbm = static_cast<int>(ceil_div(v.m, cfg.r));
    const int nbn = static_cast<int>(ceil_div(v.n, (along_k ? 4 : 32) * cfg.cpl));
    auto go = [&](auto kernel, int waves) {
        for (int64_t z = 0; z < d.batch; z += fs::kMaxGridYZ) {
            const int nz = static_cast<int>(std::min<int64_t>(d.batch - z, fs::kMaxGridYZ));
            const dim3 grid(unsigned(nbm) * unsigned(nbn), 1, static_cast<unsigned>(nz));
            launch(kernel, grid, dim3(32, waves), 0, stream, v.a, v.b, d, M, N, K, lda, ldb, v.sa, v.sb, z, nbn, nbm,
                   nz);
        }
    };
    auto shaped = [&](auto am, auto bm, auto swap) {
        constexpr int AM = decltype(am)::v, BM = decltype(bm)::v;
        constexpr bool SW = decltype(swap)::v != 0;
        auto pick = [&](auto c) {
            using C = decltype(c);
            if (cfg.r == C::r && cfg.cpl == C::cpl && cfg.w == C::w) {
                go(fs::kernel<AM, BM, SW, C::r, C::cpl, C::w>, C::w);
                return true;
            }
            return false;
        };
        std::apply([&](auto... c) { (pick(c) || ...); }, fs::Compiled{});
    };
    auto along = [&](auto swap) {
        constexpr bool SW = decltype(swap)::v != 0;
        auto pick = [&](auto c) {
            using C = decltype(c);
            if (cfg.r == C::r && cfg.cpl == C::cpl && cfg.w == C::w) {
                go(fs::kernel_k<SW, C::r, C::cpl, C::w>, C::w);
                return true;
            }
            return false;
        };
        std::apply([&](auto... c) { (pick(c) || ...); }, fs::CompiledK{});
    };
    if (v.am == fs::kDirect && v.bm == fs::kTrans) {
        shaped(Tag<0>{}, Tag<1>{}, Tag<0>{});
    } else if (along_k) {
        v.swap ? along(Tag<1>{}) : along(Tag<0>{});
    } else if (v.bm == fs::kTrans) {
        v.swap ? shaped(Tag<1>{}, Tag<1>{}, Tag<1>{}) : shaped(Tag<1>{}, Tag<1>{}, Tag<0>{});
    } else {
        shaped(Tag<1>{}, Tag<0>{}, Tag<1>{});
    }
}

}  // namespace hmr

// Test hook: forces the FS configuration on this thread (r 0: the rules').
extern "C" void hmr_test_force_gemm_fs_config(int32_t r, int32_t cpl, int32_t waves) {
    hmr::fs::forced = {r, cpl, waves};
}
