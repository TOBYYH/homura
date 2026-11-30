// The half-precision paths of hmr_conv (M4 step 8): F16 / BF16 dense convolutions (groups 1)
// with gfx12 WMMA, ported from rocm-exp's C series (conv/c1a.hip ... conv/c6g.hip, K9 delivery
// results/conv/own/k9c/delivery.md). This header has what the three translation units share:
// the WMMA operations and buffer loads of rocm-exp common/wmma.hpp, the launch padding the
// kernels were measured with, and the path table that csrc/conv.hip selects from.
//
// Numerics, in every path: products accumulate in F32 (WMMA F32_F16 / F32_BF16), the bias is
// added in F32, the result is rounded to the dtype once. A split of the reduction writes F32
// partial sums to the workspace, every split all of its tile (an empty one zeros), and a second
// kernel adds them in split order: no atomics, the same result in every process. Positions
// outside a buffer resource's range read as zero (buffer loads), which the tails rely on: past
// the end of a reduction both operands are zero, so they are not terms.
#pragma once

#include <cstdint>
#include <string>

#include "kernel.hpp"

namespace hmr {

// One path of the table: its name ("<rocm-exp program>:<configuration>"), the direction it
// computes, why it doesn't take a description (empty: it does; only the conditions of this
// path, after the common ones of csrc/conv.hip), its workspace (false if the byte count
// overflows) and its launch.
struct HalfConvPath {
    const char *name;
    int direction;
    std::string (*refusal)(const hmr_conv_desc &);
    bool (*workspace)(const hmr_conv_desc &, int64_t &);
    void (*launch)(const hmr_conv_desc &, void *, hipStream_t);
};

// The tables of csrc/conv_hf.hip (forward), conv_hb.hip (gradient of the input) and
// conv_hw.hip (gradient of the weight), as host functions (a table at namespace scope would be
// emitted in the device compilation too, with host functions in it). Their sizes are fixed here
// so that csrc/conv.hip can number the paths at compile time; each file checks its table.
constexpr int kHalfForwardPaths = 31;
constexpr int kHalfBackwardDataPaths = 22;
constexpr int kHalfBackwardWeightPaths = 23;
const HalfConvPath *half_forward_paths();
const HalfConvPath *half_backward_data_paths();
const HalfConvPath *half_backward_weight_paths();

// Step 9 path tables: F32 direct (S9v2 1x1, c8n/c8i/c8w), depthwise 3x3 (c7d, F16/BF16/F32),
// and grouped 3x3 (k8g F16/BF16, k8v F32).
constexpr int kF32S9Paths = 11;
constexpr int kF32DirectPaths = 24;
constexpr int kDwPaths = 47;
constexpr int kK8gPaths = 7;
constexpr int kK8vPaths = 16;
// Static LDS reserved by __syncthreads_or in k8g_fwd / k8g_bwd (0 for k8g_wrw).
// Both gconv_lds_bytes (csrc/conv.hip) and k8g_plan (csrc/conv_k8g.hip) count this
// against the 64 KiB hardware budget.
constexpr int64_t kK8gStaticLds = 256;
const HalfConvPath *f32_s9_paths();
const HalfConvPath *f32_direct_paths();
const HalfConvPath *dw_paths();
const HalfConvPath *k8g_paths();
const HalfConvPath *k8v_paths();

// Step 10 path tables: F32 3 x 3 Winograd, fused (k2w, k2g, k5w; csrc/conv_wino.hip), the
// weight gradient and small-batch multi-dispatch paths (k3fw, c8n x: / z:; conv_wino_wrw.hip)
// and the S9v2 batched Winograd (c8s9_wino; conv_wino_s9.hip).
constexpr int kWinoFusedPaths = 9;
constexpr int kWinoWrwPaths = 4;
constexpr int kWinoS9Paths = 7;
const HalfConvPath *wino_fused_paths();
const HalfConvPath *wino_wrw_paths();
const HalfConvPath *wino_s9_paths();

// The split of Winograd path `name` for `d` (csrc/conv.hip): the K9 rules' "/sS" when they
// choose that path for `d`, else 1.
int64_t wino_conv_split(const hmr_conv_desc &d, const char *name);

// The split of the reduction of weight-gradient path `name` for `d` (csrc/conv.hip): the K9
// rules' "/sS" when they choose that path for `d`, else 1.
int64_t half_weight_split(const hmr_conv_desc &d, const char *name);

// Runtime split / block-size / tile parameters chosen by csrc/conv.hip for Step 9 paths.
int64_t f32_conv_split(const hmr_conv_desc &d, const char *name);
int64_t dw_wrw_split(const hmr_conv_desc &d, const char *name);
int dw_wrw_threads(const hmr_conv_desc &d, const char *name);
void gconv_runtime_params(const hmr_conv_desc &d, const char *name, int &th, int &ni, int &splits);

// hmr_test_conv_extra_blocks: blocks added along x to every launch of these paths on the calling
// thread (0 normally), so that tests see every kernel ignore the blocks past its work, as the
// padding out of the dispatch slow window needs (csrc/conv.hip).
unsigned half_test_extra_blocks();

namespace {

typedef _Float16 wmma_h8 __attribute__((ext_vector_type(8)));
typedef __bf16 wmma_b8 __attribute__((ext_vector_type(8)));
typedef float wmma_f8 __attribute__((ext_vector_type(8)));
typedef unsigned short wmma_u8 __attribute__((ext_vector_type(8)));
typedef wmma_u8 wmma_u8a __attribute__((aligned(2)));
typedef unsigned short u16;
typedef unsigned short u16x4 __attribute__((ext_vector_type(4)));
typedef u16x4 u16x4a __attribute__((aligned(2)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef u16x2 u16x2a __attribute__((aligned(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

// The WMMA instruction of a dtype (rocm-exp common/wmma.hpp, the F32 accumulators only). A and
// B fragments are 8 16-bit elements per lane, as raw bits; for wave lane t and element e,
//   A: i = t % 16, k = (t / 16) * 8 + e    B: j = t % 16, k as in A
//   D: i = t % 16, j = (t / 16) * 8 + e
// out() rounds a tile to the dtype (round to nearest even).
enum WmmaInstr { F32_F16, F32_BF16 };

template <int I>
struct WmmaOp;
template <>
struct WmmaOp<F32_F16> {
    using Acc = wmma_f8;
    static __device__ inline Acc zero() { return Acc(0.0f); }
    static __device__ inline Acc run(wmma_u8 b, wmma_u8 a, Acc c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(wmma_h8, b),
                                                                 __builtin_bit_cast(wmma_h8, a), c);
    }
    static __device__ inline wmma_u8 out(Acc c) {
        return __builtin_bit_cast(wmma_u8, __builtin_convertvector(c, wmma_h8));
    }
};
template <>
struct WmmaOp<F32_BF16> {
    using Acc = wmma_f8;
    static __device__ inline Acc zero() { return Acc(0.0f); }
    static __device__ inline Acc run(wmma_u8 b, wmma_u8 a, Acc c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(wmma_b8, b),
                                                                  __builtin_bit_cast(wmma_b8, a), c);
    }
    static __device__ inline wmma_u8 out(Acc c) {
        return __builtin_bit_cast(wmma_u8, __builtin_convertvector(c, wmma_b8));
    }
};

template <int I>
__device__ __forceinline__ float to_f32(u16 u) {
    if constexpr (I == F32_F16) return float(__builtin_bit_cast(_Float16, u));
    else return __uint_as_float(unsigned(u) << 16);
}

// An element offset past every range: reads as zero. The common conditions of csrc/conv.hip
// keep every tensor below kHalfOob / 2 elements, so real offsets never reach it.
constexpr unsigned kHalfOob = 0x3ffffff0u;

// A buffer resource over n 16-bit elements from P: reads past them give zero.
__device__ __forceinline__ rsrc_t rsrc(const u16 *P, unsigned n) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<u16 *>(P), 0, int(2 * n), 0x31004000);
}

// Launches with the grid of rocm-exp's measurements: only x is padded out of the dispatch slow
// window (kernel.hpp, pad_grid_x), so the kernels ignore extra blocks along x only; their y and z
// dimensions index tiles, images and splits without a bound check.
template <class Kernel, class... Args>
inline void launch_x(Kernel kernel, dim3 grid, unsigned threads, hipStream_t stream,
                     const Args &...args) {
    grid.x += half_test_extra_blocks();
    launch<Pad::XOnly>(kernel, grid, dim3(threads), 0, stream, args...);
}

template <class Kernel, class... Args>
inline void launch_x_lds(Kernel kernel, dim3 grid, unsigned threads, size_t shared,
                         hipStream_t stream, const Args &...args) {
    grid.x += half_test_extra_blocks();
    launch<Pad::XOnly>(kernel, grid, dim3(threads), shared, stream, args...);
}

// Fast exact F32 -> BF16 round-to-nearest-even for a group of values (rocm-exp common/bf16_round.hpp).
// One NaN check per group via the group sum; non-NaN values use bfe + add3 + v_perm_b32.
__device__ __forceinline__ unsigned bf16_rne_nonnan(float x) {
    const unsigned u = __float_as_uint(x);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

__device__ __forceinline__ u16 bf16_rne(float x) {
    return __builtin_bit_cast(u16, __bf16(x));
}

template <int NV>
__device__ __forceinline__ void bf16_pack(const float *v, unsigned *d) {
    static_assert(NV % 2 == 0, "even groups");
    float s = v[0];
#pragma unroll
    for (int i = 1; i < NV; ++i) s += v[i];
    if (__builtin_expect(s != s, 0)) {
#pragma unroll
        for (int i = 0; i < NV / 2; ++i) {
            d[i] = unsigned(bf16_rne(v[2 * i])) | (unsigned(bf16_rne(v[2 * i + 1])) << 16);
        }
    } else {
#pragma unroll
        for (int i = 0; i < NV / 2; ++i) {
            d[i] = __builtin_amdgcn_perm(bf16_rne_nonnan(v[2 * i + 1]), bf16_rne_nonnan(v[2 * i]),
                                         0x07060302u);
        }
    }
}

template <int NV>
__device__ __forceinline__ void bf16_each(const float *v, u16 *h) {
    float s = v[0];
#pragma unroll
    for (int i = 1; i < NV; ++i) s += v[i];
    if (__builtin_expect(s != s, 0)) {
#pragma unroll
        for (int i = 0; i < NV; ++i) h[i] = bf16_rne(v[i]);
    } else {
#pragma unroll
        for (int i = 0; i < NV; ++i) h[i] = static_cast<u16>(bf16_rne_nonnan(v[i]) >> 16);
    }
}

inline const u16 *in16(const void *p) { return static_cast<const u16 *>(p); }
inline u16 *out16(void *p) { return static_cast<u16 *>(p); }
inline int64_t align256(int64_t b) {
    return static_cast<int64_t>((static_cast<uint64_t>(b) + 255u) & ~uint64_t{255});
}

// Whether a launch grid (gx, gy, gz) with `threads` threads along x fits HIP's hardware grid
// and per-axis work-item limits (review round 151, R182).
inline bool half_grid_ok(int64_t gx, int64_t gy, int64_t gz, unsigned threads) {
    const int64_t max_items = static_cast<int64_t>(UINT32_MAX / threads);
    const int64_t max_x = kLaunchMaxGridX < max_items ? kLaunchMaxGridX : max_items;
    return gx >= 1 && gy >= 1 && gz >= 1 && gx <= max_x && gy <= kLaunchMaxGridYZ &&
           gz <= kLaunchMaxGridYZ;
}

}  // namespace
}  // namespace hmr
