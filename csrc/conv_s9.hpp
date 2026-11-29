// Shared S9v2 F32 compute core and buffer/division helpers for F32 convolution kernels
// (M4 step 9 csrc/conv_f32_s9.hip and step 10 c8s9_wino).
//
// Kept separate from csrc/gemm_s9.hip so the GEMM translation unit's ISA stays untouched.
// The pinned-VGPR VOPD core (compute_s9) is identical to gemm_s9.hip: 128 accumulators in
// v0..v127 and double-buffered fragments in v128..v175, emitting 100% v_dual_fmac_f32 with
// FIFO single s_wait_dscnt per k-step and 0 VGPR spills.
#pragma once

#include <cstdint>

#include "conv_h.hpp"

namespace hmr {
namespace conv_s9 {

constexpr int kBk = 16;
constexpr int kNbuf = 2;
constexpr int kGroup = 8;
constexpr int kStagger = 32;

// Upper bound on 32-bit raw buffer resource size (bytes), leaving margin below 2 GiB so
// signed 32-bit voff + soff never wraps past 2^31.
constexpr uint64_t kMaxBufBytes = 0x7ffffff0ULL;
constexpr int64_t kMaxF32Elems = static_cast<int64_t>(kMaxBufBytes / 4);

using f32x2 = float __attribute__((ext_vector_type(2)));
using f32x4 = float __attribute__((ext_vector_type(4)));

extern "C" __device__ float llvm_conv_s9_buf_load_f32(__amdgpu_buffer_rsrc_t, int32_t, int32_t,
                                                      int32_t)
    __asm("llvm.amdgcn.raw.ptr.buffer.load.f32");
extern "C" __device__ f32x2 llvm_conv_s9_buf_load_v2f32(__amdgpu_buffer_rsrc_t, int32_t, int32_t,
                                                        int32_t)
    __asm("llvm.amdgcn.raw.ptr.buffer.load.v2f32");
extern "C" __device__ f32x4 llvm_conv_s9_buf_load_v4f32(__amdgpu_buffer_rsrc_t, int32_t, int32_t,
                                                        int32_t)
    __asm("llvm.amdgcn.raw.ptr.buffer.load.v4f32");

// 4-byte-aligned 128-bit load/store helpers (lower to align-4 global_load/store_b128 on gfx12).
__device__ __forceinline__ f32x4 ld4_u4(const float *p) {
    f32x4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void st4_u4(float *p, float a, float b, float c, float d) {
    const f32x4 v = {a, b, c, d};
    __builtin_memcpy(p, &v, sizeof(v));
}

__device__ __forceinline__ float ld_ok(const float *p, bool ok) { return ok ? *p : 0.0f; }

// gfx1201 raw buffer resource (dword3 = 0x30020000, matching gemm_s9.hip and rocm-exp V4).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const float *p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<float *>(p), 0, bytes, 0x30020000);
}

__device__ __forceinline__ float buf_ld1(__amdgpu_buffer_rsrc_t r, int32_t voff, int32_t soff) {
    return llvm_conv_s9_buf_load_f32(r, voff, soff, 0);
}

__device__ __forceinline__ float2 buf_ld2(__amdgpu_buffer_rsrc_t r, int32_t voff, int32_t soff) {
    f32x2 v = llvm_conv_s9_buf_load_v2f32(r, voff, soff, 0);
    return make_float2(v[0], v[1]);
}

__device__ __forceinline__ float4 buf_ld4(__amdgpu_buffer_rsrc_t r, int32_t voff, int32_t soff) {
    f32x4 v = llvm_conv_s9_buf_load_v4f32(r, voff, soff, 0);
    return make_float4(v[0], v[1], v[2], v[3]);
}

// Granlund-Montgomery unsigned division, exact for 0 <= x < 2^31 and 1 <= d <= INT32_MAX.
struct FastDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t sh;
};

inline FastDiv make_fastdiv(int d_in) {
    uint32_t d = static_cast<uint32_t>(d_in);
    if (d <= 1) return FastDiv{1, 0, 0};
    uint32_t sh = 0;
    while ((uint32_t{1} << sh) < d) ++sh;
    uint64_t m = ((uint64_t{1} << (32 + sh)) + d - 1) / d;
    return FastDiv{d, static_cast<uint32_t>(m - (uint64_t{1} << 32)), sh};
}

__device__ __forceinline__ int fast_div(int x, const FastDiv &fd) {
    if (fd.d == 1) return x;
    uint32_t ux = static_cast<uint32_t>(x);
    uint32_t t = __umulhi(ux, fd.mul);
    return static_cast<int>((t + ((ux - t) >> 1)) >> (fd.sh - 1));
}

// ---- Pinned-VGPR FIFO VOPD inner-product loops ----------------------------------------------

#define HMR_CS9_DUAL(v0, v1, va0, vb0, va1, vb1, c0, c1, x0, y0, x1, y1)                       \
    asm volatile("v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"                    \
                 : "+{v" #v0 "}"(c0), "+{v" #v1 "}"(c1)                                        \
                 : "{v" #va0 "}"(x0), "{v" #vb0 "}"(y0), "{v" #va1 "}"(x1), "{v" #vb1 "}"(y1))

#define HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, m0, m1, vc0, vc1, va0, va1)                        \
    HMR_CS9_DUAL(vc0, vc1, va0, b0, va1, b1, acc[m0][n0], acc[m1][n1], a[p][m0], b[p][n0],     \
                 a[p][m1], b[p][n1])

#define HMR_CS9_16X8_COL(p, n0, n1, b0, b1,                                                    \
                         c00, c01, c02, c03, c04, c05, c06, c07,                               \
                         c08, c09, c10, c11, c12, c13, c14, c15,                               \
                         d00, d01, d02, d03, d04, d05, d06, d07,                               \
                         d08, d09, d10, d11, d12, d13, d14, d15,                               \
                         a00, a01, a02, a03, a04, a05, a06, a07,                               \
                         a08, a09, a10, a11, a12, a13, a14, a15)                               \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 0, 1, c00, d01, a00, a01);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 1, 0, c01, d00, a01, a00);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 2, 3, c02, d03, a02, a03);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 3, 2, c03, d02, a03, a02);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 4, 5, c04, d05, a04, a05);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 5, 4, c05, d04, a05, a04);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 6, 7, c06, d07, a06, a07);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 7, 6, c07, d06, a07, a06);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 8, 9, c08, d09, a08, a09);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 9, 8, c09, d08, a09, a08);                             \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 10, 11, c10, d11, a10, a11);                           \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 11, 10, c11, d10, a11, a10);                           \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 12, 13, c12, d13, a12, a13);                           \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 13, 12, c13, d12, a13, a12);                           \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 14, 15, c14, d15, a14, a15);                           \
    HMR_CS9_16X8_ROW(p, n0, n1, b0, b1, 15, 14, c15, d14, a15, a14)

#define HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, n0, n1, vc0, vc1, vb0, vb1)                       \
    HMR_CS9_DUAL(vc0, vc1, vb0, a0, vb1, a1, acc[m0][n0], acc[m1][n1], b[p][n0], a[p][m0],     \
                 b[p][n1], a[p][m1])

#define HMR_CS9_8X16_ROW(p, m0, m1, a0, a1,                                                    \
                         c00, c01, c02, c03, c04, c05, c06, c07,                               \
                         c08, c09, c10, c11, c12, c13, c14, c15,                               \
                         d00, d01, d02, d03, d04, d05, d06, d07,                               \
                         d08, d09, d10, d11, d12, d13, d14, d15,                               \
                         b00, b01, b02, b03, b04, b05, b06, b07,                               \
                         b08, b09, b10, b11, b12, b13, b14, b15)                               \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 0, 1, c00, d01, b00, b01);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 1, 0, c01, d00, b01, b00);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 2, 3, c02, d03, b02, b03);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 3, 2, c03, d02, b03, b02);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 4, 5, c04, d05, b04, b05);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 5, 4, c05, d04, b05, b04);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 6, 7, c06, d07, b06, b07);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 7, 6, c07, d06, b07, b06);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 8, 9, c08, d09, b08, b09);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 9, 8, c09, d08, b09, b08);                            \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 10, 11, c10, d11, b10, b11);                          \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 11, 10, c11, d10, b11, b10);                          \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 12, 13, c12, d13, b12, b13);                          \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 13, 12, c13, d12, b13, b12);                          \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 14, 15, c14, d15, b14, b15);                          \
    HMR_CS9_8X16_CELL(p, m0, m1, a0, a1, 15, 14, c15, d14, b15, b14)

template <int kTm, int kTn, int kTx, int kTy, int kApitch, int kBpitch>
__device__ __forceinline__ void frag_load_s9(const float (*as)[kApitch], const float (*bs)[kBpitch],
                                             int kk, int tx, int ty, float (&a)[kTm],
                                             float (&b)[kTn]) {
    if constexpr (kTm < kTn) {
#pragma unroll
        for (int h = 0; h < kTn / 4; ++h) {
            *reinterpret_cast<float4 *>(&b[4 * h]) =
                *reinterpret_cast<const float4 *>(&bs[kk][4 * kTx * h + 4 * tx]);
        }
#pragma unroll
        for (int g = 0; g < kTm / 4; ++g) {
            *reinterpret_cast<float4 *>(&a[4 * g]) =
                *reinterpret_cast<const float4 *>(&as[kk][4 * kTy * g + 4 * ty]);
        }
    } else {
#pragma unroll
        for (int g = 0; g < kTm / 4; ++g) {
            *reinterpret_cast<float4 *>(&a[4 * g]) =
                *reinterpret_cast<const float4 *>(&as[kk][4 * kTy * g + 4 * ty]);
        }
#pragma unroll
        for (int h = 0; h < kTn / 4; ++h) {
            *reinterpret_cast<float4 *>(&b[4 * h]) =
                *reinterpret_cast<const float4 *>(&bs[kk][4 * kTx * h + 4 * tx]);
        }
    }
}

template <int kTm, int kTn, int kTx, int kTy, int kApitch, int kBpitch>
__device__ __forceinline__ void compute_s9(float (&acc)[kTm][kTn], const float (*as)[kApitch],
                                           const float (*bs)[kBpitch], int tx, int ty) {
    alignas(16) float a[2][kTm];
    alignas(16) float b[2][kTn];
    frag_load_s9<kTm, kTn, kTx, kTy, kApitch, kBpitch>(as, bs, 0, tx, ty, a[0], b[0]);
#pragma unroll
    for (int kk = 0; kk < kBk; ++kk) {
        const int p = kk & 1;
        if (kk + 1 < kBk) {
            frag_load_s9<kTm, kTn, kTx, kTy, kApitch, kBpitch>(as, bs, kk + 1, tx, ty, a[p ^ 1],
                                                               b[p ^ 1]);
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kTm >= kTn) {
            if (p == 0) {
                HMR_CS9_16X8_COL(0, 6, 7, 150, 151,
                                 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_16X8_COL(0, 4, 5, 148, 149,
                                 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_16X8_COL(0, 2, 3, 146, 147,
                                 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_16X8_COL(0, 0, 1, 144, 145,
                                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
            } else {
                HMR_CS9_16X8_COL(1, 6, 7, 174, 175,
                                 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_16X8_COL(1, 4, 5, 172, 173,
                                 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_16X8_COL(1, 2, 3, 170, 171,
                                 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_16X8_COL(1, 0, 1, 168, 169,
                                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
            }
        } else {
            if (p == 0) {
                HMR_CS9_8X16_ROW(0, 6, 7, 150, 151,
                                 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_8X16_ROW(0, 4, 5, 148, 149,
                                 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_8X16_ROW(0, 2, 3, 146, 147,
                                 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_CS9_8X16_ROW(0, 0, 1, 144, 145,
                                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
            } else {
                HMR_CS9_8X16_ROW(1, 6, 7, 174, 175,
                                 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_8X16_ROW(1, 4, 5, 172, 173,
                                 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_8X16_ROW(1, 2, 3, 170, 171,
                                 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_CS9_8X16_ROW(1, 0, 1, 168, 169,
                                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

#undef HMR_CS9_8X16_ROW
#undef HMR_CS9_8X16_CELL
#undef HMR_CS9_16X8_COL
#undef HMR_CS9_16X8_ROW
#undef HMR_CS9_DUAL

}  // namespace conv_s9
}  // namespace hmr
