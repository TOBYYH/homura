// The S9v2 series (M4 step 5d): F32 matrix product kernels ported from rocm-exp V2
// (rocm-exp/LOG.md, "V2 正式配置表", tools/gen/s09_opt.py), with homura's writeback, batches,
// workspace, dispatch-window guards, and safe buffer-load span checks.
//
// Nine paths (three per layout NN / NT / TN), each compiled with kFast = true (raw
// buffer_load_b128 / v2f32 with 32-bit offsets) and kFast = false (64-bit scalar staging fallback
// for broadcasts, overlapping rows, tiny dimensions or spans past 2 GiB):
// - NN: s09v2_pw_bxs_nn (128x256, 256t), s09v2_ph_bxs_nn (128x128, 128t),
//       s09v2_pws4_bxs_nn (128x256, 256t, split-K <= 4).
// - NT: s09v2_pw_bxs_nt, s09v2_ph_bxs_nt, s09v2_pws4_bxs_nt (same tiles, x_loader on A and B).
// - TN: s09v2_p_b_tn (256x128, 256t, 16x8/thread), s09v2_ph_b_tn (128x128, 128t),
//       s09v2_pws4_b_tn (128x256, 256t, split-K <= 4); all TN kernels keep stagger = 0.
//
// Each kernel pins its 128 accumulators to v0..v127 and double-buffered fragments to v128..v175
// via v_dual_fmac_f32 inline assembly (FIFO single s_wait_dscnt per k-step, 100% VOPD, 0 spill).

#include <algorithm>
#include <cstdint>

#include "gemm.hpp"

namespace hmr {
namespace {

constexpr int64_t kMaxGridYZ = 65535;
constexpr int kBk = 16;
constexpr int kNbuf = 2;
constexpr int kGroup = 8;
// s9_kernel's layout argument: the layout (HMR_GEMM_NN, NT, TN), plus this bit for the vector
// writeback of a scaled product.
constexpr int kScaledWrite = 4;

__device__ __forceinline__ float ld_guarded(const float *p, bool ok) { return ok ? *p : 0.0f; }

using f32x2 = float __attribute__((ext_vector_type(2)));
using f32x4 = float __attribute__((ext_vector_type(4)));

// 4-byte-aligned 128-bit vector load/store helpers: lower to LLVM `align 4` <4 x float>
// global_load_b128 / global_store_b128 on gfx12 without claiming 16-byte alignment in C++/IR.
__device__ __forceinline__ f32x4 ld4_u4(const float *p) {
    f32x4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void st4_u4(float *p, float a, float b, float c, float d) {
    const f32x4 v = {a, b, c, d};
    __builtin_memcpy(p, &v, sizeof(v));
}
extern "C" __device__ f32x2 llvm_s9_buf_load_v2f32(__amdgpu_buffer_rsrc_t, int32_t, int32_t,
                                                   int32_t)
    __asm("llvm.amdgcn.raw.ptr.buffer.load.v2f32");
extern "C" __device__ f32x4 llvm_s9_buf_load_v4f32(__amdgpu_buffer_rsrc_t, int32_t, int32_t,
                                                   int32_t)
    __asm("llvm.amdgcn.raw.ptr.buffer.load.v4f32");

// gfx1201 raw buffer resource (dword3 = 0x30020000, matching hipBLASLt 10.2 on gfx1201).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const float *p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<float *>(p), 0, bytes, 0x30020000);
}

__device__ __forceinline__ float4 buf_ld4(__amdgpu_buffer_rsrc_t r, int32_t voff, int32_t soff) {
    f32x4 v = llvm_s9_buf_load_v4f32(r, voff, soff, 0);
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float2 buf_ld2(__amdgpu_buffer_rsrc_t r, int32_t voff, int32_t soff) {
    f32x2 v = llvm_s9_buf_load_v2f32(r, voff, soff, 0);
    return make_float2(v[0], v[1]);
}

// ---- Pinned-VGPR FIFO VOPD inner-product loops ----------------------------------------------

#define HMR_S9_DUAL(v0, v1, va0, vb0, va1, vb1, c0, c1, x0, y0, x1, y1)                       \
    asm volatile("v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"                    \
                 : "+{v" #v0 "}"(c0), "+{v" #v1 "}"(c1)                                        \
                 : "{v" #va0 "}"(x0), "{v" #vb0 "}"(y0), "{v" #va1 "}"(x1), "{v" #vb1 "}"(y1))

#define HMR_S9_16X8_ROW(p, n0, n1, b0, b1, m0, m1, vc0, vc1, va0, va1)                        \
    HMR_S9_DUAL(vc0, vc1, va0, b0, va1, b1, acc[m0][n0], acc[m1][n1], a[p][m0], b[p][n0],      \
                a[p][m1], b[p][n1])

#define HMR_S9_16X8_COL(p, n0, n1, b0, b1,                                                     \
                        c00, c01, c02, c03, c04, c05, c06, c07,                                \
                        c08, c09, c10, c11, c12, c13, c14, c15,                                \
                        d00, d01, d02, d03, d04, d05, d06, d07,                                \
                        d08, d09, d10, d11, d12, d13, d14, d15,                                \
                        a00, a01, a02, a03, a04, a05, a06, a07,                                \
                        a08, a09, a10, a11, a12, a13, a14, a15)                                \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 0, 1, c00, d01, a00, a01);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 1, 0, c01, d00, a01, a00);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 2, 3, c02, d03, a02, a03);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 3, 2, c03, d02, a03, a02);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 4, 5, c04, d05, a04, a05);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 5, 4, c05, d04, a05, a04);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 6, 7, c06, d07, a06, a07);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 7, 6, c07, d06, a07, a06);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 8, 9, c08, d09, a08, a09);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 9, 8, c09, d08, a09, a08);                              \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 10, 11, c10, d11, a10, a11);                            \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 11, 10, c11, d10, a11, a10);                            \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 12, 13, c12, d13, a12, a13);                            \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 13, 12, c13, d12, a13, a12);                            \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 14, 15, c14, d15, a14, a15);                            \
    HMR_S9_16X8_ROW(p, n0, n1, b0, b1, 15, 14, c15, d14, a15, a14)

#define HMR_S9_8X16_CELL(p, m0, m1, a0, a1, n0, n1, vc0, vc1, vb0, vb1)                        \
    HMR_S9_DUAL(vc0, vc1, vb0, a0, vb1, a1, acc[m0][n0], acc[m1][n1], b[p][n0], a[p][m0],      \
                b[p][n1], a[p][m1])

#define HMR_S9_8X16_ROW(p, m0, m1, a0, a1,                                                     \
                        c00, c01, c02, c03, c04, c05, c06, c07,                                \
                        c08, c09, c10, c11, c12, c13, c14, c15,                                \
                        d00, d01, d02, d03, d04, d05, d06, d07,                                \
                        d08, d09, d10, d11, d12, d13, d14, d15,                                \
                        b00, b01, b02, b03, b04, b05, b06, b07,                                \
                        b08, b09, b10, b11, b12, b13, b14, b15)                                \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 0, 1, c00, d01, b00, b01);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 1, 0, c01, d00, b01, b00);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 2, 3, c02, d03, b02, b03);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 3, 2, c03, d02, b03, b02);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 4, 5, c04, d05, b04, b05);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 5, 4, c05, d04, b05, b04);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 6, 7, c06, d07, b06, b07);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 7, 6, c07, d06, b07, b06);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 8, 9, c08, d09, b08, b09);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 9, 8, c09, d08, b09, b08);                             \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 10, 11, c10, d11, b10, b11);                           \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 11, 10, c11, d10, b11, b10);                           \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 12, 13, c12, d13, b12, b13);                           \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 13, 12, c13, d12, b13, b12);                           \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 14, 15, c14, d15, b14, b15);                           \
    HMR_S9_8X16_CELL(p, m0, m1, a0, a1, 15, 14, c15, d14, b15, b14)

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
    float a[2][kTm], b[2][kTn];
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
                HMR_S9_16X8_COL(0, 6, 7, 150, 151,
                                96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_16X8_COL(0, 4, 5, 148, 149,
                                64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_16X8_COL(0, 2, 3, 146, 147,
                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_16X8_COL(0, 0, 1, 144, 145,
                                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
            } else {
                HMR_S9_16X8_COL(1, 6, 7, 174, 175,
                                96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_16X8_COL(1, 4, 5, 172, 173,
                                64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_16X8_COL(1, 2, 3, 170, 171,
                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_16X8_COL(1, 0, 1, 168, 169,
                                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
            }
        } else {
            if (p == 0) {
                HMR_S9_8X16_ROW(0, 6, 7, 150, 151,
                                96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_8X16_ROW(0, 4, 5, 148, 149,
                                64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_8X16_ROW(0, 2, 3, 146, 147,
                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
                HMR_S9_8X16_ROW(0, 0, 1, 144, 145,
                                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143);
            } else {
                HMR_S9_8X16_ROW(1, 6, 7, 174, 175,
                                96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
                                112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_8X16_ROW(1, 4, 5, 172, 173,
                                64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_8X16_ROW(1, 2, 3, 170, 171,
                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
                HMR_S9_8X16_ROW(1, 0, 1, 168, 169,
                                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

#undef HMR_S9_8X16_ROW
#undef HMR_S9_8X16_CELL
#undef HMR_S9_16X8_COL
#undef HMR_S9_16X8_ROW
#undef HMR_S9_DUAL

// ---- Operand loaders ------------------------------------------------------------------------

// Bank-conflict-free register-transposed buffer loader for k-contiguous operands (A_MK / B_NK).
template <int kDimTile, int kT, int kPitch>
struct XBufLoader {
    static constexpr int kQ = kDimTile * kBk / (4 * kT);
    static constexpr int kW = kDimTile * kBk / (4 * kT);  // 2 or 4 floats per thread & row
    static constexpr int kKq = kBk / kW;                  // 8 or 4 threads along k
    static_assert((kDimTile / 4) * kKq == kT && (kW == 2 || kW == 4), "xbuf tile mismatch");

    struct Addr {
        __amdgpu_buffer_rsrc_t rsrc;
        int32_t voff[4];
    };

    __device__ __forceinline__ static void xcoord(int t, int &r, int &c) {
        constexpr int kGrp = 8 * kKq;  // 32 (kKq=4) or 64 (kKq=8)
        r = 4 * ((t / kGrp) * 8 + (t % 8));
        c = ((t % kGrp) / 8) * kW;
    }

    __device__ __forceinline__ static Addr init(const float *X, int o0, int t, int dim, int K,
                                                int ld) {
        Addr ad;
        const uint32_t bytes =
            static_cast<uint32_t>((static_cast<size_t>(dim - 1) * ld + K) * 4);
        ad.rsrc = make_rsrc(X, bytes);
        int r, c;
        xcoord(t, r, c);
        const int col = min(c, K - 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) ad.voff[j] = (min(o0 + r + j, dim - 1) * ld + col) * 4;
        return ad;
    }

    template <bool kFast>
    __device__ __forceinline__ static void load_full(float4 (&s)[kQ], const float *__restrict__ X,
                                                     const Addr &ad, int o0, int k0, int t,
                                                     int dim, int ld) {
        float *v = &s[0].x;
        if constexpr (kFast) {
            const int32_t soff = k0 * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (kW == 4) {
                    *reinterpret_cast<float4 *>(v + 4 * j) = buf_ld4(ad.rsrc, ad.voff[j], soff);
                } else {
                    *reinterpret_cast<float2 *>(v + 2 * j) = buf_ld2(ad.rsrc, ad.voff[j], soff);
                }
            }
            return;
        }
        int r, c;
        xcoord(t, r, c);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float *p = X + size_t(min(o0 + r + j, dim - 1)) * ld + k0 + c;
#pragma unroll
            for (int w = 0; w < kW; ++w) v[kW * j + w] = p[w];
        }
    }

    __device__ __forceinline__ static void load_tail(float4 (&s)[kQ], const float *__restrict__ X,
                                                     int o0, int k0, int t, int dim, int K,
                                                     int ld) {
        int r, c;
        xcoord(t, r, c);
        float *v = &s[0].x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float *p = X + size_t(min(o0 + r + j, dim - 1)) * ld + k0 + c;
#pragma unroll
            for (int w = 0; w < kW; ++w) v[kW * j + w] = ld_guarded(p + w, k0 + c + w < K);
        }
    }

    __device__ __forceinline__ static void store(float (*xs)[kPitch], const float4 (&s)[kQ],
                                                 int t) {
        int r, c;
        xcoord(t, r, c);
        const float *v = &s[0].x;
#pragma unroll
        for (int w = 0; w < kW; ++w) {
            *reinterpret_cast<float4 *>(&xs[c + w][r]) =
                make_float4(v[w], v[kW + w], v[2 * kW + w], v[3 * kW + w]);
        }
    }
};

// Direct buffer_load_b128 loader for M/N-contiguous operands (A_KM in TN, B_KN in NN/TN).
template <int kDimTile, int kT, int kPitch>
struct KMajorBufLoader {
    static constexpr int kQ = kDimTile * kBk / (4 * kT);
    static constexpr int kStep = kT / (kDimTile / 4);
    static_assert(kDimTile * kBk % (4 * kT) == 0 && kT % (kDimTile / 4) == 0,
                  "kmajor tile mismatch");

    struct Addr {
        __amdgpu_buffer_rsrc_t rsrc;
        int32_t voff;
    };

    __device__ __forceinline__ static void coord(int t, int q, int &k, int &c) {
        int e = t + q * kT;
        k = e / (kDimTile / 4);
        c = (e % (kDimTile / 4)) * 4;
    }

    __device__ __forceinline__ static Addr init(const float *X, int o0, int t, int dim, int K,
                                                int ld) {
        Addr ad;
        const uint32_t bytes =
            static_cast<uint32_t>((static_cast<size_t>(K - 1) * ld + dim) * 4);
        ad.rsrc = make_rsrc(X, bytes);
        int k0_t = min(t / (kDimTile / 4), K - 1);
        int c = (t % (kDimTile / 4)) * 4;
        int idx = o0 + c;
        int col = (idx < dim) ? idx : 0;
        ad.voff = (k0_t * ld + col) * 4;
        return ad;
    }

    template <bool kFast>
    __device__ __forceinline__ static void load_full(float4 (&s)[kQ], const float *__restrict__ X,
                                                     const Addr &ad, int o0, int k0, int t,
                                                     int dim, int ld) {
        if constexpr (kFast) {
            const int32_t step = kStep * ld * 4;
            int32_t soff = k0 * ld * 4;
#pragma unroll
            for (int q = 0; q < kQ; ++q) {
                s[q] = buf_ld4(ad.rsrc, ad.voff, soff);
                if (q + 1 < kQ) soff += step;
            }
            return;
        }
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            int k, c;
            coord(t, q, k, c);
            const float *row = X + size_t(k0 + k) * ld;
            const int idx = o0 + c;
            s[q] = make_float4(row[min(idx, dim - 1)], row[min(idx + 1, dim - 1)],
                               row[min(idx + 2, dim - 1)], row[min(idx + 3, dim - 1)]);
        }
    }

    __device__ __forceinline__ static void load_tail(float4 (&s)[kQ], const float *__restrict__ X,
                                                     int o0, int k0, int t, int dim, int K,
                                                     int ld) {
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            int kk, c;
            coord(t, q, kk, c);
            const int k = k0 + kk, idx = o0 + c;
            const float *row = X + size_t(min(k, K - 1)) * ld;
            const bool ok = k < K;
            s[q] = make_float4(ld_guarded(row + min(idx, dim - 1), ok),
                               ld_guarded(row + min(idx + 1, dim - 1), ok),
                               ld_guarded(row + min(idx + 2, dim - 1), ok),
                               ld_guarded(row + min(idx + 3, dim - 1), ok));
        }
    }

    __device__ __forceinline__ static void store(float (*xs)[kPitch], const float4 (&s)[kQ],
                                                 int t) {
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            int k, c;
            coord(t, q, k, c);
            *reinterpret_cast<float4 *>(&xs[k][c]) = s[q];
        }
    }
};

// Lightweight writeback parameters (avoids passing the 200-byte hmr_gemm_desc into s9_kernel).
struct S9WriteDesc {
    float *out;
    const float *c;
    int64_t a_bstride, b_bstride;
    int64_t out_bstride, out_rstride, out_cstride;
    int64_t c_bstride, c_rstride, c_cstride;
    float alpha, beta;
    uint8_t scaled;
    uint8_t reads_input;
    uint8_t fast_out;
};

// cpu::gemm's writeback of the product `p` with the input element `c` (read when reads_input):
// alpha * p, then beta * c + that (the factors 1 skipped), as `write` (csrc/gemm.hpp). Used by
// the scaled unit's instances only (HMR_S9_SCALED_UNIT).
[[maybe_unused]] __device__ __forceinline__ float scaled_s9(float p, const float *c, float alpha, float beta,
                                           bool reads_input) {
    const float a = alpha == 1.0f ? p : p * alpha;
    if (!reads_input) return a;
    return beta == 1.0f ? *c + a : *c * beta + a;
}

// The writeback of a scaled product into rows of unit column stride, 16 bytes a store, from an
// input (when read) of unit column stride too: a row of a 1-D bias, say. A kernel instance of its
// own (kVecScaled): next to the unscaled writeback it cost the unscaled TN and NT kernels 3-9% at
// 256^3 and 512^3 (M4-Perf step 1).
template <int kTm, int kTn, int kTx, int kTy>
__device__ __forceinline__ void write_scaled_s9(const S9WriteDesc &w, int64_t ob,
                                                const float (&acc)[kTm][kTn], int i0, int j0,
                                                int tx, int ty, int M, int N) {
    float *__restrict__ out = w.out + ob * w.out_bstride;
    const int64_t ldc = w.out_rstride;
    const bool reads = w.reads_input;
    const float *cbase = reads ? w.c + ob * w.c_bstride : nullptr;
#pragma unroll
    for (int h = 0; h < kTn / 4; ++h) {
        const int j = j0 + 4 * kTx * h + 4 * tx;
        if (j >= N) continue;
#pragma unroll
        for (int m = 0; m < kTm; ++m) {
            const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
            if (i >= M) continue;
            float *__restrict__ row = out + int64_t(i) * ldc + j;
            const float *crow = reads ? cbase + int64_t(i) * w.c_rstride + j : nullptr;
            if (j + 3 < N) {
                f32x4 c = {};
                if (reads) c = ld4_u4(crow);
                float r[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float ce = c[e];
                    r[e] = scaled_s9(acc[m][4 * h + e], &ce, w.alpha, w.beta, reads);
                }
                st4_u4(row, r[0], r[1], r[2], r[3]);
            } else {
#pragma unroll
                for (int e = 0; e < 3; ++e) {
                    if (j + e < N) {
                        row[e] = scaled_s9(acc[m][4 * h + e], reads ? crow + e : nullptr, w.alpha,
                                           w.beta, reads);
                    }
                }
            }
        }
    }
}

template <int kTm, int kTn, int kTx, int kTy>
__device__ __forceinline__ void write_c_s9(const S9WriteDesc &w, int64_t ob,
                                           const float (&acc)[kTm][kTn], int i0, int j0, int tx,
                                           int ty, int M, int N) {
    constexpr int kRows = kTy * kTm;
    constexpr int kCols = kTx * kTn;
    float *__restrict__ out = w.out + ob * w.out_bstride;
    if (w.fast_out) {
        const int64_t ldc = w.out_rstride;
        if (i0 + kRows <= M && j0 + kCols <= N) {
#pragma unroll
            for (int m = 0; m < kTm; ++m) {
                const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
                float *__restrict__ row = out + int64_t(i) * ldc;
#pragma unroll
                for (int h = 0; h < kTn / 4; ++h) {
                    const int j = j0 + 4 * kTx * h + 4 * tx;
                    st4_u4(row + j, acc[m][4 * h], acc[m][4 * h + 1], acc[m][4 * h + 2],
                           acc[m][4 * h + 3]);
                }
            }
            return;
        }
        // Unscaled row-major edge tile: iterate columns outer (`h`) so each thread checks `j`
        // bounds only `kTn / 4` times instead of `kTm * (kTn / 4)` times.
#pragma unroll
        for (int h = 0; h < kTn / 4; ++h) {
            const int j = j0 + 4 * kTx * h + 4 * tx;
            if (j + 3 < N) {
#pragma unroll
                for (int m = 0; m < kTm; ++m) {
                    const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
                    if (i < M) {
                        st4_u4(out + int64_t(i) * ldc + j, acc[m][4 * h], acc[m][4 * h + 1],
                               acc[m][4 * h + 2], acc[m][4 * h + 3]);
                    }
                }
            } else if (j < N) {
                const bool c1 = j + 1 < N, c2 = j + 2 < N;
#pragma unroll
                for (int m = 0; m < kTm; ++m) {
                    const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
                    if (i < M) {
                        float *__restrict__ row = out + int64_t(i) * ldc + j;
                        row[0] = acc[m][4 * h];
                        if (c1) row[1] = acc[m][4 * h + 1];
                        if (c2) row[2] = acc[m][4 * h + 2];
                    }
                }
            }
        }
        return;
    }
    const float *__restrict__ cptr = (w.scaled && w.reads_input) ? w.c + ob * w.c_bstride : nullptr;
#pragma unroll
    for (int m = 0; m < kTm; ++m) {
        const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
#pragma unroll
        for (int n = 0; n < kTn; ++n) {
            const int j = j0 + 4 * kTx * (n / 4) + 4 * tx + n % 4;
            if (i < M && j < N) {
                float res = acc[m][n];
                if (w.scaled) {
                    res = (w.alpha == 1.0f) ? res : res * w.alpha;
                    if (cptr != nullptr) {
                        float cv = cptr[i * w.c_rstride + j * w.c_cstride];
                        res = (w.beta == 1.0f) ? cv + res : cv * w.beta + res;
                    }
                }
                out[i * w.out_rstride + j * w.out_cstride] = res;
            }
        }
    }
}

template <int kTm, int kTn, int kTx, int kTy>
__device__ __forceinline__ void write_parts_s9(float *__restrict__ dst,
                                               const float (&acc)[kTm][kTn], int i0, int j0,
                                               int tx, int ty, int M, int N) {
    constexpr int kRows = kTy * kTm;
    constexpr int kCols = kTx * kTn;
    if (i0 + kRows <= M && j0 + kCols <= N) {
#pragma unroll
        for (int m = 0; m < kTm; ++m) {
            const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
            float *__restrict__ row = dst + size_t(i) * N;
#pragma unroll
            for (int h = 0; h < kTn / 4; ++h) {
                const int j = j0 + 4 * kTx * h + 4 * tx;
                st4_u4(row + j, acc[m][4 * h], acc[m][4 * h + 1], acc[m][4 * h + 2],
                       acc[m][4 * h + 3]);
            }
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < kTn / 4; ++h) {
        const int j = j0 + 4 * kTx * h + 4 * tx;
        if (j + 3 < N) {
#pragma unroll
            for (int m = 0; m < kTm; ++m) {
                const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
                if (i < M) {
                    st4_u4(dst + size_t(i) * N + j, acc[m][4 * h], acc[m][4 * h + 1],
                           acc[m][4 * h + 2], acc[m][4 * h + 3]);
                }
            }
        } else if (j < N) {
            const bool c1 = j + 1 < N, c2 = j + 2 < N;
#pragma unroll
            for (int m = 0; m < kTm; ++m) {
                const int i = i0 + 4 * kTy * (m / 4) + 4 * ty + m % 4;
                if (i < M) {
                    float *__restrict__ row = dst + size_t(i) * N + j;
                    row[0] = acc[m][4 * h];
                    if (c1) row[1] = acc[m][4 * h + 1];
                    if (c2) row[2] = acc[m][4 * h + 2];
                }
            }
        }
    }
}

// ---- Templated S9v2 GEMM kernel -------------------------------------------------------------

// LW: the layout, plus kScaledWrite for the vector writeback of a scaled product.
template <int LW, int kTm, int kTn, int kTx, int kTy, int kStagger, bool kSplit, bool kFast>
__global__ __launch_bounds__(kTx *kTy) void s9_kernel(const float *__restrict__ A_,
                                                      const float *__restrict__ B_,
                                                      S9WriteDesc w, float *__restrict__ parts,
                                                      int M, int N, int K, int lda, int ldb,
                                                      int per, int64_t batch, int nbn, int nbm,
                                                      int nz) {
    if (past_grid(nbn, nbm, nz)) return;

    constexpr int L = LW & ~kScaledWrite;
    constexpr bool kVecScaled = (LW & kScaledWrite) != 0;
    constexpr int kT = kTx * kTy;
    constexpr int kRows = kTy * kTm;
    constexpr int kCols = kTx * kTn;
    constexpr bool kAT = (L == HMR_GEMM_TN);
    constexpr bool kBT = (L == HMR_GEMM_NT);
    constexpr int kApitch = kRows + (kAT ? 4 : 0);
    constexpr int kBpitch = kCols + (kBT ? 0 : 4);
    using ALoad = std::conditional_t<kAT, KMajorBufLoader<kRows, kT, kApitch>,
                                     XBufLoader<kRows, kT, kApitch>>;
    using BLoad = std::conditional_t<kBT, XBufLoader<kCols, kT, kBpitch>,
                                     KMajorBufLoader<kCols, kT, kBpitch>>;
    static_assert(kRows * kBk % (4 * kT) == 0 && kBk * kCols % (4 * kT) == 0, "tiles must divide");

    alignas(16) __shared__ float As[kNbuf][kBk][kApitch];
    alignas(16) __shared__ float Bs[kNbuf][kBk][kBpitch];

    const int t = threadIdx.x, tx = t % kTx, ty = t / kTx;
    const int Lb = int(blockIdx.y) * nbn + int(blockIdx.x);
    const int first = Lb / (kGroup * nbn) * kGroup, gs = min(kGroup, nbm - first);
    const int r = Lb - first * nbn;
    const int i0 = (first + r % gs) * kRows, j0 = (r / gs) * kCols;

    const bool split_active = kSplit && (parts != nullptr);
    const int64_t ob = split_active ? batch : batch + blockIdx.z;
    const float *__restrict__ A = A_ + ob * w.a_bstride;
    const float *__restrict__ B = B_ + ob * w.b_bstride;
    if constexpr (kSplit) {
        if (parts != nullptr) {
            const int kb = min(K, int(blockIdx.z) * per);
            const int ke = min(K, kb + per);
            A += kAT ? size_t(kb) * lda : size_t(kb);
            B += kBT ? size_t(kb) : size_t(kb) * ldb;
            K = ke - kb;
        }
    }

    float acc[kTm][kTn] = {};
    float4 sa[ALoad::kQ];
    float4 sb[BLoad::kQ];

    const bool need_k_guard = (L == HMR_GEMM_NN)   ? (N % 4 != 0)
                              : (L == HMR_GEMM_TN) ? (M % 4 != 0 || N % 4 != 0)
                                                   : false;
    int nfull = K / kBk;
    if constexpr (kFast) {
        if (need_k_guard && nfull > 0 && nfull * kBk == K) nfull -= 1;
    }
    typename ALoad::Addr aa{};
    typename BLoad::Addr ba{};
    if constexpr (kFast) {
        aa = ALoad::init(A, i0, t, M, K, lda);
        ba = BLoad::init(B, j0, t, N, K, ldb);
    }
    int stg = 0;
    if constexpr (kStagger > 0) {
        if (nfull > 1) {
            const unsigned key = static_cast<unsigned>(Lb) +
                                 (kSplit ? static_cast<unsigned>(blockIdx.z) * 5u : 0u);
            stg = static_cast<int>((key % static_cast<unsigned>(kStagger)) %
                                   static_cast<unsigned>(nfull));
        }
    }
    int cur_it = stg;
    if (nfull > 0) {
        ALoad::template load_full<kFast>(sa, A, aa, i0, cur_it * kBk, t, M, lda);
        BLoad::template load_full<kFast>(sb, B, ba, j0, cur_it * kBk, t, N, ldb);
    } else {
        ALoad::load_tail(sa, A, i0, 0, t, M, K, lda);
        BLoad::load_tail(sb, B, j0, 0, t, N, K, ldb);
    }
    ALoad::store(As[0], sa, t);
    BLoad::store(Bs[0], sb, t);
    __barrier(__CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    for (int step = 1; step < nfull; ++step) {
        if (++cur_it == nfull) cur_it = 0;
        ALoad::template load_full<kFast>(sa, A, aa, i0, cur_it * kBk, t, M, lda);
        BLoad::template load_full<kFast>(sb, B, ba, j0, cur_it * kBk, t, N, ldb);
        compute_s9<kTm, kTn, kTx, kTy, kApitch, kBpitch>(acc, As[cur], Bs[cur], tx, ty);
        ALoad::store(As[cur ^ 1], sa, t);
        BLoad::store(Bs[cur ^ 1], sb, t);
        __barrier(__CLK_LOCAL_MEM_FENCE);
        cur ^= 1;
    }
    if (nfull > 0 && nfull * kBk < K) {
        ALoad::load_tail(sa, A, i0, nfull * kBk, t, M, K, lda);
        BLoad::load_tail(sb, B, j0, nfull * kBk, t, N, K, ldb);
        compute_s9<kTm, kTn, kTx, kTy, kApitch, kBpitch>(acc, As[cur], Bs[cur], tx, ty);
        ALoad::store(As[cur ^ 1], sa, t);
        BLoad::store(Bs[cur ^ 1], sb, t);
        __barrier(__CLK_LOCAL_MEM_FENCE);
        cur ^= 1;
    }
    compute_s9<kTm, kTn, kTx, kTy, kApitch, kBpitch>(acc, As[cur], Bs[cur], tx, ty);

    if constexpr (kSplit) {
        if (parts != nullptr) {
            write_parts_s9<kTm, kTn, kTx, kTy>(parts + size_t(blockIdx.z) * M * N, acc, i0, j0, tx,
                                               ty, M, N);
            return;
        }
    }
    if constexpr (kVecScaled) {
        write_scaled_s9<kTm, kTn, kTx, kTy>(w, ob, acc, i0, j0, tx, ty, M, N);
    } else {
        write_c_s9<kTm, kTn, kTx, kTy>(w, ob, acc, i0, j0, tx, ty, M, N);
    }
}

#ifndef HMR_S9_SCALED_UNIT

// Vectorized 4B-aligned 128-bit slice-order reduction when unscaled, contiguous row-major
// (ldc == N), 4B-aligned output and workspace, and M * N is a multiple of 4. Starts from 0.0f so
// -0.0f matches reduce_slices bit-for-bit.
__global__ void reduce_slices_v4(const float *__restrict__ parts, float *__restrict__ out,
                                 size_t n4, int slices) {
    const size_t slice_elems = n4 * 4;
    for (size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < n4;
         e += size_t(gridDim.x) * blockDim.x) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        const size_t base = e * 4;
        for (int z = 0; z < slices; ++z) {
            const f32x4 v = ld4_u4(parts + size_t(z) * slice_elems + base);
            sx += v[0];
            sy += v[1];
            sz += v[2];
            sw += v[3];
        }
        st4_u4(out + base, sx, sy, sz, sw);
    }
}

bool checked_span_fits_buf(int64_t rows, int64_t ld, int64_t cols) {
    if (rows <= 0 || cols <= 0 || ld < cols) return false;
    int64_t span = 0, bytes = 0;
    if (!checked_mul(rows - 1, ld, span)) return false;
    if (span > INT64_MAX - cols) return false;
    span += cols;
    if (!checked_mul(span, 4, bytes)) return false;
    return static_cast<uint64_t>(bytes) <= 0x7ffffff0ULL;
}

bool s9_can_buf(int layout, const hmr_gemm_desc &d, int64_t lda, int64_t ldb) {
    const int64_t a_rows = layout == HMR_GEMM_TN ? d.k : d.m;
    const int64_t a_cols = layout == HMR_GEMM_TN ? d.m : d.k;
    const int64_t b_rows = layout == HMR_GEMM_NT ? d.n : d.k;
    const int64_t b_cols = layout == HMR_GEMM_NT ? d.k : d.n;
    if (!checked_span_fits_buf(a_rows, lda, a_cols)) return false;
    if (!checked_span_fits_buf(b_rows, ldb, b_cols)) return false;
    if (layout == HMR_GEMM_NN) return d.n >= 4;
    if (layout == HMR_GEMM_TN) return d.m >= 4 && d.n >= 4;
    return true;
}

#endif  // HMR_S9_SCALED_UNIT

bool aligned4(const void *p) { return reinterpret_cast<uintptr_t>(p) % 4 == 0; }

bool s9_fast_out(const hmr_gemm_desc &d) {
    return !d.scaled && d.out_strides[2] == 1 && d.out_strides[1] >= 0 && aligned4(d.out);
}

#ifndef HMR_S9_SCALED_UNIT

// A scaled product whose output, and input when read, have rows of unit column stride.
bool s9_vec_scaled(const hmr_gemm_desc &d) {
    return d.scaled && d.out_strides[2] == 1 && d.out_strides[1] >= 0 && aligned4(d.out) &&
           (!d.reads_input || (d.c_strides[2] == 1 && aligned4(d.c)));
}

// Whether the slices can be summed 4 elements at a time: a contiguous output, and for a scaled
// product no vector across two rows (the input is read by rows).
bool s9_can_reduce_v4(const hmr_gemm_desc &d, const void *workspace, int M, int N) {
    return (s9_fast_out(d) || s9_vec_scaled(d)) && d.out_strides[1] == d.n &&
           (size_t(M) * N) % 4 == 0 && (!d.scaled || N % 4 == 0) && aligned4(workspace);
}

#endif  // HMR_S9_SCALED_UNIT

S9WriteDesc make_write_desc(const hmr_gemm_desc &d) {
    return S9WriteDesc{
        static_cast<float *>(d.out),
        static_cast<const float *>(d.c),
        d.a_strides[0],
        d.b_strides[0],
        d.out_strides[0],
        d.out_strides[1],
        d.out_strides[2],
        d.c_strides[0],
        d.c_strides[1],
        d.c_strides[2],
        static_cast<float>(d.alpha),
        static_cast<float>(d.beta),
        static_cast<uint8_t>(d.scaled != 0),
        static_cast<uint8_t>(d.reads_input != 0),
        static_cast<uint8_t>(s9_fast_out(d)),
    };
}

}  // namespace

#ifndef HMR_S9_SCALED_UNIT

bool is_s9(int32_t path) {
    return path >= HMR_GEMM_S09V2_PW_BXS_NN && path <= HMR_GEMM_S09V2_PWS4_B_TN;
}

int s9_layout(int32_t path) {
    switch (path) {
        case HMR_GEMM_S09V2_PW_BXS_NT:
        case HMR_GEMM_S09V2_PH_BXS_NT:
        case HMR_GEMM_S09V2_PWS4_BXS_NT:
            return HMR_GEMM_NT;
        case HMR_GEMM_S09V2_P_B_TN:
        case HMR_GEMM_S09V2_PH_B_TN:
        case HMR_GEMM_S09V2_PWS4_B_TN:
            return HMR_GEMM_TN;
        default:
            return HMR_GEMM_NN;
    }
}

void s9_tile(int32_t path, int64_t &rows, int64_t &cols) {
    switch (path) {
        case HMR_GEMM_S09V2_P_B_TN:
            rows = 256;
            cols = 128;
            return;
        case HMR_GEMM_S09V2_PH_BXS_NN:
        case HMR_GEMM_S09V2_PH_BXS_NT:
        case HMR_GEMM_S09V2_PH_B_TN:
            rows = 128;
            cols = 128;
            return;
        default:
            rows = 128;
            cols = 256;
            return;
    }
}

void s9_split(const hmr_gemm_desc &d, int &slices, int &per) {
    const int64_t s = std::max<int64_t>(1, std::min<int64_t>(4, ceil_div(d.k, kBk)));
    const int64_t p = ceil_div(ceil_div(d.k, s), kBk) * kBk;
    per = static_cast<int>(p);
    slices = static_cast<int>(ceil_div(d.k, p));
}

int64_t s9_workspace_slices(int32_t path, const hmr_gemm_desc &d) {
    if (path != HMR_GEMM_S09V2_PWS4_BXS_NN && path != HMR_GEMM_S09V2_PWS4_BXS_NT &&
        path != HMR_GEMM_S09V2_PWS4_B_TN) {
        return 0;
    }
    int slices = 0, per = 0;
    s9_split(d, slices, per);
    return slices > 1 ? slices : 0;
}

void s9_launch(int32_t path, const hmr_gemm_desc &d, void *workspace, hipStream_t stream,
               void (*reduce_fallback)(const float *, const hmr_gemm_desc &, int64_t, int, int,
                                       int, hipStream_t)) {
    const int layout = s9_layout(path);
    const int64_t lda64 = layout == HMR_GEMM_TN ? d.a_strides[2] : d.a_strides[1];
    const int64_t ldb64 = layout == HMR_GEMM_NT ? d.b_strides[2] : d.b_strides[1];
    const int M = static_cast<int>(d.m), N = static_cast<int>(d.n), K = static_cast<int>(d.k);
    const int lda = static_cast<int>(lda64), ldb = static_cast<int>(ldb64);
    const float *A = static_cast<const float *>(d.a), *B = static_cast<const float *>(d.b);
    float *parts = static_cast<float *>(workspace);
    const bool fast = s9_can_buf(layout, d, lda64, ldb64);
    const S9WriteDesc w = make_write_desc(d);
    const int64_t batches = d.batch;

    int64_t kRows = 0, kCols = 0;
    s9_tile(path, kRows, kCols);
    const unsigned ux = static_cast<unsigned>(ceil_div(d.n, kCols));
    const unsigned uy = static_cast<unsigned>(ceil_div(d.m, kRows));
    const int nbn = static_cast<int>(ux), nbm = static_cast<int>(uy);

    auto by_batches = [&](auto f) {
        for (int64_t z = 0; z < batches; z += kMaxGridYZ) f(z, std::min(batches - z, kMaxGridYZ));
    };

    const bool vec_scaled = fast && s9_vec_scaled(d);
    auto run_nonsplit = [&](auto k_fast, auto k_slow, unsigned threads) {
        by_batches([&](int64_t z, int64_t n) {
            const int nz = static_cast<int>(n);
            dim3 grid(ux, uy, static_cast<unsigned>(n));
            if (vec_scaled && s9_launch_scaled(path, grid, d, z, nbn, nbm, nz, stream)) return;
            if (fast) {
                launch(k_fast, grid, dim3(threads), 0, stream, A, B, w,
                       static_cast<float *>(nullptr), M, N, K, lda, ldb, K, z, nbn, nbm, nz);
            } else {
                launch(k_slow, grid, dim3(threads), 0, stream, A, B, w,
                       static_cast<float *>(nullptr), M, N, K, lda, ldb, K, z, nbn, nbm, nz);
            }
        });
    };

    auto run_split = [&](auto k_fast, auto k_slow, unsigned threads) {
        int slices = 0, per = 0;
        s9_split(d, slices, per);
        if (slices == 1) {
            run_nonsplit(k_fast, k_slow, threads);
            return;
        }
        const bool v4 = s9_can_reduce_v4(d, workspace, M, N);
        const size_t n4 = (size_t(M) * N) / 4;
        const size_t blocks4 = (n4 + 255) / 256;
        const unsigned g4 = static_cast<unsigned>(blocks4 < 1024 ? blocks4 : 1024);
        for (int64_t b = 0; b < batches; ++b) {
            dim3 grid(ux, uy, static_cast<unsigned>(slices));
            if (fast) {
                launch(k_fast, grid, dim3(threads), 0, stream, A, B, w, parts, M, N, K, lda, ldb,
                       per, b, nbn, nbm, slices);
            } else {
                launch(k_slow, grid, dim3(threads), 0, stream, A, B, w, parts, M, N, K, lda, ldb,
                       per, b, nbn, nbm, slices);
            }
            if (v4 && d.scaled) {
                s9_reduce_scaled(parts, d, b, n4, slices, g4, stream);
            } else if (v4) {
                float *out_b = static_cast<float *>(d.out) + b * d.out_strides[0];
                launch(reduce_slices_v4, dim3(g4), dim3(256), 0, stream, parts, out_b, n4, slices);
            } else {
                reduce_fallback(parts, d, b, M, N, slices, stream);
            }
        }
    };

    switch (path) {
        case HMR_GEMM_S09V2_PW_BXS_NN:
            run_nonsplit(s9_kernel<HMR_GEMM_NN, 8, 16, 16, 16, 32, false, true>,
                         s9_kernel<HMR_GEMM_NN, 8, 16, 16, 16, 32, false, false>, 256);
            return;
        case HMR_GEMM_S09V2_PH_BXS_NN:
            run_nonsplit(s9_kernel<HMR_GEMM_NN, 8, 16, 8, 16, 32, false, true>,
                         s9_kernel<HMR_GEMM_NN, 8, 16, 8, 16, 32, false, false>, 128);
            return;
        case HMR_GEMM_S09V2_PWS4_BXS_NN:
            run_split(s9_kernel<HMR_GEMM_NN, 8, 16, 16, 16, 32, true, true>,
                      s9_kernel<HMR_GEMM_NN, 8, 16, 16, 16, 32, true, false>, 256);
            return;
        case HMR_GEMM_S09V2_PW_BXS_NT:
            run_nonsplit(s9_kernel<HMR_GEMM_NT, 8, 16, 16, 16, 32, false, true>,
                         s9_kernel<HMR_GEMM_NT, 8, 16, 16, 16, 32, false, false>, 256);
            return;
        case HMR_GEMM_S09V2_PH_BXS_NT:
            run_nonsplit(s9_kernel<HMR_GEMM_NT, 8, 16, 8, 16, 32, false, true>,
                         s9_kernel<HMR_GEMM_NT, 8, 16, 8, 16, 32, false, false>, 128);
            return;
        case HMR_GEMM_S09V2_PWS4_BXS_NT:
            run_split(s9_kernel<HMR_GEMM_NT, 8, 16, 16, 16, 32, true, true>,
                      s9_kernel<HMR_GEMM_NT, 8, 16, 16, 16, 32, true, false>, 256);
            return;
        case HMR_GEMM_S09V2_P_B_TN:
            run_nonsplit(s9_kernel<HMR_GEMM_TN, 16, 8, 16, 16, 0, false, true>,
                         s9_kernel<HMR_GEMM_TN, 16, 8, 16, 16, 0, false, false>, 256);
            return;
        case HMR_GEMM_S09V2_PH_B_TN:
            run_nonsplit(s9_kernel<HMR_GEMM_TN, 8, 16, 8, 16, 0, false, true>,
                         s9_kernel<HMR_GEMM_TN, 8, 16, 8, 16, 0, false, false>, 128);
            return;
        case HMR_GEMM_S09V2_PWS4_B_TN:
            run_split(s9_kernel<HMR_GEMM_TN, 8, 16, 16, 16, 0, true, true>,
                      s9_kernel<HMR_GEMM_TN, 8, 16, 16, 16, 0, true, false>, 256);
            return;
        default:
            return;
    }
}

#else  // HMR_S9_SCALED_UNIT

namespace {

// reduce_slices_v4 for a scaled product, with the writeback of `w` (N % 4 == 0).
__global__ void reduce_slices_v4_scaled(const float *__restrict__ parts, S9WriteDesc w,
                                        int64_t ob, size_t n4, int N, int slices) {
    const size_t slice_elems = n4 * 4;
    float *__restrict__ out = w.out + ob * w.out_bstride;
    for (size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < n4;
         e += size_t(gridDim.x) * blockDim.x) {
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base = e * 4;
        for (int z = 0; z < slices; ++z) {
            const f32x4 v = ld4_u4(parts + size_t(z) * slice_elems + base);
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[q] += v[q];
        }
        f32x4 c = {};
        if (w.reads_input) {
            c = ld4_u4(w.c + ob * w.c_bstride + int64_t(base / N) * w.c_rstride + base % N);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float cq = c[q];
            sum[q] = scaled_s9(sum[q], &cq, w.alpha, w.beta, w.reads_input);
        }
        st4_u4(out + base, sum[0], sum[1], sum[2], sum[3]);
    }
}

}  // namespace

bool s9_launch_scaled(int32_t path, dim3 grid, const hmr_gemm_desc &d, int64_t batch, int nbn,
                      int nbm, int nz, hipStream_t stream) {
    // Only the non-split paths have an instance (a split-K path with one slice writes one
    // element at a time).
    int layout = HMR_GEMM_NN;
    if (path == HMR_GEMM_S09V2_PW_BXS_NT || path == HMR_GEMM_S09V2_PH_BXS_NT) layout = HMR_GEMM_NT;
    if (path == HMR_GEMM_S09V2_P_B_TN || path == HMR_GEMM_S09V2_PH_B_TN) layout = HMR_GEMM_TN;
    const int M = static_cast<int>(d.m), N = static_cast<int>(d.n), K = static_cast<int>(d.k);
    const int lda = static_cast<int>(layout == HMR_GEMM_TN ? d.a_strides[2] : d.a_strides[1]);
    const int ldb = static_cast<int>(layout == HMR_GEMM_NT ? d.b_strides[2] : d.b_strides[1]);
    const float *A = static_cast<const float *>(d.a), *B = static_cast<const float *>(d.b);
    const S9WriteDesc w = make_write_desc(d);
    auto go = [&](auto kernel, unsigned threads) {
        launch(kernel, grid, dim3(threads), 0, stream, A, B, w, static_cast<float *>(nullptr), M,
               N, K, lda, ldb, K, batch, nbn, nbm, nz);
        return true;
    };
    constexpr int NN = HMR_GEMM_NN | kScaledWrite, NT = HMR_GEMM_NT | kScaledWrite;
    constexpr int TN = HMR_GEMM_TN | kScaledWrite;
    switch (path) {
        case HMR_GEMM_S09V2_PW_BXS_NN: return go(s9_kernel<NN, 8, 16, 16, 16, 32, false, true>, 256);
        case HMR_GEMM_S09V2_PH_BXS_NN: return go(s9_kernel<NN, 8, 16, 8, 16, 32, false, true>, 128);
        case HMR_GEMM_S09V2_PW_BXS_NT: return go(s9_kernel<NT, 8, 16, 16, 16, 32, false, true>, 256);
        case HMR_GEMM_S09V2_PH_BXS_NT: return go(s9_kernel<NT, 8, 16, 8, 16, 32, false, true>, 128);
        case HMR_GEMM_S09V2_P_B_TN: return go(s9_kernel<TN, 16, 8, 16, 16, 0, false, true>, 256);
        case HMR_GEMM_S09V2_PH_B_TN: return go(s9_kernel<TN, 8, 16, 8, 16, 0, false, true>, 128);
        default: return false;
    }
}

void s9_reduce_scaled(const float *parts, const hmr_gemm_desc &d, int64_t ob, size_t n4,
                      int slices, unsigned blocks, hipStream_t stream) {
    launch(reduce_slices_v4_scaled, dim3(blocks), dim3(256), 0, stream, parts, make_write_desc(d),
           ob, n4, static_cast<int>(d.n), slices);
}

#endif  // HMR_S9_SCALED_UNIT

}  // namespace hmr
