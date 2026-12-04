// Shared by the F16 and BF16 product sources (csrc/gemm_h.hip, the H series, and csrc/gemm_hs.hip,
// the HS family): the WMMA product, the rounding and writeback of the output, and the buffer loads
// of the any-shape kernels. Each source includes it into its own anonymous namespace, so each code
// object has its own copy.
#pragma once

#include "gemm.hpp"

namespace hmr {
namespace {
namespace h {

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef __bf16 b8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef unsigned short u8 __attribute__((ext_vector_type(8)));
// The loads and stores of 8 elements need only the elements' 2-byte alignment (gfx12 in the
// driver's default unaligned mode, rocm-exp H2).
typedef u8 u8a __attribute__((aligned(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

constexpr int64_t kMaxGridYZ = 65535;
// The factors' spans in bytes stay below this (32-bit offsets and buffer ranges).
constexpr int64_t kMaxSpanBytes = int64_t{1} << 31;

// One 16 x 16 x 16 product with an f32 accumulator. A and B fragments hold 8 elements per lane:
// A: i = t % 16, k = (t / 16) * 8 + e; B: j = t % 16, k as in A; the accumulator:
// i = t % 16, j = (t / 16) * 8 + e. The programs pass B's fragment first (their tiles are the
// transposes), which this keeps.
template <int DT>
__device__ __forceinline__ f8 mma(u8 b, u8 a, f8 c) {
    if constexpr (DT == HMR_F16) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(h8, b),
                                                                __builtin_bit_cast(h8, a), c);
    } else {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(b8, b),
                                                                 __builtin_bit_cast(b8, a), c);
    }
}

// Rounding to the dtype, to nearest even (the instructions: the programs' conversion).
template <int DT>
__device__ __forceinline__ uint16_t round_to(float f) {
    if constexpr (DT == HMR_F16) {
        return __builtin_bit_cast(uint16_t, static_cast<_Float16>(f));
    } else {
        return __builtin_bit_cast(uint16_t, static_cast<__bf16>(f));
    }
}

// The writeback's form, fixed for a block: SCALED (beta * c + alpha * p, or alpha * p) or the
// product itself; FAST, a block within the output whose rows have unit stride, with the product
// itself (the common case, whose writeback is the programs' own).
template <bool SCALED, bool FAST>
struct Form {
    static constexpr bool scaled = SCALED;
    static constexpr bool fast = FAST;
};

// The output of a product for output batch `ob`; VEC (scaled products): the writeback by vector
// operations where the input's columns have unit stride, else one element at a time; SC: a scaled product (beta * c + alpha * p),
// a launch of its own (the scaled writeback's code, even unexecuted, slows the other kernels
// 2-6% on 1-block-per-CU shapes: M4 step 5b).
template <int DT, bool SC, bool VEC = true>
struct Out {
    hmr_gemm_desc d;
    int64_t ob;

    // The output element of the f32 product `p` with the input element at `c` (read when
    // reads_input), as write<DT> (csrc/gemm.hpp): alpha * p, then beta * c + that, in f32,
    // rounded to the dtype once.
    template <bool SCALED>
    __device__ __forceinline__ uint16_t value(float p, const uint16_t *c) const {
        if constexpr (!SCALED) {
            return round_to<DT>(p);
        } else {
            const float alpha = static_cast<float>(d.alpha), beta = static_cast<float>(d.beta);
            const float a = alpha == 1.0f ? p : p * alpha;
            if (!d.reads_input) return round_to<DT>(a);
            const float v = up<DT>(*c);
            return round_to<DT>(beta == 1.0f ? v + a : v * beta + a);
        }
    }

    // value<true> of 8 elements whose inputs are consecutive at `c` (read when reads_input; a row
    // of a 1-D bias, say), by vector operations in the same order.
    __device__ __forceinline__ u8 scaled8(f8 p, const uint16_t *c) const {
        const float alpha = static_cast<float>(d.alpha), beta = static_cast<float>(d.beta);
        f8 r = alpha == 1.0f ? p : p * alpha;
        if (d.reads_input) {
            const u8 bits = *reinterpret_cast<const u8a *>(c);
            f8 v;
            if constexpr (DT == HMR_F16) {
                v = __builtin_convertvector(__builtin_bit_cast(h8, bits), f8);
            } else {
                typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
                v = __builtin_bit_cast(f8, __builtin_convertvector(bits, u32x8) << 16);
            }
            r = beta == 1.0f ? v + r : v * beta + r;
        }
        if constexpr (DT == HMR_F16) {
            return __builtin_bit_cast(u8, __builtin_convertvector(r, h8));
        } else {
            return __builtin_bit_cast(u8, __builtin_convertvector(r, b8));
        }
    }

    // Elements (i, c + e) for e < 8, those within the output: one 16-byte store for 8 columns in
    // a row of unit stride (the programs' vector store), else one at a time in a short loop.
    // FAST: all 8 are within the output, in a row of unit stride.
    template <class F>
    __device__ __forceinline__ void put8(int64_t i, int64_t c, f8 v) const {
        if (!F::fast && i >= d.m) return;
        uint16_t *o = static_cast<uint16_t *>(d.out) + ob * d.out_strides[0] + i * d.out_strides[1];
        const uint16_t *in = F::scaled ? static_cast<const uint16_t *>(d.c) + ob * d.c_strides[0] + i * d.c_strides[1]
                                       : nullptr;
        const int64_t os = d.out_strides[2], cs = d.c_strides[2];
        if (F::fast || (c + 8 <= d.n && os == 1)) {
            u8 r;
            if constexpr (!F::scaled) {
                // The programs' conversion of a whole vector.
                if constexpr (DT == HMR_F16) {
                    r = __builtin_bit_cast(u8, __builtin_convertvector(v, h8));
                } else {
                    r = __builtin_bit_cast(u8, __builtin_convertvector(v, b8));
                }
            } else if (!VEC || (d.reads_input && cs != 1)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) r[e] = value<true>(v[e], in + (c + e) * cs);
            } else {
                r = scaled8(v, in + c);
            }
            *reinterpret_cast<u8a *>(o + c) = r;
        } else {
            // A loop, not unrolled, that rotates the vector (no dynamic indexing): the rare case
            // is kept small.
#pragma unroll 1
            for (int e = 0; e < 8 && c + e < d.n; ++e) {
                o[(c + e) * os] = value<F::scaled>(v[0], in + (c + e) * cs);
                v = __builtin_shufflevector(v, v, 1, 2, 3, 4, 5, 6, 7, 0);
            }
        }
    }

    // Element (i, j), within the output.
    __device__ __forceinline__ void put1(int64_t i, int64_t j, float v) const {
        uint16_t *o = static_cast<uint16_t *>(d.out) + ob * d.out_strides[0] + i * d.out_strides[1] + j * d.out_strides[2];
        const uint16_t *in = static_cast<const uint16_t *>(d.c) + ob * d.c_strides[0] + i * d.c_strides[1] + j * d.c_strides[2];
        *o = value<SC>(v, in);
    }

    // Calls f(Form<SC, FAST>{}) for the block of rows i0.. i0 + rows and columns j0.. j0 + cols:
    // one uniform branch, so that each form's writeback is straight-line code.
    template <class F>
    __device__ __forceinline__ void form(int64_t i0, int64_t j0, int rows, int cols, F f) const {
        if constexpr (SC) {
            f(Form<true, false>{});
        } else if (i0 + rows <= d.m && j0 + cols <= d.n && d.out_strides[2] == 1) {
            f(Form<false, true>{});
        } else {
            f(Form<false, false>{});
        }
    }
};

// ---- Buffer loads of the any-shape kernels (rocm-exp H6a) ------------------------------------

// Elements of a rows x cols matrix with leading dimension ld, up to its last element.
__device__ __forceinline__ unsigned span(int rows, int cols, int ld) {
    return unsigned(rows - 1) * ld + cols;
}

// A buffer over the first n elements of p. Reads past the range are zero, per dword: a dword
// that straddles the end reads as zero too.
__device__ __forceinline__ rsrc_t rsrc(const uint16_t *p, unsigned n) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t *>(p), 0, int(2 * n), 0x31004000);
}

// 8 consecutive elements from element offset off (zero past the range).
__device__ __forceinline__ u8 ld8(rsrc_t r, unsigned off) {
    return __builtin_bit_cast(u8, __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0));
}

// The same for a vector that may cross the end n of the range. Only the last element can be
// lost: at an even position d of the vector its dword straddles the end, so that dword is
// replaced by the element read on its own (the upper half, past the matrix, is zero), by
// selects, without branches.
__device__ __forceinline__ u8 ld8_end(rsrc_t r, unsigned off, unsigned n) {
    typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
    const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
    const unsigned d = n - 1 - off;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = d == 2u * j ? last : v[j];
    return __builtin_bit_cast(u8, v);
}

// The elements of a vector along k from column kc that lie past K read as zero (by dwords: zero
// those past K, keep the lower half of the one K splits).
__device__ __forceinline__ void mask_k(u8 &v, int kc, int K) {
    typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
    u32x4 u = __builtin_bit_cast(u32x4, v);
    const int q = K - kc;  // elements to keep
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = 2 * j >= q ? 0u : 2 * j + 1 == q ? u[j] & 0xffffu : u[j];
    v = __builtin_bit_cast(u8, u);
}

// A vector along k (NT's A and B): in the last K tile, the last element of the matrix read on
// its own and the elements past K zeroed.
template <bool LAST>
__device__ __forceinline__ u8 ldk(rsrc_t r, unsigned off, unsigned n, int kc, int K) {
    if constexpr (!LAST) {
        return ld8(r, off);
    } else {
        u8 v = ld8_end(r, off, n);
        mask_k(v, kc, K);
        return v;
    }
}

// Keeps the 8 loads into v issued before any of them is used (a transpose of loaded rows):
// otherwise the compiler issues them in pairs with a wait for each pair (the edge kernels with
// every ROCm; the tile kernels from ROCm 10.2 on, 1.10-1.16x slower, LOG-C "ROCm 10.2").
__device__ __forceinline__ void issued(u8 (&v)[8]) {
    __asm__ volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]), "+v"(v[4]), "+v"(v[5]), "+v"(v[6]),
                     "+v"(v[7]));
}

}  // namespace h
}  // namespace
}  // namespace hmr
