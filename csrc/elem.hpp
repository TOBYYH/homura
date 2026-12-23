// Element types and the conversions between them, shared by the kernels: they mirror homura's
// Element::to_element (src/dtype.rs) bit for bit, including NaN payloads:
// - a float source is converted to f64 exactly (a NaN keeps its payload and becomes quiet), then
//   to the target: integers saturate to i64 (NaN is 0) and wrap, f32 rounds to nearest even
//   (a NaN keeps the top of its payload and becomes quiet), f16 and bf16 go through f32 and
//   then round to nearest even, bool is `!= 0` (NaN is true);
// - an integer source is converted to i64, then wraps to integers, rounds to f32 or f64, goes
//   through f32 to f16 and bf16, or becomes `!= 0`;
// - a bool source is 0 or 1.
// Equal dtypes copy the bytes. The conversions between floats are the device's instructions, which
// equal the `half` crate's software conversions and Rust's casts on every input, NaN payloads and
// subnormals included (compared exhaustively over all f32, f16 and bf16 values on gfx1201;
// denormals are kept, the compiler's default for these devices).
#pragma once

#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "homura_rocm.h"
#endif

namespace hmr {
namespace {

enum Kind { kBool, kInt, kFloat };

template <int DT>
struct Elem;
template <>
struct Elem<HMR_BOOL> {
    using T = uint8_t;
    static constexpr Kind kind = kBool;
};
template <>
struct Elem<HMR_U8> {
    using T = uint8_t;
    static constexpr Kind kind = kInt;
};
template <>
struct Elem<HMR_I8> {
    using T = int8_t;
    static constexpr Kind kind = kInt;
};
template <>
struct Elem<HMR_I16> {
    using T = int16_t;
    static constexpr Kind kind = kInt;
};
template <>
struct Elem<HMR_I32> {
    using T = int32_t;
    static constexpr Kind kind = kInt;
};
template <>
struct Elem<HMR_I64> {
    using T = int64_t;
    static constexpr Kind kind = kInt;
};
template <>
struct Elem<HMR_F16> {
    using T = uint16_t;
    static constexpr Kind kind = kFloat;
};
template <>
struct Elem<HMR_BF16> {
    using T = uint16_t;
    static constexpr Kind kind = kFloat;
};
template <>
struct Elem<HMR_F32> {
    using T = float;
    static constexpr Kind kind = kFloat;
};
template <>
struct Elem<HMR_F64> {
    using T = double;
    static constexpr Kind kind = kFloat;
};

__device__ inline uint64_t bits64(double v) {
    return static_cast<uint64_t>(__double_as_longlong(v));
}
__device__ inline double from_bits64(uint64_t b) {
    return __longlong_as_double(static_cast<long long>(b));
}

// The float with the bits of the bf16 `v`; a NaN becomes quiet (`half`'s bf16 to f32).
__device__ inline float bf16_to_f32(uint16_t v) {
    uint32_t b = static_cast<uint32_t>(v) << 16;
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) b |= 0x00400000u;
    return __uint_as_float(b);
}

// A float as f64: exact; a NaN becomes a quiet one with the payload shifted to the top (`half`'s
// f16_to_f64, bf16_to_f64, and Rust's f32 as f64).
template <int S>
__device__ inline double to_f64(typename Elem<S>::T x) {
    if constexpr (S == HMR_F64) {
        return x;
    } else if constexpr (S == HMR_F32) {
        return static_cast<double>(x);
    } else if constexpr (S == HMR_F16) {
        return static_cast<double>(__builtin_bit_cast(_Float16, x));
    } else {
        static_assert(S == HMR_BF16);
        return static_cast<double>(bf16_to_f32(x));
    }
}

// Rust's `v as f32`: round to nearest even; a NaN keeps the top 23 bits of its mantissa and
// becomes quiet, as with x86's cvtsd2ss, which the CPU results come from. The hardware conversion
// does the same (tests/rocm_copy.rs, nan_payloads_convert_like_the_cpu).
__device__ inline float f64_to_f32(double v) { return __double2float_rn(v); }

// `half`'s f32_to_f16: round to nearest even; a NaN keeps the top 10 bits of its mantissa and
// becomes quiet.
__device__ inline uint16_t f32_to_f16(float f) {
    uint32_t bits = __float_as_uint(f);
#ifdef __HIP_DEVICE_COMPILE__
    // No instruction, but the compiler loses sight of where `f` comes from: it would merge a
    // product into the conversion (v_fma_mixlo_f16, whatever -ffp-contract says), which rounds
    // the exact product once, not to f32 first as the CPU and an f32 result stored on its own.
    asm("" : "+v"(bits));
#endif
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(__uint_as_float(bits)));
}

// `half`'s f32_to_bf16: round to nearest even; a NaN keeps the top 7 bits of its mantissa and
// becomes quiet.
__device__ inline uint16_t f32_to_bf16(float f) {
    uint32_t x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((x >> 16) | 0x0040u);
    uint32_t round_bit = 0x00008000u;
    if ((x & round_bit) != 0 && (x & (3 * round_bit - 1)) != 0) {
        return static_cast<uint16_t>((x >> 16) + 1);
    }
    return static_cast<uint16_t>(x >> 16);
}

// Rust's `v as i64`: toward zero, saturating, NaN is 0.
__device__ inline int64_t f64_to_i64(double v) {
    if (v != v) return 0;
    if (v >= 0x1p63) return INT64_MAX;
    if (v <= -0x1p63) return INT64_MIN;
    return static_cast<int64_t>(v);
}

// Two's complement truncation of `v` to the integer type T.
template <class T>
__device__ inline T wrap(int64_t v) {
    using U = std::make_unsigned_t<T>;
    U u = static_cast<U>(static_cast<uint64_t>(v));
    T t;
    __builtin_memcpy(&t, &u, sizeof t);
    return t;
}

template <int D>
__device__ inline typename Elem<D>::T from_f32(float f) {
    if constexpr (D == HMR_F16) {
        return f32_to_f16(f);
    } else {
        static_assert(D == HMR_BF16);
        return f32_to_bf16(f);
    }
}

template <int D>
__device__ inline typename Elem<D>::T from_f64(double v) {
    if constexpr (D == HMR_F64) {
        return v;
    } else if constexpr (D == HMR_F32) {
        return f64_to_f32(v);
    } else if constexpr (D == HMR_F16 || D == HMR_BF16) {
        return from_f32<D>(f64_to_f32(v));
    } else if constexpr (D == HMR_BOOL) {
        return v != 0.0;  // NaN too
    } else {
        return wrap<typename Elem<D>::T>(f64_to_i64(v));
    }
}

template <int D>
__device__ inline typename Elem<D>::T from_i64(int64_t v) {
    if constexpr (D == HMR_F64) {
        return static_cast<double>(v);
    } else if constexpr (D == HMR_F32) {
        return static_cast<float>(v);
    } else if constexpr (D == HMR_F16 || D == HMR_BF16) {
        return from_f32<D>(static_cast<float>(v));
    } else if constexpr (D == HMR_BOOL) {
        return v != 0;
    } else {
        return wrap<typename Elem<D>::T>(v);
    }
}

template <int D>
__device__ inline typename Elem<D>::T from_bool(bool v) {
    if constexpr (D == HMR_F64) {
        return v ? 1.0 : 0.0;
    } else if constexpr (D == HMR_F32) {
        return v ? 1.0f : 0.0f;
    } else if constexpr (D == HMR_F16) {
        return v ? 0x3C00 : 0;
    } else if constexpr (D == HMR_BF16) {
        return v ? 0x3F80 : 0;
    } else {
        return v ? 1 : 0;
    }
}

// The type a floating point dtype computes in, as the CPU's FloatElement::C.
template <int DT>
struct Comp {
    using C = float;
};
template <>
struct Comp<HMR_F64> {
    using C = double;
};

// Exact widening to the computation type (half's to_f32).
template <int DT>
__device__ inline typename Comp<DT>::C up(typename Elem<DT>::T v) {
    if constexpr (DT == HMR_F16) {
        return static_cast<float>(__builtin_bit_cast(_Float16, v));
    } else if constexpr (DT == HMR_BF16) {
        return __uint_as_float(static_cast<uint32_t>(v) << 16);
    } else {
        return v;
    }
}

// Rounding to the dtype, to nearest even (half's from_f32).
template <int DT>
__device__ inline typename Elem<DT>::T down(typename Comp<DT>::C c) {
    if constexpr (DT == HMR_F16 || DT == HMR_BF16) {
        return from_f32<DT>(c);
    } else {
        return c;
    }
}

template <int D, int S>
__device__ inline typename Elem<D>::T convert(typename Elem<S>::T x) {
    if constexpr (D == S) {
        return x;
    } else if constexpr (S == HMR_F32 && (D == HMR_F16 || D == HMR_BF16)) {
        // Through f64 the value would be the same: every f32 is an f64, and back.
        return from_f32<D>(x);
    } else if constexpr (S == HMR_F16 && (D == HMR_F32 || D == HMR_BF16)) {
        float v = static_cast<float>(__builtin_bit_cast(_Float16, x));
        if constexpr (D == HMR_F32) {
            return v;
        } else {
            return from_f32<D>(v);
        }
    } else if constexpr (S == HMR_BF16 && (D == HMR_F32 || D == HMR_F16)) {
        if constexpr (D == HMR_F32) {
            return bf16_to_f32(x);
        } else {
            return from_f32<D>(bf16_to_f32(x));
        }
    } else if constexpr (Elem<S>::kind == kFloat) {
        return from_f64<D>(to_f64<S>(x));
    } else if constexpr (Elem<S>::kind == kInt) {
        return from_i64<D>(static_cast<int64_t>(x));
    } else {
        return from_bool<D>(x != 0);
    }
}

}  // namespace
}  // namespace hmr
