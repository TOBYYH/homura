// Elementwise formulas, shared by the precompiled kernels (elementwise.hip) and the kernels the
// ROCm backend generates at run time for fused elementwise groups (src/backend/rocm/fusion.rs,
// which embeds this header and elem.hpp in each hipRTC source). Both are compiled with -O3
// -ffp-contract=off, so one formula gives one result on either path.
//
// Under hipRTC (__HIPCC_RTC__) no header is included: the generated source supplies the integer
// types, the few std traits and the math constants these files use (fusion.rs, RTC_PRELUDE).
#pragma once

#ifndef __HIPCC_RTC__
#include <cmath>
#include <type_traits>

#include "elem.hpp"
#endif

namespace hmr {
namespace {
// The math functions of the CPU kernels for f32 and f64 (Rust's f32::exp is expf, and so on).
__device__ inline float m_exp(float x) { return expf(x); }
__device__ inline double m_exp(double x) { return exp(x); }
__device__ inline float m_log(float x) { return logf(x); }
__device__ inline double m_log(double x) { return log(x); }
__device__ inline float m_log1p(float x) { return log1pf(x); }
__device__ inline double m_log1p(double x) { return log1p(x); }
__device__ inline float m_sqrt(float x) { return sqrtf(x); }
__device__ inline double m_sqrt(double x) { return sqrt(x); }
__device__ inline float m_sin(float x) { return sinf(x); }
__device__ inline double m_sin(double x) { return sin(x); }
__device__ inline float m_cos(float x) { return cosf(x); }
__device__ inline double m_cos(double x) { return cos(x); }
__device__ inline float m_tanh(float x) { return tanhf(x); }
__device__ inline double m_tanh(double x) { return tanh(x); }
// A square is a product, as in PyTorch's kernels: the library's pow takes over a hundred
// instructions, and `x * x` is the correctly rounded square (norms compute one per element).
__device__ inline float m_pow(float x, float y) { return y == 2.0f ? x * x : powf(x, y); }
__device__ inline double m_pow(double x, double y) { return y == 2.0 ? x * x : pow(x, y); }
__device__ inline float m_fma(float a, float b, float c) { return fmaf(a, b, c); }
__device__ inline double m_fma(double a, double b, double c) { return fma(a, b, c); }
__device__ inline float m_abs(float x) { return fabsf(x); }
__device__ inline double m_abs(double x) { return fabs(x); }

template <class C>
__device__ inline bool is_nan(C x) {
    return x != x;
}

// cpu::num::erf, step by step in f64; its exp is the device library's.
__device__ inline double erf_f64(double x) {
    if (x != x) return x;
    double ax = fabs(x);
    double r;
    if (ax < 1.5) {
        double x2 = ax * ax;
        double term = ax;
        double sum = ax;
        double n = 0.0;
        while (term > 1e-17 * sum) {
            n += 1.0;
            term *= 2.0 * x2 / (2.0 * n + 1.0);
            sum += term;
        }
        r = M_2_SQRTPI * exp(-x2) * sum;
    } else if (ax < 6.0) {
        double f = ax;
        for (int k = 80; k >= 1; --k) f = ax + (static_cast<double>(k) * 0.5) / f;
        r = 1.0 - exp(-ax * ax) / (sqrt(M_PI) * f);
    } else {
        r = 1.0;
    }
    return copysign(r, x);
}

// Float::erf. The CPU's f32 goes through f64; here that takes hundreds of times as long as the
// device library's f32 function (within 2 ulp), as with the other transcendental functions.
__device__ inline float m_erf(float x) { return erff(x); }
__device__ inline double m_erf(double x) { return erf_f64(x); }

template <int>
constexpr bool kNever = false;

// The float unary ops of cpu::unary.
template <int OP, int DT>
struct FloatUnary {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    __device__ T operator()(T v) const { return down<DT>(f(up<DT>(v))); }
    __device__ static C f(C x) {
        const C one = 1;
        const C zero = 0;
        const C half = 0.5;
        if constexpr (OP == HMR_UNARY_NEG) {
            return -x;
        } else if constexpr (OP == HMR_UNARY_ABS) {
            return m_abs(x);
        } else if constexpr (OP == HMR_UNARY_RELU) {
            return is_nan(x) || x > zero ? x : zero;
        } else if constexpr (OP == HMR_UNARY_SIGN) {
            // NaN and -0.0 give +0.0, as in PyTorch.
            return x > zero ? one : x < zero ? -one : zero;
        } else if constexpr (OP == HMR_UNARY_EXP) {
            return m_exp(x);
        } else if constexpr (OP == HMR_UNARY_LOG) {
            return m_log(x);
        } else if constexpr (OP == HMR_UNARY_SQRT) {
            return m_sqrt(x);
        } else if constexpr (OP == HMR_UNARY_RSQRT) {
            return one / m_sqrt(x);
        } else if constexpr (OP == HMR_UNARY_RECIPROCAL) {
            return one / x;
        } else if constexpr (OP == HMR_UNARY_SIN) {
            return m_sin(x);
        } else if constexpr (OP == HMR_UNARY_COS) {
            return m_cos(x);
        } else if constexpr (OP == HMR_UNARY_ERF) {
            return m_erf(x);
        } else if constexpr (OP == HMR_UNARY_TANH) {
            return m_tanh(x);
        } else if constexpr (OP == HMR_UNARY_SIGMOID) {
            return one / (one + m_exp(-x));
        } else if constexpr (OP == HMR_UNARY_LOG_SIGMOID) {
            // PyTorch's CPU kernel: min(x, 0) - log1p(e^-|x|).
            C min = is_nan(x) || x < zero ? x : zero;
            return min - m_log1p(m_exp(-m_abs(x)));
        } else if constexpr (OP == HMR_UNARY_SILU) {
            return x / (one + m_exp(-x));
        } else if constexpr (OP == HMR_UNARY_GELU) {
            const C frac_1_sqrt_2 = static_cast<C>(M_SQRT1_2);
            return half * x * (one + m_erf(x * frac_1_sqrt_2));
        } else if constexpr (OP == HMR_UNARY_GELU_TANH) {
            // sqrt(2 / pi) in f64 (correctly rounded on both sides), then converted.
            const C k = static_cast<C>(sqrt(2.0 / M_PI));
            const C c = static_cast<C>(0.044715);
            return half * x * (one + m_tanh(k * (x + c * x * x * x)));
        } else {
            static_assert(kNever<OP>, "not a float unary op");
        }
    }
};

// Wrapping integer arithmetic on the bits, in u64 (two's complement), truncated to T.
template <class T>
__device__ inline uint64_t u64(T v) {
    return static_cast<uint64_t>(static_cast<int64_t>(v));
}
template <class T>
__device__ inline T trunc(uint64_t v) {
    return wrap<T>(static_cast<int64_t>(v));
}
template <class T>
__device__ inline T wneg(T x) {
    return trunc<T>(0 - u64(x));
}

// The integer unary ops of cpu::unary (Neg, Abs, Relu, Sign).
template <int OP, int DT>
struct IntUnary {
    using T = typename Elem<DT>::T;
    __device__ T operator()(T x) const {
        if constexpr (OP == HMR_UNARY_NEG) {
            return wneg(x);
        } else if constexpr (OP == HMR_UNARY_ABS) {
            if constexpr (std::is_unsigned_v<T>) {
                return x;
            } else {
                return x < 0 ? wneg(x) : x;
            }
        } else if constexpr (OP == HMR_UNARY_RELU) {
            return x > 0 ? x : T{0};
        } else if constexpr (OP == HMR_UNARY_SIGN) {
            return x > 0 ? T{1} : x < 0 ? wneg(T{1}) : T{0};
        } else {
            static_assert(kNever<OP>, "not an integer unary op");
        }
    }
};

// Element::to_bool: nonzero (NaN is true).
template <int DT>
__device__ inline bool to_bool(typename Elem<DT>::T v) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return up<DT>(v) != 0;
    } else {
        return v != 0;
    }
}

template <int DT>
struct LogicalNot {
    __device__ uint8_t operator()(typename Elem<DT>::T v) const { return !to_bool<DT>(v); }
};

template <class T>
struct Identity {
    __device__ T operator()(T v) const { return v; }
};

// Comparisons of two elements of one dtype (floats compare as their exact f32 / f64 values).
template <int OP, int DT>
struct Compare {
    using T = typename Elem<DT>::T;
    __device__ uint8_t operator()(T a, T b) const {
        if constexpr (Elem<DT>::kind == kFloat) {
            return cmp(up<DT>(a), up<DT>(b));
        } else {
            return cmp(a, b);
        }
    }
    template <class V>
    __device__ static bool cmp(V x, V y) {
        if constexpr (OP == HMR_BINARY_GREATER) {
            return x > y;
        } else if constexpr (OP == HMR_BINARY_GREATER_EQUAL) {
            return x >= y;
        } else if constexpr (OP == HMR_BINARY_LESS) {
            return x < y;
        } else if constexpr (OP == HMR_BINARY_LESS_EQUAL) {
            return x <= y;
        } else if constexpr (OP == HMR_BINARY_EQUAL) {
            return x == y;
        } else if constexpr (OP == HMR_BINARY_NOT_EQUAL) {
            return x != y;
        } else {
            static_assert(kNever<OP>, "not a comparison");
        }
    }
};

// Logical ops, and the arithmetic of bools: Add and Maximum are or, Mul and Minimum are and.
template <bool OR>
struct BoolBinary {
    __device__ uint8_t operator()(uint8_t a, uint8_t b) const {
        if constexpr (OR) {
            return a != 0 || b != 0;
        } else {
            return a != 0 && b != 0;
        }
    }
};

template <class T>
__device__ inline T wmul(T a, T b) {
    return trunc<T>(u64(a) * u64(b));
}

// num::int_pow: wrapping powers; a negative exponent gives 1 / base truncated.
template <class T>
__device__ inline T int_pow(T base, T exponent) {
    int64_t e = static_cast<int64_t>(exponent);
    if (e < 0) {
        int64_t b = static_cast<int64_t>(base);
        if (b == 1) return T{1};
        if (b == -1) return e % 2 == 0 ? T{1} : base;
        return T{0};
    }
    T result = 1;
    T b = base;
    uint64_t ue = static_cast<uint64_t>(e);
    while (ue > 0) {
        if (ue & 1) result = wmul(result, b);
        b = wmul(b, b);
        ue >>= 1;
    }
    return result;
}

template <int OP, int DT>
struct IntBinary {
    using T = typename Elem<DT>::T;
    __device__ T operator()(T x, T y) const {
        if constexpr (OP == HMR_BINARY_ADD) {
            return trunc<T>(u64(x) + u64(y));
        } else if constexpr (OP == HMR_BINARY_SUB) {
            return trunc<T>(u64(x) - u64(y));
        } else if constexpr (OP == HMR_BINARY_MUL) {
            return wmul(x, y);
        } else if constexpr (OP == HMR_BINARY_POW) {
            return int_pow(x, y);
        } else if constexpr (OP == HMR_BINARY_MAXIMUM) {
            return x > y ? x : y;
        } else if constexpr (OP == HMR_BINARY_MINIMUM) {
            return x < y ? x : y;
        } else {
            static_assert(kNever<OP>, "not an integer binary op");
        }
    }
};

template <int OP, int DT>
struct FloatBinary {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    __device__ T operator()(T u, T v) const {
        C x = up<DT>(u);
        C y = up<DT>(v);
        return down<DT>(f(x, y));
    }
    __device__ static C f(C x, C y) {
        if constexpr (OP == HMR_BINARY_ADD) {
            return x + y;
        } else if constexpr (OP == HMR_BINARY_SUB) {
            return x - y;
        } else if constexpr (OP == HMR_BINARY_MUL) {
            return x * y;
        } else if constexpr (OP == HMR_BINARY_DIV) {
            return x / y;
        } else if constexpr (OP == HMR_BINARY_POW) {
            return m_pow(x, y);
        } else if constexpr (OP == HMR_BINARY_MAXIMUM) {
            return is_nan(x) || x > y ? x : y;
        } else if constexpr (OP == HMR_BINARY_MINIMUM) {
            return is_nan(x) || x < y ? x : y;
        } else {
            static_assert(kNever<OP>, "not a float binary op");
        }
    }
};

// cpu::binary_scalar: the scalar in the computation type, one rounding.
template <int DT>
struct ScalarOp {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    C s;
    int mode;  // 0: x * s, 1: x / s, 2: s / x
    __device__ T operator()(T v) const { return down<DT>(f(up<DT>(v), s, mode)); }
    __device__ static C f(C x, C s, int mode) {
        return mode == 0 ? x * s : mode == 1 ? x / s : s / x;
    }
};

// cpu::fused, with the coefficient already in the computation type.
template <int OP, int DT>
struct Fused2 {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    C coefficient;
    bool small;
    __device__ T operator()(T u, T v) const {
        return down<DT>(f(up<DT>(u), up<DT>(v), coefficient, small));
    }
    __device__ static C f(C x, C y, C coefficient, bool small) {
        if constexpr (OP == HMR_FUSED_SCALED_ADD) {
            return m_fma(y, coefficient, x);
        } else if constexpr (OP == HMR_FUSED_LERP) {
            return m_fma(coefficient, y - x, small ? x : y);
        } else {
            static_assert(kNever<OP>, "not a two-operand fused op");
        }
    }
};

template <int OP, int DT>
struct Fused3 {
    using T = typename Elem<DT>::T;
    using C = typename Comp<DT>::C;
    C value;
    __device__ T operator()(T u, T v, T w) const {
        return down<DT>(f(up<DT>(u), up<DT>(v), up<DT>(w), value));
    }
    __device__ static C f(C x, C y, C z, C value) {
        if constexpr (OP == HMR_FUSED_ADDCMUL) {
            return m_fma(value * y, z, x);
        } else if constexpr (OP == HMR_FUSED_ADDCDIV) {
            return x + value * y / z;
        } else {
            static_assert(kNever<OP>, "not a three-operand fused op");
        }
    }
};

template <class T>
struct Select {
    __device__ T operator()(uint8_t c, T a, T b) const { return c != 0 ? a : b; }
};

// Select with a constant branch (hmr_where_constant): x fixed, y fixed, or both.
template <class T>
struct SelectX {
    T x;
    __device__ T operator()(uint8_t c, T b) const { return c != 0 ? x : b; }
};
template <class T>
struct SelectY {
    T y;
    __device__ T operator()(uint8_t c, T a) const { return c != 0 ? a : y; }
};
template <class T>
struct SelectXY {
    T x, y;
    __device__ T operator()(uint8_t c) const { return c != 0 ? x : y; }
};

}  // namespace
}  // namespace hmr
