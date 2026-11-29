// Depthwise 3x3 convolution paths (M4 step 9): F16, BF16, and F32 across all three directions
// (groups == C == K, padding = 1, stride in {1, 2}, dilation = 1). Ported from rocm-exp conv/c7d.hip
// (register-window paths: standard vector HX=0, whole-row HX=2 for V in {7, 14}, and odd-W
// element-load HX=3 ("o") for V in {1, 2, 4}).
//
// 47 paths:
//   fwd (15): c7d:f:{v1r1,v1r2,v2r1,v2r2,v4r1,v4r2,v8r1,v8r2,v7r1,v7r2,v14r1,v14r2,v1r1o,v2r1o,v4r1o}
//   bwd (15): c7d:b:... (mirror of fwd)
//   wrw (17): c7d:w:{v1r1,v1r2,v2r1,v2r2,v8r1,v8r2,v7r1,v7r2,v14r1,v14r2,v1r1o,v2r1o,v4r1o,
//                    v2r1t1024,v2r2t1024,v8r1t1024,v8r2t1024}
//
// Numerics: F16/BF16 read into F32, accumulated with F32 FMA, bias added in F32, rounded once
// (using bf16_pack/bf16_each RNE for BF16); F32 accumulates and stores in F32. Padding zeros in
// F and W are real terms (0 * Inf = NaN); missing taps in D select their weight to 0 (0 * 0).
#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {

template <int DT>
using DwElem = std::conditional_t<DT == 2, float, u16>;

template <int NV, int DT>
constexpr int kRawN = (DT == 2) ? NV : (NV + 1) / 2;

template <int DT>
constexpr unsigned kOobE = (DT == 2) ? 0x1ffffff0u : kHalfOob;

constexpr int64_t kF32MaxElems = int64_t{1} << 28;
constexpr int64_t kHalfMaxElems = static_cast<int64_t>(kHalfOob / 2);

template <class T>
__device__ __forceinline__ rsrc_t dw_rsrc(const T *P, size_t n) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<T *>(P), 0, int(sizeof(T) * n), 0x31004000);
}

template <int DT>
__device__ __forceinline__ float dw_lo(unsigned d) {
    if constexpr (DT == 1) return __uint_as_float(d << 16);
    else return float(__builtin_bit_cast(_Float16, u16(d)));
}

template <int DT>
__device__ __forceinline__ float dw_hi(unsigned d) {
    if constexpr (DT == 1) return __uint_as_float(d & 0xffff0000u);
    else return float(__builtin_bit_cast(_Float16, u16(d >> 16)));
}

template <int DT>
__device__ __forceinline__ DwElem<DT> dw_rnd(float v) {
    if constexpr (DT == 2) return v;
    else if constexpr (DT == 1) return bf16_rne(v);
    else return __builtin_bit_cast(u16, _Float16(v));
}

template <int DT>
__device__ __forceinline__ float dw_cvt(DwElem<DT> v) {
    if constexpr (DT == 2) return v;
    else return dw_lo<DT>(v);
}

template <int DT>
__device__ __forceinline__ float dw_ld1(rsrc_t r, unsigned off) {
    if constexpr (DT == 2) {
        return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(r, int(4 * off), 0, 0));
    } else {
        return dw_lo<DT>(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
    }
}

template <int NV, int DT>
__device__ __forceinline__ void dw_ldraw(rsrc_t r, unsigned off, unsigned *d) {
    if constexpr (DT == 2) {
        if constexpr (NV % 4 == 0) {
            for (int q = 0; q < NV / 4; ++q) {
                u32x4 a = __builtin_amdgcn_raw_buffer_load_b128(r, int(4 * off) + 16 * q, 0, 0);
                for (int i = 0; i < 4; ++i) d[4 * q + i] = a[i];
            }
        } else if constexpr (NV % 2 == 0) {
            for (int q = 0; q < NV / 2; ++q) {
                u32x2 a = __builtin_amdgcn_raw_buffer_load_b64(r, int(4 * off) + 8 * q, 0, 0);
                d[2 * q] = a[0];
                d[2 * q + 1] = a[1];
            }
        } else {
            for (int i = 0; i < NV; ++i) {
                d[i] = __builtin_amdgcn_raw_buffer_load_b32(r, int(4 * off) + 4 * i, 0, 0);
            }
        }
    } else if constexpr (NV == 16) {
        u32x4 a = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        u32x4 b = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off) + 16, 0, 0);
        for (int i = 0; i < 4; ++i) {
            d[i] = a[i];
            d[4 + i] = b[i];
        }
    } else if constexpr (NV == 8) {
        u32x4 a = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        for (int i = 0; i < 4; ++i) d[i] = a[i];
    } else if constexpr (NV == 4) {
        u32x2 a = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
        d[0] = a[0];
        d[1] = a[1];
    } else if constexpr (NV == 2) {
        d[0] = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    } else if constexpr (NV == 1) {
        d[0] = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0);
    } else if constexpr (NV % 2 == 0) {
        for (int i = 0; i < NV / 2; ++i) {
            d[i] = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off) + 4 * i, 0, 0);
        }
    } else {
        for (int i = 0; i < NV; ++i) {
            const unsigned e = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off) + 2 * i, 0, 0);
            if (i % 2 == 0) d[i / 2] = e;
            else d[i / 2] |= e << 16;
        }
    }
}

template <int NV, int DT>
__device__ __forceinline__ void dw_stvec(rsrc_t r, unsigned off, const float *v) {
    if constexpr (DT == 2) {
        if constexpr (NV % 4 == 0) {
            for (int q = 0; q < NV / 4; ++q) {
                __builtin_amdgcn_raw_buffer_store_b128(
                    u32x4{__float_as_uint(v[4 * q]), __float_as_uint(v[4 * q + 1]),
                          __float_as_uint(v[4 * q + 2]), __float_as_uint(v[4 * q + 3])},
                    r, int(4 * off) + 16 * q, 0, 0);
            }
        } else if constexpr (NV % 2 == 0) {
            for (int q = 0; q < NV / 2; ++q) {
                __builtin_amdgcn_raw_buffer_store_b64(
                    u32x2{__float_as_uint(v[2 * q]), __float_as_uint(v[2 * q + 1])}, r,
                    int(4 * off) + 8 * q, 0, 0);
            }
        } else {
            for (int i = 0; i < NV; ++i) {
                __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(v[i]), r,
                                                      int(4 * off) + 4 * i, 0, 0);
            }
        }
    } else if constexpr (NV == 1) {
        __builtin_amdgcn_raw_buffer_store_b16(dw_rnd<DT>(v[0]), r, int(2 * off), 0, 0);
    } else if constexpr (NV % 2 != 0) {
        u16 h[NV];
        if constexpr (DT == 1) bf16_each<NV>(v, h);
        else
            for (int i = 0; i < NV; ++i) h[i] = dw_rnd<DT>(v[i]);
        for (int i = 0; i < NV; ++i) {
            __builtin_amdgcn_raw_buffer_store_b16(h[i], r, int(2 * off) + 2 * i, 0, 0);
        }
    } else {
        unsigned d[NV / 2];
        if constexpr (DT == 1) bf16_pack<NV>(v, d);
        else
            for (int i = 0; i < NV / 2; ++i) {
                d[i] = unsigned(dw_rnd<DT>(v[2 * i])) | (unsigned(dw_rnd<DT>(v[2 * i + 1])) << 16);
            }
        if constexpr (NV == 4) {
            __builtin_amdgcn_raw_buffer_store_b64(u32x2{d[0], d[1]}, r, int(2 * off), 0, 0);
        } else if constexpr (NV == 2 || NV % 8 != 0) {
            for (int i = 0; i < NV / 2; ++i) {
                __builtin_amdgcn_raw_buffer_store_b32(d[i], r, int(2 * off) + 4 * i, 0, 0);
            }
        } else {
            for (int q = 0; q < NV / 8; ++q) {
                __builtin_amdgcn_raw_buffer_store_b128(
                    u32x4{d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]}, r,
                    int(2 * off) + 16 * q, 0, 0);
            }
        }
    }
}

template <int NV, int DT>
__device__ __forceinline__ void dw_stelem(rsrc_t r, unsigned rowoff, int col0, int W,
                                          const float *v) {
    DwElem<DT> h[NV];
    if constexpr (DT == 1) bf16_each<NV>(v, reinterpret_cast<u16 *>(h));
    else
        for (int i = 0; i < NV; ++i) h[i] = dw_rnd<DT>(v[i]);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (col0 + i >= W) break;
        if constexpr (DT == 2) {
            __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(h[i]), r,
                                                  int(4 * (rowoff + col0 + i)), 0, 0);
        } else {
            __builtin_amdgcn_raw_buffer_store_b16(h[i], r, int(2 * (rowoff + col0 + i)), 0, 0);
        }
    }
}

struct DwParams {
    int n, c, h, w, oh, ow;
    int L, NB;
    unsigned units;
    unsigned chunk;
    int splits;
};

template <int NV, int DT>
struct DwRow {
    float v[NV + 2];
    unsigned raw[kRawN<NV, DT>];
    bool ok;
};

template <int NV, int DT, int HX>
__device__ __forceinline__ void dw_row_issue(DwRow<NV, DT> &R, rsrc_t r, unsigned pbase, int ih,
                                             int H, int W, int col0) {
    R.ok = ih >= 0 && ih < H;
    const unsigned rowoff = pbase + unsigned(ih) * unsigned(W);
    if constexpr (HX == 3) {
#pragma unroll
        for (int i = -1; i <= NV; ++i) {
            const int col = col0 + i;
            R.v[1 + i] =
                dw_ld1<DT>(r, R.ok && col >= 0 && col < W ? rowoff + unsigned(col) : kOobE<DT>);
        }
        return;
    }
    dw_ldraw<NV, DT>(r, R.ok ? rowoff + unsigned(col0) : kOobE<DT>, R.raw);
    if constexpr (HX == 0) {
        R.v[0] = dw_ld1<DT>(r, R.ok && col0 > 0 ? rowoff + unsigned(col0) - 1 : kOobE<DT>);
        R.v[NV + 1] =
            dw_ld1<DT>(r, R.ok && col0 + NV < W ? rowoff + unsigned(col0 + NV) : kOobE<DT>);
    } else if constexpr (HX == 2) {
        R.v[0] = 0.0f;
        R.v[NV + 1] = 0.0f;
    }
}

template <int NV, int DT, int HX>
__device__ __forceinline__ void dw_row_finish(DwRow<NV, DT> &R) {
    if constexpr (HX == 3) return;
    if constexpr (DT == 2) {
        for (int i = 0; i < NV; ++i) R.v[1 + i] = __uint_as_float(R.raw[i]);
    } else {
        for (int i = 0; i < NV / 2; ++i) {
            R.v[1 + 2 * i] = dw_lo<DT>(R.raw[i]);
            R.v[2 + 2 * i] = dw_hi<DT>(R.raw[i]);
        }
        if constexpr (NV % 2) R.v[NV] = dw_lo<DT>(R.raw[NV / 2]);
    }
}

template <int V, int ST, int R, int HX, bool BWD, int DT>
__global__ __launch_bounds__(256) void dw_fwd_k(const DwElem<DT> *__restrict__ x,
                                                const DwElem<DT> *__restrict__ w,
                                                const DwElem<DT> *__restrict__ bias,
                                                DwElem<DT> *__restrict__ y, DwParams p) {
    constexpr int NV = ST * V, RS = 3 + ST, NR = ST * (R - 1) + 3;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.units) return;
    const int g = int(t % unsigned(p.L));
    const unsigned q = t / unsigned(p.L);
    const int band = int(q % unsigned(p.NB));
    const unsigned plane = q / unsigned(p.NB);
    const int c = int(plane % unsigned(p.c));
    float wk[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) wk[i] = dw_cvt<DT>(w[c * 9 + (BWD ? 8 - i : i)]);

    const rsrc_t rx = dw_rsrc(x, size_t(p.n) * p.c * p.h * p.w);
    const rsrc_t ry = dw_rsrc(y, size_t(p.n) * p.c * p.oh * p.ow);
    const unsigned pbase = plane * unsigned(p.h) * unsigned(p.w);
    const int ow0 = g * V, oh0 = band * R, col0 = ow0 * ST, ih0 = oh0 * ST - 1;
    const bool lv = col0 > 0, rv = col0 + NV < p.w;
    const float b = bias ? dw_cvt<DT>(bias[c]) : 0.0f;

    DwRow<NV, DT> ring[RS];
#pragma unroll
    for (int i = 0; i < 3; ++i) dw_row_issue<NV, DT, HX>(ring[i % RS], rx, pbase, ih0 + i, p.h, p.w, col0);
#pragma unroll
    for (int i = 0; i < 3; ++i) dw_row_finish<NV, DT, HX>(ring[i % RS]);
#pragma unroll
    for (int j = 0; j < R; ++j) {
        if (j + 1 < R) {
#pragma unroll
            for (int i = ST * j + 3; i < ST * (j + 1) + 3 && i < NR; ++i) {
                dw_row_issue<NV, DT, HX>(ring[i % RS], rx, pbase, ih0 + i, p.h, p.w, col0);
            }
        }
        float acc[V];
#pragma unroll
        for (int v = 0; v < V; ++v) acc[v] = 0.0f;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const DwRow<NV, DT> &X = ring[(ST * j + r) % RS];
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                float ws = wk[r * 3 + s];
                if (BWD && !X.ok) ws = 0.0f;
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    const int idx = ST * v + s;
                    float wt = ws;
                    if (BWD) {
                        if (idx == 0 && !lv) wt = 0.0f;
                        if (idx == NV + 1 && !rv) wt = 0.0f;
                    }
                    acc[v] = __builtin_fmaf(X.v[idx], wt, acc[v]);
                }
            }
        }
        if (j + 1 < R) {
#pragma unroll
            for (int i = ST * j + 3; i < ST * (j + 1) + 3 && i < NR; ++i) {
                dw_row_finish<NV, DT, HX>(ring[i % RS]);
            }
        }
        const int oh = oh0 + j;
        if (oh < p.oh) {
            if (bias) {
#pragma unroll
                for (int v = 0; v < V; ++v) acc[v] += b;
            }
            dw_stvec<V, DT>(ry, (plane * unsigned(p.oh) + unsigned(oh)) * unsigned(p.ow) +
                                    unsigned(ow0),
                            acc);
        }
    }
}

template <int V, int R, int HX, int DT>
__global__ __launch_bounds__(256) void dw_bwd2_k(const DwElem<DT> *__restrict__ dy,
                                                 const DwElem<DT> *__restrict__ w,
                                                 DwElem<DT> *__restrict__ dx, DwParams p) {
    constexpr int RS = 3;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= p.units) return;
    const int g = int(t % unsigned(p.L));
    const unsigned q = t / unsigned(p.L);
    const int band = int(q % unsigned(p.NB));
    const unsigned plane = q / unsigned(p.NB);
    const int c = int(plane % unsigned(p.c));
    float wk[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) wk[i] = dw_cvt<DT>(w[c * 9 + i]);

    const rsrc_t rd = dw_rsrc(dy, size_t(p.n) * p.c * p.oh * p.ow);
    const rsrc_t rx = dw_rsrc(dx, size_t(p.n) * p.c * p.h * p.w);
    const unsigned pbase = plane * unsigned(p.oh) * unsigned(p.ow);
    const int b0 = g * V, a0 = band * R;
    const bool rvh = b0 + V < p.ow;

    DwRow<V, DT> ring[RS];
    dw_row_issue<V, DT, HX>(ring[0], rd, pbase, a0, p.oh, p.ow, b0);
    dw_row_issue<V, DT, HX>(ring[1], rd, pbase, a0 + 1, p.oh, p.ow, b0);
    dw_row_finish<V, DT, HX>(ring[0]);
    dw_row_finish<V, DT, HX>(ring[1]);
#pragma unroll
    for (int j = 0; j < R; ++j) {
        if (j + 2 <= R) dw_row_issue<V, DT, HX>(ring[(j + 2) % RS], rd, pbase, a0 + j + 2, p.oh, p.ow, b0);
        const DwRow<V, DT> &A = ring[j % RS];
        const DwRow<V, DT> &B = ring[(j + 1) % RS];
        const bool bok = B.ok;
        float e[2 * V], o[2 * V];
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const bool nx = v + 1 < V || rvh;
            const float w10 = nx ? wk[3] : 0.0f, w20 = nx ? wk[6] : 0.0f;
            const float w00 = (nx && bok) ? wk[0] : 0.0f, w01 = bok ? wk[1] : 0.0f,
                        w02 = bok ? wk[2] : 0.0f;
            float s = 0.0f;
            s = __builtin_fmaf(A.v[1 + v], wk[4], s);
            e[2 * v] = s;
            s = 0.0f;
            s = __builtin_fmaf(A.v[2 + v], w10, s);
            s = __builtin_fmaf(A.v[1 + v], wk[5], s);
            e[2 * v + 1] = s;
            s = 0.0f;
            s = __builtin_fmaf(B.v[1 + v], w01, s);
            s = __builtin_fmaf(A.v[1 + v], wk[7], s);
            o[2 * v] = s;
            s = 0.0f;
            s = __builtin_fmaf(B.v[2 + v], w00, s);
            s = __builtin_fmaf(B.v[1 + v], w02, s);
            s = __builtin_fmaf(A.v[2 + v], w20, s);
            s = __builtin_fmaf(A.v[1 + v], wk[8], s);
            o[2 * v + 1] = s;
        }
        if (j + 2 <= R) dw_row_finish<V, DT, HX>(ring[(j + 2) % RS]);
        const int ih = 2 * (a0 + j);
        const unsigned pb = plane * unsigned(p.h) * unsigned(p.w);
        if constexpr (HX == 3) {
            if (ih < p.h) dw_stelem<2 * V, DT>(rx, pb + unsigned(ih) * unsigned(p.w), 2 * b0, p.w, e);
            if (ih + 1 < p.h) {
                dw_stelem<2 * V, DT>(rx, pb + unsigned(ih + 1) * unsigned(p.w), 2 * b0, p.w, o);
            }
        } else {
            const unsigned xb = pb + unsigned(2 * b0);
            if (ih < p.h) dw_stvec<2 * V, DT>(rx, xb + unsigned(ih) * unsigned(p.w), e);
            if (ih + 1 < p.h) dw_stvec<2 * V, DT>(rx, xb + unsigned(ih + 1) * unsigned(p.w), o);
        }
    }
}

template <int V, int ST, int R, int HX, int DT, int TB = 256>
__global__ __launch_bounds__(TB) void dw_wrw_k(const DwElem<DT> *__restrict__ x,
                                               const DwElem<DT> *__restrict__ dy,
                                               DwElem<DT> *__restrict__ dw,
                                               float *__restrict__ ws, DwParams p) {
    constexpr int NV = ST * V, RS = 3 + ST, NR = ST * (R - 1) + 3;
    __shared__ float red[9][TB];
    const int sidx = int(blockIdx.x), c = int(blockIdx.y);
    if (sidx >= p.splits || c >= p.c) return;
    const int T = int(blockDim.x), tid = int(threadIdx.x);
    const rsrc_t rx = dw_rsrc(x, size_t(p.n) * p.c * p.h * p.w);
    const rsrc_t rd = dw_rsrc(dy, size_t(p.n) * p.c * p.oh * p.ow);
    const unsigned beg = unsigned(sidx) * p.chunk;
    const unsigned end = min(p.units, beg + p.chunk);
    float acc[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) acc[i] = 0.0f;
    for (unsigned u = beg + unsigned(tid); u < end; u += unsigned(T)) {
        const int g = int(u % unsigned(p.L));
        const unsigned q = u / unsigned(p.L);
        const int band = int(q % unsigned(p.NB));
        const int n = int(q / unsigned(p.NB));
        const unsigned xbase =
            (unsigned(n) * unsigned(p.c) + unsigned(c)) * unsigned(p.h) * unsigned(p.w);
        const unsigned ybase =
            (unsigned(n) * unsigned(p.c) + unsigned(c)) * unsigned(p.oh) * unsigned(p.ow);
        const int ow0 = g * V, oh0 = band * R, col0 = ow0 * ST, ih0 = oh0 * ST - 1;
        DwRow<NV, DT> ring[RS];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            dw_row_issue<NV, DT, HX>(ring[i % RS], rx, xbase, ih0 + i, p.h, p.w, col0);
        }
        unsigned draw[kRawN<V, DT>];
        dw_ldraw<V, DT>(
            rd, oh0 < p.oh ? ybase + unsigned(oh0) * unsigned(p.ow) + unsigned(ow0) : kOobE<DT>,
            draw);
#pragma unroll
        for (int i = 0; i < 3; ++i) dw_row_finish<NV, DT, HX>(ring[i % RS]);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            float d[V];
            if constexpr (DT == 2) {
                for (int i = 0; i < V; ++i) d[i] = __uint_as_float(draw[i]);
            } else {
                for (int i = 0; i < V / 2; ++i) {
                    d[2 * i] = dw_lo<DT>(draw[i]);
                    d[2 * i + 1] = dw_hi<DT>(draw[i]);
                }
                if constexpr (V % 2) d[V - 1] = dw_lo<DT>(draw[V / 2]);
            }
            const bool dok = oh0 + j < p.oh;
            if (j + 1 < R) {
#pragma unroll
                for (int i = ST * j + 3; i < ST * (j + 1) + 3 && i < NR; ++i) {
                    dw_row_issue<NV, DT, HX>(ring[i % RS], rx, xbase, ih0 + i, p.h, p.w, col0);
                }
                const int oh = oh0 + j + 1;
                dw_ldraw<V, DT>(
                    rd, oh < p.oh ? ybase + unsigned(oh) * unsigned(p.ow) + unsigned(ow0) : kOobE<DT>,
                    draw);
            }
            if (dok) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const DwRow<NV, DT> &X = ring[(ST * j + r) % RS];
#pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const int k = r * 3 + s;
#pragma unroll
                        for (int v = 0; v < V; ++v) acc[k] = __builtin_fmaf(d[v], X.v[ST * v + s], acc[k]);
                    }
                }
            }
            if (j + 1 < R) {
#pragma unroll
                for (int i = ST * j + 3; i < ST * (j + 1) + 3 && i < NR; ++i) {
                    dw_row_finish<NV, DT, HX>(ring[i % RS]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) red[i][tid] = acc[i];
    __syncthreads();
    for (int h = T / 2; h > 0; h /= 2) {
        if (tid < h) {
#pragma unroll
            for (int i = 0; i < 9; ++i) red[i][tid] += red[i][tid + h];
        }
        __syncthreads();
    }
    if (tid < 9) {
        if (p.splits == 1) dw[size_t(c) * 9 + tid] = dw_rnd<DT>(red[tid][0]);
        else ws[(size_t(sidx) * p.c + c) * 9 + tid] = red[tid][0];
    }
}

template <int DT>
__global__ __launch_bounds__(256) void dw_reduce_k(const float *__restrict__ ws,
                                                   DwElem<DT> *__restrict__ dW, unsigned plane,
                                                   int S) {
    for (unsigned t = blockIdx.x * 256 + threadIdx.x; t < plane; t += gridDim.x * 256) {
        float v = ws[t];
        int s = 1;
        for (; s + 8 <= S; s += 8) {
            float b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = ws[size_t(s + i) * plane + t];
#pragma unroll
            for (int i = 0; i < 8; ++i) v += b[i];
        }
        for (; s < S; ++s) v += ws[size_t(s) * plane + t];
        dW[t] = dw_rnd<DT>(v);
    }
}

// ---- Host refusal, workspace, and dispatch --------------------------------------------------

inline std::string dw_common_refusal(const hmr_conv_desc &d, int V, int HX) {
    if (d.dtype != HMR_F16 && d.dtype != HMR_BF16 && d.dtype != HMR_F32) {
        return "F16, BF16, or F32 only";
    }
    if (d.n <= 0 || d.c <= 0 || d.k <= 0 || d.h <= 0 || d.w <= 0 || d.oh <= 0 || d.ow <= 0) {
        return "empty tensor";
    }
    if (d.groups != d.c || d.k != d.c) return "depthwise (groups == C == K) only";
    if (d.kh != 3 || d.kw != 3) return "3x3 kernel only";
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return "dilation must be 1";
    if (d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 || d.padding[3] != 1) {
        return "padding must be 1";
    }
    if (d.stride[0] != d.stride[1] || (d.stride[0] != 1 && d.stride[0] != 2)) {
        return "stride 1 or 2 only";
    }
    const int64_t nv = d.stride[0] * V;
    if (HX == 3) {
        if (d.ow % V != 0) return "OW must be a multiple of V";
    } else if (d.w % nv != 0) {
        return "W must be a multiple of stride * V";
    }
    if (HX == 2 && d.w != nv) return "whole-row V requires W == stride * V";

    const int64_t limit = (d.dtype == HMR_F32) ? kF32MaxElems : kHalfMaxElems;
    int64_t x_el = 0, y_el = 0, w_el = 0;
    if (!checked_mul(d.n, d.c, x_el) || !checked_mul(x_el, d.h, x_el) ||
        !checked_mul(x_el, d.w, x_el) || !checked_mul(d.n, d.c, y_el) ||
        !checked_mul(y_el, d.oh, y_el) || !checked_mul(y_el, d.ow, y_el) ||
        !checked_mul(d.c, int64_t{9}, w_el)) {
        return "tensor size overflows";
    }
    if (x_el >= limit || y_el >= limit || w_el >= limit) {
        return "tensor exceeds buffer limit";
    }
    const uintptr_t align = (d.dtype == HMR_F32) ? 4 : 2;
    for (const void *p : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                          static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(p) % align != 0) return "tensor is not element-aligned";
    }
    return "";
}

template <int V, int R, int HX>
std::string dw_fb_refusal(const hmr_conv_desc &d) {
    std::string why = dw_common_refusal(d, V, HX);
    if (!why.empty()) return why;
    const int64_t L = d.ow / V;
    const int64_t NB = ceil_div(d.oh, int64_t{R});
    int64_t units = 0;
    if (!checked_mul(d.n, d.c, units) || !checked_mul(units, NB, units) ||
        !checked_mul(units, L, units) || units > UINT32_MAX) {
        return "unit count overflows";
    }
    const int64_t blocks = ceil_div(units, int64_t{256});
    if (!half_grid_ok(blocks, 1, 1, 256)) return "grid exceeds HIP launch limits";
    return "";
}

bool dw_ws_zero(const hmr_conv_desc &, int64_t &bytes) {
    bytes = 0;
    return true;
}

template <int V, int R, int HX, int TB, const char *Name>
std::string dw_wrw_refusal(const hmr_conv_desc &d) {
    std::string why = dw_common_refusal(d, V, HX);
    if (!why.empty()) return why;
    const int64_t L = d.ow / V;
    const int64_t NB = ceil_div(d.oh, int64_t{R});
    int64_t units = 0;
    if (!checked_mul(d.n, NB, units) || !checked_mul(units, L, units) || units > UINT32_MAX) {
        return "unit count overflows";
    }
    const int64_t S = dw_wrw_split(d, Name);
    const int threads = (TB == 1024) ? 1024 : dw_wrw_threads(d, Name);
    if (!half_grid_ok(S, d.c, 1, static_cast<unsigned>(threads))) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <const char *Name>
bool dw_wrw_ws(const hmr_conv_desc &d, int64_t &bytes) {
    const int64_t S = dw_wrw_split(d, Name);
    if (S <= 1) {
        bytes = 0;
        return true;
    }
    int64_t el = 0;
    if (!checked_mul(S, d.c, el) || !checked_mul(el, int64_t{36}, el)) return false;
    bytes = align256(el);
    return bytes >= el;
}

template <int V, int R, int HX, int DT>
void dw_fwd_dt(const hmr_conv_desc &d, hipStream_t stream) {
    DwParams p{};
    p.n = static_cast<int>(d.n);
    p.c = static_cast<int>(d.c);
    p.h = static_cast<int>(d.h);
    p.w = static_cast<int>(d.w);
    p.oh = static_cast<int>(d.oh);
    p.ow = static_cast<int>(d.ow);
    p.L = p.ow / V;
    p.NB = static_cast<int>(ceil_div(int64_t{p.oh}, int64_t{R}));
    p.units = unsigned(p.n) * unsigned(p.c) * unsigned(p.NB) * unsigned(p.L);
    const unsigned blocks = (p.units + 255u) / 256u;
    const auto *x = static_cast<const DwElem<DT> *>(d.x);
    const auto *w = static_cast<const DwElem<DT> *>(d.weight);
    const auto *bias = d.has_bias ? static_cast<const DwElem<DT> *>(d.bias) : nullptr;
    auto *y = static_cast<DwElem<DT> *>(d.y);
    if (d.stride[0] == 1) launch_x(dw_fwd_k<V, 1, R, HX, false, DT>, dim3(blocks), 256, stream, x, w, bias, y, p);
    else launch_x(dw_fwd_k<V, 2, R, HX, false, DT>, dim3(blocks), 256, stream, x, w, bias, y, p);
}

template <int V, int R, int HX>
void dw_fwd_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    if (d.dtype == HMR_F16) dw_fwd_dt<V, R, HX, 0>(d, stream);
    else if (d.dtype == HMR_BF16) dw_fwd_dt<V, R, HX, 1>(d, stream);
    else dw_fwd_dt<V, R, HX, 2>(d, stream);
}

template <int V, int R, int HX, int DT>
void dw_bwd_dt(const hmr_conv_desc &d, hipStream_t stream) {
    DwParams p{};
    p.n = static_cast<int>(d.n);
    p.c = static_cast<int>(d.c);
    p.h = static_cast<int>(d.h);
    p.w = static_cast<int>(d.w);
    p.oh = static_cast<int>(d.oh);
    p.ow = static_cast<int>(d.ow);
    p.L = p.ow / V;
    p.NB = static_cast<int>(ceil_div(int64_t{p.oh}, int64_t{R}));
    p.units = unsigned(p.n) * unsigned(p.c) * unsigned(p.NB) * unsigned(p.L);
    const unsigned blocks = (p.units + 255u) / 256u;
    const auto *dy = static_cast<const DwElem<DT> *>(d.y);
    const auto *w = static_cast<const DwElem<DT> *>(d.weight);
    auto *dx = static_cast<DwElem<DT> *>(d.x);
    if (d.stride[0] == 1) {
        DwParams q = p;
        q.h = p.oh;
        q.w = p.ow;
        q.oh = p.h;
        q.ow = p.w;
        const DwElem<DT> *no_bias = nullptr;
        launch_x(dw_fwd_k<V, 1, R, HX, true, DT>, dim3(blocks), 256, stream, dy, w, no_bias, dx, q);
    } else {
        launch_x(dw_bwd2_k<V, R, HX, DT>, dim3(blocks), 256, stream, dy, w, dx, p);
    }
}

template <int V, int R, int HX>
void dw_bwd_launch(const hmr_conv_desc &d, void *, hipStream_t stream) {
    if (d.dtype == HMR_F16) dw_bwd_dt<V, R, HX, 0>(d, stream);
    else if (d.dtype == HMR_BF16) dw_bwd_dt<V, R, HX, 1>(d, stream);
    else dw_bwd_dt<V, R, HX, 2>(d, stream);
}

template <int V, int R, int HX, int TB, int DT>
void dw_wrw_dt(const hmr_conv_desc &d, int S, unsigned threads, void *ws_ptr, hipStream_t stream) {
    DwParams p{};
    p.n = static_cast<int>(d.n);
    p.c = static_cast<int>(d.c);
    p.h = static_cast<int>(d.h);
    p.w = static_cast<int>(d.w);
    p.oh = static_cast<int>(d.oh);
    p.ow = static_cast<int>(d.ow);
    p.L = p.ow / V;
    p.NB = static_cast<int>(ceil_div(int64_t{p.oh}, int64_t{R}));
    p.units = unsigned(p.n) * unsigned(p.NB) * unsigned(p.L);
    p.splits = S;
    p.chunk = (p.units + unsigned(S) - 1u) / unsigned(S);
    const auto *x = static_cast<const DwElem<DT> *>(d.x);
    const auto *dy = static_cast<const DwElem<DT> *>(d.y);
    auto *dw = static_cast<DwElem<DT> *>(d.weight);
    auto *ws = static_cast<float *>(ws_ptr);
    const dim3 grid(static_cast<unsigned>(S), static_cast<unsigned>(p.c), 1);
    if (d.stride[0] == 1) {
        launch_x(dw_wrw_k<V, 1, R, HX, DT, TB>, grid, threads, stream, x, dy, dw, ws, p);
    } else {
        launch_x(dw_wrw_k<V, 2, R, HX, DT, TB>, grid, threads, stream, x, dy, dw, ws, p);
    }
    if (S > 1) {
        const unsigned plane = unsigned(9 * p.c);
        const unsigned rblocks = std::min((plane + 255u) / 256u, 1024u);
        launch_x(dw_reduce_k<DT>, dim3(rblocks), 256, stream, static_cast<const float *>(ws), dw,
                 plane, S);
    }
}

template <int V, int R, int HX, int TB, const char *Name>
void dw_wrw_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    const int S = static_cast<int>(dw_wrw_split(d, Name));
    const unsigned threads = (TB == 1024) ? 1024u : static_cast<unsigned>(dw_wrw_threads(d, Name));
    if (d.dtype == HMR_F16) dw_wrw_dt<V, R, HX, TB, 0>(d, S, threads, ws_ptr, stream);
    else if (d.dtype == HMR_BF16) dw_wrw_dt<V, R, HX, TB, 1>(d, S, threads, ws_ptr, stream);
    else dw_wrw_dt<V, R, HX, TB, 2>(d, S, threads, ws_ptr, stream);
}

constexpr char kDwW1r1[] = "c7d:w:v1r1";
constexpr char kDwW1r2[] = "c7d:w:v1r2";
constexpr char kDwW2r1[] = "c7d:w:v2r1";
constexpr char kDwW2r2[] = "c7d:w:v2r2";
constexpr char kDwW8r1[] = "c7d:w:v8r1";
constexpr char kDwW8r2[] = "c7d:w:v8r2";
constexpr char kDwW7r1[] = "c7d:w:v7r1";
constexpr char kDwW7r2[] = "c7d:w:v7r2";
constexpr char kDwW14r1[] = "c7d:w:v14r1";
constexpr char kDwW14r2[] = "c7d:w:v14r2";
constexpr char kDwW1r1o[] = "c7d:w:v1r1o";
constexpr char kDwW2r1o[] = "c7d:w:v2r1o";
constexpr char kDwW4r1o[] = "c7d:w:v4r1o";
constexpr char kDwW2r1t1024[] = "c7d:w:v2r1t1024";
constexpr char kDwW2r2t1024[] = "c7d:w:v2r2t1024";
constexpr char kDwW8r1t1024[] = "c7d:w:v8r1t1024";
constexpr char kDwW8r2t1024[] = "c7d:w:v8r2t1024";

#define DW_FWD(NAME, V, R, HX) \
    HalfConvPath { NAME, HMR_CONV_FORWARD, &dw_fb_refusal<V, R, HX>, &dw_ws_zero, &dw_fwd_launch<V, R, HX> }
#define DW_BWD(NAME, V, R, HX) \
    HalfConvPath { NAME, HMR_CONV_BACKWARD_DATA, &dw_fb_refusal<V, R, HX>, &dw_ws_zero, &dw_bwd_launch<V, R, HX> }
#define DW_WRW(NAME, V, R, HX, TB)                                                                   \
    HalfConvPath {                                                                                   \
        NAME, HMR_CONV_BACKWARD_WEIGHT, &dw_wrw_refusal<V, R, HX, TB, NAME>, &dw_wrw_ws<NAME>,       \
            &dw_wrw_launch<V, R, HX, TB, NAME>                                                       \
    }

}  // namespace

const HalfConvPath *dw_paths() {
    static const HalfConvPath table[] = {
        // fwd (15)
        DW_FWD("c7d:f:v1r1", 1, 1, 0),
        DW_FWD("c7d:f:v1r2", 1, 2, 0),
        DW_FWD("c7d:f:v2r1", 2, 1, 0),
        DW_FWD("c7d:f:v2r2", 2, 2, 0),
        DW_FWD("c7d:f:v4r1", 4, 1, 0),
        DW_FWD("c7d:f:v4r2", 4, 2, 0),
        DW_FWD("c7d:f:v8r1", 8, 1, 0),
        DW_FWD("c7d:f:v8r2", 8, 2, 0),
        DW_FWD("c7d:f:v7r1", 7, 1, 2),
        DW_FWD("c7d:f:v7r2", 7, 2, 2),
        DW_FWD("c7d:f:v14r1", 14, 1, 2),
        DW_FWD("c7d:f:v14r2", 14, 2, 2),
        DW_FWD("c7d:f:v1r1o", 1, 1, 3),
        DW_FWD("c7d:f:v2r1o", 2, 1, 3),
        DW_FWD("c7d:f:v4r1o", 4, 1, 3),
        // bwd (15)
        DW_BWD("c7d:b:v1r1", 1, 1, 0),
        DW_BWD("c7d:b:v1r2", 1, 2, 0),
        DW_BWD("c7d:b:v2r1", 2, 1, 0),
        DW_BWD("c7d:b:v2r2", 2, 2, 0),
        DW_BWD("c7d:b:v4r1", 4, 1, 0),
        DW_BWD("c7d:b:v4r2", 4, 2, 0),
        DW_BWD("c7d:b:v8r1", 8, 1, 0),
        DW_BWD("c7d:b:v8r2", 8, 2, 0),
        DW_BWD("c7d:b:v7r1", 7, 1, 2),
        DW_BWD("c7d:b:v7r2", 7, 2, 2),
        DW_BWD("c7d:b:v14r1", 14, 1, 2),
        DW_BWD("c7d:b:v14r2", 14, 2, 2),
        DW_BWD("c7d:b:v1r1o", 1, 1, 3),
        DW_BWD("c7d:b:v2r1o", 2, 1, 3),
        DW_BWD("c7d:b:v4r1o", 4, 1, 3),
        // wrw (17)
        DW_WRW(kDwW1r1, 1, 1, 0, 256),
        DW_WRW(kDwW1r2, 1, 2, 0, 256),
        DW_WRW(kDwW2r1, 2, 1, 0, 256),
        DW_WRW(kDwW2r2, 2, 2, 0, 256),
        DW_WRW(kDwW8r1, 8, 1, 0, 256),
        DW_WRW(kDwW8r2, 8, 2, 0, 256),
        DW_WRW(kDwW7r1, 7, 1, 2, 256),
        DW_WRW(kDwW7r2, 7, 2, 2, 256),
        DW_WRW(kDwW14r1, 14, 1, 2, 256),
        DW_WRW(kDwW14r2, 14, 2, 2, 256),
        DW_WRW(kDwW1r1o, 1, 1, 3, 256),
        DW_WRW(kDwW2r1o, 2, 1, 3, 256),
        DW_WRW(kDwW4r1o, 4, 1, 3, 256),
        DW_WRW(kDwW2r1t1024, 2, 1, 0, 1024),
        DW_WRW(kDwW2r2t1024, 2, 2, 0, 1024),
        DW_WRW(kDwW8r1t1024, 8, 1, 0, 1024),
        DW_WRW(kDwW8r2t1024, 8, 2, 0, 1024),
    };
    static_assert(sizeof(table) / sizeof(table[0]) == kDwPaths, "dw path count");
    return table;
}

#undef DW_FWD
#undef DW_BWD
#undef DW_WRW

}  // namespace hmr
