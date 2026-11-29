// F32 direct convolution paths (M4 step 9): c8n (1x1 fwd/bwd/wrw and 3x3 col2im bwd),
// c8i (3x3 / 7x7 stride-2 forward, with .W row-window vector loader), and c8w (3x3 / 7x7 wrw).
// Ported from rocm-exp conv/c8n.hip (direct subset), conv/c8i.hip, and conv/c8w.hip.
//
// 24 paths (all F32, groups = 1, dilation = 1):
//   c8n:f:{32x64t4x4k16, 64x64t4x4k16, 64x64t8x8k16, 128x64t8x4k16, 128x64t8x8k8, 128x128t8x8k16}
//   c8n:b:{32x64t4x4k16, 64x64t4x4k16, 64x64t8x8k16, 128x64t8x4k16, 128x128t8x8k16}
//   c8n:c:32x64t4x4k16 (3x3 pad 1 stride 1/2 col2im bwd)
//   c8n:w:{32x64t4x4k16, 64x64t4x4k16, 64x64t8x8k16, 128x64t8x4k16}
//   c8i:f:{64x64t4x4k16, 64x64t4x4k16.W, 64x128t8x8k16.W, 128x64t8x8k16.W}
//   c8w:w:{64x64t4x4k16, 64x64t8x8k16, 128x64t8x4k16, 128x128t8x8k16}
#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

#include "conv_c8n.hpp"

namespace hmr {
namespace {

using conv_c8::BWD;
using conv_c8::C8nParams;
using conv_c8::c8n_gemm;
using conv_c8::c8n_reduce;
using conv_c8::Cfg;
using conv_c8::compute;
using conv_c8::f32x4;
using conv_c8::FWD;
using conv_c8::ld4;
using conv_c8::ld4_u4;
using conv_c8::st4_u4;
using conv_c8::Stage;
using conv_c8::WRW;

constexpr int64_t kMaxC8Elems = int64_t{1} << 31;

// R188: c8i and c8w compute padded input coordinates (oh * ST - PAD + r, ow * ST - PAD + s, and
// the +3 look-ahead of their 4-wide loads) in int32 on the device. Shapes whose largest such
// coordinate does not fit are refused here rather than widening the hot loops. `max_oh` is the
// largest output row a thread maps a column to (c8i also maps the tail columns of the last tile).
// Both families use a square kernel with equal padding on every side (KH - 1 == 2 * PAD).
inline bool c8_coords_fit_i32(const hmr_conv_desc &d, int64_t max_oh) {
    const int64_t st = d.stride[0], pad = d.padding[0];
    return max_oh * st + pad <= INT_MAX && (d.ow - 1) * st + pad + 3 <= INT_MAX;
}

inline const float *in_f32(const void *p) { return static_cast<const float *>(p); }
inline float *out_f32(void *p) { return static_cast<float *>(p); }
inline unsigned grid1_256(size_t total) {
    return static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 4096));
}

inline std::string c8_common_refusal(const hmr_conv_desc &d) {
    if (d.dtype != HMR_F32) return "F32 only";
    if (d.n <= 0 || d.c <= 0 || d.k <= 0 || d.h <= 0 || d.w <= 0 || d.oh <= 0 || d.ow <= 0) {
        return "empty tensor";
    }
    if (d.groups != 1) return "groups must be 1";
    if (d.dilation[0] != 1 || d.dilation[1] != 1) return "dilation must be 1";
    if (d.stride[0] != d.stride[1] || (d.stride[0] != 1 && d.stride[0] != 2)) {
        return "stride 1 or 2 only";
    }
    int64_t x_el = 0, y_el = 0, w_el = 0;
    if (!checked_mul(d.n, d.c, x_el) || !checked_mul(x_el, d.h, x_el) ||
        !checked_mul(x_el, d.w, x_el) || !checked_mul(d.n, d.k, y_el) ||
        !checked_mul(y_el, d.oh, y_el) || !checked_mul(y_el, d.ow, y_el) ||
        !checked_mul(d.k, d.c, w_el) || !checked_mul(w_el, d.kh, w_el) ||
        !checked_mul(w_el, d.kw, w_el)) {
        return "tensor size overflows";
    }
    if (x_el >= kMaxC8Elems || y_el >= kMaxC8Elems || w_el >= kMaxC8Elems) {
        return "tensor has 2^31 elements or more";
    }
    for (const void *p : {static_cast<const void *>(d.x), static_cast<const void *>(d.weight),
                          static_cast<const void *>(d.y)}) {
        if (reinterpret_cast<uintptr_t>(p) % 4 != 0) return "tensor is not 4-byte aligned";
    }
    return "";
}

// ---- c8n auxiliary kernels (stride-2 subsample and 3x3 col2im) ------------------------------

__global__ __launch_bounds__(256) void c8n_sub(const float *__restrict__ x, float *__restrict__ xs,
                                               size_t total, int H, int W, int OH, int OW) {
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < total;
         e += size_t(gridDim.x) * 256) {
        const int ow = static_cast<int>(e % OW);
        const size_t q = e / OW;
        const int oh = static_cast<int>(q % OH);
        const size_t nc = q / OH;
        xs[e] = x[(nc * H + 2 * oh) * W + 2 * ow];
    }
}

__global__ __launch_bounds__(256) void c8n_col2im(const float *__restrict__ dcols,
                                                  float *__restrict__ dx, size_t total, int H,
                                                  int W, int OH, int OW, int st) {
    const int Pp = OH * OW;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < total;
         e += size_t(gridDim.x) * 256) {
        const int iw = static_cast<int>(e % W);
        size_t q = e / W;
        const int ih = static_cast<int>(q % H);
        q /= H;
        const float *base = dcols + q * 9 * size_t(Pp);
        float v = 0.0f;
        bool any = false;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int th = ih + 1 - r;
            if (th < 0 || th % st) continue;
            const int oh = th / st;
            if (oh >= OH) continue;
#pragma unroll
            for (int x = 0; x < 3; ++x) {
                const int tw = iw + 1 - x;
                if (tw < 0 || tw % st) continue;
                const int ow = tw / st;
                if (ow >= OW) continue;
                const float term = base[size_t(r * 3 + x) * Pp + oh * OW + ow];
                v = any ? v + term : term;
                any = true;
            }
        }
        dx[e] = v;
    }
}

// ---- c8n 1x1 fwd/bwd/wrw host entry points --------------------------------------------------

inline bool c8n_1x1_sub_bytes(int dir, const hmr_conv_desc &d, int64_t &bytes) {
    if (d.stride[0] != 2 || dir == BWD) {
        bytes = 0;
        return true;
    }
    int64_t el = 0;
    if (!checked_mul(d.n, d.c, el) || !checked_mul(el, d.oh, el) || !checked_mul(el, d.ow, el) ||
        !checked_mul(el, int64_t{4}, el)) {
        return false;
    }
    bytes = align256(el);
    return bytes >= el;
}

template <int DIR, const char *Name>
bool c8n_1x1_ws(const hmr_conv_desc &d, int64_t &bytes) {
    int64_t sub = 0;
    if (!c8n_1x1_sub_bytes(DIR, d, sub)) return false;
    const int64_t S = f32_conv_split(d, Name);
    int64_t part = 0;
    if (S > 1) {
        int64_t el = 0;
        if constexpr (DIR == FWD) {
            if (!checked_mul(d.n, S, el) || !checked_mul(el, d.k, el) ||
                !checked_mul(el, d.oh * d.ow, el) || !checked_mul(el, int64_t{4}, el)) {
                return false;
            }
        } else if constexpr (DIR == BWD) {
            if (!checked_mul(d.n, S, el) || !checked_mul(el, d.c, el) ||
                !checked_mul(el, d.oh * d.ow, el) || !checked_mul(el, int64_t{4}, el)) {
                return false;
            }
        } else {
            if (!checked_mul(S, d.k, el) || !checked_mul(el, d.c, el) ||
                !checked_mul(el, int64_t{4}, el)) {
                return false;
            }
        }
        part = align256(el);
        if (part < el) return false;
    }
    return checked_add(sub, part, bytes);
}

template <class C, int DIR, const char *Name>
std::string c8n_1x1_refusal(const hmr_conv_desc &d) {
    std::string why = c8_common_refusal(d);
    if (!why.empty()) return why;
    if (d.kh != 1 || d.kw != 1) return "1x1 kernel only";
    if (d.padding[0] != 0 || d.padding[1] != 0 || d.padding[2] != 0 || d.padding[3] != 0) {
        return "padding must be 0";
    }
    const int64_t P = d.oh * d.ow;
    const int64_t M = (DIR == BWD) ? d.c : d.k;
    const int64_t N = (DIR == WRW) ? d.c : P;
    const int64_t K = (DIR == FWD) ? d.c : (DIR == BWD) ? d.k : P;
    const int64_t S = f32_conv_split(d, Name);
    const int64_t tiles = ceil_div(K, int64_t{C::KB});
    if (DIR == WRW) {
        int64_t nt = 0;
        if (!checked_mul(d.n, tiles, nt) || nt > INT_MAX) return "tile count overflows";
    }
    const int64_t tm = ceil_div(M, int64_t{C::BM});
    const int64_t tn = ceil_div(N, int64_t{C::BN});
    int64_t zz = S;
    if (DIR != WRW && !checked_mul(d.n, S, zz)) return "grid exceeds HIP launch limits";
    if (!half_grid_ok(tn, tm, zz, C::T)) return "grid exceeds HIP launch limits";
    return "";
}

template <class C, int DIR, const char *Name>
void c8n_1x1_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow), P = OH * OW;
    const int S = static_cast<int>(f32_conv_split(d, Name));
    char *ws = static_cast<char *>(ws_ptr);
    const float *xin = in_f32(d.x);
    int64_t sub = 0;
    c8n_1x1_sub_bytes(DIR, d, sub);
    if (d.stride[0] == 2 && DIR != BWD) {
        float *xs = reinterpret_cast<float *>(ws);
        const size_t tot = size_t(d.n) * d.c * P;
        launch_x(c8n_sub, dim3(grid1_256(tot)), 256, stream, in_f32(d.x), xs, tot,
                 static_cast<int>(d.h), static_cast<int>(d.w), OH, OW);
        xin = xs;
    }
    C8nParams p{};
    p.S = S;
    p.ws = reinterpret_cast<float *>(ws + sub);
    if constexpr (DIR == FWD) {
        p.a = in_f32(d.weight);
        p.lda = static_cast<int>(d.c);
        p.sa = 0;
        p.b = xin;
        p.ldb = P;
        p.sb = int64_t(d.c) * P;
        p.bias = d.has_bias ? in_f32(d.bias) : nullptr;
        p.y = out_f32(d.y);
        p.sy = int64_t(d.k) * P;
        p.M = static_cast<int>(d.k);
        p.N = P;
        p.K = static_cast<int>(d.c);
    } else if constexpr (DIR == BWD) {
        p.a = in_f32(d.weight);
        p.lda = static_cast<int>(d.c);
        p.sa = 0;
        p.b = in_f32(d.y);
        p.ldb = P;
        p.sb = int64_t(d.k) * P;
        p.y = out_f32(d.x);
        p.sy = int64_t(d.c) * d.h * d.w;
        p.M = static_cast<int>(d.c);
        p.N = P;
        p.K = static_cast<int>(d.k);
        p.s2 = (d.stride[0] == 2) ? 1 : 0;
        p.OW = OW;
        p.H = static_cast<int>(d.h);
        p.W = static_cast<int>(d.w);
    } else {
        p.a = in_f32(d.y);
        p.lda = P;
        p.sa = int64_t(d.k) * P;
        p.b = xin;
        p.ldb = P;
        p.sb = int64_t(d.c) * P;
        p.y = out_f32(d.weight);
        p.M = static_cast<int>(d.k);
        p.N = static_cast<int>(d.c);
        p.K = P;
    }
    p.nimg = static_cast<int>(d.n);
    p.P = P;
    p.tiles = static_cast<int>(ceil_div(int64_t{p.K}, int64_t{C::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.N}, int64_t{C::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{p.M}, int64_t{C::BM}));
    p.qn = 1;
    const unsigned zz = (DIR == WRW) ? static_cast<unsigned>(S) : static_cast<unsigned>(p.nimg * S);
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm), zz);
    launch_x(c8n_gemm<C, DIR>, grid, C::T, stream, p);
    if (S > 1) {
        const int nz = (DIR == WRW) ? 1 : p.nimg;
        launch_x(c8n_reduce<DIR>, dim3(grid1_256(size_t(nz) * p.M * p.N)), 256, stream, p, nz);
    }
}

// ---- c8n 3x3 col2im backward data (c:) ------------------------------------------------------

constexpr char kC8nColName[] = "c8n:c:32x64t4x4k16";

bool c8n_col_ws(const hmr_conv_desc &d, int64_t &bytes) {
    const int64_t S = f32_conv_split(d, kC8nColName);
    int64_t cols = 0;
    if (!checked_mul(d.n, int64_t{9}, cols) || !checked_mul(cols, d.c, cols) ||
        !checked_mul(cols, d.oh * d.ow, cols) || !checked_mul(cols, int64_t{4}, cols)) {
        return false;
    }
    const int64_t a_cols = align256(cols);
    if (a_cols < cols) return false;
    if (S <= 1) {
        bytes = a_cols;
        return true;
    }
    int64_t parts = 0;
    if (!checked_mul(cols, S, parts)) return false;
    const int64_t a_parts = align256(parts);
    if (a_parts < parts) return false;
    return checked_add(a_cols, a_parts, bytes);
}

std::string c8n_col_refusal(const hmr_conv_desc &d) {
    std::string why = c8_common_refusal(d);
    if (!why.empty()) return why;
    if (d.kh != 3 || d.kw != 3) return "3x3 kernel only";
    if (d.padding[0] != 1 || d.padding[1] != 1 || d.padding[2] != 1 || d.padding[3] != 1) {
        return "padding must be 1";
    }
    using C = Cfg<32, 64, 4, 4, 16>;
    int64_t M = 0;
    if (!checked_mul(d.c, int64_t{9}, M) || M > INT_MAX) return "M overflows";
    const int64_t P = d.oh * d.ow;
    const int64_t S = f32_conv_split(d, kC8nColName);
    const int64_t tm = ceil_div(M, int64_t{C::BM});
    const int64_t tn = ceil_div(P, int64_t{C::BN});
    int64_t zz = 0;
    if (!checked_mul(d.n, S, zz) || !half_grid_ok(tn, tm, zz, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

void c8n_col_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    using C = Cfg<32, 64, 4, 4, 16>;
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow), P = OH * OW;
    const int S = static_cast<int>(f32_conv_split(d, kC8nColName));
    char *ws = static_cast<char *>(ws_ptr);
    float *dcols = reinterpret_cast<float *>(ws);
    const int64_t cols_b = align256(int64_t(d.n) * 9 * d.c * P * 4);
    C8nParams p{};
    p.S = S;
    p.ws = reinterpret_cast<float *>(ws + cols_b);
    p.a = in_f32(d.weight);
    p.lda = static_cast<int>(9 * d.c);
    p.sa = 0;
    p.b = in_f32(d.y);
    p.ldb = P;
    p.sb = int64_t(d.k) * P;
    p.y = dcols;
    p.sy = int64_t(9) * d.c * P;
    p.M = static_cast<int>(9 * d.c);
    p.N = P;
    p.K = static_cast<int>(d.k);
    p.s2 = 0;
    p.nimg = static_cast<int>(d.n);
    p.P = P;
    p.tiles = static_cast<int>(ceil_div(int64_t{p.K}, int64_t{C::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.N}, int64_t{C::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{p.M}, int64_t{C::BM}));
    p.qn = 1;
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm),
                    static_cast<unsigned>(p.nimg * S));
    launch_x(c8n_gemm<C, BWD>, grid, C::T, stream, p);
    if (S > 1) {
        launch_x(c8n_reduce<BWD>, dim3(grid1_256(size_t(p.nimg) * p.M * p.N)), 256, stream, p,
                 p.nimg);
    }
    const size_t total = size_t(d.n) * d.c * d.h * d.w;
    launch_x(c8n_col2im, dim3(grid1_256(total)), 256, stream, dcols, out_f32(d.x), total,
             static_cast<int>(d.h), static_cast<int>(d.w), OH, OW, static_cast<int>(d.stride[0]));
}

// ---- c8i: 3x3 and 7x7 stride-2 direct implicit-GEMM forward ---------------------------------

struct C8iParams {
    const float *x;
    const float *w;
    const float *bias;
    float *y;
    float *ws;
    int C, H, W, K, OH, OW, P, KR;
    int nimg, S, tn, tm, tiles;
};

__device__ __forceinline__ void c8i_put(const C8iParams &p, int n, int i, int j, const float *v,
                                        int cnt) {
    float *y = p.y + (size_t(n) * p.K + i) * p.P + j;
    float o[4] = {v[0], v[1], v[2], v[3]};
    if (p.bias) {
        const float bv = p.bias[i];
#pragma unroll
        for (int q = 0; q < 4; ++q) o[q] += bv;
    }
    if (cnt == 4) {
        st4_u4(y, o[0], o[1], o[2], o[3]);
    } else {
#pragma unroll
        for (int q = 0; q < 3; ++q)
            if (q < cnt) y[q] = o[q];
    }
}

struct C8iGrp {
    int ih[4], iw[4];
    int nv;
    bool row;
};

template <class C, int KH, bool RW>
__global__ __launch_bounds__(C::T) void c8i_fwd(C8iParams p) {
    constexpr int KW = KH, PAD = KH / 2, RS = KH * KW, ST = 2;
    if (int(blockIdx.x) >= p.tn || int(blockIdx.y) >= p.tm || int(blockIdx.z) >= p.nimg * p.S) {
        return;
    }
    alignas(16) __shared__ float As[C::KB][C::AP];
    alignas(16) __shared__ float Bs[C::KB][C::BP];
    const int t = threadIdx.x, tx = t % C::TX, ty = t / C::TX;
    const int i0 = int(blockIdx.y) * C::BM, j0 = int(blockIdx.x) * C::BN;
    const int n = int(blockIdx.z) / p.S, s = int(blockIdx.z) % p.S;
    const int t0 = static_cast<int>((int64_t(s) * p.tiles) / p.S);
    const int t1 = static_cast<int>((int64_t(s + 1) * p.tiles) / p.S);
    const float *X = p.x + size_t(n) * p.C * p.H * p.W;
    const float *xend = p.x + size_t(p.nimg) * p.C * p.H * p.W;

    C8iGrp g[C::BQ];
#pragma unroll
    for (int q = 0; q < C::BQ; ++q) {
        const int e = t + q * C::T, jj = (e % (C::BN / 4)) * 4;
        const int j = j0 + jj;
        g[q].nv = max(0, min(4, p.P - j));
        const int oh = j / p.OW, ow = j - oh * p.OW;
        g[q].row = RW && g[q].nv == 4 && ow + 3 < p.OW;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int o_h = oh, o_w = ow + u;
            if (o_w >= p.OW) {
                o_h += o_w / p.OW;
                o_w %= p.OW;
            }
            g[q].ih[u] = o_h * ST - PAD;
            g[q].iw[u] = o_w * ST - PAD;
        }
    }

    auto load = [&](Stage<C> &st, int kt) {
        const int kb = kt * C::KB;
        const int kv = min(C::KB, p.KR - kb);
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T, r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
            const int cnt = i0 + r < p.K ? kv - c : 0;
            st.a[q] = ld4(p.w + size_t(i0 + r) * p.KR + kb + c, cnt);
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T, kk = e / (C::BN / 4);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kk < kv) {
                const int k = kb + kk;
                const int c = k / RS, rs = k - c * RS;
                const int r = rs / KW, sx = rs - r * KW;
                const float *xc = X + size_t(c) * p.H * p.W;
                const int ih = g[q].ih[0] + r, iw = g[q].iw[0] + sx;
                bool done = false;
                if constexpr (RW) {
                    if (g[q].row && ih >= 0 && ih < p.H) {
                        const float *xr = xc + size_t(ih) * p.W;
                        const int b0 = max(iw, 0);
                        if (iw >= -PAD && xr + b0 + 8 <= xend) {
                            const f32x4 u0 = ld4_u4(xr + b0);
                            const f32x4 u1 = ld4_u4(xr + b0 + 4);
                            const float ev[8] = {u0[0], u0[1], u0[2], u0[3],
                                                 u1[0], u1[1], u1[2], u1[3]};
                            float o[4];
#pragma unroll
                            for (int k2 = 0; k2 < 4; ++k2) {
                                const int x = iw + 2 * k2;
                                float vv;
                                if (iw >= 0) vv = ev[2 * k2];
                                else if (iw == -1) vv = (k2 == 0) ? 0.0f : ev[2 * k2 - 1];
                                else if (iw == -2) vv = (k2 == 0) ? 0.0f : ev[2 * k2 - 2];
                                else vv = (k2 < 2) ? 0.0f : ev[2 * k2 - 3];
                                o[k2] = (x >= 0 && x < p.W) ? vv : 0.0f;
                            }
                            v = make_float4(o[0], o[1], o[2], o[3]);
                            done = true;
                        }
                    }
                }
                if (!done) {
                    float o[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int y = g[q].ih[u] + r, x = g[q].iw[u] + sx;
                        const bool in = (u < g[q].nv) && y >= 0 && y < p.H && x >= 0 && x < p.W;
                        o[u] = in ? xc[size_t(y) * p.W + x] : 0.0f;
                    }
                    v = make_float4(o[0], o[1], o[2], o[3]);
                }
            }
            st.b[q] = v;
        }
    };

    float acc[C::TM][C::TN] = {};
    Stage<C> st;
    if (t0 < t1) load(st, t0);
    for (int kt = t0; kt < t1; ++kt) {
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T, r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
            As[c][r] = st.a[q].x;
            As[c + 1][r] = st.a[q].y;
            As[c + 2][r] = st.a[q].z;
            As[c + 3][r] = st.a[q].w;
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T, kk = e / (C::BN / 4), jj = (e % (C::BN / 4)) * 4;
            *reinterpret_cast<float4 *>(&Bs[kk][jj]) = st.b[q];
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (kt + 1 < t1) load(st, kt + 1);
        compute<C>(acc, As, Bs, tx, ty);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int hm = 0; hm < C::TM / 4; ++hm) {
#pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
            const int i = i0 + hm * 4 * C::TY + ty * 4 + m4;
            if (i >= p.K) continue;
#pragma unroll
            for (int hn = 0; hn < C::TN / 4; ++hn) {
                const int j = j0 + hn * 4 * C::TX + tx * 4;
                const int cnt = min(4, p.P - j);
                if (cnt <= 0) continue;
                const float v[4] = {acc[hm * 4 + m4][hn * 4], acc[hm * 4 + m4][hn * 4 + 1],
                                    acc[hm * 4 + m4][hn * 4 + 2], acc[hm * 4 + m4][hn * 4 + 3]};
                if (p.S == 1) {
                    c8i_put(p, n, i, j, v, cnt);
                } else {
                    float *w = p.ws + ((size_t(n) * p.S + s) * p.K + i) * p.P + j;
                    if (cnt == 4) {
                        st4_u4(w, v[0], v[1], v[2], v[3]);
                    } else {
#pragma unroll
                        for (int q = 0; q < 3; ++q)
                            if (q < cnt) w[q] = v[q];
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void c8i_reduce(C8iParams p) {
    const size_t plane = size_t(p.K) * p.P;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < size_t(p.nimg) * plane;
         e += size_t(gridDim.x) * 256) {
        const int z = static_cast<int>(e / plane);
        const size_t r = e - size_t(z) * plane;
        const float *w = p.ws + size_t(z) * p.S * plane + r;
        float v = w[0];
        int s = 1;
        for (; s + 8 <= p.S; s += 8) {
            float b[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) b[q] = w[(s + q) * plane];
#pragma unroll
            for (int q = 0; q < 8; ++q) v += b[q];
        }
        for (; s < p.S; ++s) v += w[s * plane];
        const float o[4] = {v, 0.0f, 0.0f, 0.0f};
        c8i_put(p, z, static_cast<int>(r / p.P), static_cast<int>(r % p.P), o, 1);
    }
}

template <class C, bool RW, const char *Name>
std::string c8i_refusal(const hmr_conv_desc &d) {
    std::string why = c8_common_refusal(d);
    if (!why.empty()) return why;
    if (d.stride[0] != 2) return "stride 2 only";
    const bool k3 = d.kh == 3 && d.kw == 3 && d.padding[0] == 1 && d.padding[1] == 1 &&
                    d.padding[2] == 1 && d.padding[3] == 1;
    const bool k7 = d.kh == 7 && d.kw == 7 && d.padding[0] == 3 && d.padding[1] == 3 &&
                    d.padding[2] == 3 && d.padding[3] == 3;
    if (!k3 && !k7) return "3x3 pad 1 or 7x7 pad 3 stride 2 only";
    int64_t KR = 0;
    if (!checked_mul(d.c, d.kh * d.kw, KR) || KR > INT_MAX) return "KR overflows";
    const int64_t P = d.oh * d.ow;
    const int64_t S = f32_conv_split(d, Name);
    const int64_t tm = ceil_div(d.k, int64_t{C::BM});
    const int64_t tn = ceil_div(P, int64_t{C::BN});
    int64_t zz = 0;
    if (!checked_mul(d.n, S, zz) || !half_grid_ok(tn, tm, zz, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    if (!c8_coords_fit_i32(d, (tn * C::BN - 1) / d.ow)) return "input coordinates overflow int32";
    return "";
}

template <const char *Name>
bool c8i_ws(const hmr_conv_desc &d, int64_t &bytes) {
    const int64_t S = f32_conv_split(d, Name);
    if (S <= 1) {
        bytes = 0;
        return true;
    }
    int64_t el = 0;
    if (!checked_mul(d.n, S, el) || !checked_mul(el, d.k, el) ||
        !checked_mul(el, d.oh * d.ow, el) || !checked_mul(el, int64_t{4}, el)) {
        return false;
    }
    bytes = align256(el);
    return bytes >= el;
}

template <class C, bool RW, const char *Name>
void c8i_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    const int S = static_cast<int>(f32_conv_split(d, Name));
    C8iParams p{};
    p.x = in_f32(d.x);
    p.w = in_f32(d.weight);
    p.bias = d.has_bias ? in_f32(d.bias) : nullptr;
    p.y = out_f32(d.y);
    p.ws = out_f32(ws_ptr);
    p.C = static_cast<int>(d.c);
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.K = static_cast<int>(d.k);
    p.OH = static_cast<int>(d.oh);
    p.OW = static_cast<int>(d.ow);
    p.P = p.OH * p.OW;
    p.KR = p.C * static_cast<int>(d.kh * d.kw);
    p.nimg = static_cast<int>(d.n);
    p.S = S;
    p.tiles = static_cast<int>(ceil_div(int64_t{p.KR}, int64_t{C::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.P}, int64_t{C::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{p.K}, int64_t{C::BM}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm),
                    static_cast<unsigned>(p.nimg * S));
    if (d.kh == 3) launch_x(c8i_fwd<C, 3, RW>, grid, C::T, stream, p);
    else launch_x(c8i_fwd<C, 7, RW>, grid, C::T, stream, p);
    if (S > 1) {
        launch_x(c8i_reduce, dim3(grid1_256(size_t(p.nimg) * p.K * p.P)), 256, stream, p);
    }
}

// ---- c8w: 3x3 and 7x7 direct implicit-GEMM weight gradient ----------------------------------

struct C8wParams {
    const float *x;
    const float *dy;
    float *y;
    float *ws;
    int C, H, W, K, OH, OW, P, NR;
    int nimg, S, tn, tm, tiles;
};

template <class C, int KH, int ST>
__global__ __launch_bounds__(C::T) void c8w_gemm(C8wParams p) {
    constexpr int KW = KH, PAD = KH / 2, RS = KH * KW;
    const int bx = int(blockIdx.x), by = int(blockIdx.y), s = int(blockIdx.z);
    if (bx >= p.tn || by >= p.tm || s >= p.S) return;

    alignas(16) __shared__ float As[C::KB][C::AP];
    alignas(16) __shared__ float Bs[C::KB][C::BP];
    const int t = threadIdx.x, tx = t % C::TX, ty = t / C::TX;
    const int i0 = by * C::BM, j0 = bx * C::BN;
    const int64_t nt = int64_t(p.nimg) * p.tiles;
    const int t0 = static_cast<int>((int64_t(s) * nt) / p.S);
    const int t1 = static_cast<int>((int64_t(s + 1) * nt) / p.S);
    const size_t HW = size_t(p.H) * p.W;

    int bc[C::BQ], br[C::BQ], bs[C::BQ];
    bool bj[C::BQ];
#pragma unroll
    for (int q = 0; q < C::BQ; ++q) {
        const int e = t + q * C::T, j = j0 + e / (C::KB / 4);
        bj[q] = j < p.NR;
        const int jc = bj[q] ? j : 0;
        bc[q] = jc / RS;
        const int rs = jc - bc[q] * RS;
        br[q] = rs / KW;
        bs[q] = rs - br[q] * KW;
    }

    auto load = [&](Stage<C> &st, int tt) {
        const int img = tt / p.tiles, kb = (tt - img * p.tiles) * C::KB;
        const int kv = min(C::KB, p.P - kb);
        const float *A = p.dy + size_t(img) * p.K * p.P;
        const float *X = p.x + size_t(img) * p.C * HW;
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T, r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
            const int cnt = i0 + r < p.K ? kv - c : 0;
            st.a[q] = ld4(A + size_t(i0 + r) * p.P + kb + c, cnt);
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T, kk = (e % (C::KB / 4)) * 4;
            const int nv = bj[q] ? kv - kk : 0;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (nv > 0) {
                const int pp = kb + kk;
                const int oh = pp / p.OW, ow = pp - oh * p.OW;
                const float *xc = X + size_t(bc[q]) * HW;
                const int ih = oh * ST - PAD + br[q], iw = ow * ST - PAD + bs[q];
                if (ST == 1 && nv >= 4 && ow + 3 < p.OW && ih >= 0 && ih < p.H && iw >= 0 &&
                    iw + 3 < p.W) {
                    const f32x4 u = ld4_u4(xc + size_t(ih) * p.W + iw);
                    o[0] = u[0];
                    o[1] = u[1];
                    o[2] = u[2];
                    o[3] = u[3];
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u >= nv) break;
                        int ohu = oh, owu = ow + u;
                        if (owu >= p.OW) {
                            ohu += owu / p.OW;
                            owu %= p.OW;
                        }
                        const int y = ohu * ST - PAD + br[q], x = owu * ST - PAD + bs[q];
                        const bool in = y >= 0 && y < p.H && x >= 0 && x < p.W;
                        o[u] = in ? xc[size_t(y) * p.W + x] : 0.0f;
                    }
                }
            }
            st.b[q] = make_float4(o[0], o[1], o[2], o[3]);
        }
    };

    float acc[C::TM][C::TN] = {};
    Stage<C> st;
    if (t0 < t1) load(st, t0);
    for (int tt = t0; tt < t1; ++tt) {
#pragma unroll
        for (int q = 0; q < C::AQ; ++q) {
            const int e = t + q * C::T, r = e / (C::KB / 4), c = (e % (C::KB / 4)) * 4;
            As[c][r] = st.a[q].x;
            As[c + 1][r] = st.a[q].y;
            As[c + 2][r] = st.a[q].z;
            As[c + 3][r] = st.a[q].w;
        }
#pragma unroll
        for (int q = 0; q < C::BQ; ++q) {
            const int e = t + q * C::T, jj = e / (C::KB / 4), kk = (e % (C::KB / 4)) * 4;
            Bs[kk][jj] = st.b[q].x;
            Bs[kk + 1][jj] = st.b[q].y;
            Bs[kk + 2][jj] = st.b[q].z;
            Bs[kk + 3][jj] = st.b[q].w;
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (tt + 1 < t1) load(st, tt + 1);
        compute<C>(acc, As, Bs, tx, ty);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }

#pragma unroll
    for (int hm = 0; hm < C::TM / 4; ++hm) {
#pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
            const int i = i0 + hm * 4 * C::TY + ty * 4 + m4;
            if (i >= p.K) continue;
#pragma unroll
            for (int hn = 0; hn < C::TN / 4; ++hn) {
                const int j = j0 + hn * 4 * C::TX + tx * 4;
                const int cnt = min(4, p.NR - j);
                if (cnt <= 0) continue;
                const float v[4] = {acc[hm * 4 + m4][hn * 4], acc[hm * 4 + m4][hn * 4 + 1],
                                    acc[hm * 4 + m4][hn * 4 + 2], acc[hm * 4 + m4][hn * 4 + 3]};
                float *w =
                    (p.S == 1 ? p.y : p.ws + size_t(s) * p.K * p.NR) + size_t(i) * p.NR + j;
                if (cnt == 4) {
                    st4_u4(w, v[0], v[1], v[2], v[3]);
                } else {
#pragma unroll
                    for (int q = 0; q < 3; ++q)
                        if (q < cnt) w[q] = v[q];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void c8w_reduce(C8wParams p) {
    const size_t plane = size_t(p.K) * p.NR;
    for (size_t e = size_t(blockIdx.x) * 256 + threadIdx.x; e < plane;
         e += size_t(gridDim.x) * 256) {
        const float *w = p.ws + e;
        float v = w[0];
        int s = 1;
        for (; s + 8 <= p.S; s += 8) {
            float b[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) b[q] = w[(s + q) * plane];
#pragma unroll
            for (int q = 0; q < 8; ++q) v += b[q];
        }
        for (; s < p.S; ++s) v += w[s * plane];
        p.y[e] = v;
    }
}

template <class C, const char *Name>
std::string c8w_refusal(const hmr_conv_desc &d) {
    std::string why = c8_common_refusal(d);
    if (!why.empty()) return why;
    const bool k3 = d.kh == 3 && d.kw == 3 && d.padding[0] == 1 && d.padding[1] == 1 &&
                    d.padding[2] == 1 && d.padding[3] == 1;
    const bool k7 = d.kh == 7 && d.kw == 7 && d.stride[0] == 2 && d.padding[0] == 3 &&
                    d.padding[1] == 3 && d.padding[2] == 3 && d.padding[3] == 3;
    if (!k3 && !k7) return "3x3 pad 1 stride 1/2 or 7x7 pad 3 stride 2 only";
    int64_t NR = 0;
    if (!checked_mul(d.c, d.kh * d.kw, NR) || NR > INT_MAX) return "NR overflows";
    const int64_t P = d.oh * d.ow;
    const int64_t tiles = ceil_div(P, int64_t{C::KB});
    int64_t nt = 0;
    if (!checked_mul(d.n, tiles, nt) || nt > INT_MAX) return "tile count overflows";
    const int64_t S = f32_conv_split(d, Name);
    const int64_t tm = ceil_div(d.k, int64_t{C::BM});
    const int64_t tn = ceil_div(NR, int64_t{C::BN});
    if (!half_grid_ok(tn, tm, S, C::T)) return "grid exceeds HIP launch limits";
    if (!c8_coords_fit_i32(d, d.oh - 1)) return "input coordinates overflow int32";
    return "";
}

template <const char *Name>
bool c8w_ws(const hmr_conv_desc &d, int64_t &bytes) {
    const int64_t S = f32_conv_split(d, Name);
    if (S <= 1) {
        bytes = 0;
        return true;
    }
    int64_t el = 0;
    if (!checked_mul(S, d.k, el) || !checked_mul(el, d.c, el) ||
        !checked_mul(el, d.kh * d.kw, el) || !checked_mul(el, int64_t{4}, el)) {
        return false;
    }
    bytes = align256(el);
    return bytes >= el;
}

template <class C, const char *Name>
void c8w_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    const int S = static_cast<int>(f32_conv_split(d, Name));
    C8wParams p{};
    p.x = in_f32(d.x);
    p.dy = in_f32(d.y);
    p.y = out_f32(d.weight);
    p.ws = out_f32(ws_ptr);
    p.C = static_cast<int>(d.c);
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.K = static_cast<int>(d.k);
    p.OH = static_cast<int>(d.oh);
    p.OW = static_cast<int>(d.ow);
    p.P = p.OH * p.OW;
    p.NR = p.C * static_cast<int>(d.kh * d.kw);
    p.nimg = static_cast<int>(d.n);
    p.S = S;
    p.tiles = static_cast<int>(ceil_div(int64_t{p.P}, int64_t{C::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{p.NR}, int64_t{C::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{p.K}, int64_t{C::BM}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm),
                    static_cast<unsigned>(S));
    if (d.kh == 3 && d.stride[0] == 1) launch_x(c8w_gemm<C, 3, 1>, grid, C::T, stream, p);
    else if (d.kh == 3) launch_x(c8w_gemm<C, 3, 2>, grid, C::T, stream, p);
    else launch_x(c8w_gemm<C, 7, 2>, grid, C::T, stream, p);
    if (S > 1) {
        launch_x(c8w_reduce, dim3(grid1_256(size_t(p.K) * p.NR)), 256, stream, p);
    }
}

// Path names (external-linkage-free constexpr char arrays for template non-type arguments).
constexpr char kC8nF32x64[] = "c8n:f:32x64t4x4k16";
constexpr char kC8nF64x64t4[] = "c8n:f:64x64t4x4k16";
constexpr char kC8nF64x64t8[] = "c8n:f:64x64t8x8k16";
constexpr char kC8nF128x64t8x4[] = "c8n:f:128x64t8x4k16";
constexpr char kC8nF128x64k8[] = "c8n:f:128x64t8x8k8";
constexpr char kC8nF128x128[] = "c8n:f:128x128t8x8k16";

constexpr char kC8nB32x64[] = "c8n:b:32x64t4x4k16";
constexpr char kC8nB64x64t4[] = "c8n:b:64x64t4x4k16";
constexpr char kC8nB64x64t8[] = "c8n:b:64x64t8x8k16";
constexpr char kC8nB128x64t8x4[] = "c8n:b:128x64t8x4k16";
constexpr char kC8nB128x128[] = "c8n:b:128x128t8x8k16";

constexpr char kC8nW32x64[] = "c8n:w:32x64t4x4k16";
constexpr char kC8nW64x64t4[] = "c8n:w:64x64t4x4k16";
constexpr char kC8nW64x64t8[] = "c8n:w:64x64t8x8k16";
constexpr char kC8nW128x64t8x4[] = "c8n:w:128x64t8x4k16";

constexpr char kC8iF64x64[] = "c8i:f:64x64t4x4k16";
constexpr char kC8iF64x64W[] = "c8i:f:64x64t4x4k16.W";
constexpr char kC8iF64x128W[] = "c8i:f:64x128t8x8k16.W";
constexpr char kC8iF128x64W[] = "c8i:f:128x64t8x8k16.W";

constexpr char kC8w64x64t4[] = "c8w:w:64x64t4x4k16";
constexpr char kC8w64x64t8[] = "c8w:w:64x64t8x8k16";
constexpr char kC8w128x64t8x4[] = "c8w:w:128x64t8x4k16";
constexpr char kC8w128x128[] = "c8w:w:128x128t8x8k16";

using C32x64 = Cfg<32, 64, 4, 4, 16>;
using C64x64t4 = Cfg<64, 64, 4, 4, 16>;
using C64x64t8 = Cfg<64, 64, 8, 8, 16>;
using C128x64t8x4 = Cfg<128, 64, 8, 4, 16>;
using C128x64k8 = Cfg<128, 64, 8, 8, 8>;
using C128x64t8x8 = Cfg<128, 64, 8, 8, 16>;
using C64x128t8x8 = Cfg<64, 128, 8, 8, 16>;
using C128x128 = Cfg<128, 128, 8, 8, 16>;

#define C8N_PATH(NAME, CFG, DIR_ENUM, HDIR)                                           \
    HalfConvPath {                                                                    \
        NAME, HDIR, &c8n_1x1_refusal<CFG, DIR_ENUM, NAME>, &c8n_1x1_ws<DIR_ENUM, NAME>, \
            &c8n_1x1_launch<CFG, DIR_ENUM, NAME>                                      \
    }
#define C8I_PATH(NAME, CFG, RW)                                                       \
    HalfConvPath {                                                                    \
        NAME, HMR_CONV_FORWARD, &c8i_refusal<CFG, RW, NAME>, &c8i_ws<NAME>,           \
            &c8i_launch<CFG, RW, NAME>                                                \
    }
#define C8W_PATH(NAME, CFG)                                                           \
    HalfConvPath {                                                                    \
        NAME, HMR_CONV_BACKWARD_WEIGHT, &c8w_refusal<CFG, NAME>, &c8w_ws<NAME>,       \
            &c8w_launch<CFG, NAME>                                                    \
    }

}  // namespace

const HalfConvPath *f32_direct_paths() {
    static const HalfConvPath table[] = {
        // c8n 1x1 fwd (6)
        C8N_PATH(kC8nF32x64, C32x64, FWD, HMR_CONV_FORWARD),
        C8N_PATH(kC8nF64x64t4, C64x64t4, FWD, HMR_CONV_FORWARD),
        C8N_PATH(kC8nF64x64t8, C64x64t8, FWD, HMR_CONV_FORWARD),
        C8N_PATH(kC8nF128x64t8x4, C128x64t8x4, FWD, HMR_CONV_FORWARD),
        C8N_PATH(kC8nF128x64k8, C128x64k8, FWD, HMR_CONV_FORWARD),
        C8N_PATH(kC8nF128x128, C128x128, FWD, HMR_CONV_FORWARD),
        // c8n 1x1 bwd (5)
        C8N_PATH(kC8nB32x64, C32x64, BWD, HMR_CONV_BACKWARD_DATA),
        C8N_PATH(kC8nB64x64t4, C64x64t4, BWD, HMR_CONV_BACKWARD_DATA),
        C8N_PATH(kC8nB64x64t8, C64x64t8, BWD, HMR_CONV_BACKWARD_DATA),
        C8N_PATH(kC8nB128x64t8x4, C128x64t8x4, BWD, HMR_CONV_BACKWARD_DATA),
        C8N_PATH(kC8nB128x128, C128x128, BWD, HMR_CONV_BACKWARD_DATA),
        // c8n 3x3 col2im bwd (1)
        {kC8nColName, HMR_CONV_BACKWARD_DATA, &c8n_col_refusal, &c8n_col_ws, &c8n_col_launch},
        // c8n 1x1 wrw (4)
        C8N_PATH(kC8nW32x64, C32x64, WRW, HMR_CONV_BACKWARD_WEIGHT),
        C8N_PATH(kC8nW64x64t4, C64x64t4, WRW, HMR_CONV_BACKWARD_WEIGHT),
        C8N_PATH(kC8nW64x64t8, C64x64t8, WRW, HMR_CONV_BACKWARD_WEIGHT),
        C8N_PATH(kC8nW128x64t8x4, C128x64t8x4, WRW, HMR_CONV_BACKWARD_WEIGHT),
        // c8i 3x3 / 7x7 stride-2 fwd (4)
        C8I_PATH(kC8iF64x64, C64x64t4, false),
        C8I_PATH(kC8iF64x64W, C64x64t4, true),
        C8I_PATH(kC8iF64x128W, C64x128t8x8, true),
        C8I_PATH(kC8iF128x64W, C128x64t8x8, true),
        // c8w 3x3 / 7x7 wrw (4)
        C8W_PATH(kC8w64x64t4, C64x64t4),
        C8W_PATH(kC8w64x64t8, C64x64t8),
        C8W_PATH(kC8w128x64t8x4, C128x64t8x4),
        C8W_PATH(kC8w128x128, C128x128),
    };
    static_assert(sizeof(table) / sizeof(table[0]) == kF32DirectPaths, "f32 direct path count");
    return table;
}

#undef C8N_PATH
#undef C8I_PATH
#undef C8W_PATH

}  // namespace hmr
