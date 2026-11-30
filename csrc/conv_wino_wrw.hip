// F32 Winograd convolution paths of the weight gradient and the small-batch multi-dispatch
// paths (M4 step 10). Ported from rocm-exp conv/k3fw.hip (the stateless "/r" F(2, 3) weight
// gradient, K remainder R3d and K9b-0) and conv/c8n.hip's x: (the stride-2 polyphase input
// gradient, K3e) and z: (the F(2, 3) weight gradient, K3f), whose batched GEMM is
// csrc/conv_c8n.hpp's.
//
// 4 paths (F32, groups 1, 3 x 3, padding 1 on every side, dilation 1):
//   k3fw:z:{k32c32t8, k64c32t8}   stride 1 weight gradient, split S at run time ("/r")
//   c8n:x:32x64t4x4k16            stride 2 input gradient
//   c8n:z:64x64t4x4k16            stride 1 weight gradient, split S at run time
//
// The weight gradient by F(2, 3): per 2 x 2 dY tile t, Y_t = A dY_t A^T (16 values); per 4 x 4
// input patch, V_t = B^T d_t B; M[q][k][c] = sum over the tiles of Y[q][k][t] V[q][c][t];
// dW = G^T M G. A split of the tiles writes each part to its own slice of the workspace (an
// empty part zeros) and the reduction adds the slices in split order: no atomics, the same bits
// in every process. A non-finite dW element is recomputed by the direct sum (n, oy, ox order,
// the padding a real term: 0 * Inf = NaN).
//
// c8n x: four dispatches: the weight transform (with one flag per block of whether a weight is
// not finite), the dY transform, the 25 GEMMs, and the output transform, which recomputes every
// output by the direct sum (over the existing terms only) when a flag is set, and otherwise the
// non-finite ones.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

#include "conv_c8n.hpp"
#include "conv_wino.hpp"

namespace hmr {
namespace {

using conv_c8::C8nParams;
using conv_c8::c8n_gemm;
using conv_c8::c8n_reduce;
using conv_c8::Cfg;
using conv_c8::FWD;
using conv_c8::WRW;

using conv_wino::WinoDiv;
using conv_wino::grid1_256;
using conv_wino::in_f32;
using conv_wino::kWinoFlags;
using conv_wino::make_wino_div;
using conv_wino::out_f32;
using conv_wino::plane_bytes;
using conv_wino::w_win;
using conv_wino::w_win5b;
using conv_wino::w_wout5b;
using conv_wino::w_wwo;
using conv_wino::w_wwt5b;
using conv_wino::w_wyt;
using conv_wino::wino_common_refusal;
using conv_wino::wino_div;
using conv_wino::wrw_dy_transform;
using conv_wino::wrw_output;
using conv_wino::wrw_x_transform;

// ---- k3fw /r: stateless split F(2, 3) weight gradient -------------------------------------

struct K3fwParams {
    const float *x;
    const float *dy;
    float *dw;
    float *M;  // workspace [S][16][K][C]
    int N, C, K, H, W, th, tw, T, S;
    WinoDiv div_tpi, div_tw, div_C;
};

// A block owns BK output channels x BC input channels and the tiles [s T / S, (s + 1) T / S) of
// split s = blockIdx.z. Per chunk of BT tiles the dY tiles and input patches are transformed into
// LDS and thread (q, kr, cr) accumulates its BK / KR x BC / CR part of M[q]. Without a split the
// block then runs the output transform of its (k, c) block; with one, k3fw_reduce does.
template <int BK, int BC, int BT, int KR, int CR>
__global__ __launch_bounds__(16 * KR * CR) void k3fw_kernel(K3fwParams p) {
    constexpr int kT = 16 * KR * CR, TK = BK / KR, TC = BC / CR;
    constexpr int KP = BK + 4, CP = BC + 4;
    constexpr int NY = (BK * BT + kT - 1) / kT, NX = (BC * BT + kT - 1) / kT;
    static_assert(BK % KR == 0 && BC % CR == 0, "k3fw tiles");
    static_assert(kT % BT == 0, "threads divide tile chunk for shared tile index");
    static_assert(TK % 4 == 0 && TC % 4 == 0 && KP % 4 == 0 && CP % 4 == 0, "float4 LDS reads");
    static_assert(16 * BT * (KP + CP) * 4 <= 65536, "k3fw LDS");
    const int c0 = blockIdx.x * BC, k0 = blockIdx.y * BK, s = blockIdx.z;
    if (c0 >= p.C || k0 >= p.K || s >= p.S) return;  // blocks padded along x
    __shared__ __attribute__((aligned(16))) float Ys[16][BT][KP];
    __shared__ __attribute__((aligned(16))) float Vs[16][BT][CP];
    const int t = threadIdx.x, q = t / (KR * CR), kr = (t % (KR * CR)) / CR, cr = t % CR;
    const int tpi = p.th * p.tw;
    const int tb = int((int64_t(s) * p.T) / p.S), te = int((int64_t(s + 1) * p.T) / p.S);
    const int tl = t % BT;
    float acc[TK][TC] = {};
    float yreg[NY][4], xreg[NX][16];
    auto load = [&](int t0) {
        // Because kT % BT == 0, every NY / NX iteration of thread t addresses the same tile
        // tg = t0 + (t % BT), so one FastDiv pair replaces 4 software divisions per step.
        const int tg = t0 + tl;
        const bool tok = tg < te;
        const int n = tok ? wino_div(tg, p.div_tpi) : 0;
        const int r = tok ? tg - n * tpi : 0;
        const int ty = tok ? wino_div(r, p.div_tw) : 0;
        const int tx = tok ? r - ty * p.tw : 0;
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int e = t + i * kT, kk = e / BT, k = k0 + kk;
            const bool ok = e < BK * BT && tok && k < p.K;
            const float *yc = p.dy + (size_t(n) * p.K + (ok ? k : 0)) * p.H * p.W;
#pragma unroll
            for (int a = 0; a < 2; ++a) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int oy = 2 * ty + a, ox = 2 * tx + b;
                    yreg[i][a * 2 + b] =
                        ok && oy < p.H && ox < p.W ? yc[size_t(oy) * p.W + ox] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int e = t + i * kT, cc = e / BT, c = c0 + cc;
            const bool ok = e < BC * BT && tok && c < p.C;
            const float *xc = p.x + (size_t(n) * p.C + (ok ? c : 0)) * p.H * p.W;
#pragma unroll
            for (int a = 0; a < 4; ++a) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int yy = 2 * ty - 1 + a, xx = 2 * tx - 1 + b;
                    xreg[i][a * 4 + b] = ok && yy >= 0 && yy < p.H && xx >= 0 && xx < p.W
                                             ? xc[size_t(yy) * p.W + xx]
                                             : 0.0f;
                }
            }
        }
    };
    if (tb < te) load(tb);
    for (int t0 = tb; t0 < te; t0 += BT) {
#pragma unroll
        for (int i = 0; i < NY; ++i) {
            const int e = t + i * kT;
            if (e < BK * BT) wrw_dy_transform(yreg[i], &Ys[0][0][0] + (e % BT) * KP + e / BT, BT * KP);
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int e = t + i * kT;
            if (e < BC * BT) wrw_x_transform(xreg[i], &Vs[0][0][0] + (e % BT) * CP + e / BT, BT * CP);
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        if (t0 + BT < te) load(t0 + BT);
#pragma unroll
        for (int tl = 0; tl < BT; ++tl) {
            alignas(16) float av[TK];
            alignas(16) float bv[TC];
#pragma unroll
            for (int i = 0; i < TK; i += 4) {
                *reinterpret_cast<float4 *>(&av[i]) =
                    *reinterpret_cast<const float4 *>(&Ys[q][tl][kr * TK + i]);
            }
#pragma unroll
            for (int j = 0; j < TC; j += 4) {
                *reinterpret_cast<float4 *>(&bv[j]) =
                    *reinterpret_cast<const float4 *>(&Vs[q][tl][cr * TC + j]);
            }
#pragma unroll
            for (int i = 0; i < TK; ++i) {
#pragma unroll
                for (int j = 0; j < TC; ++j) acc[i][j] = __builtin_fmaf(av[i], bv[j], acc[i][j]);
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
    }
    // Every split writes all of its slice (an empty one zeros).
    const size_t KC = size_t(p.K) * p.C;
    float *slice = p.M + size_t(s) * 16 * KC;
#pragma unroll
    for (int i = 0; i < TK; ++i) {
        const int k = k0 + kr * TK + i;
        if (k >= p.K) continue;
#pragma unroll
        for (int j = 0; j < TC; ++j) {
            const int c = c0 + cr * TC + j;
            if (c >= p.C) continue;
            slice[size_t(q) * KC + size_t(k) * p.C + c] = acc[i][j];
        }
    }
    if (p.S == 1) {
        // The block's own M (written by its threads above) through global memory.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        for (int e = t; e < BK * BC; e += kT) {
            const int k = k0 + e / BC, c = c0 + e % BC;
            if (k >= p.K || c >= p.C) continue;
            float m[4][4];
#pragma unroll
            for (int qq = 0; qq < 16; ++qq) m[qq / 4][qq % 4] = p.M[size_t(qq) * KC + size_t(k) * p.C + c];
            wrw_output(m, p.x, p.dy, p.dw, p.N, k, c, p.C, p.K, p.H, p.W);
        }
    }
}

// The splits' slices added in split order, then the output transform.
__global__ __launch_bounds__(256) void k3fw_reduce(K3fwParams p) {
    const size_t KC = size_t(p.K) * p.C;
    const size_t e = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (e >= KC) return;  // blocks padded along x
    const int k = wino_div(int(e), p.div_C), c = int(e) - k * p.C;
    float m[4][4] = {};
    for (int s = 0; s < p.S; ++s) {
        const size_t base = size_t(s) * 16 * KC + e;
#pragma unroll
        for (int qq = 0; qq < 16; ++qq) m[qq / 4][qq % 4] += p.M[base + size_t(qq) * KC];
    }
    wrw_output(m, p.x, p.dy, p.dw, p.N, k, c, p.C, p.K, p.H, p.W);
}

// ---- host side ------------------------------------------------------------------------------

// The F(2, 3) weight gradient's tiles: 2 x 2 dY outputs per tile.
int64_t wrw_tiles(const hmr_conv_desc &d) {
    return d.n * ceil_div(d.h, int64_t{2}) * ceil_div(d.w, int64_t{2});  // below the element count
}

// k3fw: the split (the rules' "/sS" for the descriptions they choose this path for, else 1).
template <const char *Name>
int64_t k3fw_split(const hmr_conv_desc &d) {
    return std::max<int64_t>(1, wino_conv_split(d, Name));
}

template <int BK, int BC, int KR, int CR, const char *Name>
std::string k3fw_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 1);
    if (!why.empty()) return why;
    // R189: k3fw_kernel steps t0 += BT (8) while t0 < te <= T in int32; keep T <= INT_MAX - 8
    // so the loop increment can never overflow signed int32.
    if (wrw_tiles(d) > INT_MAX - 8) return "tile count overflows int32";
    const int64_t S = k3fw_split<Name>(d);
    if (!half_grid_ok(ceil_div(d.c, int64_t{BC}), ceil_div(d.k, int64_t{BK}), S, 16 * KR * CR)) {
        return "grid exceeds HIP launch limits";
    }
    if (S > 1 && !half_grid_ok(ceil_div(d.k * d.c, int64_t{256}), 1, 1, 256)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <const char *Name>
bool k3fw_ws(const hmr_conv_desc &d, int64_t &bytes) {
    return plane_bytes(d.k * d.c, 16, k3fw_split<Name>(d), bytes);
}

template <int BK, int BC, int KR, int CR, const char *Name>
void k3fw_launch(const hmr_conv_desc &d, void *ws, hipStream_t stream) {
    K3fwParams p{};
    p.x = in_f32(d.x);
    p.dy = in_f32(d.y);
    p.dw = out_f32(d.weight);
    p.M = out_f32(ws);
    p.N = static_cast<int>(d.n);
    p.C = static_cast<int>(d.c);
    p.K = static_cast<int>(d.k);
    p.H = static_cast<int>(d.h);
    p.W = static_cast<int>(d.w);
    p.th = static_cast<int>(ceil_div(d.h, int64_t{2}));
    p.tw = static_cast<int>(ceil_div(d.w, int64_t{2}));
    p.T = static_cast<int>(wrw_tiles(d));
    p.S = static_cast<int>(k3fw_split<Name>(d));
    p.div_tpi = make_wino_div(p.th * p.tw);
    p.div_tw = make_wino_div(p.tw);
    p.div_C = make_wino_div(p.C);
    const dim3 grid(static_cast<unsigned>(ceil_div(d.c, int64_t{BC})),
                    static_cast<unsigned>(ceil_div(d.k, int64_t{BK})), static_cast<unsigned>(p.S));
    launch_x(k3fw_kernel<BK, BC, 8, KR, CR>, grid, 16 * KR * CR, stream, p);
    if (p.S > 1) {
        launch_x(k3fw_reduce, dim3(static_cast<unsigned>(ceil_div(d.k * d.c, int64_t{256}))), 256,
                 stream, p);
    }
}

// c8n z: workspace [Y 16 K T][V 16 C T][M 16 K C][parts 16 S K C if S > 1].
struct WrwLayout {
    int64_t y, v, m, part, total;
};
bool wrw_layout(const hmr_conv_desc &d, int64_t S, WrwLayout &l) {
    const int64_t T = wrw_tiles(d);
    if (!plane_bytes(d.k, T, 16, l.y) || !plane_bytes(d.c, T, 16, l.v) || !plane_bytes(d.k, d.c, 16, l.m)) {
        return false;
    }
    l.part = 0;
    if (S > 1 && !plane_bytes(d.k * d.c, S, 16, l.part)) return false;
    return checked_add(l.y, l.v, l.total) && checked_add(l.total, l.m, l.total) &&
           checked_add(l.total, l.part, l.total);
}

template <const char *Name>
int64_t c8nz_split(const hmr_conv_desc &d) {
    return std::max<int64_t>(1, wino_conv_split(d, Name));
}

using C8nZ = Cfg<64, 64, 4, 4, 16>;
using C8nX = Cfg<32, 64, 4, 4, 16>;

template <const char *Name>
std::string c8nz_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 1);
    if (!why.empty()) return why;
    const int64_t S = c8nz_split<Name>(d);
    int64_t zz = 0;
    if (!checked_mul(int64_t{16}, S, zz) ||
        !half_grid_ok(ceil_div(d.c, int64_t{C8nZ::BN}), ceil_div(d.k, int64_t{C8nZ::BM}), zz, C8nZ::T)) {
        return "grid exceeds HIP launch limits";
    }
    WrwLayout l{};
    if (!wrw_layout(d, S, l)) return "workspace size overflows";
    return "";
}

template <const char *Name>
bool c8nz_ws(const hmr_conv_desc &d, int64_t &bytes) {
    WrwLayout l{};
    if (!wrw_layout(d, c8nz_split<Name>(d), l)) return false;
    bytes = l.total;
    return true;
}

template <const char *Name>
void c8nz_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    const int S = static_cast<int>(c8nz_split<Name>(d));
    WrwLayout l{};
    wrw_layout(d, S, l);
    char *ws = static_cast<char *>(ws_ptr);
    float *Yb = reinterpret_cast<float *>(ws);
    float *Vb = reinterpret_cast<float *>(ws + l.y);
    float *Mb = reinterpret_cast<float *>(ws + l.y + l.v);
    float *part = reinterpret_cast<float *>(ws + l.y + l.v + l.m);
    const int H = static_cast<int>(d.h), W = static_cast<int>(d.w);
    const int th = static_cast<int>(ceil_div(d.h, int64_t{2}));
    const int tw = static_cast<int>(ceil_div(d.w, int64_t{2}));
    const int T = static_cast<int>(wrw_tiles(d));
    const int K = static_cast<int>(d.k), C = static_cast<int>(d.c), N = static_cast<int>(d.n);
    const WinoDiv div_T = make_wino_div(T);
    const WinoDiv div_tpi = make_wino_div(th * tw);
    const WinoDiv div_tw = make_wino_div(tw);
    launch_x(w_wyt, dim3(grid1_256(size_t(K) * T)), 256, stream, in_f32(d.y), Yb, K, H, W, th,
             tw, T, div_T, div_tpi, div_tw);
    launch_x(w_win, dim3(grid1_256(size_t(C) * T)), 256, stream, in_f32(d.x), Vb, C, H, W, th,
             tw, T, div_T, div_tpi, div_tw);
    C8nParams p{};
    p.S = S;
    p.a = Yb;
    p.lda = T;
    p.sa = 0;
    p.b = Vb;
    p.ldb = T;
    p.sb = 0;
    p.bias = nullptr;
    p.y = Mb;
    p.ws = part;
    p.M = K;
    p.N = C;
    p.K = T;
    p.nimg = 1;
    p.qn = 16;
    p.qa = int64_t{K} * T;
    p.qb = int64_t{C} * T;
    p.tiles = static_cast<int>(ceil_div(int64_t{T}, int64_t{C8nZ::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{C}, int64_t{C8nZ::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{K}, int64_t{C8nZ::BM}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm),
                    static_cast<unsigned>(16 * S));
    launch_x(c8n_gemm<C8nZ, WRW>, grid, C8nZ::T, stream, p);
    if (S > 1) {
        launch_x(c8n_reduce<WRW>, dim3(grid1_256(size_t(16) * K * C)), 256, stream, p, 16);
    }
    launch_x(w_wwo, dim3(grid1_256(size_t(K) * C)), 256, stream, Mb, in_f32(d.x), in_f32(d.y),
             out_f32(d.weight), N, K, C, H, W, make_wino_div(C));
}

// c8n x: workspace [U 25 K C][V 25 K T][M 25 C T][flags].
struct XLayout {
    int64_t u, v, m, flags, total, T;
};
bool x_layout(const hmr_conv_desc &d, XLayout &l) {
    l.T = d.n * ceil_div(d.h, int64_t{4}) * ceil_div(d.w, int64_t{4});
    if (!plane_bytes(d.k, d.c, 25, l.u) || !plane_bytes(d.k, l.T, 25, l.v) ||
        !plane_bytes(d.c, l.T, 25, l.m)) {
        return false;
    }
    l.flags = align256(kWinoFlags * 4);
    return l.T < INT_MAX && checked_add(l.u, l.v, l.total) && checked_add(l.total, l.m, l.total) &&
           checked_add(l.total, l.flags, l.total);
}

std::string c8nx_refusal(const hmr_conv_desc &d) {
    std::string why = wino_common_refusal(d, 2);
    if (!why.empty()) return why;
    XLayout l{};
    if (!x_layout(d, l)) return "workspace size overflows";
    if (!half_grid_ok(ceil_div(l.T, int64_t{C8nX::BN}), ceil_div(d.c, int64_t{C8nX::BM}), 25, C8nX::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

bool c8nx_ws(const hmr_conv_desc &d, int64_t &bytes) {
    XLayout l{};
    if (!x_layout(d, l)) return false;
    bytes = l.total;
    return true;
}

void c8nx_launch(const hmr_conv_desc &d, void *ws_ptr, hipStream_t stream) {
    XLayout l{};
    x_layout(d, l);
    char *ws = static_cast<char *>(ws_ptr);
    float *U = reinterpret_cast<float *>(ws);
    float *Vb = reinterpret_cast<float *>(ws + l.u);
    float *Mb = reinterpret_cast<float *>(ws + l.u + l.v);
    int *flags = reinterpret_cast<int *>(ws + l.u + l.v + l.m);
    const int H = static_cast<int>(d.h), W = static_cast<int>(d.w);
    const int OH = static_cast<int>(d.oh), OW = static_cast<int>(d.ow);
    const int th = static_cast<int>(ceil_div(d.h, int64_t{4}));
    const int tw = static_cast<int>(ceil_div(d.w, int64_t{4}));
    const int T = static_cast<int>(l.T);
    const int Ci = static_cast<int>(d.k), Co = static_cast<int>(d.c);
    const WinoDiv div_T = make_wino_div(T);
    const WinoDiv div_tpi = make_wino_div(th * tw);
    const WinoDiv div_tw = make_wino_div(tw);
    launch_x(w_wwt5b, dim3(kWinoFlags), 256, stream, in_f32(d.weight), U, flags, Co, Ci);
    launch_x(w_win5b, dim3(grid1_256(size_t(Ci) * T)), 256, stream, in_f32(d.y), Vb, Ci, OH, OW,
             th, tw, T, div_T, div_tpi, div_tw);
    C8nParams p{};
    p.S = 1;
    p.a = U;
    p.lda = Ci;
    p.sa = int64_t{Co} * Ci;
    p.b = Vb;
    p.ldb = T;
    p.sb = int64_t{Ci} * T;
    p.bias = nullptr;
    p.y = Mb;
    p.sy = int64_t{Co} * T;
    p.M = Co;
    p.N = T;
    p.K = Ci;
    p.P = T;
    p.nimg = 25;
    p.tiles = static_cast<int>(ceil_div(int64_t{Ci}, int64_t{C8nX::KB}));
    p.tn = static_cast<int>(ceil_div(int64_t{T}, int64_t{C8nX::BN}));
    p.tm = static_cast<int>(ceil_div(int64_t{Co}, int64_t{C8nX::BM}));
    const dim3 grid(static_cast<unsigned>(p.tn), static_cast<unsigned>(p.tm), 25);
    launch_x(c8n_gemm<C8nX, FWD>, grid, C8nX::T, stream, p);
    launch_x(w_wout5b, dim3(grid1_256(size_t(Co) * T)), 256, stream, Mb, flags, in_f32(d.y),
             in_f32(d.weight), out_f32(d.x), Co, Ci, H, W, OH, OW, th, tw, T, div_T, div_tpi,
             div_tw);
}

constexpr char kK3fw32[] = "k3fw:z:k32c32t8";
constexpr char kK3fw64[] = "k3fw:z:k64c32t8";
constexpr char kC8nZ[] = "c8n:z:64x64t4x4k16";

}  // namespace

const HalfConvPath *wino_wrw_paths() {
    static const HalfConvPath table[] = {
        // k3fw stateless "/r": KR = CR = 4 (256 threads) and KR = 8, CR = 4 (512), BT = 8.
        {kK3fw32, HMR_CONV_BACKWARD_WEIGHT, &k3fw_refusal<32, 32, 4, 4, kK3fw32>, &k3fw_ws<kK3fw32>,
         &k3fw_launch<32, 32, 4, 4, kK3fw32>},
        {kK3fw64, HMR_CONV_BACKWARD_WEIGHT, &k3fw_refusal<64, 32, 8, 4, kK3fw64>, &k3fw_ws<kK3fw64>,
         &k3fw_launch<64, 32, 8, 4, kK3fw64>},
        {"c8n:x:32x64t4x4k16", HMR_CONV_BACKWARD_DATA, &c8nx_refusal, &c8nx_ws, &c8nx_launch},
        {kC8nZ, HMR_CONV_BACKWARD_WEIGHT, &c8nz_refusal<kC8nZ>, &c8nz_ws<kC8nZ>,
         &c8nz_launch<kC8nZ>},
    };
    static_assert(sizeof(table) / sizeof(table[0]) == kWinoWrwPaths, "Winograd wrw path count");
    return table;
}

}  // namespace hmr
