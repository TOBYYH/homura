// C3: forward convolution through an internal NHWC copy of the input (PLAN.md section 6, C3
// sub-plan). The caller's tensors stay NCHW / OIHW / NCHW; every call:
//   1. prep (one dispatch): W -> W'[K_out][KH][KW][C] (C2's reorder; not for 1 x 1) and
//      X[N][C][H][W] -> X'[N][Hx][Wx][C] in the workspace. 1 x 1 stride S: X' holds only the
//      sampled pixels (Hx = OH, Wx = OW), so the convolution is a stride-1 GEMM.
//   2. the convolution: GEMM M = K_out, N = OH*OW per image (grid.z; IP: all images), K =
//      KH*KW*C in (r, t, c) order, C % 32 == 0 so a K tile is 32 channels of one tap. A B unit
//      is one output pixel's 8 consecutive channels: one 16-byte load that is half a B fragment
//      as it is (no transpose, no selects; any OW, stride 2 reads no extra elements). Padding
//      per pixel and tap: the whole vector is valid or reads zero through an out-of-range
//      buffer offset (the zeros are real terms, 0 * inf = NaN).
//   3. split > 1: the fixed-order F32 reduce (C2's).
// The output is written as NCHW directly (columns = pixels, contiguous within an image): a lane
// holds 8 consecutive columns of one row, one 16-byte store.
// The fragment scheme, LDS layout, block order, PF 1 and write-back rules are C2's.
#pragma once
#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c3k {

constexpr unsigned OOB = kHalfOob;  // element offset past any buffer range: loads read zero

__device__ __forceinline__ wmma_u8 ld8(rsrc_t r, unsigned off) {
    return __builtin_bit_cast(wmma_u8, __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0));
}

// --- prep ---------------------------------------------------------------------------------

struct PrepP {
    int K, C, H, W;   // input
    int Hd, Wd;       // destination pixel grid (H x W, or OH x OW for 1 x 1)
    int Hx, Wx;       // X' row count and width
    int SS, P;        // source sampling stride (1 x 1: the stride; else 1), padding
    int nimg;
    int nrb;          // reorder blocks (K, or 0)
    int nct, npt;     // transpose tiles: 32 channels x 64 destination pixels
    unsigned nx;      // X elements
};

// One block: 256 threads. Blocks [0, nrb): reorder W row k (C2's 16-byte version). Then the
// transpose tiles (img, channel tile, pixel tile).
template <int KHW>
__global__ __launch_bounds__(256) void c3_prep(const u16* __restrict__ W, u16* __restrict__ Wr, const u16* __restrict__ X,
                                               u16* __restrict__ Xn, PrepP q) {
    __shared__ u32x4 s4[1024];
    int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b < q.nrb) {
        const u16* s = reinterpret_cast<const u16*>(s4);
        const unsigned n8 = unsigned(q.C) * KHW / 8, c8 = unsigned(q.C) / 8;
        const u32x4* src = reinterpret_cast<const u32x4*>(W) + size_t(b) * n8;
        u32x4* dst = reinterpret_cast<u32x4*>(Wr) + size_t(b) * n8;
        u32x4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned i = tid + 256u * j;
            if (i < n8) v[j] = src[i];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned i = tid + 256u * j;
            if (i < n8) s4[i] = v[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned i = tid + 256u * j;
            if (i < n8) {
                const unsigned rt = i / c8, c = (i - rt * c8) * 8;
                u32x4 o;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    o[e] = unsigned(s[(c + 2 * e) * KHW + rt]) | unsigned(s[(c + 2 * e + 1) * KHW + rt]) << 16;
                dst[i] = o;
            }
        }
        return;
    }
    b -= q.nrb;
    const int ntt = q.nimg * q.nct * q.npt;
    if (b < ntt) {
        u16 (*s)[66] = reinterpret_cast<u16 (*)[66]>(s4);  // [32][66]
        const int img = b / (q.nct * q.npt), rem = b - img * q.nct * q.npt;
        const int ct = rem / q.npt, pt = rem - ct * q.npt;
        const int hwd = q.Hd * q.Wd;
        const rsrc_t rx = rsrc(X, q.nx);
        {
            // Load: 32 channels x 8 groups of 8 destination pixels.
            const int cl = tid / 8, pg = tid % 8, c = ct * 32 + cl, p0 = pt * 64 + pg * 8;
            u16 L[8];
            const size_t plane = (size_t(img) * q.C + c) * q.H * q.W;
            const unsigned off = c < q.C ? unsigned(plane + p0) : OOB;
            if (q.SS == 1 && (off == OOB || off + 8 <= q.nx)) {
                const u32x4 t = __builtin_amdgcn_raw_buffer_load_b128(rx, int(2 * off), 0, 0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    L[2 * j] = u16(t[j]);
                    L[2 * j + 1] = u16(t[j] >> 16);
                }
            } else if (q.SS == 1) {
                // The vector would cross the end of X: the dword holding the last element would
                // read zero (as C2's END), so element by element.
#pragma unroll
                for (int e = 0; e < 8; ++e) L[e] = u16(__builtin_amdgcn_raw_buffer_load_b16(rx, int(2 * (off + e)), 0, 0));
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int p = p0 + e, hd = p / q.Wd, wd = p - hd * q.Wd;
                    const unsigned off = c < q.C && p < hwd ? unsigned(plane + size_t(hd * q.SS) * q.W + wd * q.SS) : OOB;
                    L[e] = u16(__builtin_amdgcn_raw_buffer_load_b16(rx, int(2 * off), 0, 0));
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) s[cl][pg * 8 + e] = L[e];
        }
        __syncthreads();
        {
            // Store: 64 pixels x 4 groups of 8 channels, 16 bytes each.
            const int pl = tid / 4, cg = tid % 4, c = ct * 32 + cg * 8;
            int p = pt * 64 + pl;
            if (p < hwd && c < q.C) {
                const int hd = p / q.Wd, wd = p - hd * q.Wd;
                const size_t pix = (size_t(img) * q.Hx + hd + q.P) * q.Wx + wd + q.P;
                u32x4 o;
#pragma unroll
                for (int e = 0; e < 4; ++e) o[e] = unsigned(s[cg * 8 + 2 * e][pl]) | unsigned(s[cg * 8 + 2 * e + 1][pl]) << 16;
                *reinterpret_cast<u32x4*>(Xn + pix * q.C + c) = o;
            }
        }
        return;
    }
}

// --- convolution --------------------------------------------------------------------------

// Tile configuration: wave tile MR*16 x GW*16, WM x WN waves; S split-K; PF 1 register
// prefetch; IP images in the GEMM N axis. KS (C4a): K tiles of 32 rows per
// barrier pair (the K step is 32 KS; LDS and prefetch registers KS times).
template <int MR_, int GW_, int WM_, int WN_, int S_ = 1, int PF_ = 1, bool IP_ = false, int KS_ = 1>
struct Cfg {
    static constexpr int MR = MR_, GW = GW_, WM = WM_, WN = WN_, S = S_, PF = PF_, KS = KS_;
    static constexpr bool IP = IP_;
    static constexpr int NR = GW, BM = WM * MR * 16, BN = WN * GW * 16, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static constexpr int BU = BN * 4, AU = 2 * MF * 32;
    static constexpr int BPT = (BU + T - 1) / T, APT = (AU + T - 1) / T;
};
template <int KH_, int S_, int P_>
struct Geo {
    static constexpr int KH = KH_, KW = KH_, S = S_, P = P_, KHW = KH_ * KH_;
};

struct Prob {
    int M, N, K, C;
    int H, W;        // the convolution's input grid (1 x 1: OH x OW)
    int Hx, Wx;      // X' grid
    int OW;
    unsigned hwo;    // OH*OW
    int nimg;
    unsigned na, nx; // A, X' elements
};

template <class C, class G, int I, bool BIAS>
__device__ __forceinline__ void c3_item(const u16* __restrict__ A, const u16* __restrict__ Xn, u16* __restrict__ Y,
                                        const u16* __restrict__ bias, float* __restrict__ ws, const Prob& p, int bx,
                                        int by, int bz, int nbn, int nbm) {
    __shared__ wmma_u8 Af[2 * C::KS][C::MF][32], Bf[2 * C::KS][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int L = by * nbn + bx;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    const int z = C::IP ? 0 : int(bz / C::S);
    const int split = C::S > 1 ? int(bz % C::S) : 0;
    const int M = p.M, N = p.N, K = p.K, Cc = p.C;
    const rsrc_t ra = rsrc(A, p.na), rb = rsrc(Xn, p.nx);

    // B units: u = j * 4 + o (column j of the tile, channel octet o of the K tile). Per unit:
    // the X' offset of its pixel at tap (0, 0) and channel 8 o (may be negative before the
    // tap offset is added), and the valid taps (bit r * KW + t).
    int pb[C::BPT];
    unsigned msk[C::BPT];
#pragma unroll
    for (int q = 0; q < C::BPT; ++q) {
        const int u = tid + q * C::T, j = u / 4, o = u % 4;
        unsigned jc = j0 + j;
        const bool in = jc < unsigned(N) && (C::BU % C::T == 0 || u < C::BU);
        int im = z;
        if constexpr (C::IP) {
            im = int(jc / p.hwo);
            jc -= unsigned(im) * p.hwo;
        }
        const int oh = int(jc / unsigned(p.OW)), ow = int(jc) - oh * p.OW;
        unsigned m = 0;
        const int ih0 = oh * G::S - G::P, iw0 = ow * G::S - G::P;
        pb[q] = ((im * p.Hx + ih0) * p.Wx + iw0) * Cc + o * 8;
#pragma unroll
        for (int r = 0; r < G::KH; ++r)
#pragma unroll
            for (int tt = 0; tt < G::KW; ++tt) {
                const int ih = ih0 + r, iw = iw0 + tt;
                bool v = unsigned(ih) < unsigned(p.H) && unsigned(iw) < unsigned(p.W);
                m |= (in && v ? 1u : 0u) << (r * G::KW + tt);
            }
        msk[q] = m;
    }
    typename WmmaOp<I>::Acc acc[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::zero();

    auto compute = [&]() {
#pragma unroll
        for (int kt = 0; kt < 2 * C::KS; ++kt) {
            wmma_u8 fa[C::MR], fb[C::NR];
#pragma unroll
            for (int r = 0; r < C::MR; ++r) fa[r] = Af[kt][wm * C::MR + r][t];
#pragma unroll
            for (int n = 0; n < C::NR; ++n) fb[n] = Bf[kt][wn * C::NR + n][t];
#pragma unroll
            for (int r = 0; r < C::MR; ++r)
#pragma unroll
                for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::run(fb[n], fa[r], acc[r][n]);
        }
    };
    // K tiles ti = tap * nct + channel tile; split s takes [s * tps, (s + 1) * tps).
    const int nct = Cc / 32, nt = G::KHW * nct;
    int tb = 0, te = nt;
    if constexpr (C::S > 1) {
        const int tps = (nt + C::S - 1) / C::S;
        tb = min(nt, split * tps);
        te = min(nt, tb + tps);
    }
    // fetch(ti): the K tiles ti .. ti + KS - 1; tiles from te on read zeros (A and B OOB).
    wmma_u8 rbv[C::KS][C::BPT], rav[C::KS][C::APT];
    auto fetch = [&](int ti0) {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            const int ti = ti0 + ks;
            const bool live = C::KS == 1 || ti < te;
            const int rt = ti / nct, ct = ti - rt * nct;
            const int r = rt / G::KW, tt = rt - r * G::KW;
            const int dt = (r * p.Wx + tt) * Cc + ct * 32;
            const int bit = r * G::KW + tt;
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    rbv[ks][q] = ld8(rb, live && (msk[q] >> bit) & 1u ? unsigned(pb[q] + dt) : OOB);
                }
            }
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) {
                    const int t32 = u % 32, kt = (u / 32) % 2, ra_ = u / 64;
                    rav[ks][q] = ld8(ra, live ? (i0 + ra_ * 16 + t32 % 16) * unsigned(K) + ti * 32 + kt * 16 + (t32 / 16) * 8 : OOB);
                }
            }
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int j = u / 4, o = u % 4;
                    Bf[2 * ks + o / 2][j / 16][(o % 2) * 16 + j % 16] = rbv[ks][q];
                }
            }
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) Af[2 * ks + (u / 32) % 2][u / 64][u % 32] = rav[ks][q];
            }
        }
    };
    if (tb < te) {
        fetch(tb);
        for (int ti = tb; ti < te; ti += C::KS) {
            stage();
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if constexpr (C::PF == 1) {
                if (ti + C::KS < te) fetch(ti + C::KS);
                compute();
            } else {
                compute();
                if (ti + C::KS < te) fetch(ti + C::KS);
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }

    // Write-back. Column c of the GEMM: image (IP: c / hwo, else z) and pixel; a lane holds the
    // 8 consecutive columns cg0 + g*8 + e of row i.
    const unsigned hw = p.hwo;
    if constexpr (C::S > 1) {
        const size_t plane = size_t(p.nimg) * M * hw;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
            if (i >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned c = cg0 + e, im = unsigned(z);
                    if (c >= unsigned(N)) continue;
                    if constexpr (C::IP) {
                        im = c / hw;
                        c -= im * hw;
                    }
                    ws[split * plane + (size_t(im) * M + i) * hw + c] = acc[r][gq][e];
                }
            }
        }
        return;
    }
    wmma_u8 d[C::MR][C::GW];
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
        const float bv = BIAS && i < unsigned(M) ? to_f32<I>(bias[i]) : 0.0f;
#pragma unroll
        for (int gq = 0; gq < C::GW; ++gq) {
            wmma_f8 v = acc[r][gq];
            if constexpr (BIAS) {
                v += bv;
            }
            d[r][gq] = WmmaOp<I>::out(v);
        }
    }
    u16* Yz = Y + size_t(z) * M * hw;
    const bool edge = C::IP || i0 + C::BM > unsigned(M) || j0 + C::BN > unsigned(N);
    if (!edge) {
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq)
                *reinterpret_cast<wmma_u8a*>(Yz + size_t(i) * hw + j0 + (wn * C::NR + gq) * 16 + g * 8) = d[r][gq];
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
        if (i >= unsigned(M)) continue;
#pragma unroll
        for (int gq = 0; gq < C::GW; ++gq) {
            const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
            if (cg0 >= unsigned(N)) continue;
            unsigned c = cg0;
            u16* Yi = Yz;
            if constexpr (C::IP) {
                const unsigned im = c / hw;
                c -= im * hw;
                Yi = Y + size_t(im) * M * hw;
            }
            if (cg0 + 8 <= unsigned(N) && c + 8 <= hw) {
                *reinterpret_cast<wmma_u8a*>(Yi + size_t(i) * hw + c) = d[r][gq];
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned ce = cg0 + e;
                    if (ce >= unsigned(N)) continue;
                    u16* Ye = Yz;  // per image: the column is the pixel
                    if constexpr (C::IP) {
                        const unsigned im = ce / hw;
                        ce -= im * hw;
                        Ye = Y + size_t(im) * M * hw;
                    }
                    Ye[size_t(i) * hw + ce] = d[r][gq][e];
                }
            }
        }
    }
}

template <class C, class G, int I, bool BIAS>
__global__ __launch_bounds__(C::T) void c3(const u16* __restrict__ A, const u16* __restrict__ Xn, u16* __restrict__ Y,
                                           const u16* __restrict__ bias, float* __restrict__ ws, Prob p) {
    c3_item<C, G, I, BIAS>(A, Xn, Y, bias, ws, p, int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), int(gridDim.x),
                           int(gridDim.y));
}

template <int S, int I, bool BIAS>
__global__ __launch_bounds__(256) void c3_reduce(const float* __restrict__ ws, const u16* __restrict__ bias,
                                                 u16* __restrict__ Y, int M, unsigned hw, size_t plane, size_t n) {
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        float v = ws[t];
#pragma unroll
        for (int s = 1; s < S; ++s) v += ws[s * plane + t];
        const unsigned i = unsigned(t / hw % M);
        if constexpr (BIAS) {
            v += to_f32<I>(bias[i]);
        }
        Y[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

}  // namespace c3k
}  // namespace
}  // namespace hmr
