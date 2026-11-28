// C5: backward data (dX) through internal NHWC copies (PLAN.md section 6, C5 sub-plan). The
// caller's dY (NCHW) and W (OIHW) stay as they are; dX is written NCHW. Every call:
//   1. prep (one dispatch):
//      - W [K][C][KH][KW] -> A [C][KH][KW][K] (a transpose of W viewed as [K][C*KH*KW]), so a
//        row c of the GEMM has K_out contiguous per tap;
//      - dY [N][K][OH*OW] -> dY' [N][OH*OW][K];
//      - 3 x 3: per input channel c a 9-bit mask of the taps (r * KW + s) that hold a
//        non-finite W[k][c][r][s] for some k (the missing-term repair below).
//   2. the convolution: GEMM M = C, K = taps * K_out, N = the pixels of one residue class of
//      dX (images in N with IP). The class (a, b) = (ih mod S, iw mod S) has the taps r = r0 +
//      S*qr, r0 = (a + P) mod S (likewise s): for those, oh = (ih + P - r) / S = i + dr0 - qr
//      is an integer for every pixel (i, j) = ((ih - a) / S, (iw - b) / S) of the class; the
//      other taps have no terms there and are not computed (no zero insertion). Stride 1 is
//      one class with all taps; 1 x 1 stride 2 has one class with a tap and three without (their
//      pixels are written as 0). The classes run in one dispatch, the one with the most taps
//      first. A K tile is 32 channels of dY' at one tap; a B unit is one pixel's 8 consecutive
//      channels (C3's 16-byte load). A dY position outside [0, OH) x [0, OW) is read as zero.
//   3. missing terms (PLAN C series constraint 2): such a term does not exist, but the zero read
//      takes part in the WMMA; zero times a non-finite weight would give NaN where the contract
//      has no term. Where the mask of row c meets the class taps whose dY position is outside
//      for the element, the element is recomputed exactly in F32 (VALU, existing terms only).
//      Finite weights: one mask load per row and no recompute.
//   4. split > 1: F32 partial sums in dX layout, the fixed-order reduce (which also repairs).
#pragma once

#include <type_traits>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c5k {

constexpr unsigned OOB = kHalfOob;  // element offset past any buffer range: loads read zero

__device__ __forceinline__ wmma_u8 ld8(rsrc_t r, unsigned off) {
    return __builtin_bit_cast(wmma_u8, __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0));
}

template <int I>
__device__ __forceinline__ bool nonfinite(u16 u) {
    constexpr unsigned e = I == F32_F16 ? 0x7c00u : 0x7f80u;
    return (u & e) == e;
}

// --- prep ---------------------------------------------------------------------------------

struct PrepP {
    int K, C, KHW;
    int OH, OW;          // dY grid
    int nimg;
    int nwc, nwp;        // W transpose tiles: K / 32 channel tiles x (C*KHW) / 64 pixel tiles
    int nyc, nyp;        // dY transpose tiles per image
    int nmb;             // mask blocks (8 input channels each), 0 for 1 x 1
    unsigned nw, ny;     // W, dY elements
};

// Transpose tile (ct, pt) of one plane src[nch][npix] (elements from sbase) into
// dst[npix][nch]: 32 channels x 64 pixels through LDS, 16-byte stores (C3's transpose).
__device__ __forceinline__ void ttile(rsrc_t rs, unsigned nsrc, size_t sbase, u16* __restrict__ dst, int nch, int npix,
                                      int ct, int pt, u16 (*s)[66], int tid) {
    {
        const int cl = tid / 8, pg = tid % 8, c = ct * 32 + cl, p0 = pt * 64 + pg * 8;
        u16 L[8];
        const unsigned off = c < nch ? unsigned(sbase + size_t(c) * npix + p0) : OOB;
        if (off == OOB || off + 8 <= nsrc) {
            const u32x4 t = __builtin_amdgcn_raw_buffer_load_b128(rs, int(2 * off), 0, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                L[2 * j] = u16(t[j]);
                L[2 * j + 1] = u16(t[j] >> 16);
            }
        } else {
            // The vector would cross the end of the buffer: element by element.
#pragma unroll
            for (int e = 0; e < 8; ++e) L[e] = u16(__builtin_amdgcn_raw_buffer_load_b16(rs, int(2 * (off + e)), 0, 0));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s[cl][pg * 8 + e] = L[e];
    }
    __syncthreads();
    {
        const int pl = tid / 4, cg = tid % 4, c = ct * 32 + cg * 8;
        int p = pt * 64 + pl;
        if (p < npix && c < nch) {
            u32x4 o;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] = unsigned(s[cg * 8 + 2 * e][pl]) | unsigned(s[cg * 8 + 2 * e + 1][pl]) << 16;
            *reinterpret_cast<u32x4*>(dst + size_t(p) * nch + c) = o;
        }
    }
}

// One block: 256 threads. Blocks: the W transpose tiles, the dY transpose tiles (image, channel
// tile, pixel tile), the mask blocks.
template <int I, int KHW>
__global__ __launch_bounds__(256) void c5_prep(const u16* __restrict__ W, u16* __restrict__ A, const u16* __restrict__ dY,
                                               u16* __restrict__ dYn, u16* __restrict__ wmask, PrepP q) {
    __shared__ u16 s[32][66];
    int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nwt = q.nwc * q.nwp;
    if (b < nwt) {
        const int ct = b / q.nwp, pt = b - ct * q.nwp;
        ttile(rsrc(W, q.nw), q.nw, 0, A, q.K, q.C * KHW, ct, pt, s, tid);
        return;
    }
    b -= nwt;
    const int nyt = q.nimg * q.nyc * q.nyp;
    if (b < nyt) {
        const int img = b / (q.nyc * q.nyp), rem = b - img * q.nyc * q.nyp;
        const int ct = rem / q.nyp, pt = rem - ct * q.nyp;
        const int ohw = q.OH * q.OW;
        ttile(rsrc(dY, q.ny), q.ny, size_t(img) * q.K * ohw, dYn + size_t(img) * ohw * q.K, q.K, ohw, ct, pt, s, tid);
        return;
    }
    if constexpr (KHW > 1) {
        b -= nyt;
        if (b >= q.nmb) return;
        // Mask block: input channels c0 .. c0 + 7. Per k, W[k][c0 .. c0 + 7][taps] is 8 * KHW
        // contiguous elements = KHW 16-byte vectors (aligned: (k*C + c0) * KHW * 2 bytes is a
        // multiple of 16 * KHW). Each thread ORs the non-finite bits of its vectors into a
        // 72-bit word (position ci * KHW + tap); the block ORs the words (shuffles, then LDS).
        static_assert(KHW == 9, "mask blocks: 3 x 3");
        const int c0 = b * 8;
        unsigned m[3] = {0, 0, 0};  // positions 0-31, 32-63, 64-71
        const unsigned nv = unsigned(q.K) * KHW;
        for (unsigned i = tid; i < nv; i += 256) {
            const unsigned k = i / KHW, j = i - k * KHW;
            const u32x4 v = *reinterpret_cast<const u32x4*>(W + (size_t(k) * q.C + c0) * KHW + j * 8);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned h = (v[e / 2] >> (16 * (e % 2))) & 0xffffu;
                const unsigned pos = j * 8 + e;
                const unsigned bit = nonfinite<I>(u16(h)) ? 1u : 0u;
                m[pos / 32] |= bit << (pos % 32);
            }
        }
        __shared__ unsigned red[8][3];
#pragma unroll
        for (int x = 0; x < 3; ++x)
#pragma unroll
            for (int d = 16; d >= 1; d /= 2) m[x] |= unsigned(__shfl_xor(int(m[x]), d, 32));
        if (tid % 32 == 0)
#pragma unroll
            for (int x = 0; x < 3; ++x) red[tid / 32][x] = m[x];
        __syncthreads();
        if (tid < 8) {
            unsigned all[3] = {0, 0, 0};
#pragma unroll
            for (int w = 0; w < 8; ++w)
#pragma unroll
                for (int x = 0; x < 3; ++x) all[x] |= red[w][x];
            unsigned v = 0;
#pragma unroll
            for (int t = 0; t < KHW; ++t) {
                const unsigned pos = unsigned(tid) * KHW + t;
                v |= ((all[pos / 32] >> (pos % 32)) & 1u) << t;
            }
            wmask[c0 + tid] = u16(v);
        }
    }
}

// --- convolution --------------------------------------------------------------------------

// Tile configuration: wave tile MR*16 x GW*16, WM x WN waves; S split-K; PF 1 register
// prefetch; IP images in the GEMM N axis; KS K tiles of 32 per barrier pair (C4a); PR (stride
// 2) the column classes b = 0, 1 in one block with padded class rows (C5c).
template <int MR_, int GW_, int WM_, int WN_, int S_ = 1, int PF_ = 1, bool IP_ = false, int KS_ = 1, bool PR_ = false>
struct Cfg {
    static constexpr int MR = MR_, GW = GW_, WM = WM_, WN = WN_, S = S_, PF = PF_, KS = KS_;
    static constexpr bool IP = IP_, PR = PR_;
    static constexpr int NR = GW, BM = WM * MR * 16, BN = WN * GW * 16, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static constexpr int BU = BN * 4, AU = 2 * MF * 32;
    static constexpr int BPT = (BU + T - 1) / T, APT = (AU + T - 1) / T;
};
// Geometry: kernel KH x KH, stride S, padding P; NCL = S*S residue classes.
template <int KH_, int S_, int P_>
struct Geo {
    static constexpr int KH = KH_, KW = KH_, S = S_, P = P_, KHW = KH_ * KH_, NCL = S_ * S_;
};

struct Prob {
    int M, K;        // C rows; K_out (dY' channels)
    int H, W;        // dX grid
    int OH, OW;      // dY grid
    int nimg;        // images of the call (IP: in N)
    int imgs;        // images computed
    unsigned na, ny; // A, dY' elements
};

// The residue class q (taps-first order) of a dimension: a, r0, number of taps, dr0.
template <class G>
struct Cls {
    int a, r0, n, d0;
    __device__ __forceinline__ explicit Cls(int q) {
        a = ((q - G::P) % G::S + G::S) % G::S;
        r0 = (a + G::P) % G::S;
        n = r0 < G::KH ? (G::KH - r0 + G::S - 1) / G::S : 0;
        d0 = (a + G::P - r0) / G::S;
    }
};

// dX[img][c][ih][iw] from the definition (existing terms only), F32: the repair of an element
// whose missing terms meet non-finite weights.
template <class G, int I>
__device__ float exact_dx(const u16* __restrict__ A, const u16* __restrict__ dYn, const Prob& p, int c, int img, int ih,
                          int iw) {
    float acc = 0.0f;
    for (int r = 0; r < G::KH; ++r) {
        const int nh = ih + G::P - r;
        if (nh < 0 || nh % G::S) continue;
        const int oh = nh / G::S;
        if (oh >= p.OH) continue;
        for (int s = 0; s < G::KW; ++s) {
            const int nw = iw + G::P - s;
            if (nw < 0 || nw % G::S) continue;
            const int ow = nw / G::S;
            if (ow >= p.OW) continue;
            const u16* a = A + (size_t(c) * G::KHW + r * G::KW + s) * p.K;
            const u16* y = dYn + ((size_t(img) * p.OH + oh) * p.OW + ow) * p.K;
            for (int k = 0; k < p.K; ++k) acc += to_f32<I>(a[k]) * to_f32<I>(y[k]);
        }
    }
    return acc;
}

// Taps (bit r * KW + s) of the GEMM of (ih, iw)'s class whose dY position is outside.
template <class G>
__device__ __forceinline__ unsigned missing_taps(const Prob& p, int ih, int iw) {
    unsigned m = 0;
#pragma unroll
    for (int r = 0; r < G::KH; ++r) {
        const int nh = ih + G::P - r;
        if ((nh % G::S + G::S) % G::S) continue;
        const bool oh_out = nh < 0 || nh / G::S >= p.OH;
#pragma unroll
        for (int s = 0; s < G::KW; ++s) {
            const int nw = iw + G::P - s;
            if ((nw % G::S + G::S) % G::S) continue;
            const bool ow_out = nw < 0 || nw / G::S >= p.OW;
            if (oh_out || ow_out) m |= 1u << (r * G::KW + s);
        }
    }
    return m;
}

template <class C, class G, int I>
__global__ __launch_bounds__(C::T) void c5(const u16* __restrict__ A, const u16* __restrict__ dYn, u16* __restrict__ Y,
                                           const u16* __restrict__ wmask, float* __restrict__ ws, Prob p) {
    __shared__ wmma_u8 Af[2 * C::KS][C::MF][32], Bf[2 * C::KS][C::NF][32];
    // PR (stride 2): one block computes the column classes b = 0 and 1 of one row class in two
    // passes (two accumulator sets); the class rows are padded to Wr = a multiple of 8 columns,
    // so a lane's 8 columns lie in one dX row and the two passes interleave into 16-byte stores.
    constexpr bool PR = C::PR && G::S == 2;
    constexpr int NP = PR ? 2 : 1;
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int nbn = gridDim.x, nbm = gridDim.y, L = blockIdx.y * nbn + blockIdx.x;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    // z = ((class * images) + image) * S + split; the class with the most taps first. PR: the
    // class is the row class only.
    const int split = C::S > 1 ? int(blockIdx.z % C::S) : 0;
    const int zr = int(blockIdx.z / C::S);
    const int nzi = C::IP ? 1 : p.imgs;
    const int q = zr / nzi, z = C::IP ? 0 : zr - q * nzi;
    const Cls<G> ch(PR ? q : q / G::S);
    // Column class of pass ps (PR: b = ps).
    auto colq = [&](int ps) { return PR ? (ps + G::P) % G::S : q % G::S; };
    const int Hc = (p.H - ch.a + G::S - 1) / G::S;
    const int Wc0 = (p.W - Cls<G>(colq(0)).a + G::S - 1) / G::S;
    const int Wr = PR ? (Wc0 + 7) / 8 * 8 : Wc0;  // column index pitch of a class row
    const unsigned hwc = unsigned(Hc * Wr);
    const int N = C::IP ? p.imgs * int(hwc) : int(hwc);
    if (j0 >= unsigned(N) || i0 >= unsigned(p.M)) return;
    const int M = p.M, K = p.K;
    const rsrc_t ra = rsrc(A, p.na), rb = rsrc(dYn, p.ny);

    typename WmmaOp<I>::Acc acc[NP][C::MR][C::NR];
#pragma unroll
    for (int ps = 0; ps < NP; ++ps) {
        const Cls<G> cw(colq(ps));
        const int Wc = (p.W - cw.a + G::S - 1) / G::S;
        // B units: u = j * 4 + o (column j of the tile, channel octet o of the K tile). Per
        // unit: the dY' offset of (img, i, j) and channel 8 o, and the class taps with dY inside
        // (bit tq).
        int pb[C::BPT];
        unsigned msk[C::BPT];
#pragma unroll
        for (int qq = 0; qq < C::BPT; ++qq) {
            const int u = tid + qq * C::T, j = u / 4, o = u % 4;
            unsigned jc = j0 + j;
            bool in = jc < unsigned(N) && (C::BU % C::T == 0 || u < C::BU);
            int im = z;
            if constexpr (C::IP) {
                im = int(jc / hwc);
                jc -= unsigned(im) * hwc;
            }
            const int i = int(jc / unsigned(Wr)), jj = int(jc) - i * Wr;
            in = in && jj < Wc;
            pb[qq] = ((im * p.OH + i) * p.OW + jj) * K + o * 8;
            unsigned m = 0;
            for (int qr = 0; qr < ch.n; ++qr)
                for (int qs = 0; qs < cw.n; ++qs) {
                    const int oh = i + ch.d0 - qr, ow = jj + cw.d0 - qs;
                    const bool v = unsigned(oh) < unsigned(p.OH) && unsigned(ow) < unsigned(p.OW);
                    m |= (in && v ? 1u : 0u) << (qr * cw.n + qs);
                }
            msk[qq] = m;
        }
#pragma unroll
        for (int r = 0; r < C::MR; ++r)
#pragma unroll
            for (int n = 0; n < C::NR; ++n) acc[ps][r][n] = WmmaOp<I>::zero();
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
                    for (int n = 0; n < C::NR; ++n) acc[ps][r][n] = WmmaOp<I>::run(fb[n], fa[r], acc[ps][r][n]);
            }
        };
        // K tiles ti = tap * nct + channel tile; split s takes [s * tps, (s + 1) * tps).
        const int ntap = ch.n * cw.n, nct = K / 32, nt = ntap * nct;
        int tb = 0, te = nt;
        if constexpr (C::S > 1) {
            const int tps = (nt + C::S - 1) / C::S;
            tb = min(nt, split * tps);
            te = min(nt, tb + tps);
        }
        wmma_u8 rbv[C::KS][C::BPT], rav[C::KS][C::APT];
        auto fetch = [&](int ti0) {
#pragma unroll
            for (int ks = 0; ks < C::KS; ++ks) {
                const int ti = ti0 + ks;
                const bool live = C::KS == 1 || ti < te;
                const int tq = ti / nct, ct = ti - tq * nct;
                const int qr = tq / cw.n, qs = tq - qr * cw.n;
                const int dt = ((ch.d0 - qr) * p.OW + (cw.d0 - qs)) * K + ct * 32;
                int r = ch.r0 + G::S * qr, s = cw.r0 + G::S * qs;
                const unsigned acol = unsigned(r * G::KW + s) * unsigned(K) + unsigned(ct * 32);
#pragma unroll
                for (int qq = 0; qq < C::BPT; ++qq) {
                    const int u = tid + qq * C::T;
                    if (C::BU % C::T == 0 || u < C::BU)
                        rbv[ks][qq] = ld8(rb, live && (msk[qq] >> tq) & 1u ? unsigned(pb[qq] + dt) : OOB);
                }
#pragma unroll
                for (int qq = 0; qq < C::APT; ++qq) {
                    const int u = tid + qq * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const int t32 = u % 32, kt = (u / 32) % 2, ra_ = u / 64;
                        const unsigned row = i0 + ra_ * 16 + t32 % 16;
                        rav[ks][qq] = ld8(ra, live && row < unsigned(M)
                                                  ? row * unsigned(G::KHW * K) + acol + kt * 16 + (t32 / 16) * 8
                                                  : OOB);
                    }
                }
            }
        };
        auto stage = [&]() {
#pragma unroll
            for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
                for (int qq = 0; qq < C::BPT; ++qq) {
                    const int u = tid + qq * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const int j = u / 4, o = u % 4;
                        Bf[2 * ks + o / 2][j / 16][(o % 2) * 16 + j % 16] = rbv[ks][qq];
                    }
                }
#pragma unroll
                for (int qq = 0; qq < C::APT; ++qq) {
                    const int u = tid + qq * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) Af[2 * ks + (u / 32) % 2][u / 64][u % 32] = rav[ks][qq];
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
    }
    // Write-back. Column jc of pass ps: image (IP: jc / hwc, else z), class pixel (i, j) ->
    // (ih, iw) = (S i + a, S j + b); j >= Wc (PR padding, the narrower b = 1 class) is no pixel.
    // A lane holds the 8 consecutive columns cg0 + g*8 + e of row c.
    const unsigned hw = unsigned(p.H * p.W);
    auto pixel = [&](int ps, unsigned jc, int& im, int& ih, int& iw) -> bool {
        const Cls<G> cw(colq(ps));
        im = z;
        if constexpr (C::IP) {
            im = int(jc / hwc);
            jc -= unsigned(im) * hwc;
        }
        const int i = int(jc / unsigned(Wr)), jj = int(jc) - i * Wr;
        ih = G::S * i + ch.a;
        iw = G::S * jj + cw.a;
        return iw < p.W;
    };
    if constexpr (C::S > 1) {
        const size_t plane = size_t(p.nimg) * M * hw;
#pragma unroll
        for (int ps = 0; ps < NP; ++ps)
#pragma unroll
            for (int r = 0; r < C::MR; ++r) {
                const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
                if (c >= unsigned(M)) continue;
#pragma unroll
                for (int gq = 0; gq < C::GW; ++gq) {
                    const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const unsigned jc = cg0 + e;
                        if (jc >= unsigned(N)) continue;
                        int im, ih, iw;
                        if (!pixel(ps, jc, im, ih, iw)) continue;
                        ws[split * plane + (size_t(im) * M + c) * hw + unsigned(ih) * p.W + iw] = acc[ps][r][gq][e];
                    }
                }
            }
        return;
    }
    // Missing-term repair: rows whose mask is non-zero (some non-finite weight).
    unsigned rmask[C::MR];
    bool any = false;
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
        rmask[r] = G::KHW > 1 && c < unsigned(M) ? wmask[c] : 0u;
        any |= rmask[r] != 0;
    }
    wmma_u8 d[NP][C::MR][C::GW];
#pragma unroll
    for (int ps = 0; ps < NP; ++ps)
#pragma unroll
        for (int r = 0; r < C::MR; ++r)
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                wmma_f8 v = acc[ps][r][gq];
                if (any && rmask[r]) {
                    const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
                    const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
                    for (int e = 0; e < 8; ++e) {
                        if (cg0 + e >= unsigned(N)) continue;
                        int im, ih, iw;
                        if (!pixel(ps, cg0 + e, im, ih, iw)) continue;
                        if (rmask[r] & missing_taps<G>(p, ih, iw)) v[e] = exact_dx<G, I>(A, dYn, p, int(c), im, ih, iw);
                    }
                }
                d[ps][r][gq] = WmmaOp<I>::out(v);
            }
    if constexpr (G::S == 1) {
        // One class = the image: the column is the pixel, 8 consecutive columns are contiguous
        // within an image (C3's write-back).
        u16* Yz = Y + size_t(z) * M * hw;
        const bool edge = C::IP || i0 + C::BM > unsigned(M) || j0 + C::BN > unsigned(N);
        if (!edge) {
#pragma unroll
            for (int r = 0; r < C::MR; ++r) {
                const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
#pragma unroll
                for (int gq = 0; gq < C::GW; ++gq)
                    *reinterpret_cast<wmma_u8a*>(Yz + size_t(c) * hw + j0 + (wn * C::NR + gq) * 16 + g * 8) = d[0][r][gq];
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
            if (c >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
                if (cg0 >= unsigned(N)) continue;
                unsigned col = cg0;
                u16* Yi = Yz;
                if constexpr (C::IP) {
                    const unsigned im = col / hw;
                    col -= im * hw;
                    Yi = Y + size_t(im) * M * hw;
                }
                if (cg0 + 8 <= unsigned(N) && col + 8 <= hw) {
                    *reinterpret_cast<wmma_u8a*>(Yi + size_t(c) * hw + col) = d[0][r][gq];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        unsigned ce = cg0 + e;
                        if (ce >= unsigned(N)) continue;
                        u16* Ye = Yz;
                        if constexpr (C::IP) {
                            const unsigned im = ce / hw;
                            ce -= im * hw;
                            Ye = Y + size_t(im) * M * hw;
                        }
                        Ye[size_t(c) * hw + ce] = d[0][r][gq][e];
                    }
                }
            }
        }
    } else if constexpr (PR) {
        // Pairs: the lane's 8 columns j .. j + 7 (one padded class row) of passes b = 0, 1 are
        // dX (ih, 2j .. 2j + 15): two 16-byte stores when inside the row, else element by element.
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
            if (c >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
                if (cg0 >= unsigned(N)) continue;
                int im, ih, iw;
                pixel(0, cg0, im, ih, iw);
                u16* dst = Y + (size_t(im) * M + c) * hw + unsigned(ih) * p.W + iw;
                if (iw + 16 <= p.W) {
                    wmma_u8 o0, o1;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        o0[2 * e] = d[0][r][gq][e];
                        o0[2 * e + 1] = d[1][r][gq][e];
                        o1[2 * e] = d[0][r][gq][e + 4];
                        o1[2 * e + 1] = d[1][r][gq][e + 4];
                    }
                    *reinterpret_cast<wmma_u8a*>(dst) = o0;
                    *reinterpret_cast<wmma_u8a*>(dst + 8) = o1;
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
#pragma unroll
                        for (int b = 0; b < 2; ++b)
                            if (iw + 2 * e + b < p.W) dst[2 * e + b] = d[b][r][gq][e];
                }
            }
        }
    } else {
        // Stride 2: the class pixels are every other element of dX, one 16-bit store each.
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned c = i0 + (wm * C::MR + r) * 16 + lane;
            if (c >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + (wn * C::NR + gq) * 16 + g * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (cg0 + e >= unsigned(N)) continue;
                    int im, ih, iw;
                    pixel(0, cg0 + e, im, ih, iw);
                    Y[(size_t(im) * M + c) * hw + unsigned(ih) * p.W + iw] = d[0][r][gq][e];
                }
            }
        }
    }
}

// Fixed-order reduce over the splits (dX layout), with the missing-term repair.
template <class G, int S, int I>
__global__ __launch_bounds__(256) void c5_reduce(const float* __restrict__ ws, u16* __restrict__ Y, const u16* __restrict__ A,
                                                 const u16* __restrict__ dYn, const u16* __restrict__ wmask, Prob p,
                                                 size_t plane, size_t n) {
    const unsigned hw = unsigned(p.H * p.W);
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        float v = ws[t];
#pragma unroll
        for (int s = 1; s < S; ++s) v += ws[s * plane + t];
        if constexpr (G::KHW > 1) {
            const unsigned c = unsigned(t / hw % unsigned(p.M));
            const unsigned m = wmask[c];
            if (m) {
                const int img = int(t / (size_t(hw) * p.M)), pix = int(t % hw), ih = pix / p.W, iw = pix % p.W;
                if (m & missing_taps<G>(p, ih, iw)) v = exact_dx<G, I>(A, dYn, p, int(c), img, ih, iw);
            }
        }
        Y[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

}  // namespace c5k
}  // namespace
}  // namespace hmr
