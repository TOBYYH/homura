// C2: implicit GEMM forward convolution in NCHW (PLAN.md section 6, C2 sub-plan): 3 x 3
// stride 1 / 2 padding 1, and the stem (7 x 7 stride 2 padding 3). Per image (grid.z):
// Y[K_out, OH*OW] = A[K_out, K] . B[K, OH*OW] (+ bias by row), K = C*KH*KW.
//
// The fragment scheme, LDS layout, block order and write-back are C1a's (conv/c1a.hip): a lane
// loads V output columns of 8 B rows and transposes them into V fragments; V | OW, so the V
// columns lie in one output row (oh, ow0..ow0+V-1). B row kappa = (c, r, t) of that lane reads
// x_pad[c][oh*S + r - P][(ow0 + n)*S + t - P], n < V: LV = S*V consecutive input elements from
// iw0 = ow0*S + t - P, every S-th kept (stride 2 as C1b's read-skip). Padding:
//   - a row ih outside [0, H): the buffer offset is put out of range, the load reads zero;
//   - left: the vector would start before the input row (iw0 < 0; at c = 0, ih = 0 even before
//     the tensor, which is never read). It is loaded from the first valid input instead, and
//     shifted by q = ceil(-iw0 / S) outputs (selects; q <= QMAX = ceil(P / S));
//   - right: outputs n with iw0 + S*n >= W are zeroed (cnt).
// The padding zeros are real terms (0 * inf = NaN); the tile and K-tail fill (rows >= K, A and
// B both zero) are not.
//
// K order (ORD):
//   CRS  kappa = (c*KH + r)*KW + t, A = W as stored (OIHW = [K_out, K] row-major). Every B row
//        computes its own (c, r, t), address and padding.
//   RSC  kappa = (r*KW + t)*C + c: W is first reordered to [K_out][KH][KW][C] in the workspace
//        (one more dispatch, counted). With C % 32 == 0 a K tile is 32 channels of one tap, so
//        the address and padding of a unit are computed once per tap; rows differ by H*W.
// The tensor's last element: a vector that holds it at an even position relative to its start
// reads the dword that crosses the end as zero, so tiles holding channel C - 1 load it on its
// own (ldv END, as C1a's last tile).
#pragma once

#include <type_traits>
#include <utility>

#include "conv_h.hpp"

namespace hmr {
namespace {
namespace c2k {

enum Ord { CRS, RSC };

constexpr unsigned OOB = kHalfOob;  // element offset past any buffer range: loads read zero

// LV consecutive elements from element offset off (zero past the range n). END: the dword
// holding the last element n - 1 may cross the end and read zero; it is read on its own.
template <int LV, bool END>
__device__ __forceinline__ void ldv(u16 (&out)[8], rsrc_t r, unsigned off, unsigned n) {
    if constexpr (LV == 1) {
        out[0] = u16(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
        return;
    } else {
        constexpr int D = LV / 2;
        unsigned v[D];
        if constexpr (D == 4) {
            const u32x4 t = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = t[j];
        } else if constexpr (D == 2) {
            const u32x2 t = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
            v[0] = t[0];
            v[1] = t[1];
        } else {
            v[0] = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
        }
        if constexpr (END) {
            const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
            const unsigned d = n - 1 - off;
#pragma unroll
            for (int j = 0; j < D; ++j) v[j] = d == 2u * j ? last : v[j];
        }
#pragma unroll
        for (int j = 0; j < D; ++j) {
            out[2 * j] = u16(v[j]);
            out[2 * j + 1] = u16(v[j] >> 16);
        }
    }
}

__device__ __forceinline__ wmma_u8 ld8(rsrc_t r, unsigned off) {
    return __builtin_bit_cast(wmma_u8, __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0));
}
__device__ __forceinline__ wmma_u8 ld8_end(rsrc_t r, unsigned off, unsigned n) {
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
    const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
    const unsigned d = n - 1 - off;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = d == 2u * j ? last : v[j];
    return __builtin_bit_cast(wmma_u8, v);
}
__device__ __forceinline__ void mask_a(wmma_u8& v, int kc, int K) {
    u32x4 u = __builtin_bit_cast(u32x4, v);
    const int q = K - kc;
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = 2 * j >= q ? 0u : 2 * j + 1 == q ? u[j] & 0xffffu : u[j];
    v = __builtin_bit_cast(wmma_u8, u);
}

// Tile configuration (as C1a) and the convolution geometry.
// RU: B rows per unit (8: a whole fragment per lane; 4: half a fragment, twice the units, so
// every thread loads B when BN / V is small; round 2). S: split-K (RSC; F32 partial sums in
// the workspace, a second kernel adds them in split order).
// PF: 1 = register prefetch of the next K tile (RSC; round 3). OP: the GEMM N axis runs over
// output rows padded to OWp = a multiple of V (OW = 7 -> 8); the padding columns are computed
// and not written (round 3). IP: the images are part of the GEMM N axis (column = image *
// OH * OWp + oh * OWp + ow; grid.z = split only), so a tile spans images and only the last
// tile has empty columns (OW = 7: 49 / 56 of the columns are outputs instead of 49 / 64; the
// OW = 7 supplement).
template <int MR_, int GW_, int V_, int WM_, int WN_, int ORD_, int RU_ = 8, int S_ = 1, int PF_ = 0, bool OP_ = false,
          bool IP_ = false>
struct Cfg {
    static constexpr int MR = MR_, GW = GW_, V = V_, WM = WM_, WN = WN_, ORD = ORD_, RU = RU_, S = S_, PF = PF_;
    static constexpr bool OP = OP_, IP = IP_;

    static constexpr int NR = GW * V, BM = WM * MR * 16, BN = WN * GW * 16 * V, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;
    static constexpr int BU = 32 * BN / (RU * V), AU = 2 * MF * 32;
    static constexpr int BPT = (BU + T - 1) / T, APT = (AU + T - 1) / T;
    static_assert(RU == 8 || RU == 4, "RU");
    static constexpr int GA = 0;
    static constexpr bool MASKED = false;
};
// GA 4 (conv/c5r.hip "rp:" configurations): RSC without the reorder dispatch, the weights read as
// stored with 16-byte loads and reordered in registers (K order: 8-channel block, tap, channel).
// One dispatch, no workspace (split 1).
template <class B, int MODE = 1>
struct GACfg : B {
    static constexpr int GA = MODE;
    static constexpr bool MASKED = false;
    static_assert(B::ORD == 1 && B::S == 1, "gathered A is for RSC without a split");
    static_assert(MODE == 4, "only the register-reordered A (rp:) is ported");
};
template <int KH_, int S_, int P_>
struct Geo {
    static constexpr int KH = KH_, KW = KH_, S = S_, P = P_, KHW = KH_ * KH_;
    static constexpr int QMAX = (P_ + S_ - 1) / S_;
};

struct Prob {
    int M, N, K;     // GEMM: K_out, OH*OW (IP: images * OH * OWp), C*KH*KW
    int C, H, W, OW, OWp;  // OWp: the row width of the GEMM N axis (OW, or padded)
    int OHW;         // OH * OWp: the GEMM columns of one image
    unsigned hwi, hwo;
    int nimg;
    unsigned na;     // A elements (M*K)
};

// Padding of a B row: input row ih, first input column iw0 (both may be in the padding).
// base: element offset of the first loaded input within a channel (OOB for a padding row),
// q: leading padding outputs (the load starts at output q), cnt: outputs left of the right edge.
// ib: the element offset of the unit's image (IP; 0 otherwise), part of base.
struct BRow {
    unsigned base;
    int q, cnt;
};
template <class G>
__device__ __forceinline__ BRow bparam(const Prob& p, int ih, int iw0, unsigned ib) {
    constexpr int S = G::S;
    const bool valid = unsigned(ih) < unsigned(p.H) && ib != OOB;
    int q = iw0 < 0 ? (S == 1 ? -iw0 : (1 - iw0) >> 1) : 0;
    const int start = iw0 + S * q;
    const int d = p.W - iw0;
    int cnt = d <= 0 ? 0 : (S == 1 ? d : (d + 1) >> 1);
    return BRow{valid ? ib + unsigned(ih * p.W + start) : OOB, q, cnt};
}
__device__ __forceinline__ unsigned boff(const BRow& b, const Prob& p, int c) {
    return b.base == OOB ? OOB : unsigned(c) * p.hwi + b.base;
}
// The V outputs from the LV loaded inputs L: output n (q <= n < cnt) is L[S * (n - q)].
template <class C, class G>
__device__ __forceinline__ void bsel(u16 (&out)[8], const u16 (&L)[8], int q, int cnt) {
    constexpr int S = G::S;
#pragma unroll
    for (int n = 0; n < C::V; ++n) {
        u16 v = 0;
#pragma unroll
        for (int qv = 0; qv <= G::QMAX; ++qv) {
            const int idx = S * (n - qv);
            if (idx >= 0) v = q == qv ? L[idx] : v;
        }
        out[n] = n >= q && n < cnt ? v : u16(0);
    }
}

// V outputs of one B row of channel c.
template <class C, class G, bool END>
__device__ __forceinline__ void brow(u16 (&out)[8], rsrc_t rb, unsigned nb, const Prob& p, int c, int ih, int iw0,
                                     unsigned ib) {
    const BRow b = bparam<G>(p, ih, iw0, ib);
    u16 L[8];
    ldv<G::S * C::V, END>(L, rb, boff(b, p, c), nb);
    bsel<C, G>(out, L, b.q, b.cnt);
}

// Raw loads kept in registers for the prefetch: LV elements.
template <int LV> struct Raw { typedef unsigned short T; };
template <> struct Raw<2> { typedef unsigned T; };
template <> struct Raw<4> { typedef u32x2 T; };
template <> struct Raw<8> { typedef u32x4 T; };
template <int LV>
__device__ __forceinline__ typename Raw<LV>::T ldraw(rsrc_t r, unsigned off) {
    if constexpr (LV == 8) return __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
    else if constexpr (LV == 4) return __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
    else if constexpr (LV == 2) return __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    else return u16(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
}
// Unpacks a raw load; d: the tensor's last element n - 1 relative to the load (patched into
// dword d / 2 when d is even, as ldv END), last: its value.
template <int LV>
__device__ __forceinline__ void unraw(u16 (&L)[8], const typename Raw<LV>::T& v, unsigned d, unsigned last) {
    if constexpr (LV == 1) {
        L[0] = v;
    } else {
        constexpr int D = LV / 2;
        unsigned w[D];
        if constexpr (D == 1) w[0] = v;
        else
#pragma unroll
            for (int j = 0; j < D; ++j) w[j] = v[j];
#pragma unroll
        for (int j = 0; j < D; ++j) {
            w[j] = d == 2u * j ? last : w[j];
            L[2 * j] = u16(w[j]);
            L[2 * j + 1] = u16(w[j] >> 16);
        }
    }
}

// Compile-time loop: f(integral_constant<int, J>) for J in the sequence.
template <class F, int... J>
__device__ __forceinline__ void static_for(F&& f, std::integer_sequence<int, J...>) {
    (f(std::integral_constant<int, J>{}), ...);
}

template <class C, class G, int I, bool BIAS>
__global__ __launch_bounds__(C::T) void c2(const u16* __restrict__ A, const u16* __restrict__ X, u16* __restrict__ Y,
                                           const u16* __restrict__ bias, float* __restrict__ ws, Prob p) {
    __shared__ wmma_u8 Af[2][C::MF][32], Bf[2][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int nbn = gridDim.x, nbm = gridDim.y, L = blockIdx.y * nbn + blockIdx.x;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    const size_t z = blockIdx.z / C::S;
    const int split = C::S > 1 ? int(blockIdx.z % C::S) : 0;
    const int M = p.M, N = p.N, K = p.K;
    const int Kl = K;
    // IP: z = 0, the buffer covers every image and each unit adds its image's offset.
    const u16* B = X + z * size_t(p.C) * p.hwi;
    u16* Yz = Y + z * size_t(M) * p.hwo;
    const unsigned nb = C::IP ? unsigned(p.nimg - int(z)) * unsigned(p.C) * p.hwi : unsigned(p.C) * p.hwi;
    const rsrc_t ra = rsrc(A, p.na), rb = rsrc(B, nb);
    // B unit u: lane l (column group lane), row group rg of RU rows (row rg * RU of the K tile),
    // column group grp.
    constexpr int RG = 32 / C::RU;
    auto unit_l = [](int u) { return u % 16; };
    auto unit_row = [](int u) { return (u / 16) % RG * C::RU; };
    auto unit_grp = [](int u) { return u / (16 * RG); };
    // Per B unit of this thread: oh * S - P and ow0 * S - P of its V columns (IP: and the
    // offset of its image; columns past the last image read zeros, OOB).
    int ohs[C::BPT], ows[C::BPT];
    unsigned ibs[C::BPT];
#pragma unroll
    for (int q = 0; q < C::BPT; ++q) {
        const int u = tid + q * C::T, l = unit_l(u), grp = unit_grp(u);
        unsigned jc = j0 + grp * 16 * C::V + l * C::V;
        ibs[q] = 0;
        if constexpr (C::IP) {
            const unsigned im = jc / unsigned(p.OHW);
            jc -= im * unsigned(p.OHW);
            ibs[q] = im < unsigned(p.nimg) ? im * unsigned(p.C) * p.hwi : OOB;
        }
        const unsigned oh = jc / unsigned(p.OWp), ow0 = jc - oh * unsigned(p.OWp);
        ohs[q] = int(oh) * G::S - G::P;
        ows[q] = int(ow0) * G::S - G::P;
    }
    typename WmmaOp<I>::Acc acc[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::zero();

    auto compute = [&]() {
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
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
    // A: K columns [ka, ka + 32) of the (reordered) weights; LAST masks past Kl.
    // A unit of row k at RSC column (tap rt, channel c), or at column kc = rt*C + c of the stored
    // or reordered A.
    auto ld8a = [&](unsigned k, unsigned rt, unsigned c) -> wmma_u8 {
        return ld8(ra, k * unsigned(K) + rt * unsigned(p.C) + c);
    };
    auto stage_a = [&](int ka, auto last_tag) {
        constexpr bool LAST = decltype(last_tag)::value;
        if constexpr (C::GA != 0) {  // RSC: ka = rt*C + 32-channel block
            const unsigned rt = unsigned(ka) / unsigned(p.C), cb = unsigned(ka) - rt * unsigned(p.C);
#pragma unroll
            for (int q = 0; q < C::APT; ++q) {
                const int u = tid + q * C::T;
                if (C::AU % C::T == 0 || u < C::AU) {
                    const int t32 = u % 32, kt = (u / 32) % 2, r = u / 64;
                    const wmma_u8 v = ld8a(i0 + r * 16 + t32 % 16, rt, cb + kt * 16 + (t32 / 16) * 8);
                    Af[kt][r][t32] = v;
                }
            }
            return;
        }
#pragma unroll
        for (int q = 0; q < C::APT; ++q) {
            const int u = tid + q * C::T;
            if (C::AU % C::T == 0 || u < C::AU) {
                const int t32 = u % 32, kt = (u / 32) % 2, r = u / 64;
                const int kc = ka + kt * 16 + (t32 / 16) * 8;
                const unsigned off = (i0 + r * 16 + t32 % 16) * unsigned(K) + kc;
                wmma_u8 v = LAST ? ld8_end(ra, off, p.na) : ld8(ra, off);
                if (LAST) mask_a(v, kc, Kl);
                Af[kt][r][t32] = v;
            }
        }
    };
    // B unit store: rows[e][n] (e < RU) -> fragments (RU 4: the half hh of each).
    auto put_b = [&](int u, u16 (&rows)[8][8]) {
        const int l = unit_l(u), row = unit_row(u), grp = unit_grp(u);
        const int kt = row / 16, gg = (row / 8) % 2, hh = (row / 4) % 2;
#pragma unroll
        for (int n = 0; n < C::V; ++n) {
            if constexpr (C::RU == 8) {
                wmma_u8 f;
#pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = rows[e][n];
                Bf[kt][grp * C::V + n][gg * 16 + l] = f;
            } else {
                u16x4 f;
#pragma unroll
                for (int e = 0; e < 4; ++e) f[e] = rows[e][n];
                reinterpret_cast<u16x4*>(&Bf[kt][grp * C::V + n][gg * 16 + l])[hh] = f;
            }
        }
    };
    auto finish = [&]() {
        __barrier(__CLK_LOCAL_MEM_FENCE);
        compute();
        __barrier(__CLK_LOCAL_MEM_FENCE);
    };

    if constexpr (C::ORD == CRS) {
        // CRS: every row its own (c, r, t). Tiles holding channel C - 1 (kappa >= (C-1)*KHW)
        // read the tensor's last element (END); the last tile also masks rows >= Kl.
        auto stage_b = [&](int k0, auto last_tag, auto end_tag) {
            constexpr bool LAST = decltype(last_tag)::value, END = decltype(end_tag)::value;
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int row = unit_row(u);
                    u16 rows[8][8];
#pragma unroll
                    for (int e = 0; e < C::RU; ++e) {
                        const int kap = k0 + row + e;
                        const int c = kap / G::KHW, rem = kap - c * G::KHW;
                        int r = rem / G::KW, tt = rem - r * G::KW;
                        brow<C, G, END>(rows[e], rb, nb, p, c, ohs[q] + r, ows[q] + tt, ibs[q]);
                        if (LAST && kap >= Kl)
#pragma unroll
                            for (int n = 0; n < C::V; ++n) rows[e][n] = 0;
                    }
                    put_b(u, rows);
                }
            }
        };
        // Tiles ti: k0 = 32 ti; those from kend hold channel C - 1 (END), the last one also
        // masks rows >= Kl (LAST). Split s takes the tiles [s * tps, (s + 1) * tps) (round 4).
        const int klast = (Kl - 1) & ~31, nt = klast / 32 + 1;
        const int kend = min(klast, ((p.C - 1) * G::KHW) & ~31);
        int tb = 0, te = nt;
        if constexpr (C::S > 1) {
            const int tps = (nt + C::S - 1) / C::S;
            tb = min(nt, split * tps);
            te = min(nt, tb + tps);
        }
        auto sync_tile = [&](int ti) {
            const int k0 = ti * 32;
            if (ti == nt - 1) {
                stage_b(k0, std::true_type{}, std::true_type{});
                stage_a(k0, std::true_type{});
            } else if (k0 >= kend) {
                stage_b(k0, std::false_type{}, std::true_type{});
                stage_a(k0, std::false_type{});
            } else {
                stage_b(k0, std::false_type{}, std::false_type{});
                stage_a(k0, std::false_type{});
            }
            finish();
        };
        if constexpr (C::PF == 0) {
            for (int ti = tb; ti < te; ++ti) sync_tile(ti);
        } else {
            // PF 1 over the tiles before the last: per row, the raw load, (q, cnt) and (END
            // tiles) the position of the tensor's last element stay in registers. The last
            // tile (LAST: A and K masks) is loaded without prefetch.
            constexpr int LV = G::S * C::V;
            typename Raw<LV>::T rbv[C::BPT][C::RU];
            int bq[C::BPT][C::RU], bc[C::BPT][C::RU];
            unsigned bd[C::BPT][C::RU], bl = 0;
            wmma_u8 rav[C::APT];
            auto fetch = [&](int ti) {
                const int k0 = ti * 32;
                const bool endt = k0 >= kend;
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const int row = unit_row(u);
#pragma unroll
                        for (int e = 0; e < C::RU; ++e) {
                            const int kap = k0 + row + e;
                            const int c = kap / G::KHW, rem = kap - c * G::KHW;
                            int r = rem / G::KW, tt = rem - r * G::KW;
                            const BRow b = bparam<G>(p, ohs[q] + r, ows[q] + tt, ibs[q]);
                            const unsigned off = boff(b, p, c);
                            bq[q][e] = b.q;
                            bc[q][e] = b.cnt;
                            rbv[q][e] = ldraw<LV>(rb, off);
                            bd[q][e] = endt && off != OOB ? nb - 1 - off : 0xffffffffu;
                        }
                    }
                }
                bl = endt ? __builtin_amdgcn_raw_buffer_load_b16(rb, int(2 * (nb - 1)), 0, 0) : 0u;
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const int t32 = u % 32, kt = (u / 32) % 2, ra_ = u / 64;
                        rav[q] = ld8(ra, (i0 + ra_ * 16 + t32 % 16) * unsigned(K) + k0 + kt * 16 + (t32 / 16) * 8);
                    }
                }
            };
            auto stage = [&]() {
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        u16 rows[8][8];
#pragma unroll
                        for (int e = 0; e < C::RU; ++e) {
                            u16 L[8];
                            unraw<LV>(L, rbv[q][e], bd[q][e], bl);
                            bsel<C, G>(rows[e], L, bq[q][e], bc[q][e]);
                        }
                        put_b(u, rows);
                    }
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) Af[(u / 32) % 2][u / 64][u % 32] = rav[q];
                }
            };
            const int tp = min(te, nt - 1);  // the pipelined tiles [tb, tp)
            if (tb < tp) {
                fetch(tb);
                for (int ti = tb; ti < tp; ++ti) {
                    stage();
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                    if (ti + 1 < tp) fetch(ti + 1);
                    compute();
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                }
            }
            if (te == nt && tb < nt) sync_tile(nt - 1);
        }
    } else if constexpr (C::GA >= 4) {
        // K remainder R1a: RSC without the reorder dispatch, the weights read as stored with
        // 16-byte loads. K runs over 32-channel periods qq of 9 K tiles each.
        //   GA 4 (register reorder): K order (8-channel block, tap, channel); K tile j of a
        //     period holds the (block, tap) pairs 4j..4j+3 (pair = block * 9 + tap). Thread
        //     tid owns A row i0 + tid: per 8-channel block it loads the 72 weights
        //     W[k][c..c+7][0..8] (9 aligned 16-byte loads, one tile ahead) and builds each
        //     pair's A unit from them in registers (one 16-bit select per value pair).
        // The B side is RSC's: a unit is RU consecutive channels of one tap.
        static_assert(G::KHW == 9, "R1a: 3 x 3 only");
        static_assert(C::BM <= C::T, "R1a: at most one A row per thread");
        constexpr int LV = G::S * C::V;
        const int nq = p.C / 32;
        typename Raw<LV>::T rbv[C::BPT][C::RU];
        int bq[C::BPT], bc[C::BPT];
        unsigned bd[C::BPT], bl = 0;
        auto fetch_b = [&](int qq, int j) {
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int row = unit_row(u);
                    int rt, c0;
                    const int pr = 4 * j + row / 8, cc = pr / 9;
                    rt = pr - cc * 9;
                    c0 = (4 * qq + cc) * 8 + row % 8;
                    int r = rt / 3, tt = rt - r * 3;
                    const BRow b = bparam<G>(p, ohs[q] + r, ows[q] + tt, ibs[q]);
                    bq[q] = b.q;
                    bc[q] = b.cnt;
#pragma unroll
                    for (int e = 0; e < C::RU; ++e) rbv[q][e] = ldraw<LV>(rb, boff(b, p, c0 + e));
                    // The unit holds channel C - 1 only as its last row.
                    const unsigned offl = boff(b, p, c0 + C::RU - 1);
                    bd[q] = c0 + C::RU == p.C && offl != OOB ? nb - 1 - offl : 0xffffffffu;
                }
            }
            bl = qq == nq - 1 ? __builtin_amdgcn_raw_buffer_load_b16(rb, int(2 * (nb - 1)), 0, 0) : 0u;
        };
        auto stage_b = [&]() {
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    u16 rows[8][8];
#pragma unroll
                    for (int e = 0; e < C::RU; ++e) {
                        u16 L[8];
                        unraw<LV>(L, rbv[q][e], e == C::RU - 1 ? bd[q] : 0xffffffffu, bl);
                        bsel<C, G>(rows[e], L, bq[q], bc[q]);
                    }
                    put_b(u, rows);
                }
            }
        };
        // GA 4: the four 8-channel blocks of a period, 9 dwords x 4 each.
        u32x4 araw[4][9];
        const unsigned arow = (i0 + unsigned(tid)) * unsigned(p.C) * 9u;
        auto fetch_a = [&](int qq, auto cc_tag) {
            // Unconditional (threads past BM read zeros): a conditional definition would keep
            // every chunk live across the period loop (first build: 256 VGPRs and spills).
            constexpr int CC = decltype(cc_tag)::value;
            const unsigned off = tid < C::BM ? arow + unsigned(qq * 32 + CC * 8) * 9u : OOB;
#pragma unroll
            for (int v = 0; v < 9; ++v)
                araw[CC][v] = __builtin_amdgcn_raw_buffer_load_b128(ra, int(2 * (off == OOB ? OOB : off + 8 * v)), 0, 0);
        };
        // The A unit of pair PR from block PR / 9's chunk.
        auto unit4 = [&](auto pr_tag) -> wmma_u8 {
            constexpr int PR = decltype(pr_tag)::value, CC = PR / 9;
            constexpr int RT = PR % 9;
            u32x4 o;
            static_for(
                [&](auto m_tag) {
                    constexpr int M2 = decltype(m_tag)::value;
                    constexpr int e0 = 18 * M2 + RT, e1 = e0 + 9;  // values 2m, 2m + 1
                    const unsigned d0 = araw[CC][e0 / 8][(e0 / 2) % 4], d1 = araw[CC][e1 / 8][(e1 / 2) % 4];
                    const unsigned lo = e0 % 2 ? d0 >> 16 : d0 & 0xffffu;
                    const unsigned hi = e1 % 2 ? d1 & 0xffff0000u : d1 << 16;
                    o[M2] = lo | hi;
                },
                std::make_integer_sequence<int, 4>{});
            return __builtin_bit_cast(wmma_u8, o);
        };
        // Block CC (1, 2, 3) is loaded in tile LD = 2 CC - 1 for its first tile LD + 1, which
        // also holds the last pairs of block CC - 1. Those units are built before the load
        // (pre[]), so the two chunks are never live together.
        wmma_u8 pre[4];
        auto prebuild = [&](auto j_tag) {  // in tile J (1, 3, 5), for tile J + 1
            constexpr int J = decltype(j_tag)::value;
            static_for(
                [&](auto s_tag) {
                    constexpr int S = decltype(s_tag)::value, PR = 4 * (J + 1) + S;
                    if constexpr ((J + 1) / 2 - 1 == PR / 9) pre[S] = unit4(std::integral_constant<int, PR>{});
                },
                std::make_integer_sequence<int, 4>{});
        };
        auto stage_a4 = [&](auto j_tag) {
            constexpr int J = decltype(j_tag)::value;
            if (tid < C::BM) {
                static_for(
                    [&](auto s_tag) {
                        constexpr int S = decltype(s_tag)::value, PR = 4 * J + S;
                        wmma_u8 v;
                        if constexpr ((J == 2 || J == 4 || J == 6) && PR / 9 == J / 2 - 1) v = pre[S];
                        else v = unit4(std::integral_constant<int, PR>{});
                        Af[S / 2][tid / 16][(S % 2) * 16 + tid % 16] = v;
                    },
                    std::make_integer_sequence<int, 4>{});
            }
        };

        fetch_a(0, std::integral_constant<int, 0>{});
        fetch_b(0, 0);
        for (int qq = 0; qq < nq; ++qq) {
            static_for(
                [&](auto j_tag) {
                    constexpr int J = decltype(j_tag)::value;
                    stage_b();
                    stage_a4(j_tag);
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                    if (J < 8) fetch_b(qq, J + 1);
                    else if (qq + 1 < nq) fetch_b(qq + 1, 0);
                    // Block CC is first used by tile 9 CC / 4 and loaded one tile before.
                    if constexpr (J == 1 || J == 3 || J == 5) {
                        prebuild(j_tag);  // the old chunk's units of tile J + 1, then its load
                        fetch_a(qq, std::integral_constant<int, (J + 1) / 2>{});
                    }
                    if constexpr (J == 8)
                        if (qq + 1 < nq) fetch_a(qq + 1, std::integral_constant<int, 0>{});
                    compute();
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                },
                std::make_integer_sequence<int, 9>{});
        }
    } else {
        // RSC: flattened K tiles ti = tap * nct + channel tile; per tile, each unit's row
        // offset, shift and count once (rows differ by H*W). Split s takes the tiles
        // [s * tps, (s + 1) * tps).
        const int nct = p.C / 32, nt = G::KHW * nct;
        int tb = 0, te = nt;
        if constexpr (C::S > 1) {
            const int tps = (nt + C::S - 1) / C::S;
            tb = min(nt, split * tps);
            te = min(nt, tb + tps);
        }
        auto stage_b = [&](int r, int tt, int c0, auto end_tag) {
            constexpr bool END = decltype(end_tag)::value;
#pragma unroll
            for (int q = 0; q < C::BPT; ++q) {
                const int u = tid + q * C::T;
                if (C::BU % C::T == 0 || u < C::BU) {
                    const int row = unit_row(u);
                    u16 rows[8][8];
#pragma unroll
                    for (int e = 0; e < C::RU; ++e)
                        brow<C, G, END>(rows[e], rb, nb, p, c0 + row + e, ohs[q] + r, ows[q] + tt, ibs[q]);
                    put_b(u, rows);
                }
            }
        };
        auto tap = [&](int ti, int& r, int& tt, int& ct) {
            const int rt = ti / nct;
            ct = ti - rt * nct;
            r = rt / G::KW;
            tt = rt - r * G::KW;
        };
        if constexpr (C::PF == 0) {
            for (int ti = tb; ti < te; ++ti) {
                int r, tt, ct;
                tap(ti, r, tt, ct);
                if (ct == nct - 1) stage_b(r, tt, ct * 32, std::true_type{});
                else stage_b(r, tt, ct * 32, std::false_type{});
                stage_a(ti / nct * p.C + ct * 32, std::false_type{});
                finish();
            }
        } else {
            // PF 1: the next tile's raw loads, each unit's (q, cnt) and, in the tiles holding
            // channel C - 1, the tensor's last element stay in registers; selects, transposes
            // and the LDS writes happen when the tile is staged.
            constexpr int LV = G::S * C::V;
            typename Raw<LV>::T rbv[C::BPT][C::RU];
            int bq[C::BPT], bc[C::BPT];
            unsigned bd[C::BPT], bl[C::BPT];
            wmma_u8 rav[C::APT];
            auto fetch = [&](int ti) {
                int r, tt, ct;
                tap(ti, r, tt, ct);
                const bool endt = ct == nct - 1;
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const int row = unit_row(u);
                        const BRow b = bparam<G>(p, ohs[q] + r, ows[q] + tt, ibs[q]);
                        bq[q] = b.q;
                        bc[q] = b.cnt;
#pragma unroll
                        for (int e = 0; e < C::RU; ++e) rbv[q][e] = ldraw<LV>(rb, boff(b, p, ct * 32 + row + e));
                        // Only the unit's last row can be channel C - 1.
                        const unsigned offl = boff(b, p, ct * 32 + row + C::RU - 1);
                        bd[q] = endt && row + C::RU == 32 && offl != OOB ? nb - 1 - offl : 0xffffffffu;
                        bl[q] = endt ? __builtin_amdgcn_raw_buffer_load_b16(rb, int(2 * (nb - 1)), 0, 0) : 0u;
                    }
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const int t32 = u % 32, kt = (u / 32) % 2, ra_ = u / 64;
                        rav[q] = ld8a(i0 + ra_ * 16 + t32 % 16, unsigned(ti / nct), unsigned(ct * 32 + kt * 16 + (t32 / 16) * 8));
                    }
                }
            };
            auto stage = [&]() {
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        u16 rows[8][8];
#pragma unroll
                        for (int e = 0; e < C::RU; ++e) {
                            u16 L[8];
                            unraw<LV>(L, rbv[q][e], e == C::RU - 1 ? bd[q] : 0xffffffffu, bl[q]);
                            bsel<C, G>(rows[e], L, bq[q], bc[q]);
                        }
                        put_b(u, rows);
                    }
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) Af[(u / 32) % 2][u / 64][u % 32] = rav[q];
                }
            };
            if (tb < te) {
                fetch(tb);
                for (int ti = tb; ti < te; ++ti) {
                    stage();
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                    if (ti + 1 < te) fetch(ti + 1);
                    compute();
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                }
            }
        }
    }

    if constexpr (C::S > 1) {
        // F32 partial sums ws[split][image][M][OH*OW]; every split writes its whole tile (an
        // empty split writes zeros).
        const size_t plane = size_t(p.nimg) * M * p.hwo;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
            if (i >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + ((wn * C::NR + gq * C::V) / C::V) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned c = cg0 + C::V * (g * 8 + e);
#pragma unroll
                    for (int n = 0; n < C::V; ++n) {
                        unsigned j = c + n, im = unsigned(z);
                        if (j >= unsigned(N)) continue;
                        if constexpr (C::IP) {
                            im = j / unsigned(p.OHW);
                            j -= im * unsigned(p.OHW);
                        }
                        const unsigned oh = j / unsigned(p.OWp), ow = j - oh * unsigned(p.OWp);
                        if (ow < unsigned(p.OW))
                            ws[split * plane + (size_t(im) * M + i) * p.hwo + oh * unsigned(p.OW) + ow] = acc[r][gq * C::V + n][e];
                    }
                }
            }
        }
        return;
    }

    // Write-back (C1a): bias in F32, one rounding; interior blocks without predicates.
    const unsigned hw = p.hwo;
    const bool edge = i0 + C::BM > unsigned(M) || j0 + C::BN > unsigned(N);
    wmma_u8 d[C::MR][C::GW][C::V];
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
        const float bv = BIAS && i < unsigned(M) ? to_f32<I>(bias[i]) : 0.0f;
#pragma unroll
        for (int gq = 0; gq < C::GW; ++gq) {
#pragma unroll
            for (int n = 0; n < C::V; ++n) {
                wmma_f8 v = acc[r][gq * C::V + n];
                if constexpr (BIAS) {
                    v += bv;
                }
                d[r][gq][n] = WmmaOp<I>::out(v);
            }
        }
    }
    auto store_vec = [&](u16* dst, int r, int gq, int e) {
        if constexpr (C::V == 8) {
            wmma_u8 o;
#pragma unroll
            for (int n = 0; n < 8; ++n) o[n] = d[r][gq][n][e];
            *reinterpret_cast<wmma_u8a*>(dst) = o;
        } else if constexpr (C::V == 4) {
            u16x4 o;
#pragma unroll
            for (int n = 0; n < 4; ++n) o[n] = d[r][gq][n][e];
            *reinterpret_cast<u16x4a*>(dst) = o;
        } else if constexpr (C::V == 2) {
            u16x2 o;
            o[0] = d[r][gq][0][e];
            o[1] = d[r][gq][1][e];
            *reinterpret_cast<u16x2a*>(dst) = o;
        } else {
            *dst = d[r][gq][0][e];
        }
    };
    if constexpr (C::OP || C::IP) {
        // Padded rows: GEMM column c -> (oh, ow) with OWp; only ow < OW is written. IP: the
        // image first (a V group never crosses an output row, V | OWp).
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
            if (i >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + ((wn * C::NR + gq * C::V) / C::V) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned c = cg0 + C::V * (g * 8 + e);
                    if (c >= unsigned(N)) continue;
                    unsigned j = c;
                    u16* Yi = Yz;
                    if constexpr (C::IP) {
                        const unsigned im = j / unsigned(p.OHW);
                        j -= im * unsigned(p.OHW);
                        Yi = Y + size_t(im) * M * hw;
                    }
                    const unsigned oh = j / unsigned(p.OWp), ow0 = j - oh * unsigned(p.OWp);
                    u16* dst = Yi + size_t(i) * hw + oh * unsigned(p.OW) + ow0;
                    if (ow0 + C::V <= unsigned(p.OW)) {
                        store_vec(dst, r, gq, e);
                    } else {
#pragma unroll
                        for (int n = 0; n < C::V; ++n)
                            if (ow0 + n < unsigned(p.OW)) dst[n] = d[r][gq][n][e];
                    }
                }
            }
        }
        return;
    }
    if (!edge) {
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const unsigned cg0 = j0 + ((wn * C::NR + gq * C::V) / C::V) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) store_vec(Yz + size_t(i) * hw + cg0 + C::V * (g * 8 + e), r, gq, e);
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < C::MR; ++r) {
        const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
        if (i >= unsigned(M)) continue;
#pragma unroll
        for (int gq = 0; gq < C::GW; ++gq) {
            const unsigned cg0 = j0 + ((wn * C::NR + gq * C::V) / C::V) * 16 * C::V;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned c = cg0 + C::V * (g * 8 + e);
                if (c + C::V <= unsigned(N)) {
                    store_vec(Yz + size_t(i) * hw + c, r, gq, e);
                } else {
#pragma unroll
                    for (int n = 0; n < C::V; ++n)
                        if (c + n < unsigned(N)) Yz[size_t(i) * hw + c + n] = d[r][gq][n][e];
                }
            }
        }
    }
}

// Split-K reduction (C1a): y = round(sum over splits in order + bias).
template <int S, int I, bool BIAS>
__global__ __launch_bounds__(256) void c2_reduce(const float* __restrict__ ws, const u16* __restrict__ bias,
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

// RSC: W[k][c][rt] -> W'[k][rt][c] (per call, into the workspace). One block per output
// channel k: its C*KHW weights are read into LDS and written back tap-major (round 3; one
// thread per output reading at stride KHW took 22 us for 512 x 512 x 3 x 3, one thread per
// (k, c) 11-16 us). OW = 7 supplement: 16-byte loads and stores, all of a thread's loads issued
// before the first LDS write (the 2-byte loop was latency bound: 19.7 us for 512 x 256 x 3 x 3).
// C % 8 == 0 (RSC: C % 32), C*KHW <= 8192 (LDS 16 KiB, four vectors per thread).
template <int KHW>
__global__ __launch_bounds__(256) void c2_reorder(const u16* __restrict__ W, u16* __restrict__ Wr, int C, int K) {
    if (int(blockIdx.x) >= K) return;  // padding blocks (pad_grid_x)
    __shared__ u32x4 s4[1024];
    const u16* s = reinterpret_cast<const u16*>(s4);
    const unsigned n8 = unsigned(C) * KHW / 8, c8 = unsigned(C) / 8;
    const u32x4* src = reinterpret_cast<const u32x4*>(W) + size_t(blockIdx.x) * n8;
    u32x4* dst = reinterpret_cast<u32x4*>(Wr) + size_t(blockIdx.x) * n8;
    u32x4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = threadIdx.x + 256u * j;
        if (i < n8) v[j] = src[i];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = threadIdx.x + 256u * j;
        if (i < n8) s4[i] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned i = threadIdx.x + 256u * j;
        if (i < n8) {
            const unsigned rt = i / c8, c = (i - rt * c8) * 8;
            u32x4 o;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                o[e] = unsigned(s[(c + 2 * e) * KHW + rt]) | unsigned(s[(c + 2 * e + 1) * KHW + rt]) << 16;
            dst[i] = o;
        }
    }
}

}  // namespace c2k
}  // namespace
}  // namespace hmr
