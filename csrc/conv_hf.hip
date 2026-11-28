// The half-precision forward convolutions of hmr_conv (M4 step 8, csrc/conv_h.hpp): rocm-exp's
// c1a (1 x 1, NCHW direct), c2 (3 x 3 and the 7 x 7 stem, NCHW direct) and c3 (through an internal
// NHWC copy), with the configurations the K9 rules choose (rocm-exp conv/k9b_rules.py,
// half_rule_k9b; conv/fwd_rules.py). The kernels are rocm-exp's without their fault injection
// and harness; csrc/conv.hip selects them.
#include <algorithm>
#include <type_traits>

#include "conv_h.hpp"
#include "conv_h_c2.hpp"
#include "conv_h_c3.hpp"

namespace hmr {
namespace {

// ---- shared loads --------------------------------------------------------------------------

// V consecutive elements from element offset off (zero past the range). END: the vector may
// cross the end n of the range; the dword holding the last element would read as zero, so that
// element is read on its own and selected (rocm-exp half/h06c_n256.hip).
template <int V, bool END>
__device__ __forceinline__ void ldv(u16 (&out)[8], rsrc_t r, unsigned off, unsigned n) {
    if constexpr (V == 8) {
        u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
        if constexpr (END) {
            const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
            const unsigned d = n - 1 - off;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = d == 2u * j ? last : v[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[2 * j] = u16(v[j]);
            out[2 * j + 1] = u16(v[j] >> 16);
        }
    } else if constexpr (V == 4) {
        u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
        if constexpr (END) {
            const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
            const unsigned d = n - 1 - off;
#pragma unroll
            for (int j = 0; j < 2; ++j) v[j] = d == 2u * j ? last : v[j];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            out[2 * j] = u16(v[j]);
            out[2 * j + 1] = u16(v[j] >> 16);
        }
    } else if constexpr (V == 2) {
        unsigned v = __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
        if constexpr (END) {
            const unsigned last = __builtin_amdgcn_raw_buffer_load_b16(r, int(2 * (n - 1)), 0, 0);
            v = n - 1 == off ? last : v;
        }
        out[0] = u16(v);
        out[1] = u16(v >> 16);
    } else {
        out[0] = u16(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
    }
}

// Raw B loads of one unit (8 rows x V columns), kept in registers for the prefetch (PF >= 1)
// and unpacked when staged; full K tiles only (no range end inside, no K mask).
template <int V>
struct RawB {
    typedef unsigned short T;
};
template <>
struct RawB<8> {
    typedef u32x4 T;
};
template <>
struct RawB<4> {
    typedef u32x2 T;
};
template <>
struct RawB<2> {
    typedef unsigned T;
};

template <int V>
__device__ __forceinline__ typename RawB<V>::T ldraw(rsrc_t r, unsigned off) {
    if constexpr (V == 8) return __builtin_amdgcn_raw_buffer_load_b128(r, int(2 * off), 0, 0);
    else if constexpr (V == 4) return __builtin_amdgcn_raw_buffer_load_b64(r, int(2 * off), 0, 0);
    else if constexpr (V == 2) return __builtin_amdgcn_raw_buffer_load_b32(r, int(2 * off), 0, 0);
    else return u16(__builtin_amdgcn_raw_buffer_load_b16(r, int(2 * off), 0, 0));
}
template <int V>
__device__ __forceinline__ u16 unraw(const typename RawB<V>::T &v, int n) {
    if constexpr (V == 1) return v;
    else if constexpr (V == 2) return u16(v >> (16 * n));
    else return u16(v[n / 2] >> (16 * (n % 2)));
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
// Zeroes the elements of an A fragment from column K on (kc: the fragment's first column).
__device__ __forceinline__ void mask_a(wmma_u8 &v, int kc, int K) {
    u32x4 u = __builtin_bit_cast(u32x4, v);
    const int q = K - kc;
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = 2 * j >= q ? 0u : 2 * j + 1 == q ? u[j] & 0xffffu : u[j];
    v = __builtin_bit_cast(wmma_u8, u);
}

// ---- c1a: 1 x 1 forward (rocm-exp conv/c1a.hip, C1a / C1b) ----------------------------------
//
// In NCHW, Y[n][K, OH*OW] = W[K, C] . X[n][C, H*W] (+ bias by row): GEMM M = K (output
// channels), N = OH*OW per image (grid.z), K = C. A lane loads V consecutive columns of 8 B rows
// and transposes them into V fragments (H5a-n's scheme), so fragment n of a column group (16
// lanes x V columns) holds the columns {V*l + n}; accumulator n of element e is column
// V*(g*8 + e) + n of the group.
//   MR  16-row A fragments per wave        GW  column groups per wave (NR = GW*V fragments)
//   V   columns per lane: 8 / 4 / 2 / 1 (128 / 64 / 32 / 16-bit loads)
//   WM  waves along M, WN waves along N    block tile BM = WM*MR*16 x BN = WN*GW*16*V
//   S   split-K over grid.z (F32 partial sums, reduced in split order by c1a_reduce)
//   PF  prefetch of the full K tiles: 0 none, 1 registers + one LDS buffer, 2 two LDS buffers
//   SK  input stride: 1, or 2 = read-skip (stride 2: a lane's V output columns are 2V
//       consecutive input elements of one row, loaded as one vector, the even ones kept; V | OW)
//   KS  K tiles of 32 per prefetched step (K step 32 KS; PF > 0)
// The last K tile is peeled (zeroes past K, keeps the last element of a vector that crosses the
// end). Blocks are ordered in groups of 4 M tiles over the N tiles.
template <int MR_, int GW_, int V_, int WM_, int WN_, int S_ = 1, int PF_ = 0, int SK_ = 1, int KS_ = 1>
struct C1Cfg {
    static constexpr int MR = MR_, GW = GW_, V = V_, WM = WM_, WN = WN_, S = S_, PF = PF_, KS = KS_;
    static_assert(KS == 1 || PF > 0, "K step > 32 needs the prefetch path");
    static constexpr int SK = SK_, LV = SK * V;
    static_assert(SK == 1 || (SK == 2 && V <= 4), "read-skip: V <= 4");
    static constexpr int NR = GW * V, BM = WM * MR * 16, BN = WN * GW * 16 * V, T = 32 * WM * WN;
    static constexpr int MF = BM / 16, NF = BN / 16;         // A / B fragments per k tile
    static constexpr int BU = 4 * BN / V, AU = 2 * MF * 32;  // B / A load units per K step
    static constexpr int BPT = (BU + T - 1) / T, APT = (AU + T - 1) / T;
    static constexpr int NB = PF == 2 ? 2 : 1;  // LDS buffers
    static_assert(V == 8 || V == 4 || V == 2 || V == 1, "V");
};

struct C1P {
    int M, N, K;  // GEMM: K_out, columns (per image), C
    int hw;       // OH*OW: output plane, and the workspace's
    int hwi;      // H*W: input plane (B's row stride)
    int W, OW;    // input / output width (read-skip addresses)
    int nimg;
    unsigned na;  // A elements (M*K)
};

template <class C, int I, bool BIAS>
__global__ __launch_bounds__(C::T) void c1a(const u16 *__restrict__ A, const u16 *__restrict__ X,
                                            u16 *__restrict__ Y, const u16 *__restrict__ bias,
                                            float *__restrict__ ws, C1P p) {
    __shared__ wmma_u8 Af[C::NB][2 * C::KS][C::MF][32], Bf[C::NB][2 * C::KS][C::NF][32];
    const int tid = threadIdx.x, w = tid / 32, t = tid % 32, lane = t % 16, g = t / 16;
    const int wm = w % C::WM, wn = w / C::WM;
    const int nbn = gridDim.x, nbm = gridDim.y, L = blockIdx.y * nbn + blockIdx.x;
    const int first = L / (4 * nbn) * 4, gs = min(4, nbm - first), pos = L - first * nbn;
    const unsigned i0 = (first + pos % gs) * C::BM, j0 = (pos / gs) * C::BN;
    if (i0 >= unsigned(p.M) || j0 >= unsigned(p.N)) return;  // padding blocks (pad_grid_x)
    // grid.z = image * S + split.
    const int split = C::S > 1 ? int(blockIdx.z) % C::S : 0;
    const size_t z = blockIdx.z / C::S;
    const int M = p.M, N = p.N, K = p.K, hw = p.hw;
    const unsigned ldb = p.hwi;
    const u16 *B = X + z * size_t(K) * p.hwi;
    u16 *Yz = Y + z * size_t(M) * hw;
    const unsigned nb = unsigned(K) * p.hwi;  // B's range: one image
    const rsrc_t ra = rsrc(A, p.na), rb = rsrc(B, nb);
    // Read-skip: per B unit of this thread, the element offset of its first column in a B row
    // (2 * oh * W + 2 * ow of the first output column).
    unsigned bco[C::SK == 2 ? C::BPT : 1];
    if constexpr (C::SK == 2) {
#pragma unroll
        for (int q = 0; q < C::BPT; ++q) {
            const int u = tid + q * C::T, l = u % 16, grp = u / 64;
            const unsigned jc = j0 + grp * 16 * C::V + l * C::V;
            const unsigned oh = jc / unsigned(p.OW), ow = jc - oh * unsigned(p.OW);
            bco[q] = 2 * oh * unsigned(p.W) + 2 * ow;
        }
    }
    auto bcol = [&](int q) -> unsigned {
        if constexpr (C::SK == 2) {
            return bco[q];
        } else {
            const int u = tid + q * C::T, l = u % 16, grp = u / 64;
            return j0 + grp * 16 * C::V + l * C::V;
        }
    };
    typename WmmaOp<I>::Acc acc[C::MR][C::NR];
#pragma unroll
    for (int r = 0; r < C::MR; ++r)
#pragma unroll
        for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::zero();

    // nkt: the 16-row halves to compute (2 for one K tile, 2 KS for a prefetched step).
    auto compute = [&](int b, int nkt) {
#pragma unroll
        for (int kt = 0; kt < 2 * C::KS; ++kt) {
            if (kt >= nkt) break;
            wmma_u8 fa[C::MR], fb[C::NR];
#pragma unroll
            for (int r = 0; r < C::MR; ++r) fa[r] = Af[b][kt][wm * C::MR + r][t];
#pragma unroll
            for (int n = 0; n < C::NR; ++n) fb[n] = Bf[b][kt][wn * C::NR + n][t];
#pragma unroll
            for (int r = 0; r < C::MR; ++r)
#pragma unroll
                for (int n = 0; n < C::NR; ++n) acc[r][n] = WmmaOp<I>::run(fb[n], fa[r], acc[r][n]);
        }
    };
    // One K step without prefetch (all K tiles when PF = 0; the peeled last tile always).
    auto ktile = [&](int k0, auto last_tag) {
        constexpr bool LAST = decltype(last_tag)::value;
        // B: unit u = (((grp * 2 + kt) * 2 + gg) * 16 + l).
#pragma unroll
        for (int q = 0; q < C::BPT; ++q) {
            const int u = tid + q * C::T;
            if (C::BU % C::T == 0 || u < C::BU) {
                const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
                u16 rows[8][8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned k = k0 + kt * 16 + gg * 8 + e;
                    if constexpr (C::SK == 1) {
                        ldv<C::V, LAST>(rows[e], rb, k * ldb + j0 + grp * 16 * C::V + l * C::V, nb);
                    } else {
                        u16 in[8];
                        ldv<C::LV, LAST>(in, rb, k * ldb + bcol(q), nb);
#pragma unroll
                        for (int n = 0; n < C::V; ++n) rows[e][n] = in[2 * n];
                    }
                    if (LAST && k >= unsigned(K))
#pragma unroll
                        for (int n = 0; n < C::V; ++n) rows[e][n] = 0;
                }
#pragma unroll
                for (int n = 0; n < C::V; ++n) {
                    wmma_u8 f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[e] = rows[e][n];
                    Bf[0][kt][grp * C::V + n][gg * 16 + l] = f;
                }
            }
        }
        // A: unit u = ((r * 2 + kt) * 32 + t32).
#pragma unroll
        for (int q = 0; q < C::APT; ++q) {
            const int u = tid + q * C::T;
            if (C::AU % C::T == 0 || u < C::AU) {
                const int t32 = u % 32, kt = (u / 32) % 2, r = u / 64;
                const int kc = k0 + kt * 16 + (t32 / 16) * 8;
                const unsigned off = (i0 + r * 16 + t32 % 16) * unsigned(K) + kc;
                wmma_u8 v = LAST ? ld8_end(ra, off, p.na) : ld8(ra, off);
                if (LAST) mask_a(v, kc, K);
                Af[0][kt][r][t32] = v;
            }
        }
        __barrier(__CLK_LOCAL_MEM_FENCE);
        compute(0, 2);
        __barrier(__CLK_LOCAL_MEM_FENCE);
    };
    const int klast = (K - 1) & ~31;
    // Full K tiles [kb, kend), then the peeled last tile if this split holds it.
    int kb = 0, kend = klast;
    bool has_last = true;
    if constexpr (C::S > 1) {
        // Split s takes K tiles [s * tps, (s + 1) * tps); the one holding klast peels it.
        const int nt = klast / 32 + 1, tps = (nt + C::S - 1) / C::S;
        const int ke = min(nt, (split + 1) * tps) * 32;
        kb = split * tps * 32;
        kend = min(ke, klast);
        has_last = ke > klast && kb <= klast;
    }
    if constexpr (C::PF == 0) {
        for (int k0 = kb; k0 < kend; k0 += 32) ktile(k0, std::false_type{});
    } else {
        // The loads of the next K step are issued before the current one is computed and stay
        // in registers. PF 1: one LDS buffer, stage -> barrier -> issue next -> compute ->
        // barrier. PF 2: two LDS buffers, the other buffer is staged with step k + 1 while step
        // k is computed and step k + 2's loads are in flight, one barrier per step. KS > 1: a
        // step is the tiles k0, k0 + 32, ...; those from kend on read zeros (kHalfOob).
        constexpr int KST = 32 * C::KS;
        typename RawB<C::LV>::T rbv[C::KS][C::BPT][8];
        wmma_u8 rav[C::KS][C::APT];
        auto fetch = [&](int k0s) {
#pragma unroll
            for (int ks = 0; ks < C::KS; ++ks) {
                const int k0 = k0s + 32 * ks;
                const bool live = C::KS == 1 || k0 < kend;
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const int gg = (u / 16) % 2, kt = (u / 32) % 2;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const unsigned k = k0 + kt * 16 + gg * 8 + e;
                            rbv[ks][q][e] = ldraw<C::LV>(rb, live ? k * ldb + bcol(q) : kHalfOob);
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) {
                        const int t32 = u % 32, kt = (u / 32) % 2, r = u / 64;
                        rav[ks][q] = ld8(ra, live ? (i0 + r * 16 + t32 % 16) * unsigned(K) + k0 +
                                                        kt * 16 + (t32 / 16) * 8
                                                  : kHalfOob);
                    }
                }
            }
        };
        auto stage = [&](int b) {
#pragma unroll
            for (int ks = 0; ks < C::KS; ++ks) {
#pragma unroll
                for (int q = 0; q < C::BPT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::BU % C::T == 0 || u < C::BU) {
                        const int l = u % 16, gg = (u / 16) % 2, kt = (u / 32) % 2, grp = u / 64;
#pragma unroll
                        for (int n = 0; n < C::V; ++n) {
                            wmma_u8 f;
#pragma unroll
                            for (int e = 0; e < 8; ++e) f[e] = unraw<C::LV>(rbv[ks][q][e], C::SK * n);
                            Bf[b][2 * ks + kt][grp * C::V + n][gg * 16 + l] = f;
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < C::APT; ++q) {
                    const int u = tid + q * C::T;
                    if (C::AU % C::T == 0 || u < C::AU) Af[b][2 * ks + (u / 32) % 2][u / 64][u % 32] = rav[ks][q];
                }
            }
        };
        if (kb < kend) {
            fetch(kb);
            if constexpr (C::PF == 1) {
                for (int k0 = kb; k0 < kend; k0 += KST) {
                    stage(0);
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                    if (k0 + KST < kend) fetch(k0 + KST);
                    compute(0, 2 * C::KS);
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                }
            } else {
                stage(0);
                __barrier(__CLK_LOCAL_MEM_FENCE);
                if (kb + KST < kend) fetch(kb + KST);
                int b = 0;
                for (int k0 = kb; k0 < kend; k0 += KST, b ^= 1) {
                    if (k0 + KST < kend) {
                        stage(1 - b);
                        if (k0 + 2 * KST < kend) fetch(k0 + 2 * KST);
                    }
                    compute(b, 2 * C::KS);
                    __barrier(__CLK_LOCAL_MEM_FENCE);
                }
            }
        }
    }
    if (has_last) ktile(klast, std::true_type{});

    if constexpr (C::S > 1) {
        // F32 partial sums: ws[split][image][M][hw]; every split writes its whole tile (an
        // empty split writes zeros), the reduction adds them in split order.
        const size_t plane = size_t(p.nimg) * M * hw;
#pragma unroll
        for (int r = 0; r < C::MR; ++r) {
            const unsigned i = i0 + (wm * C::MR + r) * 16 + lane;
            if (i >= unsigned(M)) continue;
#pragma unroll
            for (int gq = 0; gq < C::GW; ++gq) {
                const int f0 = wn * C::NR + gq * C::V;
                const unsigned cg0 = j0 + (f0 / C::V) * 16 * C::V;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned c = cg0 + C::V * (g * 8 + e);
#pragma unroll
                    for (int n = 0; n < C::V; ++n) {
                        const unsigned j = c + n;
                        if (j >= unsigned(N)) continue;
                        ws[split * plane + (z * M + i) * hw + j] = acc[r][gq * C::V + n][e];
                    }
                }
            }
        }
        return;
    }
    // Write-back: bias in F32, then one rounding. Interior blocks store without predicates;
    // edge blocks test every vector.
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
                if constexpr (BIAS) v += bv;
                d[r][gq][n] = WmmaOp<I>::out(v);
            }
        }
    }
    auto store_vec = [&](u16 *dst, int r, int gq, int e) {
        if constexpr (C::V == 8) {
            wmma_u8 o;
#pragma unroll
            for (int n = 0; n < 8; ++n) o[n] = d[r][gq][n][e];
            *reinterpret_cast<wmma_u8a *>(dst) = o;
        } else if constexpr (C::V == 4) {
            u16x4 o;
#pragma unroll
            for (int n = 0; n < 4; ++n) o[n] = d[r][gq][n][e];
            *reinterpret_cast<u16x4a *>(dst) = o;
        } else if constexpr (C::V == 2) {
            u16x2 o;
            o[0] = d[r][gq][0][e];
            o[1] = d[r][gq][1][e];
            *reinterpret_cast<u16x2a *>(dst) = o;
        } else {
            *dst = d[r][gq][0][e];
        }
    };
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

// Split-K reduction: y = round(sum over splits in order + bias), one thread per element
// (grid-stride; padding blocks start past the end and do nothing).
template <int S, int I, bool BIAS>
__global__ __launch_bounds__(256) void c1a_reduce(const float *__restrict__ ws, const u16 *__restrict__ bias,
                                                  u16 *__restrict__ Y, int M, int hw, size_t plane, size_t n) {
    for (size_t t = blockIdx.x * size_t(256) + threadIdx.x; t < n; t += size_t(gridDim.x) * 256) {
        float v = ws[t];
#pragma unroll
        for (int s = 1; s < S; ++s) v += ws[s * plane + t];
        const unsigned i = unsigned(t / hw % M);
        if constexpr (BIAS) v += to_f32<I>(bias[i]);
        Y[t] = WmmaOp<I>::out(wmma_f8(v))[0];
    }
}

// Subsample (C1b "u:"): Xs[n][c][oh][ow] = X[n][c][2 oh][2 ow] into the workspace, one thread
// per VS consecutive outputs of a row (VS = 4 / 2 with a 128 / 64-bit load of the 2 VS inputs
// when W is even and VS | OW, else 1), for the stride-1 kernel on [C, OH*OW] images.
template <int VS>
__global__ __launch_bounds__(256) void c1a_subsample(const u16 *__restrict__ X, u16 *__restrict__ Xs, int H, int W,
                                                     int OH, int OW, unsigned nx, unsigned nvec) {
    const rsrc_t rx = rsrc(X, nx);
    const unsigned ohw = unsigned(OH) * OW;
    for (unsigned t = blockIdx.x * 256u + threadIdx.x; t < nvec; t += gridDim.x * 256u) {
        const unsigned e0 = t * VS, plane = e0 / ohw, pos = e0 - plane * ohw, oh = pos / unsigned(OW),
                       ow = pos - oh * unsigned(OW);
        const unsigned src = plane * unsigned(H) * W + 2 * oh * unsigned(W) + 2 * ow;
        if constexpr (VS == 4) {
            const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rx, int(2 * src), 0, 0);
            u16x4 o;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = u16(v[j]);
            *reinterpret_cast<u16x4a *>(Xs + e0) = o;
        } else if constexpr (VS == 2) {
            const u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rx, int(2 * src), 0, 0);
            u16x2 o;
            o[0] = u16(v[0]);
            o[1] = u16(v[1]);
            *reinterpret_cast<u16x2a *>(Xs + e0) = o;
        } else {
            Xs[e0] = u16(__builtin_amdgcn_raw_buffer_load_b16(rx, int(2 * src), 0, 0));
        }
    }
}

// The geometry c1a computes: x [n, c, h, w] with the description's stride (1 or 2), no padding.
struct C1Geo {
    int n, c, h, w, k, oh, ow, stride;
    const u16 *x, *weight, *bias;
    u16 *y;
};

C1Geo c1_geo(const hmr_conv_desc &d) {
    return {int(d.n), int(d.c), int(d.h), int(d.w), int(d.k), int(d.oh), int(d.ow), int(d.stride[0]),
            in16(d.x), in16(d.weight), in16(d.has_bias ? d.bias : nullptr), out16(d.y)};
}

int64_t c1_sub_bytes(const hmr_conv_desc &d) { return align256(2 * d.n * d.c * d.oh * d.ow); }

template <class C, int I, bool BIAS>
void c1a_launch3(const C1Geo &g, void *ws, hipStream_t s) {
    C1P p;
    p.M = g.k;
    p.K = g.c;
    p.hw = g.oh * g.ow;
    p.hwi = g.h * g.w;
    p.W = g.w;
    p.OW = g.ow;
    p.nimg = g.n;
    p.na = unsigned(p.M) * unsigned(p.K);
    p.N = p.hw;
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, g.n * C::S);
    float *part = static_cast<float *>(ws);
    launch_x(c1a<C, I, BIAS>, grid, C::T, s, g.weight, g.x, g.y, g.bias, part, p);
    if constexpr (C::S > 1) {
        const size_t n = size_t(g.n) * p.M * p.hw;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c1a_reduce<C::S, I, BIAS>, dim3(blocks), 256, s, static_cast<const float *>(part), g.bias,
                 g.y, p.M, p.hw, n, n);
    }
}

template <class C>
void c1a_dispatch(const C1Geo &g, int dtype, void *ws, hipStream_t s) {
    const bool bias = g.bias != nullptr;
    if (dtype == HMR_F16) {
        if (bias) c1a_launch3<C, F32_F16, true>(g, ws, s);
        else c1a_launch3<C, F32_F16, false>(g, ws, s);
    } else {
        if (bias) c1a_launch3<C, F32_BF16, true>(g, ws, s);
        else c1a_launch3<C, F32_BF16, false>(g, ws, s);
    }
}

template <int VS>
void c1a_subsample_vs(const C1Geo &g, u16 *xs, hipStream_t s) {
    const unsigned nvec = unsigned(int64_t(g.n) * g.c * g.oh * g.ow / VS);
    const unsigned blocks = std::min<unsigned>((nvec + 255) / 256, 4096);
    const unsigned nx = unsigned(int64_t(g.n) * g.c * g.h * g.w);
    launch_x(c1a_subsample<VS>, dim3(blocks), 256, s, g.x, xs, g.h, g.w, g.oh, g.ow, nx, nvec);
}

// The workspace of a c1a configuration: the subsampled input ("u:"), then the F32 partial sums
// of a split.
template <class C, bool SUB>
bool c1a_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    bytes = (SUB ? c1_sub_bytes(d) : 0) + (C::S > 1 ? int64_t{4} * C::S * d.n * d.k * d.oh * d.ow : 0);
    return true;  // below 2^40 under the common conditions (every tensor < 2^29 elements)
}

template <class C, bool SUB>
void c1a_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    C1Geo g = c1_geo(d);
    if constexpr (SUB) {
        u16 *xs = static_cast<u16 *>(ws);
        if (g.w % 2 == 0 && g.ow % 4 == 0) c1a_subsample_vs<4>(g, xs, s);
        else if (g.w % 2 == 0 && g.ow % 2 == 0) c1a_subsample_vs<2>(g, xs, s);
        else c1a_subsample_vs<1>(g, xs, s);
        g.x = xs;
        g.h = g.oh;
        g.w = g.ow;
        g.stride = 1;
        c1a_dispatch<C>(g, d.dtype, static_cast<char *>(ws) + c1_sub_bytes(d), s);
    } else {
        c1a_dispatch<C>(g, d.dtype, ws, s);
    }
}

// rocm-exp's legality of a c1a configuration: 1 x 1 without padding (the common conditions),
// the configuration's stride, V | OW for read-skip, and HIP's launch grid limits.
template <class C, bool SUB>
std::string c1a_refusal(const hmr_conv_desc &d) {
    if (d.kh != 1 || d.kw != 1) return "c1a computes 1 x 1 kernels only";
    if (d.padding[0] != 0) return "c1a takes no padding";
    const int stride = SUB || C::SK == 2 ? 2 : 1;
    if (d.stride[0] != stride) return std::string("this c1a configuration takes stride ") + std::to_string(stride);
    if (C::SK == 2 && d.ow % C::V != 0) return "read-skip needs OW to be a multiple of " + std::to_string(C::V);
    if (!half_grid_ok(ceil_div(d.oh * d.ow, C::BN), ceil_div(d.k, C::BM), d.n * C::S, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class C, bool SUB = false>
constexpr HalfConvPath c1a_path(const char *name) {
    return {name, HMR_CONV_FORWARD, c1a_refusal<C, SUB>, c1a_workspace<C, SUB>, c1a_launch<C, SUB>};
}

// ---- c2: 3 x 3 and the stem, NCHW direct (rocm-exp conv/c2.hip; csrc/conv_h_c2.hpp) ---------

int64_t c2_reorder_bytes(const hmr_conv_desc &d) { return align256(2 * d.k * d.c * d.kh * d.kw); }

template <class C, class G, int I, bool BIAS>
void c2_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c2k;
    Prob p;
    p.M = int(d.k);
    p.C = int(d.c);
    p.K = int(d.c) * G::KHW;
    p.H = int(d.h);
    p.W = int(d.w);
    p.OW = int(d.ow);
    p.OWp = C::OP ? (p.OW + C::V - 1) / C::V * C::V : p.OW;
    p.hwi = unsigned(d.h * d.w);
    p.hwo = unsigned(d.oh * d.ow);
    p.OHW = int(d.oh) * p.OWp;
    p.nimg = int(d.n);
    p.na = unsigned(p.M) * unsigned(p.K);
    p.N = C::IP ? int(d.n) * p.OHW : p.OHW;
    const u16 *A = in16(d.weight);
    constexpr bool reorder = C::ORD == RSC && C::GA == 0;
    if constexpr (reorder) {
        u16 *wr = static_cast<u16 *>(ws);
        launch_x(c2_reorder<G::KHW>, dim3(unsigned(d.k)), 256, s, in16(d.weight), wr, int(d.c), int(d.k));
        A = wr;
    }
    float *part = reinterpret_cast<float *>(static_cast<char *>(ws) + (reorder ? c2_reorder_bytes(d) : 0));
    const u16 *bias = in16(d.has_bias ? d.bias : nullptr);
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, (C::IP ? 1 : int(d.n)) * C::S);
    launch_x(c2<C, G, I, BIAS>, grid, C::T, s, A, in16(d.x), out16(d.y), bias, part, p);
    if constexpr (C::S > 1) {
        const size_t n = size_t(d.n) * p.M * p.hwo;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c2_reduce<C::S, I, BIAS>, dim3(blocks), 256, s, static_cast<const float *>(part), bias, out16(d.y),
                 p.M, p.hwo, n, n);
    }
}

template <class C, class G>
void c2_dispatch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    if (d.dtype == HMR_F16) {
        if (d.has_bias) c2_launch4<C, G, F32_F16, true>(d, ws, s);
        else c2_launch4<C, G, F32_F16, false>(d, ws, s);
    } else {
        if (d.has_bias) c2_launch4<C, G, F32_BF16, true>(d, ws, s);
        else c2_launch4<C, G, F32_BF16, false>(d, ws, s);
    }
}

// The geometries of a c2 path: G3 the 3 x 3 padding 1 strides it is built for (1: stride 1, 2:
// stride 2, 3: both), STEM the 7 x 7 stride 2 padding 3 stem. Only the geometries the rules choose
// it for are built (rocm-exp's rp: at stride 2 used scratch memory, LOG-C K9a).
template <class C, int G3, bool STEM>
void c2_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c2k;
    if constexpr (G3 & 1) {
        if (d.kh == 3 && d.stride[0] == 1) return c2_dispatch<C, Geo<3, 1, 1>>(d, ws, s);
    }
    if constexpr ((G3 & 2) != 0 && C::V <= 4) {
        if (d.kh == 3 && d.stride[0] == 2) return c2_dispatch<C, Geo<3, 2, 1>>(d, ws, s);
    }
    if constexpr (STEM && C::V <= 4) {
        if (d.kh == 7) return c2_dispatch<C, Geo<7, 2, 3>>(d, ws, s);
    }
}

template <class C, int G3, bool STEM>
bool c2_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    using namespace c2k;
    bytes = (C::ORD == RSC && C::GA == 0 ? c2_reorder_bytes(d) : 0) +
            (C::S > 1 ? int64_t{4} * C::S * d.n * d.k * d.oh * d.ow : 0);
    return true;
}

// rocm-exp's legality of a c2 configuration (conv/c2.hip, d.unsupported), for the geometries
// built: V | OW (padded rows OP: only when V doesn't divide OW); RSC needs C % 32 == 0, and its
// reorder C * KH * KW <= 8192 (LDS); the gathered A (rp:) 3 x 3 only.
template <class C, int G3, bool STEM>
std::string c2_refusal(const hmr_conv_desc &d) {
    using namespace c2k;
    const bool s1 = (G3 & 1) && d.kh == 3 && d.padding[0] == 1 && d.stride[0] == 1;
    const bool s2 = (G3 & 2) && d.kh == 3 && d.padding[0] == 1 && d.stride[0] == 2;
    const bool stem = STEM && d.kh == 7 && d.padding[0] == 3 && d.stride[0] == 2;
    if (!s1 && !s2 && !stem) {
        return std::string("this c2 configuration takes") + (G3 & 1 ? " 3 x 3 stride 1 padding 1" : "") +
               (G3 & 2 ? " 3 x 3 stride 2 padding 1" : "") + (STEM ? " 7 x 7 stride 2 padding 3" : "") + " only";
    }
    if (!C::OP && d.ow % C::V) return "OW must be a multiple of " + std::to_string(C::V);
    if (C::OP && d.ow % C::V == 0) return "padded rows only when V doesn't divide OW";
    if (C::ORD == RSC && d.c % 32) return "RSC needs C % 32 == 0";
    if (C::ORD == RSC && C::GA == 0 && d.c * d.kh * d.kw > 8192) return "the RSC reorder needs C * KH * KW <= 8192";
    const int64_t owp = C::OP ? ceil_div(d.ow, C::V) * C::V : d.ow;
    const int64_t ohw = d.oh * owp;
    const int64_t n_col = C::IP ? d.n * ohw : ohw;
    if (n_col > INT32_MAX ||
        !half_grid_ok(ceil_div(n_col, C::BN), ceil_div(d.k, C::BM), (C::IP ? 1 : d.n) * C::S, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    if (C::ORD == RSC && C::GA == 0 && !half_grid_ok(d.k, 1, 1, 256)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class C, int G3, bool STEM>
constexpr HalfConvPath c2_path(const char *name) {
    return {name, HMR_CONV_FORWARD, c2_refusal<C, G3, STEM>, c2_workspace<C, G3, STEM>, c2_launch<C, G3, STEM>};
}

// ---- c3: through an internal NHWC copy (rocm-exp conv/c3.hip; csrc/conv_h_c3.hpp) -----------
//
// One prep dispatch reorders W to [K][KH][KW][C] (3 x 3) and copies X to X' = NHWC (1 x 1: only
// the sampled OH x OW pixels) in the workspace; the convolution reads X' 16 bytes along C.

int64_t c3_wr_bytes(const hmr_conv_desc &d) { return d.kh == 1 ? 0 : align256(2 * d.k * d.c * d.kh * d.kw); }
int64_t c3_xn_bytes(const hmr_conv_desc &d) {
    const int64_t hd = d.kh == 1 ? d.oh : d.h, wd = d.kh == 1 ? d.ow : d.w;
    return align256(2 * d.n * hd * wd * d.c);
}

template <class C, class G, int I, bool BIAS>
void c3_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c3k;
    char *wsb = static_cast<char *>(ws);
    u16 *wr = reinterpret_cast<u16 *>(wsb);
    u16 *xn = reinterpret_cast<u16 *>(wsb + c3_wr_bytes(d));
    float *part = reinterpret_cast<float *>(wsb + c3_wr_bytes(d) + c3_xn_bytes(d));
    PrepP q;
    q.K = int(d.k);
    q.C = int(d.c);
    q.H = int(d.h);
    q.W = int(d.w);
    q.Hd = G::KHW == 1 ? int(d.oh) : int(d.h);
    q.Wd = G::KHW == 1 ? int(d.ow) : int(d.w);
    q.Hx = q.Hd;
    q.Wx = q.Wd;
    q.SS = G::KHW == 1 ? int(d.stride[0]) : 1;
    q.P = 0;
    q.nimg = int(d.n);
    q.nrb = G::KHW > 1 ? int(d.k) : 0;
    q.nct = (q.C + 31) / 32;
    q.npt = (q.Hd * q.Wd + 63) / 64;
    q.nx = unsigned(d.n * d.c * d.h * d.w);
    launch_x(c3_prep<G::KHW>, dim3(unsigned(q.nrb + q.nimg * q.nct * q.npt)), 256, s, in16(d.weight), wr, in16(d.x),
             xn, q);
    Prob p;
    p.M = int(d.k);
    p.C = int(d.c);
    p.K = int(d.c) * G::KHW;
    p.H = q.Hd;
    p.W = q.Wd;
    p.Hx = q.Hx;
    p.Wx = q.Wx;
    p.OW = int(d.ow);
    p.hwo = unsigned(d.oh * d.ow);
    p.nimg = int(d.n);
    p.N = C::IP ? int(d.n) * int(p.hwo) : int(p.hwo);
    p.na = unsigned(p.M) * unsigned(p.K);
    p.nx = unsigned(size_t(d.n) * q.Hx * q.Wx * d.c);
    const u16 *A = G::KHW > 1 ? wr : in16(d.weight);
    const u16 *bias = in16(d.has_bias ? d.bias : nullptr);
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, (C::IP ? 1 : int(d.n)) * C::S);
    launch_x(c3<C, G, I, BIAS>, grid, C::T, s, A, static_cast<const u16 *>(xn), out16(d.y), bias, part, p);
    if constexpr (C::S > 1) {
        const size_t n = size_t(d.n) * p.M * p.hwo;
        const unsigned blocks = unsigned(std::min<size_t>((n + 255) / 256, 2048));
        launch_x(c3_reduce<C::S, I, BIAS>, dim3(blocks), 256, s, static_cast<const float *>(part), bias, out16(d.y),
                 p.M, p.hwo, n, n);
    }
}

template <class C, class G>
void c3_dispatch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    if (d.dtype == HMR_F16) {
        if (d.has_bias) c3_launch4<C, G, F32_F16, true>(d, ws, s);
        else c3_launch4<C, G, F32_F16, false>(d, ws, s);
    } else {
        if (d.has_bias) c3_launch4<C, G, F32_BF16, true>(d, ws, s);
        else c3_launch4<C, G, F32_BF16, false>(d, ws, s);
    }
}

// K3: the 3 x 3 kernels (strides 1 and 2) are built; K1: the 1 x 1 ones (both strides through the
// prep's sampling).
template <class C, bool K1, bool K3>
void c3_launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
    using namespace c3k;
    if constexpr (K1) {
        if (d.kh == 1) return c3_dispatch<C, Geo<1, 1, 0>>(d, ws, s);
    }
    if constexpr (K3) {
        if (d.kh == 3 && d.stride[0] == 1) return c3_dispatch<C, Geo<3, 1, 1>>(d, ws, s);
        if (d.kh == 3) return c3_dispatch<C, Geo<3, 2, 1>>(d, ws, s);
    }
}

template <class C, bool K1, bool K3>
bool c3_workspace(const hmr_conv_desc &d, int64_t &bytes) {
    bytes = c3_wr_bytes(d) + c3_xn_bytes(d) + (C::S > 1 ? int64_t{4} * C::S * d.n * d.k * d.oh * d.ow : 0);
    return true;
}

// rocm-exp's legality of c3 (conv/c3.hip): 1 x 1 padding 0 or 3 x 3 padding 1, stride 1 or 2;
// C % 32 == 0 (16-byte loads along C of X'); 3 x 3: C * 9 <= 8192 (the reorder's LDS).
template <class C, bool K1, bool K3>
std::string c3_refusal(const hmr_conv_desc &d) {
    const bool k1 = K1 && d.kh == 1 && d.padding[0] == 0;
    const bool k3 = K3 && d.kh == 3 && d.padding[0] == 1;
    if ((!k1 && !k3) || (d.stride[0] != 1 && d.stride[0] != 2)) {
        return std::string("this c3 configuration takes") + (K1 ? " 1 x 1 padding 0" : "") +
               (K3 ? " 3 x 3 padding 1" : "") + " at stride 1 or 2 only";
    }
    if (d.c % 32) return "c3 needs C % 32 == 0";
    if (k3 && d.c * 9 > 8192) return "c3 needs C * 9 <= 8192 for 3 x 3";
    const int64_t hd = d.kh == 1 ? d.oh : d.h, wd = d.kh == 1 ? d.ow : d.w;
    const int64_t pblocks = (d.kh > 1 ? d.k : 0) + d.n * ceil_div(d.c, 32) * ceil_div(hd * wd, 64);
    const int64_t n_col = C::IP ? d.n * d.oh * d.ow : d.oh * d.ow;
    if (pblocks > INT32_MAX || n_col > INT32_MAX || !half_grid_ok(pblocks, 1, 1, 256) ||
        !half_grid_ok(ceil_div(n_col, C::BN), ceil_div(d.k, C::BM), (C::IP ? 1 : d.n) * C::S, C::T)) {
        return "grid exceeds HIP launch limits";
    }
    return "";
}

template <class C, bool K1, bool K3>
constexpr HalfConvPath c3_path(const char *name) {
    return {name, HMR_CONV_FORWARD, c3_refusal<C, K1, K3>, c3_workspace<C, K1, K3>, c3_launch<C, K1, K3>};
}

}  // namespace

// The forward paths, in the order of their numbers (csrc/conv.hip). Names are rocm-exp's.
const HalfConvPath *half_forward_paths() {
    static const HalfConvPath paths[] = {
    // c1a, stride 1 (MR, GW, V, WM, WN, S, PF, SK, KS).
    c1a_path<C1Cfg<2, 1, 8, 4, 2, 1, 1>>("c1a:128x256p1"),
    c1a_path<C1Cfg<2, 1, 4, 4, 1>>("c1a:128x64v4"),
    c1a_path<C1Cfg<2, 1, 4, 4, 1, 1, 1>>("c1a:128x64v4p1"),
    c1a_path<C1Cfg<2, 1, 4, 4, 1, 8, 1, 1, 2>>("c1a:128x64v4s8p1k2"),
    c1a_path<C1Cfg<2, 1, 4, 8, 1>>("c1a:256x64v4"),
    c1a_path<C1Cfg<2, 1, 4, 8, 1, 1, 1>>("c1a:256x64v4p1"),
    c1a_path<C1Cfg<1, 1, 4, 2, 1>>("c1a:32x64v4w2"),
    c1a_path<C1Cfg<1, 1, 4, 2, 1, 1, 1>>("c1a:32x64v4w2p1"),
    c1a_path<C1Cfg<1, 1, 4, 2, 1, 1, 2>>("c1a:32x64v4w2p2"),
    c1a_path<C1Cfg<1, 1, 4, 2, 1, 1, 2, 1, 2>>("c1a:32x64v4w2p2k2"),
    c1a_path<C1Cfg<2, 1, 8, 2, 2>>("c1a:64x256"),
    c1a_path<C1Cfg<1, 1, 4, 4, 1>>("c1a:64x64v4"),
    // c1a, stride 2: read-skip ("r") and subsample first ("u:").
    c1a_path<C1Cfg<2, 2, 2, 4, 1, 1, 0, 2>>("c1a:128x64v2r"),
    c1a_path<C1Cfg<1, 4, 1, 1, 1, 1, 0, 2>>("c1a:16x64v1r"),
    c1a_path<C1Cfg<2, 4, 1, 8, 1, 1, 0, 2>>("c1a:256x64v1r"),
    c1a_path<C1Cfg<2, 2, 2, 8, 1, 1, 1, 2>>("c1a:256x64v2rp1"),
    c1a_path<C1Cfg<1, 2, 2, 4, 1, 1, 0, 2>>("c1a:64x64v2r"),
    c1a_path<C1Cfg<1, 2, 2, 4, 1, 1, 1, 2>>("c1a:64x64v2rp1"),
    c1a_path<C1Cfg<2, 1, 4, 4, 1, 1, 1>, true>("c1a:u:128x64v4p1"),
    c1a_path<C1Cfg<1, 1, 4, 2, 1, 1, 2>, true>("c1a:u:32x64v4w2p2"),
    // c2 (MR, GW, V, WM, WN, ORD, RU, S, PF, OP; GACfg 4 = W reordered in registers).
    c2_path<c2k::Cfg<1, 2, 4, 4, 1, c2k::CRS, 4, 1, 1>, 0, true>("c2:c:64x128v4hp"),
    c2_path<c2k::Cfg<1, 1, 4, 4, 1, c2k::CRS, 4, 8, 1, true>, 3, false>("c2:c:64x64v4hos8p"),
    c2_path<c2k::Cfg<1, 1, 4, 4, 1, c2k::CRS, 4, 1, 1>, 0, true>("c2:c:64x64v4hp"),
    c2_path<c2k::Cfg<2, 1, 4, 4, 1, c2k::RSC, 4, 1, 1>, 3, false>("c2:r:128x64v4hp"),
    c2_path<c2k::Cfg<1, 1, 4, 4, 1, c2k::RSC, 4>, 3, false>("c2:r:64x64v4h"),
    c2_path<c2k::GACfg<c2k::Cfg<1, 1, 4, 4, 1, c2k::RSC, 4, 1, 1>, 4>, 1, false>("c2:rp:64x64v4hp"),
    // c3 (MR, GW, WM, WN, S, PF, IP, KS).
    c3_path<c3k::Cfg<2, 4, 4, 2, 1, 1, true>, true, false>("c3:n:128x128pi"),
    c3_path<c3k::Cfg<2, 4, 4, 1, 1, 1, true>, false, true>("c3:n:128x64pi"),
    c3_path<c3k::Cfg<2, 4, 8, 1, 1, 1, true>, false, true>("c3:n:256x64pi"),
    c3_path<c3k::Cfg<1, 4, 4, 1, 1, 1, false, 2>, false, true>("c3:n:64x64pk2"),
    c3_path<c3k::Cfg<1, 4, 4, 1, 4, 1, false, 2>, false, true>("c3:n:64x64s4pk2"),
    };
    static_assert(sizeof paths / sizeof paths[0] == kHalfForwardPaths, "kHalfForwardPaths");
    return paths;
}

}  // namespace hmr
