// The half-precision gradients of the weight of hmr_conv (M4 step 8, csrc/conv_h.hpp): rocm-exp's
// c6n (1 x 1, NCHW direct NT GEMM; "/r" reads stride 2 by skipping), c6t (3 x 3 and the stem,
// NCHW direct with input-row windows in registers; "/gKG" sums KG groups of the reduction inside
// a block) and c6g (3 x 3 through internal NHWC copies), with the configurations the K9 rules
// choose (rocm-exp conv/wrw_rules.py, k9b_rules.py). The reduction over (n, oh, ow) may be split
// ("/sS", chosen with the configuration by the rules, csrc/conv.hip half_weight_split): S F32
// partial sums in the workspace, added in split order and rounded once. Padding positions of the
// input are zeros that take part (0 * inf = NaN), as on the CPU.
#include <algorithm>

#include "conv_h.hpp"
#include "conv_h_c6g.hpp"
#include "conv_h_c6n.hpp"
#include "conv_h_c6t.hpp"

namespace hmr {
namespace {

// The kernels divide by multiplying: x / d as (x * m) >> 40 with m = ceil(2^40 / d), for x up to
// `xmax`. With e = m * d - 2^40 (0 <= e < d), the quotient is exact when xmax * e < 2^40, and the
// 64-bit product doesn't overflow when xmax * m < 2^64 (review/M4.md step 8, section 2 item 2;
// rocm-exp states no range).
bool magic_exact(uint64_t xmax, uint64_t d) {
    if (d == 0) return false;
    const unsigned __int128 two40 = (unsigned __int128)1 << 40;
    const unsigned __int128 m = (two40 + d - 1) / d, e = m * d - two40;
    return (unsigned __int128)xmax * e < two40 && (unsigned __int128)xmax * m < ((unsigned __int128)1 << 64);
}

// The reduction (n, oh, ow) as the kernels index it: R = N * OH * OW positions, each split into
// an image (/ P) and, for the row windows and read-skip, a row (/ OW).
std::string reduction_refusal(const hmr_conv_desc &d) {
    const uint64_t P = uint64_t(d.oh * d.ow), R = uint64_t(d.n) * P;
    if (R > 0 && !magic_exact(R - 1, P)) return "the reduction is too long for the kernel's division by OH * OW";
    if (P > 0 && !magic_exact(P - 1, uint64_t(d.ow))) return "the image is too large for the kernel's division by OW";
    return "";
}

// ---- c6n: 1 x 1 (rocm-exp conv/c6n.hip; csrc/conv_h_c6n.hpp) -------------------------------

int64_t c6n_sub_bytes(const hmr_conv_desc &d) { return d.stride[0] == 2 ? align256(2 * d.n * d.c * d.oh * d.ow) : 0; }

template <class C, bool RS, int I>
void c6n_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s, int S) {
    using namespace c6nk;
    P p;
    p.M = int(d.k);
    p.N = int(d.c);
    p.S = S;
    p.Pp = unsigned(d.oh * d.ow);
    p.R = unsigned(d.n) * p.Pp;
    p.na = unsigned(d.n * d.k * d.oh * d.ow);
    p.nb = unsigned(d.n * d.c) * p.Pp;
    p.magic = ((1ull << 40) + p.Pp - 1) / p.Pp;
    p.OW = unsigned(d.ow);
    p.W = unsigned(d.w);
    p.HW = unsigned(d.h * d.w);
    p.magic_ow = ((1ull << 40) + p.OW - 1) / p.OW;
    const u16 *X = in16(d.x);
    char *wsb = static_cast<char *>(ws);
    if constexpr (RS) p.nb = unsigned(d.n * d.c * d.h * d.w);
    if (d.stride[0] == 2 && !RS) {
        u16 *Xs = reinterpret_cast<u16 *>(wsb);
        const size_t n = size_t(d.n) * d.c * p.Pp;
        launch_x(c6_subsample, dim3(unsigned(std::min<size_t>((n + 255) / 256, 4096))), 256, s, X, Xs, int(d.h),
                 int(d.w), int(d.oh), int(d.ow), n);
        X = Xs;
    }
    float *part = reinterpret_cast<float *>(wsb + (RS ? 0 : c6n_sub_bytes(d)));
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, unsigned(S));
    launch_x(c6n<C, I, RS>, grid, C::T, s, in16(d.y), X, out16(d.weight), part, p);
    if (S > 1) {
        const size_t plane = size_t(p.M) * p.N;
        launch_x(c6nk::c6_reduce<I>, dim3(unsigned(std::min<size_t>((plane + 255) / 256, 2048))), 256, s,
                 static_cast<const float *>(part), out16(d.weight), plane, S);
    }
}

template <class C, bool RS>
void c6n_launch_named(const hmr_conv_desc &d, void *ws, hipStream_t s, const char *name) {
    const int S = int(half_weight_split(d, name));
    const bool rs = RS && d.stride[0] == 2;
    if (d.dtype == HMR_F16) {
        if (rs) c6n_launch4<C, true, F32_F16>(d, ws, s, S);
        else c6n_launch4<C, false, F32_F16>(d, ws, s, S);
    } else {
        if (rs) c6n_launch4<C, true, F32_BF16>(d, ws, s, S);
        else c6n_launch4<C, false, F32_BF16>(d, ws, s, S);
    }
}

bool c6n_workspace_named(const hmr_conv_desc &d, int64_t &bytes, const char *name, bool rs) {
    const int64_t S = half_weight_split(d, name);
    bytes = (rs && d.stride[0] == 2 ? 0 : c6n_sub_bytes(d)) + (S > 1 ? int64_t{4} * S * d.k * d.c : 0);
    return true;
}

// rocm-exp's legality of c6n (conv/c6n.hip): 1 x 1 padding 0 at stride 1 or 2, U | OH * OW,
// read-skip (stride 2): U | OW; and the range of the division.
std::string c6n_refusal_u(const hmr_conv_desc &d, int U, bool rs) {
    if (d.kh != 1 || d.padding[0] != 0 || (d.stride[0] != 1 && d.stride[0] != 2)) {
        return "c6n takes 1 x 1 padding 0 at stride 1 or 2 only";
    }
    if ((d.oh * d.ow) % U) return "c6n's load width " + std::to_string(U) + " must divide OH * OW";
    if (rs && d.stride[0] == 2 && d.ow % U) return "c6n's read-skip needs its load width to divide OW";
    return reduction_refusal(d);
}

// ---- c6t: 3 x 3 and the stem (rocm-exp conv/c6t.hip; csrc/conv_h_c6t.hpp) -----------------

template <class C, class G, int U, int UA, bool SC, int I, int KG>
void c6t_launch5(const hmr_conv_desc &d, void *ws, hipStream_t s, int S) {
    using namespace c6tk;
    P p;
    p.M = int(d.k);
    p.N = int(d.c * d.kh * d.kw);
    p.S = S;
    p.Pp = unsigned(d.oh * d.ow);
    p.OW = unsigned(d.ow);
    p.H = unsigned(d.h);
    p.W = unsigned(d.w);
    p.C = unsigned(d.c);
    p.R = unsigned(d.n) * p.Pp;
    p.na = unsigned(d.n * d.k * d.oh * d.ow);
    p.nb = unsigned(d.n * d.c * d.h * d.w);
    p.magic_p = ((1ull << 40) + p.Pp - 1) / p.Pp;
    p.magic_ow = ((1ull << 40) + p.OW - 1) / p.OW;
    float *part = static_cast<float *>(ws);
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, unsigned(S));
    launch_x(c6t<C, G, U, UA, SC, I, KG>, grid, C::T * KG, s, in16(d.y), in16(d.x), out16(d.weight), part, p);
    if (S > 1) {
        const size_t plane = size_t(p.M) * p.N;
        launch_x(c6tk::c6_reduce<I>, dim3(unsigned(std::min<size_t>((plane + 255) / 256, 2048))), 256, s,
                 static_cast<const float *>(part), out16(d.weight), plane, S);
    }
}

// The load widths of the shape (rocm-exp's launch3): U output columns per load, UA, and the
// scalar loads SC when no vector width divides the input rows.
template <class C, class G, int I, int KG>
void c6t_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s, int S) {
    const int64_t ow = d.ow, pp = d.oh * d.ow, w = d.w;
    auto al = [&](int u) { return std::min(8, u * G::S); };
    if (ow % 8 == 0 && pp % 8 == 0 && w % al(8) == 0) c6t_launch5<C, G, 8, 8, false, I, KG>(d, ws, s, S);
    else if (!G::KH7 && ow % 4 == 0 && pp % 8 == 0 && w % al(4) == 0) c6t_launch5<C, G, 4, 8, false, I, KG>(d, ws, s, S);
    else if (!G::KH7 && ow % 2 == 0 && pp % 4 == 0 && w % al(2) == 0) c6t_launch5<C, G, 2, 4, false, I, KG>(d, ws, s, S);
    else if (w % al(1) == 0) c6t_launch5<C, G, 1, 1, false, I, KG>(d, ws, s, S);
    else c6t_launch5<C, G, 1, 1, true, I, KG>(d, ws, s, S);
}

template <class C, bool STEM, int KG>
void c6t_dispatch(const hmr_conv_desc &d, void *ws, hipStream_t s, int S) {
    using namespace c6tk;
    const bool f16 = d.dtype == HMR_F16;
    if constexpr (STEM) {
        if (f16) c6t_launch4<C, Geo<7, 7, 2, 3>, F32_F16, KG>(d, ws, s, S);
        else c6t_launch4<C, Geo<7, 7, 2, 3>, F32_BF16, KG>(d, ws, s, S);
    } else if (d.stride[0] == 1) {
        if (f16) c6t_launch4<C, Geo<3, 3, 1, 1>, F32_F16, KG>(d, ws, s, S);
        else c6t_launch4<C, Geo<3, 3, 1, 1>, F32_BF16, KG>(d, ws, s, S);
    } else {
        if (f16) c6t_launch4<C, Geo<3, 3, 2, 1>, F32_F16, KG>(d, ws, s, S);
        else c6t_launch4<C, Geo<3, 3, 2, 1>, F32_BF16, KG>(d, ws, s, S);
    }
}

// rocm-exp's legality of c6t (conv/c6t.hip): 3 x 3 padding 1 at stride 1 or 2, or (the stem
// configurations) 7 x 7 padding 3 stride 2 with C * 49 <= 160 (one column block); and the range
// of the division.
std::string c6t_refusal_stem(const hmr_conv_desc &d, bool stem) {
    const bool g3 = d.kh == 3 && d.padding[0] == 1 && (d.stride[0] == 1 || d.stride[0] == 2);
    const bool g7 = d.kh == 7 && d.padding[0] == 3 && d.stride[0] == 2;
    if (stem && !g7) return "this c6t configuration takes the 7 x 7 stride 2 padding 3 stem only";
    if (!stem && !g3) return "this c6t configuration takes 3 x 3 padding 1 at stride 1 or 2 only";
    if (stem && d.c * 49 > 160) return "the stem configurations take C * 49 <= 160";
    return reduction_refusal(d);
}

// ---- c6g: 3 x 3 through NHWC copies (rocm-exp conv/c6g.hip; csrc/conv_h_c6g.hpp) -----------

int64_t c6g_copies_bytes(const hmr_conv_desc &d) {
    return align256(2 * d.n * d.oh * d.ow * d.k) + align256(2 * d.n * d.h * d.w * d.c);
}

template <class C, int I>
void c6g_launch4(const hmr_conv_desc &d, void *ws, hipStream_t s, int S) {
    using namespace c6gk;
    const int OH = int(d.oh), OW = int(d.ow), Pp = OH * OW;
    const size_t rows = size_t(d.n) * Pp;
    char *wsb = static_cast<char *>(ws);
    u16 *dYt = reinterpret_cast<u16 *>(wsb);
    u16 *Xt = reinterpret_cast<u16 *>(wsb + align256(int64_t(rows) * d.k * 2));
    float *part = reinterpret_cast<float *>(wsb + c6g_copies_bytes(d));
    const int K = int(d.k), Cc = int(d.c), H = int(d.h), W = int(d.w);
    PrepQ q;
    q.t[0] = Tr{in16(d.y), dYt, K, OH, OW, (K + 31) / 32, (Pp + 63) / 64, unsigned(rows * K)};
    q.t[1] = Tr{in16(d.x), Xt, Cc, H, W, (Cc + 31) / 32, (H * W + 63) / 64, unsigned(d.n * d.c * d.h * d.w)};
    q.nimg = int(d.n);
    q.nb0 = q.nimg * q.t[0].nct * q.t[0].npt;
    launch_x(prep, dim3(unsigned(q.nb0 + q.nimg * q.t[1].nct * q.t[1].npt)), 256, s, q);
    G p;
    p.M = K;
    p.N = 9 * Cc;
    p.K = int(rows);
    p.C = Cc;
    p.H = H;
    p.W = W;
    p.OH = OH;
    p.OW = OW;
    p.P = Pp;
    p.str = int(d.stride[0]);
    p.na = unsigned(rows * K);
    p.nx = unsigned(d.n * d.c * d.h * d.w);
    const dim3 grid((p.N + C::BN - 1) / C::BN, (p.M + C::BM - 1) / C::BM, unsigned(S));
    launch_x(gemm<C, I>, grid, C::T, s, static_cast<const u16 *>(dYt), static_cast<const u16 *>(Xt),
             out16(d.weight), part, p);
    launch_x(reorder<I>, dim3(unsigned(p.M)), 256, s, static_cast<const float *>(part), out16(d.weight), S, p.M,
             p.N, p.C);
}

// ---- the table entries ---------------------------------------------------------------------
//
// Each entry is a distinct function instance (the name is a template argument), so the launch
// can find its split from the rules by its name.

template <const char *NAME, class C, bool RS>
struct C6nPath {
    static void launch(const hmr_conv_desc &d, void *ws, hipStream_t s) { c6n_launch_named<C, RS>(d, ws, s, NAME); }
    static bool workspace(const hmr_conv_desc &d, int64_t &bytes) { return c6n_workspace_named(d, bytes, NAME, RS); }
    static std::string refusal(const hmr_conv_desc &d) {
        std::string why = c6n_refusal_u(d, C::U, RS);
        if (!why.empty()) return why;
        if (!half_grid_ok(ceil_div(d.c, C::BN), ceil_div(d.k, C::BM), half_weight_split(d, NAME), C::T)) {
            return "grid exceeds HIP launch limits";
        }
        return "";
    }
    static constexpr HalfConvPath path() { return {NAME, HMR_CONV_BACKWARD_WEIGHT, refusal, workspace, launch}; }
};

template <const char *NAME, class C, bool STEM, int KG>
struct C6tPath {
    static void launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
        c6t_dispatch<C, STEM, KG>(d, ws, s, int(half_weight_split(d, NAME)));
    }
    static bool workspace(const hmr_conv_desc &d, int64_t &bytes) {
        const int64_t S = half_weight_split(d, NAME);
        bytes = S > 1 ? int64_t{4} * S * d.k * d.c * d.kh * d.kw : 0;
        return true;
    }
    static std::string refusal(const hmr_conv_desc &d) {
        std::string why = c6t_refusal_stem(d, STEM);
        if (!why.empty()) return why;
        if (!half_grid_ok(ceil_div(d.c * d.kh * d.kw, C::BN), ceil_div(d.k, C::BM), half_weight_split(d, NAME),
                          C::T * KG)) {
            return "grid exceeds HIP launch limits";
        }
        return "";
    }
    static constexpr HalfConvPath path() { return {NAME, HMR_CONV_BACKWARD_WEIGHT, refusal, workspace, launch}; }
};

template <const char *NAME, class C>
struct C6gPath {
    static void launch(const hmr_conv_desc &d, void *ws, hipStream_t s) {
        const int S = int(half_weight_split(d, NAME));
        if (d.dtype == HMR_F16) c6g_launch4<C, F32_F16>(d, ws, s, S);
        else c6g_launch4<C, F32_BF16>(d, ws, s, S);
    }
    static bool workspace(const hmr_conv_desc &d, int64_t &bytes) {
        const int64_t S = half_weight_split(d, NAME);
        bytes = c6g_copies_bytes(d) + (S > 1 ? int64_t{4} * S * d.k * 9 * d.c : int64_t{2} * d.k * 9 * d.c);
        return true;
    }
    // rocm-exp's legality (conv/c6g.hip): 3 x 3 padding 1 at stride 1 or 2, K_out % 8, C % 8
    // (the copies' 16-byte stores; C % V, V = 8); and the reorder's LDS row of 4608 elements,
    // 9 C <= 4608 (only a comment in rocm-exp, review/M4.md step 8, section 2 item 1).
    static std::string refusal(const hmr_conv_desc &d) {
        if (d.kh != 3 || d.padding[0] != 1 || (d.stride[0] != 1 && d.stride[0] != 2)) {
            return "c6g takes 3 x 3 padding 1 at stride 1 or 2 only";
        }
        if (d.k % 8 || d.c % C::V) return "c6g needs K_out % 8 == 0 and C % " + std::to_string(C::V) + " == 0";
        if (9 * d.c > 4608) return "c6g's reorder takes C <= 512";
        const int64_t pblocks = d.n * (ceil_div(d.k, 32) * ceil_div(d.oh * d.ow, 64) +
                                       ceil_div(d.c, 32) * ceil_div(d.h * d.w, 64));
        if (pblocks > INT32_MAX || !half_grid_ok(pblocks, 1, 1, 256) || !half_grid_ok(d.k, 1, 1, 256) ||
            !half_grid_ok(ceil_div(d.c * 9, C::BN), ceil_div(d.k, C::BM), half_weight_split(d, NAME), C::T)) {
            return "grid exceeds HIP launch limits";
        }
        return "";
    }
    static constexpr HalfConvPath path() { return {NAME, HMR_CONV_BACKWARD_WEIGHT, refusal, workspace, launch}; }
};

constexpr char k6n_128x128p[] = "c6n:n:128x128p", k6n_128x128pu1[] = "c6n:n:128x128pu1",
               k6n_128x128pu1r[] = "c6n:n:128x128pu1/r", k6n_128x128pu4[] = "c6n:n:128x128pu4",
               k6n_128x128pu4r[] = "c6n:n:128x128pu4/r", k6n_128x64p[] = "c6n:n:128x64p",
               k6n_256x128p[] = "c6n:n:256x128p", k6n_64x128p[] = "c6n:n:64x128p", k6n_64x64p[] = "c6n:n:64x64p",
               k6n_64x64pu1[] = "c6n:n:64x64pu1", k6n_64x64pu1r[] = "c6n:n:64x64pu1/r",
               k6n_64x64pu4[] = "c6n:n:64x64pu4", k6n_64x64pu4r[] = "c6n:n:64x64pu4/r";
constexpr char k6t_128x192p[] = "c6t:t:128x192p", k6t_32x160p[] = "c6t:t:32x160p",
               k6t_64x160pg2[] = "c6t:t:64x160p/g2", k6t_64x192p[] = "c6t:t:64x192p",
               k6t_64x192pg2[] = "c6t:t:64x192p/g2", k6t_64x48p[] = "c6t:t:64x48p", k6t_64x48pg4[] = "c6t:t:64x48p/g4",
               k6t_64x96p[] = "c6t:t:64x96p", k6t_64x96pg4[] = "c6t:t:64x96p/g4";
constexpr char k6g_128x256[] = "c6g:g:128x256";

}  // namespace

// The paths of the weight's gradient, in the order of their numbers (csrc/conv.hip).
const HalfConvPath *half_backward_weight_paths() {
    using c6nk::Cfg;
    static const HalfConvPath paths[] = {
        // c6n (MR, NR, WM, WN, PF, KS, U).
        C6nPath<k6n_128x128p, Cfg<2, 4, 4, 2>, false>::path(),
        C6nPath<k6n_128x128pu1, Cfg<2, 4, 4, 2, 1, 1, 1>, false>::path(),
        C6nPath<k6n_128x128pu1r, Cfg<2, 4, 4, 2, 1, 1, 1>, true>::path(),
        C6nPath<k6n_128x128pu4, Cfg<2, 4, 4, 2, 1, 1, 4>, false>::path(),
        C6nPath<k6n_128x128pu4r, Cfg<2, 4, 4, 2, 1, 1, 4>, true>::path(),
        C6nPath<k6n_128x64p, Cfg<4, 2, 2, 2>, false>::path(),
        C6nPath<k6n_256x128p, Cfg<4, 4, 4, 2>, false>::path(),
        C6nPath<k6n_64x128p, Cfg<2, 4, 2, 2>, false>::path(),
        C6nPath<k6n_64x64p, Cfg<2, 2, 2, 2>, false>::path(),
        C6nPath<k6n_64x64pu1, Cfg<2, 2, 2, 2, 1, 1, 1>, false>::path(),
        C6nPath<k6n_64x64pu1r, Cfg<2, 2, 2, 2, 1, 1, 1>, true>::path(),
        C6nPath<k6n_64x64pu4, Cfg<2, 2, 2, 2, 1, 1, 4>, false>::path(),
        C6nPath<k6n_64x64pu4r, Cfg<2, 2, 2, 2, 1, 1, 4>, true>::path(),
        // c6t (MR, NR, WM, WN), the stem, KG.
        C6tPath<k6t_128x192p, c6tk::Cfg<2, 6, 4, 2>, false, 1>::path(),
        C6tPath<k6t_32x160p, c6tk::Cfg<1, 5, 2, 2>, true, 1>::path(),
        C6tPath<k6t_64x160pg2, c6tk::Cfg<2, 5, 2, 2>, true, 2>::path(),
        C6tPath<k6t_64x192p, c6tk::Cfg<2, 6, 2, 2>, false, 1>::path(),
        C6tPath<k6t_64x192pg2, c6tk::Cfg<2, 6, 2, 2>, false, 2>::path(),
        C6tPath<k6t_64x48p, c6tk::Cfg<2, 3, 2, 1>, false, 1>::path(),
        C6tPath<k6t_64x48pg4, c6tk::Cfg<2, 3, 2, 1>, false, 4>::path(),
        C6tPath<k6t_64x96p, c6tk::Cfg<2, 3, 2, 2>, false, 1>::path(),
        C6tPath<k6t_64x96pg4, c6tk::Cfg<2, 3, 2, 2>, false, 4>::path(),
        // c6g (c5n's MR, GW, V, VA, WM, WN).
        C6gPath<k6g_128x256, c5nk::Cfg<2, 1, 8, 4, 4, 2>>::path(),
    };
    static_assert(sizeof paths / sizeof paths[0] == kHalfBackwardWeightPaths, "kHalfBackwardWeightPaths");
    return paths;
}

}  // namespace hmr
