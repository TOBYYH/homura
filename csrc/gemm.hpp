// Shared by the matrix product sources (csrc/gemm.hip, csrc/gemm_s.hip, csrc/gemm_h.hip): the
// writeback of cpu::gemm, and the interface of the S and H series' paths, which gemm.hip selects
// and launches.
#pragma once

#include <string>

#include "elem.hpp"
#include "kernel.hpp"

namespace hmr {
namespace {

// The type a dtype's products accumulate in on the generic path (and are staged in): the
// computation type for floats, 64 bits for integers.
template <int DT>
struct Acc {
    using A = int64_t;
};
template <>
struct Acc<HMR_F32> {
    using A = float;
};
template <>
struct Acc<HMR_F64> {
    using A = double;
};
template <>
struct Acc<HMR_F16> {
    using A = float;
};
template <>
struct Acc<HMR_BF16> {
    using A = float;
};

// The output element of the product `p`, with the input element at `c` (read only if needed),
// in cpu::gemm's steps: alpha * p (skipped for alpha == 1), then beta * c + that (beta * c
// skipped for beta == 1), each rounded to the computation type (f32 for half precision, whose
// result is rounded to the dtype once at the end); integers wrap.
template <int DT>
__device__ inline typename Elem<DT>::T write(const hmr_gemm_desc &d, typename Acc<DT>::A p,
                                             const typename Elem<DT>::T *c) {
    if constexpr (Elem<DT>::kind == kFloat) {
        using C = typename Comp<DT>::C;
        if (!d.scaled) return down<DT>(p);
        C alpha = static_cast<C>(d.alpha), beta = static_cast<C>(d.beta);
        C a = alpha == C(1) ? p : p * alpha;
        if (!d.reads_input) return down<DT>(a);
        C v = up<DT>(*c);
        return down<DT>(beta == C(1) ? v + a : v * beta + a);
    } else {
        using U = uint64_t;
        U r = static_cast<U>(p);
        if (d.scaled) {
            U alpha = static_cast<U>(d.alpha_int), beta = static_cast<U>(d.beta_int);
            U a = d.alpha_int == 1 ? r : r * alpha;
            if (d.reads_input) {
                U v = static_cast<U>(static_cast<int64_t>(*c));
                r = d.beta_int == 1 ? v + a : v * beta + a;
            } else {
                r = a;
            }
        }
        return from_i64<DT>(static_cast<int64_t>(r));
    }
}

// The output of a product: element (i, j) of output batch `ob`, written back as cpu::gemm does.
struct Direct {
    hmr_gemm_desc d;
    int64_t ob;
    __device__ void put(int64_t i, int64_t j, float v) const {
        const float *c = d.reads_input ? static_cast<const float *>(d.c) + ob * d.c_strides[0] +
                                             i * d.c_strides[1] + j * d.c_strides[2]
                                       : nullptr;
        static_cast<float *>(d.out)[ob * d.out_strides[0] + i * d.out_strides[1] +
                                    j * d.out_strides[2]] = write<HMR_F32>(d, v, c);
    }
};

// The layout of the factors (HMR_GEMM_NN ...): a unit stride along a dimension of size 0 or 1
// is any stride.
inline int layout_of(const hmr_gemm_desc &d) {
    bool an = d.a_strides[2] == 1 || d.k <= 1, at = d.a_strides[1] == 1 || d.m <= 1;
    bool bn = d.b_strides[2] == 1 || d.n <= 1, bt = d.b_strides[1] == 1 || d.k <= 1;
    if (an && bn) return HMR_GEMM_NN;
    if (an && bt) return HMR_GEMM_NT;
    if (at && bn) return HMR_GEMM_TN;
    if (at && bt) return HMR_GEMM_TT;
    return HMR_GEMM_STRIDED;
}

// The early exit of a product kernel launched through `launch` (kernel.hpp), whose grid
// `pad_grid` may have padded: true for the blocks past nx x ny x nz. `first` are kernel arguments
// the prologue reads anyway; the empty asm keeps their scalar loads ahead of the branch, so a block
// starts on one batch of argument loads. Without it the compiler sinks them past the branch, which
// costs 1-wave half products about 0.6 us per launch (F16 1024^3 +2.6%, M4 step 5c). The S series
// passes none: there the asm, a possible memory access, turns the scalar loads of A into vector
// ones (48 -> 104 VGPRs, 1.35x slower); its guard costs at most 0.9% (F32 1024^3).
template <class T>
__device__ __forceinline__ void loaded_first(const T &v) {
    __asm__ volatile("" ::"s"(v));
}

template <class... T>
__device__ __forceinline__ bool past_grid(unsigned nx, unsigned ny, unsigned nz, const T &...first) {
    (loaded_first(first), ...);
    return blockIdx.x >= nx || blockIdx.y >= ny || blockIdx.z >= nz;
}

}  // namespace

// Queues dst[b][i * dst_ld + j] = src[b * src_batch + i + j * src_ld] for b < batches, i < rows,
// j < cols, with dst's batches dst_batch elements apart (csrc/copy.hip, the transposing copy;
// elements of `size` bytes: 1, 2, 4 or 8).
void launch_transpose_matrices(void *dst, const void *src, int size, int64_t batches, int64_t rows,
                               int64_t cols, int64_t dst_batch, int64_t src_batch, int64_t dst_ld,
                               int64_t src_ld, hipStream_t stream);

// The S series (csrc/gemm_s.hip and csrc/gemm_s9.hip): F32 paths ported from rocm-exp's measured
// programs.
//
// s_refusal: why `path` doesn't take `d` of layout `layout` ("": it does).
// s_preferred: the path the measured rules prefer for `d` (they may still refuse it), or -1.
// s_workspace: the bytes of workspace `path` needs for `d`, or -1 if the count overflows.
// s_launch: queues `d` along `path` (which takes it) on `stream`, with that workspace.
std::string s_refusal(int32_t path, const hmr_gemm_desc &d, int layout);
int32_t s_preferred(const hmr_gemm_desc &d, int layout);
int64_t s_workspace(int32_t path, const hmr_gemm_desc &d);
void s_launch(int32_t path, const hmr_gemm_desc &d, void *workspace, hipStream_t stream);

// The S9v2 family (csrc/gemm_s9.hip), dispatched through the S series entry points above.
bool is_s9(int32_t path);
int s9_layout(int32_t path);
void s9_tile(int32_t path, int64_t &rows, int64_t &cols);
int64_t s9_workspace_slices(int32_t path, const hmr_gemm_desc &d);
void s9_launch(int32_t path, const hmr_gemm_desc &d, void *workspace, hipStream_t stream,
               void (*reduce_fallback)(const float *, const hmr_gemm_desc &, int64_t, int, int,
                                       int, hipStream_t));

// The S9v2 code that writes scaled products back by vector operations, in a code object of its
// own (csrc/gemm_s9_scaled.hip). s9_launch_scaled queues the instance of `path` for `d` if it has
// one (false: it doesn't); s9_reduce_scaled sums the split-K slices of output batch `ob` into
// `d.out`, n4 vectors of 4 elements (d.n % 4 == 0).
bool s9_launch_scaled(int32_t path, dim3 grid, const hmr_gemm_desc &d, int64_t batch, int nbn,
                      int nbm, int nz, hipStream_t stream);
void s9_reduce_scaled(const float *parts, const hmr_gemm_desc &d, int64_t ob, size_t n4,
                      int slices, unsigned blocks, hipStream_t stream);

// The H series (csrc/gemm_h.hip): F16 and BF16 paths ported from rocm-exp's measured programs,
// with the same four functions.
std::string h_refusal(int32_t path, const hmr_gemm_desc &d, int layout);
int32_t h_preferred(const hmr_gemm_desc &d, int layout);
int64_t h_workspace(int32_t path, const hmr_gemm_desc &d);
void h_launch(int32_t path, const hmr_gemm_desc &d, void *workspace, hipStream_t stream);

// The HS family (csrc/gemm_hs.hip, run through the H series' functions): why `path` doesn't take
// `d` beyond the H series' common reasons ("": it does), the HS path the measurements prefer for
// `d` (-1: none; h_preferred tries it first), and queues `d` along `path` on `stream`.
std::string hs_refusal(int32_t path, const hmr_gemm_desc &d);
int32_t hs_preferred(const hmr_gemm_desc &d, int layout);
void hs_launch(int32_t path, const hmr_gemm_desc &d, hipStream_t stream);

// The FS family (csrc/gemm_fs.hip, run through the S series' functions), as HS: why `path`
// doesn't take `d` beyond the S series' common reasons, the FS path the measurements prefer for
// `d` (-1: none; s_preferred tries it first), and queues `d` along `path` on `stream`.
std::string fs_refusal(int32_t path, const hmr_gemm_desc &d);
int32_t fs_preferred(const hmr_gemm_desc &d, int layout);
void fs_launch(int32_t path, const hmr_gemm_desc &d, hipStream_t stream);

}  // namespace hmr
