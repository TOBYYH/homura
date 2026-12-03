// Copies, dtype conversions and fills of strided tensors. The conversions are those of elem.hpp,
// which mirror homura's Element::to_element.
#include <utility>

#include "elem.hpp"
#include "gemm.hpp"
#include "kernel.hpp"

using hmr::guarded;

namespace hmr {
namespace {

// The element offsets of linear index `i` (row-major over dst's sizes) in dst and in src.
__device__ inline void offsets(const hmr_tensor_desc &dst, const hmr_tensor_desc &src, int64_t i,
                               int64_t &od, int64_t &os) {
    od = dst.offset;
    os = src.offset;
    for (int k = dst.ndim - 1; k > 0; --k) {
        int64_t size = dst.sizes[k];
        int64_t q = i / size;
        int64_t idx = i - q * size;
        i = q;
        od += idx * dst.strides[k];
        os += idx * src.strides[k];
    }
    if (dst.ndim > 0) {
        od += i * dst.strides[0];
        os += i * src.strides[0];
    }
}

template <int D, int S>
__global__ void copy_kernel(hmr_tensor_desc dst, hmr_tensor_desc src, int64_t n) {
    auto *out = static_cast<typename Elem<D>::T *>(dst.data);
    const auto *in = static_cast<const typename Elem<S>::T *>(src.data);
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        int64_t od, os;
        offsets(dst, src, i, od, os);
        out[od] = convert<D, S>(in[os]);
    }
}

// Both operands flat and contiguous from their offsets, or the source uniform (is_uniform):
// no index arithmetic. A uniform source's element is read and converted once.
template <int D, int S>
__global__ void copy_flat_kernel(typename Elem<D>::T *out, const typename Elem<S>::T *in,
                                 int64_t n, bool uniform) {
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (uniform) {
        typename Elem<D>::T value = convert<D, S>(in[0]);
        for (int64_t i = start; i < n; i += step) out[i] = value;
        return;
    }
    for (int64_t i = start; i < n; i += step) out[i] = convert<D, S>(in[i]);
}

template <class T>
__global__ void fill_kernel(hmr_tensor_desc dst, T value, int64_t n) {
    auto *out = static_cast<T *>(dst.data);
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        int64_t od, os;
        offsets(dst, dst, i, od, os);
        out[od] = value;
    }
}
// The unsigned integer of `Size` bytes, and a vector of P of them at the elements' alignment.
template <int Size>
struct Bits;
template <>
struct Bits<1> {
    using T = uint8_t;
};
template <>
struct Bits<2> {
    using T = uint16_t;
};
template <>
struct Bits<4> {
    using T = uint32_t;
};
template <>
struct Bits<8> {
    using T = uint64_t;
};

// The most blocks of transpose_kernel's grid (1024 per shader engine already fill the GPU);
// its blocks take the remaining tiles in turn.
constexpr int64_t kTransposeBlocks = 4096;

// Elements a thread of transpose_kernel moves along each of the two dimensions: 16 bytes per
// load and store (8 for single bytes).
constexpr int transpose_side(int size) { return size == 8 ? 2 : size == 4 ? 4 : 8; }

// A copy between operands of one dtype whose last two dimensions transpose each other: the bits
// of out[od + i * ld_out + j] = in[os + i + j * ld_in] for i < rows, j < cols, over the outer
// dimensions. Tiles of 16 x 16 thread blocks of P x P elements; a thread loads P runs of P
// elements along i and stores them as P runs along j, transposed in registers. A wave covers
// 8 blocks along i by 4 along j, so its loads and stores are runs of several vectors.
template <int Size>
__global__ __launch_bounds__(kThreads) void transpose_kernel(hmr_tensor_desc dst,
                                                             hmr_tensor_desc src, int64_t tiles) {
    using T = typename Bits<Size>::T;
    constexpr int P = transpose_side(Size);
    constexpr int kTileSide = 16 * P;
    typedef T V __attribute__((ext_vector_type(P)));
    typedef V Va __attribute__((aligned(sizeof(T))));
    const int rank = dst.ndim;
    const int64_t rows = dst.sizes[rank - 2], cols = dst.sizes[rank - 1];
    const int64_t ld_out = dst.strides[rank - 2], ld_in = src.strides[rank - 1];
    const int64_t tiles_i = ceil_div(rows, kTileSide), tiles_j = ceil_div(cols, kTileSide);
    const int t = threadIdx.x;
    const int ti = t % 8 + 8 * (t / 32 % 2), tj = t / 8 % 4 + 4 * (t / 64);
    T *out = static_cast<T *>(dst.data);
    const T *in = static_cast<const T *>(src.data);
    for (int64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        int64_t outer = tile / (tiles_i * tiles_j);
        const int64_t within = tile - outer * (tiles_i * tiles_j);
        const int64_t i0 = within / tiles_j * kTileSide + ti * P;
        const int64_t j0 = within % tiles_j * kTileSide + tj * P;
        if (i0 >= rows || j0 >= cols) continue;
        int64_t od = dst.offset, os = src.offset;
        for (int k = rank - 3; k >= 0; --k) {
            const int64_t q = outer / dst.sizes[k];
            const int64_t idx = outer - q * dst.sizes[k];
            outer = q;
            od += idx * dst.strides[k];
            os += idx * src.strides[k];
        }
        if (i0 + P <= rows && j0 + P <= cols) {
            V col[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                col[j] = *reinterpret_cast<const Va *>(in + os + i0 + (j0 + j) * ld_in);
            }
#pragma unroll
            for (int i = 0; i < P; ++i) {
                V row;
#pragma unroll
                for (int j = 0; j < P; ++j) row[j] = col[j][i];
                *reinterpret_cast<Va *>(out + od + (i0 + i) * ld_out + j0) = row;
            }
        } else {
            for (int64_t i = i0; i < i0 + P && i < rows; ++i) {
                for (int64_t j = j0; j < j0 + P && j < cols; ++j) {
                    out[od + i * ld_out + j] = in[os + i + j * ld_in];
                }
            }
        }
    }
}

// Whether copying src to dst transposes the last two dimensions, with enough elements along both
// for a thread's P x P tile; if so, `dst` and `src` become the descriptions transpose_kernel reads
// (dst contiguous along the last dimension, src along the one before it).
inline bool as_transpose(hmr_tensor_desc &dst, hmr_tensor_desc &src) {
    const int rank = dst.ndim;
    if (dst.dtype != src.dtype || rank < 2) return false;
    const int r = rank - 2, c = rank - 1;
    const int side = transpose_side(element_size(dst.dtype));
    if (dst.sizes[r] < side || dst.sizes[c] < side) return false;
    if (dst.strides[c] == 1 && src.strides[r] == 1 && src.strides[c] > 1) return true;
    if (dst.strides[r] == 1 && src.strides[c] == 1 && dst.strides[c] > 1) {
        // The same copy with the two dimensions named the other way round.
        for (hmr_tensor_desc *d : {&dst, &src}) {
            std::swap(d->sizes[r], d->sizes[c]);
            std::swap(d->strides[r], d->strides[c]);
        }
        return true;
    }
    return false;
}

inline void launch_transpose(const hmr_tensor_desc &dst, const hmr_tensor_desc &src, int64_t n,
                             hipStream_t stream) {
    const int rank = dst.ndim;
    const int size = element_size(dst.dtype);
    const int64_t side = 16 * transpose_side(size);
    const int64_t rows = dst.sizes[rank - 2], cols = dst.sizes[rank - 1];
    const int64_t tiles = n / rows / cols * ceil_div(rows, side) * ceil_div(cols, side);
    const dim3 grid(static_cast<unsigned>(tiles < kTransposeBlocks ? tiles : kTransposeBlocks));
    switch (size) {
        case 1: launch(transpose_kernel<1>, grid, dim3(kThreads), 0, stream, dst, src, tiles); break;
        case 2: launch(transpose_kernel<2>, grid, dim3(kThreads), 0, stream, dst, src, tiles); break;
        case 4: launch(transpose_kernel<4>, grid, dim3(kThreads), 0, stream, dst, src, tiles); break;
        default: launch(transpose_kernel<8>, grid, dim3(kThreads), 0, stream, dst, src, tiles); break;
    }
}

template <int D, int S>
void launch_copy(const hmr_tensor_desc &dst, const hmr_tensor_desc &src, int64_t n,
                 hipStream_t stream) {
    bool uniform = is_uniform(src);
    if (is_flat(dst) && (is_flat(src) || uniform)) {
        auto *out = static_cast<typename Elem<D>::T *>(dst.data) + dst.offset;
        const auto *in = static_cast<const typename Elem<S>::T *>(src.data) + src.offset;
        launch(copy_flat_kernel<D, S>, blocks_for(n), dim3(kThreads), 0, stream, out, in, n,
               uniform);
    } else {
        launch(copy_kernel<D, S>, blocks_for(n), dim3(kThreads), 0, stream, dst, src, n);
    }
}

template <int D>
void launch_copy_from(const hmr_tensor_desc &dst, const hmr_tensor_desc &src, int64_t n,
                      hipStream_t stream) {
    switch (src.dtype) {
        case HMR_BOOL: return launch_copy<D, HMR_BOOL>(dst, src, n, stream);
        case HMR_U8: return launch_copy<D, HMR_U8>(dst, src, n, stream);
        case HMR_I8: return launch_copy<D, HMR_I8>(dst, src, n, stream);
        case HMR_I16: return launch_copy<D, HMR_I16>(dst, src, n, stream);
        case HMR_I32: return launch_copy<D, HMR_I32>(dst, src, n, stream);
        case HMR_I64: return launch_copy<D, HMR_I64>(dst, src, n, stream);
        case HMR_F16: return launch_copy<D, HMR_F16>(dst, src, n, stream);
        case HMR_BF16: return launch_copy<D, HMR_BF16>(dst, src, n, stream);
        case HMR_F32: return launch_copy<D, HMR_F32>(dst, src, n, stream);
        default: return launch_copy<D, HMR_F64>(dst, src, n, stream);
    }
}

void launch_copy_any(const hmr_tensor_desc &dst, const hmr_tensor_desc &src, int64_t n,
                     hipStream_t stream) {
    switch (dst.dtype) {
        case HMR_BOOL: return launch_copy_from<HMR_BOOL>(dst, src, n, stream);
        case HMR_U8: return launch_copy_from<HMR_U8>(dst, src, n, stream);
        case HMR_I8: return launch_copy_from<HMR_I8>(dst, src, n, stream);
        case HMR_I16: return launch_copy_from<HMR_I16>(dst, src, n, stream);
        case HMR_I32: return launch_copy_from<HMR_I32>(dst, src, n, stream);
        case HMR_I64: return launch_copy_from<HMR_I64>(dst, src, n, stream);
        case HMR_F16: return launch_copy_from<HMR_F16>(dst, src, n, stream);
        case HMR_BF16: return launch_copy_from<HMR_BF16>(dst, src, n, stream);
        case HMR_F32: return launch_copy_from<HMR_F32>(dst, src, n, stream);
        default: return launch_copy_from<HMR_F64>(dst, src, n, stream);
    }
}

template <class T>
void launch_fill(const hmr_tensor_desc &dst, uint64_t bits, int64_t n, hipStream_t stream) {
    T value;
    __builtin_memcpy(&value, &bits, sizeof value);
    launch(fill_kernel<T>, blocks_for(n), dim3(kThreads), 0, stream, dst, value, n);
}

}  // namespace

void launch_transpose_matrices(void *dst, const void *src, int size, int64_t batches, int64_t rows,
                               int64_t cols, int64_t dst_batch, int64_t src_batch, int64_t dst_ld,
                               int64_t src_ld, hipStream_t stream) {
    hmr_tensor_desc d{}, s{};
    d.data = dst;
    s.data = const_cast<void *>(src);
    // The kernels read the element size only.
    d.dtype = s.dtype = size == 1 ? HMR_U8 : size == 2 ? HMR_F16 : size == 4 ? HMR_F32 : HMR_F64;
    d.ndim = s.ndim = 3;
    const int64_t sizes[3] = {batches, rows, cols};
    const int64_t dst_strides[3] = {dst_batch, dst_ld, 1}, src_strides[3] = {src_batch, 1, src_ld};
    for (int k = 0; k < 3; ++k) {
        d.sizes[k] = s.sizes[k] = sizes[k];
        d.strides[k] = dst_strides[k];
        s.strides[k] = src_strides[k];
    }
    launch_transpose(d, s, batches * rows * cols, stream);
}

}  // namespace hmr

extern "C" {

hmr_status hmr_copy(hmr_context_t ctx, const hmr_tensor_desc *dst, const hmr_tensor_desc *src) {
    return guarded([&] {
        int64_t n = 0, ns = 0;
        if (hmr_status s = hmr::check_desc(*dst, n)) return s;
        if (hmr_status s = hmr::check_desc(*src, ns)) return s;
        bool same_sizes = dst->ndim == src->ndim;
        for (int k = 0; same_sizes && k < dst->ndim; ++k) {
            same_sizes = dst->sizes[k] == src->sizes[k];
        }
        if (!same_sizes) return hmr::fail(HMR_INVALID, "copy operands have different sizes");
        if (n == 0) return HMR_OK;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        if (hmr_status s = hmr::injected_data_failure("hipGetLastError()")) return s;
        // The launch is checked with hipGetLastError, which must report this launch only.
        (void)hipGetLastError();
        hmr_tensor_desc td = *dst, ts = *src;
        if (hmr::as_transpose(td, ts)) {
            hmr::launch_transpose(td, ts, n, ctx->stream);
        } else {
            hmr::launch_copy_any(*dst, *src, n, ctx->stream);
        }
        HMR_HIP(hipGetLastError());
        return HMR_OK;
    });
}

hmr_status hmr_fill(hmr_context_t ctx, const hmr_tensor_desc *dst, uint64_t bits) {
    return guarded([&] {
        int64_t n = 0;
        if (hmr_status s = hmr::check_desc(*dst, n)) return s;
        if (n == 0) return HMR_OK;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        if (hmr_status s = hmr::injected_data_failure("hipGetLastError()")) return s;
        (void)hipGetLastError();
        switch (hmr::element_size(dst->dtype)) {
            case 1: hmr::launch_fill<uint8_t>(*dst, bits, n, ctx->stream); break;
            case 2: hmr::launch_fill<uint16_t>(*dst, bits, n, ctx->stream); break;
            case 4: hmr::launch_fill<uint32_t>(*dst, bits, n, ctx->stream); break;
            default: hmr::launch_fill<uint64_t>(*dst, bits, n, ctx->stream); break;
        }
        HMR_HIP(hipGetLastError());
        return HMR_OK;
    });
}

hmr_status hmr_copy_device(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes) {
    return guarded([&] {
        if (nbytes == 0) return HMR_OK;
        hmr::DeviceGuard guard;
        if (hmr_status s = guard.enter(ctx->device)) return s;
        if (hmr_status s = hmr::injected_data_failure("hipMemcpyAsync(DeviceToDevice)")) return s;
        HMR_HIP(hipMemcpyAsync(dst, src, nbytes, hipMemcpyDeviceToDevice, ctx->stream));
        return HMR_OK;
    });
}

}  // extern "C"
