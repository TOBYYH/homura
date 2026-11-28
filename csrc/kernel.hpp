// Helpers for launching kernels over tensor descriptions, shared by the kernel sources.
#pragma once

#include <string>
#include <utility>

#include "common.hpp"

namespace hmr {
namespace {

constexpr int kThreads = 256;
// Stays outside the ROCm dispatch-size slow window (k * 65536 - 4096, k * 65536 + 6144]:
// 65408 * 256 = 255 * 65536 + 32768 (halfway between multiples).
constexpr int64_t kMaxBlocks = (1 << 16) - 128;

// ROCm 10.2 / gfx1201 dispatch-size slow window (rocm-exp LOG-C K9-0; M4 step 5c): dispatches
// whose total thread count falls in (k * 65536 - 4096, k * 65536 + 6144] for any k >= 1 hit a
// per-process bimodal ~17 us duration floor (~14 us overhead on ~3 us kernels). `pad_grid` pads
// the grid past the upper end of the window; every kernel launched through `hmr::launch`
// ignores blocks past its work.
constexpr uint64_t kDispatchPeriod = 65536;
constexpr uint64_t kDispatchBelow = 4096;
constexpr uint64_t kDispatchAbove = 6144;
constexpr unsigned kLaunchMaxGridX = 0x7FFFFFFFu;
constexpr unsigned kLaunchMaxGridYZ = 65535u;

// n / d rounded up, for n >= 0 and d > 0, without forming n + d - 1 (which overflows for the
// largest sizes; review round 131, R154).
__host__ __device__ inline constexpr int64_t ceil_div(int64_t n, int64_t d) { return n / d + (n % d != 0); }

// Byte and word counts of workspaces, computed without signed overflow (which is undefined, and
// whose wrapped results once passed for small or negative sizes; review round 131, R154): each
// returns false once a step overflows int64_t.
inline bool checked_mul(int64_t a, int64_t b, int64_t &r) {
    return !__builtin_mul_overflow(a, b, &r);
}
inline bool checked_add(int64_t a, int64_t b, int64_t &r) {
    return !__builtin_add_overflow(a, b, &r);
}

inline bool in_dispatch_window(uint64_t tot) {
    if (tot <= kDispatchPeriod - kDispatchBelow) return false;
    uint64_t r = tot % kDispatchPeriod;
    return r > kDispatchPeriod - kDispatchBelow || r <= kDispatchAbove;
}

// Pads `grid` along z, y or x so that total threads (grid.x * grid.y * grid.z * block_threads)
// leave (k * 65536 - 4096, k * 65536 + 6144] for all k >= 1, never expanding an unused axis
// (y == 1 or z == 1) and keeping each axis within both its block limit and HIP's per-axis
// work-item limit (`gridDim[axis] * blockDim[axis] < 2^32`). Prefers the outermost active axis
// (z -> y -> x) whenever its extra block count is small (<= 256 and <= total blocks), so dummy
// blocks are appended at the end of hardware dispatch order instead of interleaved into 2-D/3-D
// tiles; otherwise minimizes extra blocks.
// Returns `grid` unchanged when already outside the window or when no single axis can leave it.
inline dim3 pad_grid(dim3 grid, dim3 block) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        block.x == 0 || block.y == 0 || block.z == 0) {
        return grid;
    }
    int64_t bxy = 0, threads_s = 0;
    if (!checked_mul(block.x, block.y, bxy) || !checked_mul(bxy, block.z, threads_s)) {
        return grid;
    }
    int64_t xy = 0, xyz = 0, tot_s = 0;
    if (!checked_mul(grid.x, grid.y, xy) || !checked_mul(xy, grid.z, xyz) ||
        !checked_mul(xyz, threads_s, tot_s)) {
        return grid;
    }
    uint64_t tot = static_cast<uint64_t>(tot_s);
    if (!in_dispatch_window(tot)) return grid;

    const unsigned orig[3] = {grid.x, grid.y, grid.z};
    const unsigned blk[3] = {block.x, block.y, block.z};
    const unsigned grid_limit[3] = {kLaunchMaxGridX, kLaunchMaxGridYZ, kLaunchMaxGridYZ};
    int best_axis = -1;
    unsigned best_d = 0;
    uint64_t best_extra = ~uint64_t{0};

    for (int axis = 2; axis >= 0; --axis) {
        // Never turn a 1D launch into 2D or 2D into 3D: kernels only guard axes they use.
        if (axis > 0 && orig[axis] == 1) continue;
        uint64_t other_blocks = static_cast<uint64_t>(xyz) / orig[axis];
        uint64_t other_threads = other_blocks * static_cast<uint64_t>(threads_s);
        if (other_threads % kDispatchPeriod == 0) continue;
        // HIP requires gridDim[axis] * blockDim[axis] < 2^32 in addition to maxGridSize[axis].
        const unsigned max_blocks_for_items = UINT32_MAX / blk[axis];
        const unsigned axis_limit =
            grid_limit[axis] < max_blocks_for_items ? grid_limit[axis] : max_blocks_for_items;
        unsigned max_d = axis_limit > orig[axis] ? axis_limit - orig[axis] : 0;
        if (max_d > 10241u) max_d = 10241u;
        for (unsigned d = 1; d <= max_d; ++d) {
            int64_t next = 0;
            if (!checked_mul(static_cast<int64_t>(other_threads),
                             static_cast<int64_t>(orig[axis]) + d, next)) {
                break;
            }
            if (!in_dispatch_window(static_cast<uint64_t>(next))) {
                uint64_t extra = static_cast<uint64_t>(d) * other_blocks;
                if (extra <= 256u && extra <= static_cast<uint64_t>(xyz)) {
                    best_axis = axis;
                    best_d = d;
                    axis = -1;
                    break;
                }
                if (extra < best_extra) {
                    best_extra = extra;
                    best_axis = axis;
                    best_d = d;
                }
                break;
            }
        }
    }
    if (best_axis < 0) return grid;
    dim3 out = grid;
    if (best_axis == 0) out.x += best_d;
    else if (best_axis == 1) out.y += best_d;
    else out.z += best_d;
    return out;
}

// Pads only grid.x past the dispatch slow window, for kernels that index other things than work
// items with their y and z blocks (the half-precision convolutions of csrc/conv_h*.hip, as
// rocm-exp measured them). The grid is unchanged when no x leaves the window (the other
// dimensions already make a multiple of the period).
inline dim3 pad_grid_x(dim3 grid, dim3 block) {
    const uint64_t per = uint64_t(grid.y) * grid.z * block.x * block.y * block.z;
    if (grid.x == 0 || per == 0 || per % kDispatchPeriod == 0) return grid;
    const unsigned max_blocks_for_items = UINT32_MAX / block.x;
    const unsigned axis_limit =
        kLaunchMaxGridX < max_blocks_for_items ? kLaunchMaxGridX : max_blocks_for_items;
    if (grid.x > axis_limit) return grid;
    const unsigned max_d = axis_limit - grid.x < 10241u ? axis_limit - grid.x : 10241u;
    for (unsigned d = 0; d <= max_d; ++d) {
        if (!in_dispatch_window(per * (uint64_t(grid.x) + d))) {
            grid.x += d;
            return grid;
        }
    }
    return grid;
}

// Which axes `launch` may pad: any (pad_grid; kernels guard every axis they use) or x only
// (pad_grid_x).
enum class Pad { Any, XOnly };

// The single kernel launch wrapper of the ROCm layer (checked by tools/check_launch.py): pads the
// grid past the dispatch slow window and launches `kernel`.
template <Pad P = Pad::Any, class Kernel, class... Args>
inline void launch(Kernel kernel, dim3 grid, dim3 block, size_t shared, hipStream_t stream,
                   const Args &...args) {
    const dim3 padded = P == Pad::Any ? pad_grid(grid, block) : pad_grid_x(grid, block);
    hipLaunchKernelGGL(kernel, padded, block, shared, stream, args...);
}

inline dim3 blocks_for(int64_t n) {
    int64_t b = ceil_div(n, kThreads);
    return dim3(static_cast<unsigned>(b < kMaxBlocks ? b : kMaxBlocks));
}

inline bool is_flat(const hmr_tensor_desc &d) {
    return d.ndim == 0 || (d.ndim == 1 && d.strides[0] == 1);
}

// One element read at every index: an input broadcast from a single element, which the Rust
// side's dimension merging (copy::merge_dims) hands over as one dimension of stride 0. The flat
// paths read its element once per thread (review/M4.md, uniform operands).
inline bool is_uniform(const hmr_tensor_desc &d) {
    return d.ndim == 1 && d.strides[0] == 0;
}

inline int element_size(int dtype) {
    switch (dtype) {
        case HMR_BOOL:
        case HMR_U8:
        case HMR_I8:
            return 1;
        case HMR_I16:
        case HMR_F16:
        case HMR_BF16:
            return 2;
        case HMR_I32:
        case HMR_F32:
            return 4;
        default:
            return 8;
    }
}

// Checks a description from the Rust side; returns its number of elements in `n`. Strides may
// be negative only with `negative_strides`.
inline hmr_status check_desc(const hmr_tensor_desc &d, int64_t &n, bool negative_strides = false) {
    if (d.dtype < HMR_BOOL || d.dtype > HMR_F64) {
        return fail(HMR_INVALID, "invalid dtype " + std::to_string(d.dtype));
    }
    if (d.ndim < 0 || d.ndim > HMR_MAX_DIMS) {
        return fail(HMR_INVALID, "invalid number of dimensions " + std::to_string(d.ndim));
    }
    n = 1;
    for (int k = 0; k < d.ndim; ++k) {
        if (d.sizes[k] < 0) return fail(HMR_INVALID, "negative size");
        if (d.strides[k] < 0 && !negative_strides) return fail(HMR_INVALID, "negative stride");
        n *= d.sizes[k];
    }
    return HMR_OK;
}

// Descriptions of a kernel's operands, passed by value; operand 0 is the output, whose sizes
// all operands have.
template <int N>
struct Operands {
    hmr_tensor_desc d[N];
};

// The element offsets of linear index `i` (row-major over the output's sizes) in each operand.
template <int N>
__device__ inline void offsets_n(const Operands<N> &ops, int64_t i, int64_t (&o)[N]) {
    for (int k = 0; k < N; ++k) o[k] = ops.d[k].offset;
    const hmr_tensor_desc &out = ops.d[0];
    for (int dim = out.ndim - 1; dim > 0; --dim) {
        int64_t size = out.sizes[dim];
        int64_t q = i / size;
        int64_t idx = i - q * size;
        i = q;
        for (int k = 0; k < N; ++k) o[k] += idx * ops.d[k].strides[dim];
    }
    if (out.ndim > 0) {
        for (int k = 0; k < N; ++k) o[k] += i * ops.d[k].strides[0];
    }
}

// Checks the descriptions of `ops` (as check_desc) and that they all have the output's sizes;
// returns the number of elements in `n`. The inputs' strides may be negative only with
// `negative_inputs`.
template <int N>
hmr_status check_operands(const Operands<N> &ops, int64_t &n, bool negative_inputs = false) {
    if (hmr_status s = check_desc(ops.d[0], n)) return s;
    for (int k = 1; k < N; ++k) {
        int64_t m = 0;
        if (hmr_status s = check_desc(ops.d[k], m, negative_inputs)) return s;
        bool same = ops.d[k].ndim == ops.d[0].ndim;
        for (int j = 0; same && j < ops.d[0].ndim; ++j) {
            same = ops.d[k].sizes[j] == ops.d[0].sizes[j];
        }
        if (!same) return fail(HMR_INVALID, "kernel operands have different sizes");
    }
    return HMR_OK;
}

template <int V>
struct Tag {
    static constexpr int v = V;
};

// Calls body(Tag<V>{}) for the V of `Vs` equal to `value`; false if there is none.
template <int... Vs, class B>
bool select(int value, std::integer_sequence<int, Vs...>, B &&body) {
    bool result = false;
    (void)((value == Vs ? (result = body(Tag<Vs>{}), true) : false) || ...);
    return result;
}

using AllDtypes = std::integer_sequence<int, HMR_BOOL, HMR_U8, HMR_I8, HMR_I16, HMR_I32, HMR_I64,
                                        HMR_F16, HMR_BF16, HMR_F32, HMR_F64>;
using IntDtypes = std::integer_sequence<int, HMR_U8, HMR_I8, HMR_I16, HMR_I32, HMR_I64>;
using FloatDtypes = std::integer_sequence<int, HMR_F16, HMR_BF16, HMR_F32, HMR_F64>;

// Queues the kernels that `body` launches on the context's stream, on its device, and checks
// the launches. `body` returns false (and queues nothing) for an op the dtypes don't support.
// A failure injected by hmr_test_fail_data comes before anything is queued.
template <class F>
hmr_status launch_on(hmr_context_t ctx, const char *what, F body) {
    DeviceGuard guard;
    if (hmr_status s = guard.enter(ctx->device)) return s;
    if (hmr_status s = injected_data_failure("hipGetLastError()")) return s;
    // The launch is checked with hipGetLastError, which must report this launch only.
    (void)hipGetLastError();
    if (!body(ctx->stream)) return fail(HMR_INVALID, std::string(what) + ": unsupported dtype");
    HMR_HIP(hipGetLastError());
    return HMR_OK;
}

}  // namespace
}  // namespace hmr
