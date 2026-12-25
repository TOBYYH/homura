/*
 * The C ABI between homura's Rust code and its ROCm layer (libhomura_rocm.a).
 *
 * Plain C, depending only on <stdint.h> and <stddef.h>, so that bindgen generates the Rust side
 * (src/backend/rocm/ffi.rs, regenerated and compared by tools/gen_rocm_ffi.py). Conventions:
 *
 * - Every entry point returns an hmr_status. On failure, hmr_last_error() returns a message for
 *   the calling thread, valid until that thread's next call into this library.
 * - No C++ exception crosses this boundary.
 * - Entry points that use a device switch the calling thread's current HIP device to it and
 *   restore the previous one before returning, so callers (including user code calling HIP
 *   directly) never see it change.
 * - Enumerations are passed as int32_t with the values below, and hmr_abi_check() reports the
 *   layout of every struct so that the Rust side can check it against its own.
 */
#ifndef HOMURA_ROCM_H
#define HOMURA_ROCM_H

#ifndef __HIPCC_RTC__
#include <stddef.h>
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes. */
#define HMR_OK 0
/* A device (or pinned host) allocation failed for lack of memory. */
#define HMR_OUT_OF_MEMORY 1
/* An argument is invalid, such as a device index out of range or an unsupported GPU. */
#define HMR_INVALID 2
/* The HIP runtime returned an error. */
#define HMR_HIP_ERROR 3
/* An error inside this library, such as an unexpected C++ exception. */
#define HMR_INTERNAL_ERROR 4

typedef int32_t hmr_status;

/* The message of the calling thread's last failure, or "" if there was none. */
const char *hmr_last_error(void);

/* Length of the character arrays in hmr_device_properties, including the terminating NUL. */
#define HMR_NAME_LEN 256
#define HMR_ARCH_LEN 64

typedef struct hmr_device_properties {
    /* Marketing name, such as "AMD Radeon AI PRO R9700". */
    char name[HMR_NAME_LEN];
    /* GPU architecture without target features, such as "gfx1201". */
    char arch[HMR_ARCH_LEN];
    /* hipDeviceProp_t::multiProcessorCount: workgroup processors (two compute units each) on
     * RDNA GPUs. */
    int32_t multiprocessor_count;
    int32_t warp_size;
    uint64_t total_memory;
} hmr_device_properties;

/* Number of visible ROCm devices; 0 (and HMR_OK) when there are none or no driver. */
hmr_status hmr_device_count(int32_t *count);

hmr_status hmr_device_properties_get(int32_t device, hmr_device_properties *out);

/* hipMemGetInfo on `device`. */
hmr_status hmr_mem_get_info(int32_t device, uint64_t *free_bytes, uint64_t *total_bytes);

/* A device's execution context: its stream. */
typedef struct hmr_context *hmr_context_t;

/*
 * Creates the context of `device`: checks that the GPU's architecture is one this library was
 * built for (HMR_INVALID otherwise), creates the stream and runs a probe kernel on it. On failure
 * nothing is left allocated.
 */
hmr_status hmr_context_create(int32_t device, hmr_context_t *out);

hmr_status hmr_context_destroy(hmr_context_t ctx);

/* Waits until all work queued on the context's stream has finished. */
hmr_status hmr_context_synchronize(hmr_context_t ctx);

/*
 * Device memory, which the Rust side's caching allocator (src/backend/caching.rs) requests in
 * segments and hands out in blocks.
 *
 * hmr_malloc: hipMalloc of `nbytes` on `device`; HMR_OUT_OF_MEMORY when the device has no
 * memory left (the failure doesn't linger as HIP's last error).
 * hmr_free: hipFree of a pointer from hmr_malloc.
 */
hmr_status hmr_malloc(int32_t device, uint64_t nbytes, void **out);
hmr_status hmr_free(int32_t device, void *ptr);

/* Queues setting `nbytes` at `ptr` to the byte `value` on the context's stream (hipMemsetAsync). */
hmr_status hmr_memset(hmr_context_t ctx, void *ptr, uint8_t value, uint64_t nbytes);

/* Copies to host in stream order and returns when the copy is complete. */
hmr_status hmr_copy_to_host(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes);
/*
 * Copies to the device in stream order. Small copies may finish asynchronously using a
 * context-owned staging buffer. The host source can be reused as soon as this returns.
 * Calls on the same context must serialize their submissions.
 */
hmr_status hmr_copy_from_host(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes);

/* Element types, numbered as homura's DType. Bool elements are bytes holding 0 or 1, F16 and
 * BF16 elements are their 16-bit patterns. */
#define HMR_BOOL 0
#define HMR_U8 1
#define HMR_I8 2
#define HMR_I16 3
#define HMR_I32 4
#define HMR_I64 5
#define HMR_F16 6
#define HMR_BF16 7
#define HMR_F32 8
#define HMR_F64 9

/* The most dimensions a tensor description has (after the Rust side merges what it can). */
#define HMR_MAX_DIMS 25

/*
 * A strided tensor in device memory: the element at index (i_0, ..., i_{ndim-1}) is element
 * offset + sum_k i_k * strides[k] of the array of `dtype` elements at `data`. Only the first
 * `ndim` sizes and strides are used; ndim is 0 for a single element. Passed by value to kernels.
 */
typedef struct hmr_tensor_desc {
    void *data;
    int64_t offset;
    int32_t dtype;
    int32_t ndim;
    int64_t sizes[HMR_MAX_DIMS];
    int64_t strides[HMR_MAX_DIMS];
} hmr_tensor_desc;

/*
 * Queues dst[i] = src[i] for every index of dst, converting src's elements to dst's dtype as
 * homura's Element::cast does (the same bytes when the dtypes are equal). Both have the same
 * ndim and sizes; src's strides may be 0 (broadcasting). dst's elements are distinct and don't
 * partially overlap src's.
 */
hmr_status hmr_copy(hmr_context_t ctx, const hmr_tensor_desc *dst, const hmr_tensor_desc *src);

/* Queues setting every element of dst to the value whose bytes are the low bytes of `bits`
 * (little endian, as many as the element's size). */
hmr_status hmr_fill(hmr_context_t ctx, const hmr_tensor_desc *dst, uint64_t bits);

/* Queues copying `nbytes` from `src` to `dst`, both device memory of the context's device that
 * doesn't overlap (hipMemcpyAsync). */
hmr_status hmr_copy_device(hmr_context_t ctx, void *dst, const void *src, uint64_t nbytes);

/*
 * Elementwise kernels. They compute what the CPU reference backend computes
 * (src/backend/cpu/mod.rs): floating point math in f32 for F16, BF16 and F32 and in f64 for F64,
 * rounding to the dtype once; wrapping integer arithmetic. All operands have the same ndim and
 * sizes; inputs may have stride 0 (broadcasting); the output's elements are distinct and don't
 * partially overlap an input's (an input may be the output itself). Each entry checks its
 * descriptions and returns HMR_INVALID for an op the dtypes don't support.
 */

/* Unary ops, numbered as homura's UnaryOp. */
#define HMR_UNARY_NEG 0
#define HMR_UNARY_ABS 1
#define HMR_UNARY_SIGN 2
#define HMR_UNARY_RELU 3
#define HMR_UNARY_EXP 4
#define HMR_UNARY_LOG 5
#define HMR_UNARY_SQRT 6
#define HMR_UNARY_RSQRT 7
#define HMR_UNARY_RECIPROCAL 8
#define HMR_UNARY_SIN 9
#define HMR_UNARY_COS 10
#define HMR_UNARY_ERF 11
#define HMR_UNARY_TANH 12
#define HMR_UNARY_SIGMOID 13
#define HMR_UNARY_LOG_SIGMOID 14
#define HMR_UNARY_SILU 15
#define HMR_UNARY_GELU 16
#define HMR_UNARY_GELU_TANH 17
#define HMR_UNARY_LOGICAL_NOT 18

/* Binary ops, numbered as homura's BinaryOp. */
#define HMR_BINARY_ADD 0
#define HMR_BINARY_SUB 1
#define HMR_BINARY_MUL 2
#define HMR_BINARY_DIV 3
#define HMR_BINARY_POW 4
#define HMR_BINARY_MAXIMUM 5
#define HMR_BINARY_MINIMUM 6
#define HMR_BINARY_GREATER 7
#define HMR_BINARY_GREATER_EQUAL 8
#define HMR_BINARY_LESS 9
#define HMR_BINARY_LESS_EQUAL 10
#define HMR_BINARY_EQUAL 11
#define HMR_BINARY_NOT_EQUAL 12
#define HMR_BINARY_LOGICAL_AND 13
#define HMR_BINARY_LOGICAL_OR 14

/* The optimizers' fused steps (homura's Fused). */
#define HMR_FUSED_SCALED_ADD 0
#define HMR_FUSED_LERP 1
#define HMR_FUSED_ADDCMUL 2
#define HMR_FUSED_ADDCDIV 3

/* out = op(src). LogicalNot writes Bool; the other ops write src's dtype. */
hmr_status hmr_unary(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                     const hmr_tensor_desc *src);

/* out = op(a, b) for a and b of one dtype. Comparisons and logical ops write Bool. */
hmr_status hmr_binary(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                      const hmr_tensor_desc *a, const hmr_tensor_desc *b);

/* out = op(a, c), or op(c, a) if constant_first, as hmr_binary with every element of the other
 * operand equal to c: the element of a's dtype whose bytes are the low bytes of `bits` (as in
 * hmr_fill). */
hmr_status hmr_binary_constant(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                               const hmr_tensor_desc *a, uint64_t bits, int32_t constant_first);

/* out = a * s, a / s or (scalar_first) s / a for a floating point `a`, with `s` rounded to the
 * computation type (f32 for F16, BF16 and F32). Only HMR_BINARY_MUL and HMR_BINARY_DIV. */
hmr_status hmr_binary_scalar(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                             const hmr_tensor_desc *a, double s, int32_t scalar_first);

/*
 * The fused step `op` for floating point operands of one dtype; `c` is NULL for ScaledAdd and
 * Lerp. `coefficient` is already in the computation type: alpha (rounded to the dtype first),
 * the Lerp coefficient (weight, or weight - 1 when `small` is 0) or value.
 *   ScaledAdd: fma(b, coefficient, a);  Lerp: fma(coefficient, b - a, small ? a : b);
 *   Addcmul: fma(coefficient * b, c, a);  Addcdiv: a + coefficient * b / c.
 */
hmr_status hmr_fused(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                     const hmr_tensor_desc *a, const hmr_tensor_desc *b,
                     const hmr_tensor_desc *c, double coefficient, int32_t small);

/* One step on disjoint, contiguous arrays of the same floating point dtype. Moment pointers
 * can be NULL when the corresponding state is disabled. The host computes Adam's bias
 * corrections from its CPU step counter. */
typedef struct hmr_sgd_options {
    double lr;
    double weight_decay;
    double momentum;
    double dampening;
    int32_t maximize;
    int32_t nesterov;
    int32_t initialize;
} hmr_sgd_options;

typedef struct hmr_adam_options {
    double beta1;
    double beta2;
    double eps;
    double step_size;
    double bias_correction2_sqrt;
    double weight_decay;
    double decay_factor;
    int32_t maximize;
    int32_t decoupled;
} hmr_adam_options;

hmr_status hmr_sgd_step(hmr_context_t ctx, int32_t dtype, int64_t n, void *param,
                        const void *grad, void *moment, const hmr_sgd_options *options);
hmr_status hmr_adam_step(hmr_context_t ctx, int32_t dtype, int64_t n, void *param,
                         const void *grad, void *avg, void *avg_sq, void *max_avg_sq,
                         const hmr_adam_options *options);

/*
 * addr: out[i][j] = beta * input[i][j] + alpha * v1[i] * v2[j], with the steps of the CPU's
 * kernel (src/backend/cpu/linalg.rs, addr), for every dtype. All four descriptions have the
 * output's two dimensions [n, m]: v1 with stride 0 along the columns, v2 along the rows, and
 * the input broadcast; `input` is NULL when beta is zero (it isn't read).
 *   floats (coefficients rounded to the dtype, in `alpha` and `beta`): a = alpha * v1[i]
 *     (skipped for alpha == 1), p = a * v2[j], out = p or (beta == 1 ? c : beta * c) + p, each
 *     step in the computation type (f32 for F16, BF16 and F32, f64 for F64) rounded to the dtype;
 *   integers (`alpha_int`, `beta_int`): wrapping, alpha * (v1[i] * v2[j]) + beta * c;
 *   Bool (`alpha_int`, `beta_int` 0 or 1): (v1[i] and alpha and v2[j]) or c.
 */
hmr_status hmr_addr(hmr_context_t ctx, const hmr_tensor_desc *out, const hmr_tensor_desc *v1,
                    const hmr_tensor_desc *v2, const hmr_tensor_desc *input, double alpha,
                    double beta, int64_t alpha_int, int64_t beta_int);

/* out = cond ? x : y; cond is Bool, x and y have out's dtype. */
hmr_status hmr_where(hmr_context_t ctx, const hmr_tensor_desc *out, const hmr_tensor_desc *cond,
                     const hmr_tensor_desc *x, const hmr_tensor_desc *y);

/* hmr_where with a constant branch: a null `x` (or `y`) is every element equal to the element of
 * out's dtype whose bytes are the low bytes of `x_bits` (`y_bits`), as in hmr_fill. Either or
 * both may be null. */
hmr_status hmr_where_constant(hmr_context_t ctx, const hmr_tensor_desc *out,
                              const hmr_tensor_desc *cond, const hmr_tensor_desc *x,
                              uint64_t x_bits, const hmr_tensor_desc *y, uint64_t y_bits);

/* out = src where the column minus the row index (the last two dimensions, ndim >= 2) is at
 * least (upper) or at most `diagonal`, else 0. */
hmr_status hmr_triangle(hmr_context_t ctx, const hmr_tensor_desc *out,
                        const hmr_tensor_desc *src, int64_t diagonal, int32_t upper);

/* out = src for one dtype, where src's strides may be negative (flipped dimensions). */
hmr_status hmr_flip(hmr_context_t ctx, const hmr_tensor_desc *out, const hmr_tensor_desc *src);

/*
 * Random sampling with the Philox4x32-10 counter of src/ops/random.rs: block `n` (counter
 * [n, n >> 32, 0, 0]) under the key [seed, seed >> 32]; the caller reserves the blocks of a call
 * (from `offset` on) as the CPU does and advances the generator. `out` is flat and contiguous.
 *
 * hmr_random_uniform: from + u * (to - from) in f64 for a float `out`, u from 53 bits (two words
 * per block) for F64 and from the dtype's significand bits (one word per element) otherwise,
 * rounded to the dtype; a result that rounds to `to` (with from < to) becomes `from`.
 * hmr_random_normal: Box-Muller in f64, two elements per block (cos, then sin), rounded to the
 * dtype.
 */
hmr_status hmr_random_uniform(hmr_context_t ctx, const hmr_tensor_desc *out, uint64_t seed,
                              uint64_t offset, double from, double to);
hmr_status hmr_random_normal(hmr_context_t ctx, const hmr_tensor_desc *out, uint64_t seed,
                             uint64_t offset, double mean, double std);

/* The Philox blocks of one tile of hmr_random_int. */
#define HMR_RANDOM_INT_TILE 256

/*
 * One batch of the CPU's integer rejection sampling (sample_int in src/ops/random.rs): the 64-bit
 * words of `blocks` blocks from `offset` on, two per block in the order [w0 w1] then [w2 w3];
 * the words >= `threshold`, in that order, become low + word % range (wrapping) and fill the I64
 * `out` until it is full, the rest are dropped. With threshold 0 every word is taken and
 * `workspace` may be NULL. Otherwise `workspace` holds 2 * tiles + 1 words of device memory,
 * tiles = ceil(blocks / HMR_RANDOM_INT_TILE), and the batch's number of words >= threshold
 * (which may exceed out's elements) is left in its last word.
 */
hmr_status hmr_random_int(hmr_context_t ctx, const hmr_tensor_desc *out, uint64_t seed,
                          uint64_t offset, uint64_t blocks, int64_t low, uint64_t range,
                          uint64_t threshold, void *workspace);

/*
 * Reductions (csrc/reduce.hip, the plans in csrc/reduce.hpp). A reduction is described by:
 * - `kept`: the kept dimensions with the source's strides, data, offset and dtype;
 * - `red`: the reduced dimensions with the source's strides (and dtype);
 * - the outputs: contiguous with the kept sizes.
 * The reduced elements of an output are folded in an order that depends only on these sizes
 * and strides. Some plans need device memory: hmr_reduce_workspace gives its size in bytes for
 * hmr_reduce and hmr_arg_reduce (var = 0) or hmr_var (var = 1), and `workspace` must hold at
 * least that many bytes (it may be NULL when it is 0).
 */
#define HMR_REDUCE_SUM 0
#define HMR_REDUCE_PROD 1
#define HMR_REDUCE_MEAN 2
#define HMR_REDUCE_MAX 3
#define HMR_REDUCE_MIN 4
#define HMR_REDUCE_ALL 5
#define HMR_REDUCE_ANY 6

hmr_status hmr_reduce_workspace(const hmr_tensor_desc *kept, const hmr_tensor_desc *red,
                                int32_t var, int64_t *bytes);

/* The plan hmr_reduce / hmr_var / hmr_arg_reduce choose for a reduction, for the fused reductions
 * of M5 step 4, which fold in the same order: plan[0] the workspace bytes (as
 * hmr_reduce_workspace), plan[1] the lanes per output (1, 32 or 256), plan[2] the chunks of the
 * reduced range, plan[3] their size, plan[4] the size of the last (merged) reduced dimension. */
hmr_status hmr_reduce_plan(const hmr_tensor_desc *kept, const hmr_tensor_desc *red, int32_t var,
                           int64_t *plan);

/* cpu::reduce: floats sum, multiply and average in f64; integers and bools sum and multiply
 * into I64 (wrapping); max and min keep the dtype (the first NaN wins, then the first of equal
 * values); all and any give BOOL (U8 for U8). Max and min need a nonempty reduction. */
hmr_status hmr_reduce(hmr_context_t ctx, int32_t op, const hmr_tensor_desc *out,
                      const hmr_tensor_desc *kept, const hmr_tensor_desc *red, void *workspace,
                      int64_t workspace_bytes);

/* cpu::var: the variance of float elements in f64 with two passes, divided by
 * max(0, n - correction) (NaN for n = 0), and its square root with take_sqrt. */
hmr_status hmr_var(hmr_context_t ctx, const hmr_tensor_desc *out, const hmr_tensor_desc *kept,
                   const hmr_tensor_desc *red, double correction, int32_t take_sqrt,
                   void *workspace, int64_t workspace_bytes);

/* cpu::arg_reduce: the index (I64) along the one reduced dimension of the maximum (or minimum)
 * and, if `values` is not NULL, the value; the first NaN wins, then the first of equal values. */
hmr_status hmr_arg_reduce(hmr_context_t ctx, const hmr_tensor_desc *values,
                          const hmr_tensor_desc *indices, const hmr_tensor_desc *kept,
                          const hmr_tensor_desc *red, int32_t is_max, void *workspace,
                          int64_t workspace_bytes);

/* cpu::softmax along rows of `n` elements: `out_rows` and `src_rows` describe the other
 * dimensions (same sizes), the row elements are `out_stride` / `src_stride` apart. Few long rows
 * need a workspace of hmr_softmax_workspace bytes (NULL when it is 0). */
hmr_status hmr_softmax_workspace(const hmr_tensor_desc *src_rows, int64_t n, int64_t src_stride,
                                 int64_t *bytes);
/* The plan hmr_softmax chooses: plan[0] the workspace bytes (as hmr_softmax_workspace), plan[1]
 * whether it splits its rows, plan[2] the lanes per row, plan[3] the elements a lane keeps in
 * registers (0: none). */
hmr_status hmr_softmax_plan(const hmr_tensor_desc *src_rows, int64_t n, int64_t src_stride,
                            int64_t *plan);
hmr_status hmr_softmax(hmr_context_t ctx, const hmr_tensor_desc *out_rows,
                       const hmr_tensor_desc *src_rows, int64_t n, int64_t out_stride,
                       int64_t src_stride, int32_t log, void *workspace,
                       int64_t workspace_bytes);

/* cpu::exclusive_cumprod along lines of `n` elements, described as for hmr_softmax. */
hmr_status hmr_exclusive_cumprod(hmr_context_t ctx, const hmr_tensor_desc *out_lines,
                                 const hmr_tensor_desc *src_lines, int64_t n, int64_t out_stride,
                                 int64_t src_stride, int32_t reverse);

/*
 * nll_loss (csrc/loss.hip). `target` (I64 or U8) and `input`, the log-probabilities at class 0 with
 * the classes `class_stride` elements apart, are described over the same positions, in their
 * logical order; `weight` (may be NULL) has one element per class in at most one dimension. The
 * targets other than `ignore_index` are classes: check them first (hmr_index_check, in the same
 * execution lock).
 */
#define HMR_NLL_NONE 0
#define HMR_NLL_SUM 1
#define HMR_NLL_MEAN 2

/* The workspace bytes of hmr_nll_loss with a reduction over `n` positions. */
hmr_status hmr_nll_loss_workspace(int64_t n, int64_t *bytes);

/* The loss of every position (HMR_NLL_NONE), or their sum or mean, into the contiguous `out` of the
 * dtype of `input`. The mean also writes its divisor, the weights of the positions added up, to
 * `total` (an f64 for F64, else an f32), which may be NULL otherwise. There is at least one
 * position; the workspace is only read and written with a reduction. */
hmr_status hmr_nll_loss(hmr_context_t ctx, const hmr_tensor_desc *out, void *total,
                        const hmr_tensor_desc *input, int64_t classes, int64_t class_stride,
                        const hmr_tensor_desc *target, const hmr_tensor_desc *weight,
                        int64_t ignore_index, int32_t reduction, void *workspace,
                        int64_t workspace_bytes);

/* The gradient of the input into the contiguous `out`, [outer, classes, inner] with outer * inner
 * positions: -weight * grad at the target class of each position and zero elsewhere, with
 * grad / total for the mean (`total` not NULL). `grad` is described over the positions like
 * `target`, with strides 0 for a reduced loss. Targets that are no classes give zeros. */
hmr_status hmr_nll_loss_backward(hmr_context_t ctx, const hmr_tensor_desc *out, int64_t classes,
                                 int64_t inner, const hmr_tensor_desc *grad, const void *total,
                                 const hmr_tensor_desc *target, const hmr_tensor_desc *weight,
                                 int64_t ignore_index);

/*
 * Indexing (csrc/index.hip). Index tensors are I32 or I64; positions are checked before they
 * are used (hmr_index_check, in the same execution lock), so the kernels take them as valid.
 */

/* The first element of `index`, in row-major order of its logical positions, that is outside
 * [low, high) and, if has_exempt, not equal to `exempt`: queues writing its position to slot[0]
 * (UINT64_MAX if there is none) and its value to slot[1]. `slot` is two words of device memory.
 * `index` may also be U8 (the targets of nll_loss). */
hmr_status hmr_index_check(hmr_context_t ctx, const hmr_tensor_desc *index, int64_t low,
                           int64_t high, int32_t has_exempt, int64_t exempt, uint64_t *slot);

/* cpu::index_select: out (src's sizes but `index`'s length along dim) gets the slices of src
 * along dim at the positions of the 1-D `index`, negative ones counted from the end if
 * wrap_negative. */
hmr_status hmr_index_select(hmr_context_t ctx, const hmr_tensor_desc *out,
                            const hmr_tensor_desc *src, const hmr_tensor_desc *index, int32_t dim,
                            int32_t wrap_negative);

/* cpu::gather: out (index's sizes) gets src at each index position with the coordinate along
 * dim replaced by the index element. */
hmr_status hmr_gather(hmr_context_t ctx, const hmr_tensor_desc *out, const hmr_tensor_desc *src,
                      const hmr_tensor_desc *index, int32_t dim);

/* One indexed dimension of advanced indexing: out (I64) = (if first) or += coord * stride, the
 * coordinate wrapped by `size` when negative; `coord` has out's sizes (broadcast). */
hmr_status hmr_index_positions(hmr_context_t ctx, const hmr_tensor_desc *out,
                               const hmr_tensor_desc *coord, int64_t size, int64_t stride,
                               int32_t first);

/* cpu::index_overwrite: slice i of src along dim is copied to slice positions[i] of out, the last
 * of repeated positions winning. `positions` is a contiguous 1-D I64 tensor; the workspace has
 * hmr_index_overwrite_workspace bytes for out's size along dim. */
hmr_status hmr_index_overwrite_workspace(int64_t size, int64_t *bytes);
hmr_status hmr_index_overwrite(hmr_context_t ctx, const hmr_tensor_desc *out,
                               const hmr_tensor_desc *src, const hmr_tensor_desc *positions,
                               int32_t dim, void *workspace, int64_t workspace_bytes);

/* cpu::index_add: slice i of src along dim is added into slice index[i] of out, each element of
 * out summed in f64 (floats; integers wrap in i64, bools are or-ed) in the order of i and rounded
 * once. The workspace has hmr_index_add_workspace bytes for `m` positions (`size`, out's size
 * along dim, bounds them). */
hmr_status hmr_index_add_workspace(int64_t m, int64_t size, int64_t *bytes);
hmr_status hmr_index_add(hmr_context_t ctx, const hmr_tensor_desc *out,
                         const hmr_tensor_desc *src, const hmr_tensor_desc *index, int32_t dim,
                         void *workspace, int64_t workspace_bytes);

/* cpu::scatter_add: src at each index position is added into out at that position with the
 * coordinate along dim replaced by the index element, summed as hmr_index_add sums, in row-major
 * order of the index positions. The workspace has hmr_scatter_add_workspace bytes for the index's
 * number of elements. */
hmr_status hmr_scatter_add_workspace(int64_t n, int64_t *bytes);
hmr_status hmr_scatter_add(hmr_context_t ctx, const hmr_tensor_desc *out,
                           const hmr_tensor_desc *src, const hmr_tensor_desc *index, int32_t dim,
                           void *workspace, int64_t workspace_bytes);

/* cpu::max_pool2d_backward for any indices inside the plane (hmr_max_pool2d_gather_backward is
 * the path for indices inside their windows): each element of grad is added into
 * the contiguous out at the plane position `indices` (I64, grad's sizes, checked to lie in the
 * plane) holds for it, in the dtype, one at a time in row-major order of grad. The workspace has
 * hmr_max_pool2d_backward_workspace bytes for grad's number of elements. */
hmr_status hmr_max_pool2d_backward_workspace(int64_t n, int64_t *bytes);
hmr_status hmr_max_pool2d_backward(hmr_context_t ctx, const hmr_tensor_desc *out,
                                   const hmr_tensor_desc *grad, const hmr_tensor_desc *indices,
                                   void *workspace, int64_t workspace_bytes);

/* cpu::mask_coordinates in two calls: hmr_mask_count queues counting the true elements of the
 * BOOL mask, whose number it leaves at word total_word of the workspace (hmr_mask_workspace bytes
 * for the mask's number of elements); hmr_mask_coordinates then writes coordinate d of the k-th
 * true element, in row-major order, to out[d][k] (I64, contiguous, mask's rank x the number). */
hmr_status hmr_mask_workspace(int64_t n, int64_t *bytes, int64_t *total_word);
hmr_status hmr_mask_count(hmr_context_t ctx, const hmr_tensor_desc *mask, void *workspace,
                          int64_t workspace_bytes);
hmr_status hmr_mask_coordinates(hmr_context_t ctx, const hmr_tensor_desc *mask, void *workspace,
                                int64_t workspace_bytes, const hmr_tensor_desc *out);

/*
 * Pooling (csrc/pool.hip): the planes are all dimensions but the last two.
 */

/* cpu::max_pool2d: out and indices (I64, plane positions) for the windows of input; `geometry`
 * holds the kernel size, stride, padding and dilation, each for the height and the width. */
hmr_status hmr_max_pool2d(hmr_context_t ctx, const hmr_tensor_desc *out,
                          const hmr_tensor_desc *indices, const hmr_tensor_desc *input,
                          const int64_t *geometry);

/* The check of max_pool2d's indices (I64, the output's sizes) for its backward, in a plane of
 * height x width: slot[0] gets the first position, in row-major order, whose index is outside
 * the plane (UINT64_MAX for none), slot[1] that index, and slot[2] 1 if an index inside the
 * plane is outside the window (of `geometry`, as in hmr_max_pool2d, positions in the padding
 * included) of its output position, else 0. `slot` is three words of device memory. */
hmr_status hmr_max_pool2d_check(hmr_context_t ctx, const hmr_tensor_desc *indices,
                                int64_t height, int64_t width, const int64_t *geometry,
                                uint64_t *slot);

/* cpu::max_pool2d_backward for indices inside their windows of `geometry`
 * (hmr_max_pool2d_check found none outside): each element of out (the input's shape, contiguous)
 * gets, from zero, the elements of grad whose index in `indices` (I64, grad's sizes) is its
 * position, added in the dtype in row-major order of grad. Every element of out is written;
 * nothing is sorted. */
hmr_status hmr_max_pool2d_gather_backward(hmr_context_t ctx, const hmr_tensor_desc *out,
                                          const hmr_tensor_desc *grad,
                                          const hmr_tensor_desc *indices,
                                          const int64_t *geometry);

/* cpu::adaptive_avg_pool2d and its backward (out has the input's shape). */
hmr_status hmr_adaptive_avg_pool2d(hmr_context_t ctx, const hmr_tensor_desc *out,
                                   const hmr_tensor_desc *input);
hmr_status hmr_adaptive_avg_pool2d_backward(hmr_context_t ctx, const hmr_tensor_desc *out,
                                            const hmr_tensor_desc *grad);

/* cpu::unfold_backward: out has x's shape, grad that of x.unfold(dim, size, step). */
hmr_status hmr_unfold_backward(hmr_context_t ctx, const hmr_tensor_desc *out,
                               const hmr_tensor_desc *grad, int32_t dim, int64_t size,
                               int64_t step);

/*
 * Matrix products with their writeback (csrc/gemm.hip): cpu::gemm (src/backend/cpu/linalg.rs).
 *
 * For each output batch o, row i and column j:
 *   p = sum over k of a[b][i][k] * b[b][k][j], for the batch b = o, or summed over all batches
 *       (sum_batches, addbmm) after rounding each batch's product to the computation type;
 *   out[o][i][j] = scaled ? beta * c[o][i][j] + alpha * p : p, with the CPU's steps and roundings.
 * The operands are the addresses of element (0, 0, 0) with element strides for (batch, row,
 * column); a stride may be 0 (broadcasting) and any value for a dimension of size 0 or 1. The
 * output has batch batches (1 with sum_batches); its elements are distinct and don't overlap the
 * factors or the input. With k == 0 (or no batches to sum) the products are exact zeros.
 *
 * Floats accumulate in their computation type (f32 for F16, BF16 and F32, f64 for F64), with the
 * fused multiply-add of the path; sums of batches in f64. Half precision is written back in f32
 * and rounded to the dtype once. Integers wrap in 64 bits and are truncated once. Bool has no
 * path.
 */
typedef struct hmr_gemm_desc {
    int32_t dtype;
    /* Nonzero: the output is the sum of the batches' products (one output batch). */
    int32_t sum_batches;
    /* Nonzero: beta * c + alpha * p; zero: p, and c and the coefficients are unused. */
    int32_t scaled;
    /* Nonzero: c is read (scaled and beta != 0). */
    int32_t reads_input;
    int64_t batch, m, n, k;
    const void *a;
    const void *b;
    const void *c;
    void *out;
    /* Strides in elements: (batch, row, column) of a [batch, m, k], b [batch, k, n], c and out
     * [batches of the output, m, n]. */
    int64_t a_strides[3];
    int64_t b_strides[3];
    int64_t c_strides[3];
    int64_t out_strides[3];
    /* Floats: the coefficients' values, exact in the computation type. */
    double alpha;
    double beta;
    /* Integers: the coefficients. */
    int64_t alpha_int;
    int64_t beta_int;
} hmr_gemm_desc;

/* The paths of hmr_gemm. HMR_GEMM_GENERIC takes every description of the float and integer
 * dtypes. The others are named by the rocm-exp programs they were ported from: S, the F32
 * kernels of the S series (the configuration table in rocm-exp/LOG.md), with NN, NT, TN for the
 * layouts they take, NARROW for M <= 16 and SPLITK for those that split k into slices summed in
 * a workspace; H, the F16 and BF16 kernels of the H series (the configuration table in
 * rocm-exp/LOG-H.md, F32 accumulation). */
#define HMR_GEMM_GENERIC 0
#define HMR_GEMM_S08A_S7A5_UNAL 1
#define HMR_GEMM_S07G_BK16 2
#define HMR_GEMM_S08C_NARROW_T256 3
#define HMR_GEMM_S08C_SPLITK_T128 4
#define HMR_GEMM_S08B_S8A1_NT 5
#define HMR_GEMM_S08B_NARROW_NT 6
#define HMR_GEMM_S08B_SPLITK_NT_T128 7
#define HMR_GEMM_S08B_S7G1_NT 8
#define HMR_GEMM_S08B_S7G1_TN 9
#define HMR_GEMM_S08B_NARROW_TN 10
#define HMR_GEMM_H04A 11
#define HMR_GEMM_H06NTN_4A 12
#define HMR_GEMM_H06TN_4A 13
#define HMR_GEMM_H06C_4A 14
#define HMR_GEMM_H06FK_NT4A 15
#define HMR_GEMM_H06FK_TN4A 16
#define HMR_GEMM_H02G_G4L 17
#define HMR_GEMM_H02N256 18
#define HMR_GEMM_H06TN_N256 19
#define HMR_GEMM_H06C_N256 20
#define HMR_GEMM_H06FK_TN256 21
#define HMR_GEMM_H06NTK_N256 22
#define HMR_GEMM_H06FK_NT256 23
#define HMR_GEMM_H06NNG_4X 24
#define HMR_GEMM_H06NTGP_4X 25
#define HMR_GEMM_H06TNG_4X 26
#define HMR_GEMM_H06TNGB_4X 27
#define HMR_GEMM_H06NTW32 28
#define HMR_GEMM_H06W1_NARROW 29
#define HMR_GEMM_H06TZ_4A 30
#define HMR_GEMM_H06FZ_N256 31
#define HMR_GEMM_S09V2_PW_BXS_NN 32
#define HMR_GEMM_S09V2_PH_BXS_NN 33
#define HMR_GEMM_S09V2_PWS4_BXS_NN 34
#define HMR_GEMM_S09V2_PW_BXS_NT 35
#define HMR_GEMM_S09V2_PH_BXS_NT 36
#define HMR_GEMM_S09V2_PWS4_BXS_NT 37
#define HMR_GEMM_S09V2_P_B_TN 38
#define HMR_GEMM_S09V2_PH_B_TN 39
#define HMR_GEMM_S09V2_PWS4_B_TN 40
/* TT: one factor transposed into the workspace, then the fast path the rules choose for the NT
 * (A transposed back) or TN (B transposed back) product it makes. */
#define HMR_GEMM_TT_A_NT 41
#define HMR_GEMM_TT_B_TN 42
/* HS: F16 and BF16 products with few rows (or, SWAP, computed as C^T = B^T A^T, few columns):
 * the waves of a block split K and their partial tiles are summed in the block. */
#define HMR_GEMM_HS_NN 43
#define HMR_GEMM_HS_NT 44
#define HMR_GEMM_HS_TN 45
#define HMR_GEMM_HS_NN_SWAP 46
#define HMR_GEMM_HS_NT_SWAP 47
#define HMR_GEMM_HS_TN_SWAP 48
/* FS: the same for F32 products, on the vector units. */
#define HMR_GEMM_FS_NN 49
#define HMR_GEMM_FS_NT 50
#define HMR_GEMM_FS_TN 51
#define HMR_GEMM_FS_NN_SWAP 52
#define HMR_GEMM_FS_NT_SWAP 53
#define HMR_GEMM_FS_TN_SWAP 54
/* HNT64: F16 and BF16 NT products with few rows in 64 x 128 blocks, K steps of 64. */
#define HMR_GEMM_HNT64 55
#define HMR_GEMM_PATHS 56

/* The storage of the factors, as the paths see it: each with a unit stride along k (N for a, T
 * for b) or along its other dimension (T for a, N for b); HMR_GEMM_STRIDED when one has neither. */
#define HMR_GEMM_NN 0
#define HMR_GEMM_NT 1
#define HMR_GEMM_TN 2
#define HMR_GEMM_TT 3
#define HMR_GEMM_STRIDED 4

/*
 * Rewrites a description whose batches share b (b's batch stride is 0, as for a weight
 * broadcast over the batches of `x @ w`) as one batch of batch * m rows, when the rows of
 * consecutive batches of a, the output and the read input continue each other, as PyTorch's
 * matmul folds `[..., m, k] @ [k, n]` into one mm. Other descriptions (and sums of batches) are
 * left as they are. Both forms describe the same product; the folded one has one product of
 * more rows to choose a path for. HMR_INVALID for a description hmr_gemm_select refuses for its
 * sizes or strides.
 */
hmr_status hmr_gemm_fold(hmr_gemm_desc *desc);

/*
 * The path hmr_gemm takes for a description, by fixed rules of its dtype, layout, sizes and
 * alignment (no timing), and the layout of its factors. HMR_INVALID for a description no path
 * takes, or that a path forced by hmr_test_force_gemm_path doesn't take (with the reason).
 */
hmr_status hmr_gemm_select(const hmr_gemm_desc *desc, int32_t *path, int32_t *layout);

/* The name of a path, for HOMURA_ROCM_GEMM_LOG; HMR_INVALID for an unknown one. */
hmr_status hmr_gemm_path_name(int32_t path, const char **name);

/* The bytes of workspace a path needs for a description (0: none). */
hmr_status hmr_gemm_workspace(const hmr_gemm_desc *desc, int32_t path, int64_t *bytes);

/* Queues the product on the context's stream along `path`, which hmr_gemm_select chose (or a
 * path that takes the description), with at least the workspace hmr_gemm_workspace reported. */
hmr_status hmr_gemm(hmr_context_t ctx, const hmr_gemm_desc *desc, int32_t path, void *workspace,
                    int64_t workspace_bytes);

/*
 * 2-D convolutions (csrc/conv.hip): the forward pass and the gradients of homura's conv2d on
 * ROCm, as three operations of the same geometry. For an input x [n, c, h, w], a weight
 * w [k, c / groups, kh, kw] and an output y [n, k, oh, ow], output channel `o` sees the input
 * channels of its group (o / (k / groups)), and
 *   F (HMR_CONV_FORWARD):         y[n][o][i][j] = sum over the group's channels c', r < kh,
 *                                 s < kw of x[n][c'][i * stride_h - pad_top + r * dilation_h]
 *                                 [j * stride_w - pad_left + s * dilation_w] * w[o][c'][r][s],
 *                                 plus bias[o] if there is one;
 *   D (HMR_CONV_BACKWARD_DATA):   x = the gradient of the input for the output gradient y,
 *                                 the sum of the terms of F's sums that the input element
 *                                 takes part in (with y in place of the products' results);
 *   W (HMR_CONV_BACKWARD_WEIGHT): w = the gradient of the weight for the input x and the
 *                                 output gradient y, the sum over n, i and j of F's terms.
 * In F and W the positions of the padding are zeros that take part (0 * inf is NaN, as on the
 * CPU); in D only the terms that exist are summed (a stride that skips an input element leaves
 * it without terms: zero). oh and ow are the output sizes of the padding on all four sides.
 *
 * Every tensor is contiguous (row-major) and given by the address of its first element; the
 * operation writes the one of its direction (y, x or w) and reads the others it needs. Floats
 * accumulate in their computation type (f32 for F16, BF16 and F32, f64 for F64) with fused
 * multiply-adds in a fixed order, add the bias there and are rounded to the dtype once;
 * integers wrap in 64 bits and are truncated once. Bool has no path.
 */
#define HMR_CONV_FORWARD 0
#define HMR_CONV_BACKWARD_DATA 1
#define HMR_CONV_BACKWARD_WEIGHT 2

typedef struct hmr_conv_desc {
    int32_t dtype;
    int32_t direction;
    /* Nonzero: the forward pass adds bias (k elements); zero for the gradients. */
    int32_t has_bias;
    int32_t reserved;
    int64_t n, c, h, w;
    int64_t k, kh, kw;
    int64_t oh, ow;
    int64_t groups;
    /* Height, then width. */
    int64_t stride[2];
    int64_t dilation[2];
    /* Top, bottom, left, right. */
    int64_t padding[4];
    void *x;
    void *weight;
    void *y;
    const void *bias;
} hmr_conv_desc;

/* The paths of hmr_conv, named by the rocm-exp programs they were ported from. HMR_CONV_C7X
 * (rocm-exp's generic fallback, C7-0) takes every description: one thread per output element.
 * HMR_CONV_C7X_SPLIT takes the weight gradients with at least two terms per element: it splits
 * the sum over (n, i, j) into chunks of a length fixed by the shape, sums each in a workspace and
 * then the chunks in order. */
#define HMR_CONV_C7X 0
#define HMR_CONV_C7X_SPLIT 1
/* Paths HMR_CONV_HALF_FIRST to HMR_CONV_STEP9_FIRST - 1 take F16 / BF16 descriptions of groups 1
 * with WMMA (rocm-exp's C series, csrc/conv_h.hpp), each with its own conditions (among them
 * tensors at 16-byte aligned addresses and below 2^29 elements). Paths HMR_CONV_STEP9_FIRST to
 * HMR_CONV_PATHS - 1 add F32 direct convolutions (S9v2 1 x 1, c8n, c8i, c8w), depthwise 3 x 3
 * (c7d, F16 / BF16 / F32) and grouped 3 x 3 (k8g F16 / BF16, k8v F32). hmr_conv_path_name names
 * every fast path "<program>:<configuration>". The rules choose one where its conditions hold,
 * the generic path otherwise; a split reduction writes F32 parts to the workspace and sums them
 * in split order. Paths HMR_CONV_STEP10_FIRST to HMR_CONV_PATHS - 1 add the F32 3 x 3
 * Winograd convolutions (fused k2w / k2g / k5w, k3fw, c8n x: / z:, c8s9_wino), which recompute
 * every non-finite output by the direct sum. */
#define HMR_CONV_HALF_FIRST 2
#define HMR_CONV_STEP9_FIRST 78
#define HMR_CONV_STEP10_FIRST 183
#define HMR_CONV_PATHS 203

/*
 * The path hmr_conv takes for a description, by fixed rules of its direction, dtype and sizes
 * (no timing). HMR_INVALID for a description no path takes (with the reason), or that a path
 * forced by hmr_test_force_conv_path doesn't take.
 */
hmr_status hmr_conv_select(const hmr_conv_desc *desc, int32_t *path);

/* The name of a path, for HOMURA_ROCM_CONV_LOG; HMR_INVALID for an unknown one. */
hmr_status hmr_conv_path_name(int32_t path, const char **name);

/* The bytes of workspace a path needs for a description (0: none). */
hmr_status hmr_conv_workspace(const hmr_conv_desc *desc, int32_t path, int64_t *bytes);

/* Queues the operation on the context's stream along `path`, which hmr_conv_select chose (or a
 * path that takes the description), with at least the workspace hmr_conv_workspace reported. */
hmr_status hmr_conv(hmr_context_t ctx, const hmr_conv_desc *desc, int32_t path, void *workspace,
                    int64_t workspace_bytes);

/*
 * Batch normalization (csrc/norm.hip): the forward pass and the gradients of homura's
 * batch_norm on ROCm, with the operations and roundings of its CPU implementation
 * (src/nn/functional/norm.rs, src/autograd/formulas/norm.rs). `opmath` is the dtype the values
 * are computed in: F32 for F16 and BF16 inputs, otherwise the input's. A channel's statistics are
 * sums over the `count` elements of that channel, accumulated in opmath with the plan of the
 * reductions (csrc/reduce.hpp) for `kept` and `red`, so they have the bits of the reductions
 * homura's composite implementation runs on the same layout; only the squared deviations of a
 * training pass are summed otherwise (`Shifted` in csrc/norm.hip), unless the input is F64 or
 * `mean` is given.
 *
 * `kept` (the C channels) and `red` (the other dimensions) describe the contiguous source x of
 * the reductions in the input's dtype, as hmr_reduce takes them; in the backward reduction the
 * output gradient `grad` has x's layout (the address of its first element). Per-channel buffers
 * are contiguous arrays of C elements: in opmath (mean, invstd, sum, saved_*, coef_*) or in
 * param_dtype (weight, bias, grad_weight, grad_bias). The running statistics are in param_dtype
 * and may have any layout of C elements (data null: none).
 *
 * - hmr_batch_norm_stats (training): the mean of each channel (unless `mean` gives it), the sum
 *   of the squared deviations, PyTorch's saved statistics (the mean and invstd, rounded to
 *   param_dtype and back to opmath) into saved_mean and saved_invstd, the update of the running
 *   statistics with HMR_BN_UPDATE, and the coefficients of the output, alpha into coef_a and
 *   beta into coef_b: y = x * alpha + beta.
 * - hmr_batch_norm_eval_stats (evaluation): from the running statistics, alpha and beta (the
 *   forward pass, invstd in opmath), or with `backward` the mean and invstd of the backward pass
 *   (invstd in f64) into saved_mean and saved_invstd. One thread per channel.
 * - hmr_batch_norm_apply: out = x * alpha + beta for the channel (dimension 1) of each element.
 * - hmr_batch_norm_backward_reduce: the sums of grad (unless `sum` gives them) and of
 *   (x - mean) * grad; grad_bias and grad_weight with HMR_BN_GRAD_BIAS and HMR_BN_GRAD_WEIGHT,
 *   and with HMR_BN_GRAD_INPUT and HMR_BN_TRAINING the coefficients of the input's gradient,
 *   k = dotp * invstd * invstd / count into coef_a and the mean of grad into coef_b.
 * - hmr_batch_norm_backward_input: the input's gradient, (g - coef_b - (x - mean) * coef_a) *
 *   invstd in training and g * invstd otherwise, times the weight with HMR_BN_HAS_WEIGHT.
 */
#define HMR_BN_HAS_WEIGHT 1
#define HMR_BN_HAS_BIAS 2
#define HMR_BN_TRAINING 4
#define HMR_BN_UPDATE 8
#define HMR_BN_GRAD_INPUT 16
#define HMR_BN_GRAD_WEIGHT 32
#define HMR_BN_GRAD_BIAS 64

typedef struct hmr_batch_norm_desc {
    /* The input's (and the output's and its gradients') dtype. */
    int32_t dtype;
    /* The parameters', running statistics' and parameter gradients' dtype. */
    int32_t param_dtype;
    int32_t flags;
    int32_t reserved;
    int64_t channels;
    /* Elements per channel. */
    int64_t count;
    double eps;
    double momentum;
    hmr_tensor_desc kept;
    hmr_tensor_desc red;
    const void *grad;
    const void *mean;
    const void *invstd;
    const void *sum;
    const void *weight;
    const void *bias;
    hmr_tensor_desc running_mean;
    hmr_tensor_desc running_var;
    void *saved_mean;
    void *saved_invstd;
    void *coef_a;
    void *coef_b;
    void *grad_weight;
    void *grad_bias;
} hmr_batch_norm_desc;

/* The bytes of workspace hmr_batch_norm_stats (backward = 0) or hmr_batch_norm_backward_reduce
 * (backward != 0) needs for the reduction of `kept` and `red` (0: none). */
hmr_status hmr_batch_norm_workspace(const hmr_tensor_desc *kept, const hmr_tensor_desc *red,
                                    int32_t backward, int64_t *bytes);

hmr_status hmr_batch_norm_stats(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                void *workspace, int64_t workspace_bytes);

hmr_status hmr_batch_norm_eval_stats(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                     int32_t backward);

hmr_status hmr_batch_norm_apply(hmr_context_t ctx, const hmr_tensor_desc *out,
                                const hmr_tensor_desc *x, const void *alpha, const void *beta,
                                int64_t channels);

hmr_status hmr_batch_norm_backward_reduce(hmr_context_t ctx, const hmr_batch_norm_desc *desc,
                                          void *workspace, int64_t workspace_bytes);

hmr_status hmr_batch_norm_backward_input(hmr_context_t ctx, const hmr_tensor_desc *out,
                                         const hmr_tensor_desc *grad, const hmr_tensor_desc *x,
                                         const hmr_batch_norm_desc *desc);

/* Whether hmr_test_force_batch_norm_composite asked the calling thread's batch norms on ROCm to
 * run homura's composite implementation instead of the kernels above. */
int32_t hmr_batch_norm_composite_forced(void);

/* The architectures this library was built for, separated by ';' (HOMURA_OFFLOAD_ARCH). */
const char *hmr_built_archs(void);

/* Layout of the structs and values of the enumerations, as compiled into the library. */
typedef struct hmr_abi_info {
    uint32_t abi_info_size;
    uint32_t properties_size;
    uint32_t properties_align;
    uint32_t properties_offsets[5];
    int32_t status_values[5];
    int32_t name_len;
    int32_t arch_len;
    uint32_t desc_size;
    uint32_t desc_align;
    uint32_t desc_offsets[6];
    int32_t dtype_values[10];
    int32_t max_dims;
    uint32_t gemm_desc_size;
    uint32_t gemm_desc_align;
    uint32_t conv_desc_size;
    uint32_t conv_desc_align;
    uint32_t batch_norm_desc_size;
    uint32_t batch_norm_desc_align;
    uint32_t sgd_options_size;
    uint32_t sgd_options_align;
    uint32_t adam_options_size;
    uint32_t adam_options_align;
} hmr_abi_info;

void hmr_abi_check(hmr_abi_info *out);

/*
 * Runtime compilation (hipRTC) and module loading/launching for JIT kernels (M5).
 *
 * hmr_jit_version: linked hipRTC major/minor version and HIP runtime build version
 *   (`hipRuntimeGetVersion`, which distinguishes ROCm releases even when hipRTC's own major/minor
 *   stays fixed).
 * hmr_jit_compile: compiles `source` with hipRTC for `arch` (plus `options[0..n_options]`),
 *   returning a newly allocated code object buffer (`*code_out`, `*code_len_out`) and, when
 *   `name_expr` is non-NULL, the lowered symbol name (`lowered_out`, NUL-terminated). Does not
 *   touch any HIP context or stream; safe to run concurrently off the device execution lock.
 *   Free `*code_out` with `hmr_jit_free_code`.
 * hmr_jit_load / hmr_jit_unload: loads a code object onto `device` (`hipModuleLoadData` +
 *   `hipModuleGetFunction`) into an opaque kernel handle, and unloads it.
 * hmr_jit_launch: launches `kernel` on `ctx`'s stream after applying `hmr::pad_grid` to avoid
 *   the ROCm 10.2 dispatch-size slow window.
 */
typedef struct hmr_kernel *hmr_kernel_t;

hmr_status hmr_jit_version(int32_t *major, int32_t *minor, int32_t *runtime_version);
hmr_status hmr_jit_compile(const char *arch, const char *source, const char *name_expr,
                           const char *const *options, int32_t n_options, uint8_t **code_out,
                           size_t *code_len_out, char *lowered_out, size_t lowered_cap);
void hmr_jit_free_code(uint8_t *code);
hmr_status hmr_jit_load(int32_t device, const uint8_t *code, size_t code_len,
                        const char *kernel_name, hmr_kernel_t *out);
hmr_status hmr_jit_unload(hmr_kernel_t kernel);
hmr_status hmr_jit_launch(hmr_context_t ctx, hmr_kernel_t kernel, const uint32_t grid[3],
                          const uint32_t block[3], uint32_t shared_mem, void **args,
                          int32_t n_args);

/*
 * Testing hooks, not part of the supported interface.
 *
 * hmr_test_fail_stream_create(n): the calling thread's next n stream creations fail with
 * HMR_OUT_OF_MEMORY, to test that a failed context creation is not cached and can be retried.
 * hmr_test_fail_after_probe(n): the calling thread's next n context creations fail with a host
 * allocation failure (std::bad_alloc) after the stream and the probe kernel succeeded, to test
 * that a late failure destroys the stream.
 * hmr_test_fail_properties(n): the calling thread's next n hmr_device_properties_get calls fail
 * with HMR_HIP_ERROR, to test that a context created before such a failure is destroyed.
 * hmr_test_fail_data(n, out_of_memory): the calling thread's next n data operations (hmr_copy,
 * hmr_fill, hmr_copy_device, hmr_copy_to_host, hmr_copy_from_host, and the kernels, samplers,
 * reductions, indexing, pooling, matrix product, convolution and batch norm entries above)
 * fail before queueing any work, as their HIP call would: with hipErrorOutOfMemory if
 * out_of_memory is nonzero, else with hipErrorInvalidHandle (review round 124, R148 and R149).
 * hmr_test_index_value(): the second step of hmr_index_check alone: if slot[0] (a logical
 * position of `index`, set by the caller) isn't UINT64_MAX, writes the value there to slot[1], to
 * test positions far beyond what a check could reach in a test (2^60 and more, in views with
 * zero strides).
 * hmr_test_wide_pool(on): while `on` is nonzero, hmr_max_pool2d_check and
 * hmr_max_pool2d_gather_backward on the calling thread use their int64_t coordinates even where
 * int32_t ones fit, to test them on tensors of a testable size.
 * hmr_test_pool_candidates(): the number of (output row, output column) pairs the gathering
 * backward of max_pool2d visits over all input positions of a plane of height x width with this
 * geometry and output size, counted on the host with the kernel's own walk, to test that it
 * visits exactly the covering windows (review round 135, R159).
 * hmr_test_force_gemm_path(path): hmr_gemm_select on the calling thread chooses `path` (-1: its
 * own rules), or fails if that path doesn't take the description, to test every path.
 * hmr_test_force_gemm_hs_config(mr, ct, waves, ks): the HS paths on the calling thread run the
 * configuration (mr, ct, waves, ks) (mr 0: their rules'), and refuse descriptions while they lack
 * it, to test every configuration.
 * hmr_test_force_gemm_fs_config(rows, cols, waves): the same for the FS paths (rows of the tile,
 * columns a lane, waves; rows 0: their rules').
 * hmr_test_force_conv_path(path): the same for hmr_conv_select.
 * hmr_test_conv_extra_blocks(blocks): every launch of the half-precision convolution paths on the
 * calling thread gets `blocks` more blocks along x (0 normally), to test that the kernels ignore
 * the blocks past their work, as the padding out of the dispatch slow window needs.
 * hmr_test_conv_calls(): the number of hmr_conv calls on the calling thread that queued work, per
 * direction (counts[HMR_CONV_FORWARD] and so on), to test that gradients nobody needs aren't
 * computed.
 * hmr_test_force_batch_norm_composite(on): while `on` is 1, hmr_batch_norm_composite_forced
 * returns 1 on the calling thread, so that its batch norms run the composite implementation;
 * while it is 2, the kernels compute the training statistics in two passes over the input, whose
 * bits must be the composite implementation's (review/M4.md, step 7). 0 is the normal state,
 * which reads the input once and may round the variance differently (review/M5.md, step 5).
 * hmr_test_batch_norm_calls(): the number of calls on the calling thread that queued work of
 * hmr_batch_norm_stats, hmr_batch_norm_eval_stats, hmr_batch_norm_apply,
 * hmr_batch_norm_backward_reduce and hmr_batch_norm_backward_input (counts[0] to counts[4]).
 * hmr_test_live_streams(): the number of streams the calling thread created and hasn't destroyed.
 * hmr_test_current_device(): the calling thread's current HIP device (hipGetDevice).
 * hmr_test_set_current_device(): hipSetDevice for the calling thread.
 * hmr_test_fail(): fails with HMR_INVALID and `message`, to test the thread-local messages.
 */
void hmr_test_fail_stream_create(int32_t n);
void hmr_test_fail_after_probe(int32_t n);
void hmr_test_fail_properties(int32_t n);
void hmr_test_fail_data(int32_t n, int32_t out_of_memory);
hmr_status hmr_test_index_value(hmr_context_t ctx, const hmr_tensor_desc *index,
                                uint64_t *slot);
void hmr_test_wide_pool(int32_t on);
void hmr_test_force_gemm_path(int32_t path);
void hmr_test_force_gemm_hs_config(int32_t mr, int32_t ct, int32_t waves, int32_t ks);
void hmr_test_force_gemm_fs_config(int32_t rows, int32_t cols, int32_t waves);
void hmr_test_force_conv_path(int32_t path);
void hmr_test_conv_extra_blocks(uint32_t blocks);
void hmr_test_conv_calls(int64_t *counts);
void hmr_test_force_batch_norm_composite(int32_t on);
void hmr_test_batch_norm_calls(int64_t *counts);
hmr_status hmr_test_pool_candidates(const int64_t *geometry, int64_t height, int64_t width,
                                    int64_t out_h, int64_t out_w, int64_t *count);
int32_t hmr_test_live_streams(void);
hmr_status hmr_test_current_device(int32_t *device);
hmr_status hmr_test_set_current_device(int32_t device);
hmr_status hmr_test_fail(const char *message);

#ifdef __cplusplus
}
#endif

#endif
