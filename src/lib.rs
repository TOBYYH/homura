//! homura: a PyTorch-like tensor computing framework written in Rust, with hardware backends built
//! on the vendors' latest official development tools.
//!
//! The design follows PyTorch: [`Tensor`] has reference semantics, operations broadcast and
//! promote dtypes like PyTorch, and tensor methods use PyTorch's names. Everything else follows
//! Rust conventions.
//!
//! ```
//! use homura::{DType, Tensor};
//!
//! let x = homura::tensor([[1., 2.], [3., 4.]]);
//! let w = homura::ones([2, 3]);
//! let y = x.matmul(&w).relu() * 0.5;
//! assert_eq!(y.shape(), [2, 3]);
//! assert_eq!(y.sum().item::<f32>(), 15.0);
//! ```
//!
//! [`autograd`] computes gradients like PyTorch's autograd, including gradients of gradients:
//! operations on tensors that require grad record a backward graph, which
//! [`Tensor::backward`] or [`autograd::grad`] runs. [`nn`] has PyTorch's module machinery:
//! parameters, state dicts, loading and conversion of module trees; [`optim`] has optimizers that
//! update the parameters.
//!
//! # CPU threads
//!
//! Large CPU operations split their outputs between [`num_threads`] threads (by default the
//! available parallelism, or the `HOMURA_NUM_THREADS` environment variable; see
//! [`set_num_threads`]). Every element is computed with the same operations in the same order
//! whichever thread computes it, so results don't depend on the number of threads. Operations
//! that can't be split that way, such as sums over a whole tensor and `index_add`, run on the
//! calling thread. Operations on different tensors from several threads run at the same time;
//! as in PyTorch, in-place operations on shared memory from several threads must be
//! synchronized by the caller.
//!
//! # GPUs
//!
//! With the `rocm` feature, tensors live on AMD GPUs as [`Device::Rocm`] (`"rocm:0"`). Create
//! them there ([`zeros_with`]`(shape, Device::Rocm(0))`), move them with [`Tensor::to`] (or
//! [`Tensor::try_to`], which reports running out of memory instead of panicking), and move
//! models with [`nn::Module::to`] or, all or nothing, [`nn::Module::try_to`]. Every operation
//! runs on the device of its operands, with homura's own kernels. Work is queued on one stream
//! per device and runs asynchronously: reading values back ([`Tensor::to_vec`],
//! [`Tensor::item`], moving to the CPU) and [`Device::synchronize`] wait for it, and so do the
//! operations that check positions on the device (indexing, `embedding`, `nll_loss`), which
//! read a few bytes back to report errors like the CPU. They don't wait for integers that came
//! from the host, in uploads of up to 4 MiB, whose range homura remembers: the uploaded tensor, its
//! views, copies and conversions to other integer dtypes, until something else writes to them. The
//! README describes the build: ROCm 10.2 or later and a gfx1201 GPU.
//!
//! ## Differences from PyTorch on GPUs
//!
//! A GPU computes what homura's CPU backend computes, not what PyTorch's CUDA backend does:
//!
//! - Sums, means, products, variances, softmax and log-softmax, and the statistics of batch
//!   normalization accumulate in the computation type, `F32` for `F16`, `BF16` and `F32` and
//!   `F64` for `F64`, as PyTorch's CUDA backend does (the CPU accumulates every float dtype in
//!   `F64`), and softmax uses the device's `expf` and `logf` for them. Their results differ from
//!   the CPU's by the rounding of that accumulation, which grows with the number of elements
//!   reduced, and an intermediate sum, product or squared deviation beyond the range of `F32`
//!   becomes infinite where the CPU's stays finite (the `F32` mean of `[3e38, 3e38]` is
//!   infinite); the order of the operations is fixed by the shapes and layouts.
//! - `index_add`, `scatter_add`, `index_put` with `accumulate` and the gradients of indexing
//!   and `embedding` add repeated positions in the CPU's order, so their results don't depend
//!   on timing (PyTorch's CUDA kernels use atomics).
//! - Matrix products and convolutions accumulate `F16` and `BF16` in `F32` and round once,
//!   `F32` in `F32` and `F64` in `F64`; the CPU accumulates every float dtype in `F64`. Where
//!   intermediate sums leave the `F32` range, a GPU can give an infinity or NaN for a result
//!   that the CPU computes as finite.
//! - `nll_loss` and its gradient have kernels of their own, which compute `F16` and `BF16` in
//!   `F32` and round the loss and the gradient once. The number of targets (or their total
//!   weight) that divides the mean stays in `F32` too; on the CPU it is infinite in `F16` beyond
//!   65504. The gradient with `create_graph`, and label smoothing and probability targets in
//!   `cross_entropy`, still use the general operations.
//! - Transcendental functions (`exp`, `log`, `sin`, `tanh`, `erf` and the operations built
//!   from them, such as `gelu`, `silu` and the normal distribution) use the device's math
//!   library and may differ from the CPU's in the last place.
//! - The optimizers' steps compute each element in the computation type and round each tensor
//!   they write once, as PyTorch's fused steps (`fused=True`) do: `F32` and `F64` parameters
//!   get the CPU's bits, `F16` and `BF16` ones the results of the `F32` step on their widened
//!   values, rounded to the dtype, where the CPU rounds after every operation.
//! - Data movement, casts, comparisons, arithmetic, indexing and pooling give the CPU's bits,
//!   and so do random numbers, which come from the same generator ([`manual_seed`]), so that a
//!   GPU draws the CPU's uniform numbers, dropout masks and integers. The exception is a chain
//!   of `F16` or `BF16` operations fused into one kernel (next item).
//! - Elementwise operations (arithmetic, comparisons, `where`, casts and `concat`) that one
//!   thread records one after another on the same elements run as one kernel, compiled at run
//!   time with hipRTC and cached on disk, so the first run of a program spends some time
//!   compiling. A floating point reduction (`sum`, `mean`, `prod`, `max`, `min`, `var`, `std`)
//!   or softmax over those elements joins them, and so do the elementwise operations on a
//!   reduction's result, broadcast back or not: `rms_norm` and `layer_norm` are one kernel each
//!   (unless there are fewer than 512 rows, of 8192 elements or more: their sums are split
//!   over several blocks, and nothing on the same elements joins a split sum's result).
//!   Inside such a kernel `F16` and `BF16` values stay in `F32` and are rounded only where they
//!   are written to memory and where a cast reads them; the CPU rounds after every operation.
//!   `F32`, `F64`, integer and `Bool` results keep the bits of the separate operations. Which
//!   operations share a kernel follows from the program alone (the operations, shapes, dtypes,
//!   layouts and a per-thread limit of open chains), so the results are the same in every run
//!   and process. With several threads this holds as long as no thread reads a tensor whose
//!   computation another thread recorded and hasn't waited for, and [`Device::synchronize`]
//!   isn't called while other threads record: both end another thread's chains at a moment
//!   that depends on timing. The environment variable `HOMURA_JIT=0` turns fusion off.
//! - Kernels are chosen by fixed rules from the shapes, dtypes and layouts, never by timing.
//!   With the same build, inputs and seed on the same GPU architecture, matrix products,
//!   convolutions and batch normalization give the same bits in every run and process.
//! - The optimizers check their coefficients on GPU parameters as on the CPU: a step that
//!   would convert one to a type it overflows panics with the CPU's message before changing
//!   anything.
//! - A kernel operand has at most 25 dimensions after merging contiguous ones (PyTorch's limit
//!   too).
//! - Copies between two GPUs go through the host; more than one GPU hasn't been tested.
//! - `conv2d` records `ConvolutionBackward0` on ROCm and other operations on the CPU, and
//!   saved ROCm tensors name the location `"cpu"` (see [`nn`] and [`io`]).
//! - No vendor compute library (hipBLASLt, rocBLAS, MIOpen) is used: every kernel is homura's.
//!
//! The API is not stable yet.

// `#[derive(nn::Module)]` in this crate, and code shared with the integration tests
// (`src/autograd/test_support`), name the crate `homura`.
extern crate self as homura;

// The README's examples run as documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod autograd;
mod backend;
mod defaults;
mod device;
mod dtype;
mod error;
pub mod io;
pub mod nn;
mod ops;
pub mod optim;
mod shape;
mod storage;
mod tensor;

pub use half::{bf16, f16};

pub use autograd::{
    GradModeGuard, enable_grad, is_grad_enabled, no_grad, set_grad_enabled, with_enable_grad,
    with_grad_enabled, with_no_grad,
};
pub use defaults::{
    DeviceScope, default_device, default_dtype, device_scope, num_threads, set_default_device,
    set_default_dtype, set_num_threads, with_device,
};
pub use device::{Device, DeviceProperties, MemInfo, MemoryStats};
pub use dtype::{DType, Element, Scalar, can_cast, promote_types};
pub use error::{Error, OutOfMemoryError, Result};
pub use io::{
    load, load_safetensors, load_safetensors_from_bytes, save, save_safetensors,
    save_safetensors_to_bytes,
};
pub use ops::{
    GeluApproximate, Number, Operand, ValuesAndIndices, concat, manual_seed, rand, rand_like,
    rand_with, randint, randint_with, randn, randn_like, randn_with, stack, where_,
};
pub use shape::{DimSize, Dims, IntoShape, IntoShapeSpec, Shape, Strides};
pub use tensor::{
    Ellipsis, IndexItem, IndexSpec, NestedData, NewAxis, Tensor, TensorIndex, TensorOptions,
    arange, arange_step, arange_step_with, arange_with, eye, eye_with, full, full_like, full_with,
    linspace, linspace_with, ones, ones_like, ones_with, tensor, tensor_with, try_full_with,
    try_ones_with, try_zeros_with, zeros, zeros_like, zeros_with,
};
