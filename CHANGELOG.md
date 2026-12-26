# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) as Cargo applies it to 0.x versions.

## [Unreleased]

### Added

- `Tensor::relu_`, the in-place `relu`.
- An API guide in `docs/` (linked from the README), organized by task: tensors, devices and
  runtime, automatic differentiation, neural networks, optimizers, checkpoint I/O and
  pretrained models, with instructions for building the Rustdoc reference.

### Changed

- **Numeric contract (ROCm):** GPU reductions of F32, F16 and BF16 tensors accumulate in `f32`
  instead of `f64`, like PyTorch: `sum`, `mean`, `prod`, `var`, `std`, `logsumexp`,
  `softmax` / `log_softmax` (now with `expf` / `logf`), `nll_loss` / `cross_entropy`, and the
  batch-norm statistics and gradient sums. F64 tensors still accumulate in `f64`, and the CPU
  backend is unchanged. Results stay deterministic (fixed reduction plans) but may differ from
  0.5.x in the last bits, and intermediate sums, products and squared deviations beyond the
  `f32` range now overflow to infinity (the F32 mean of `[3e38, 3e38]` is `inf`).
- **Numeric contract (ROCm):** `batch_norm` in training computes the mean and the variance of F32,
  F16 and BF16 inputs in one pass over the elements instead of two. The mean keeps its bits; the
  variance, and what follows from it, can change in the last bits. It is as exact as before for
  ordinary inputs (a few units in the last place) and much more exact when a channel's mean is
  large compared to its deviation.
- On ROCm, the output of `batch_norm` runs in the same kernel as the elementwise operations that
  follow it (a residual sum, a ReLU), with the same bits.
- On ROCm, elementwise operations with an operand broadcast along the last dimension or repeated
  for every row (`[n, c, h, w] * [c, 1, 1]`, `[n, d] + [d]`) read and write vectors instead of
  single elements in fused kernels, reductions of one tensor shape that don't depend on each other
  share one pass over the elements also when their sums are split, and in-place updates of single
  elements, such as the batch counters of batch norms, run together, up to 16 in a kernel.
- `homura-models`: ResNets add the residual and apply their ReLUs in place, which takes less
  memory (ResNet-50 inference on a batch of 32 in F16 on ROCm: a peak of 297 MiB instead of
  397). F16 and BF16 logits may differ in the last bits on ROCm.
- On ROCm, the backward pass of `max_pool2d` without a dilation computes four neighbouring
  elements per thread, with the same bits.
- **Numeric contract (ROCm):** elementwise operations that a thread records one after another
  on the same elements (arithmetic, comparisons, `where`, casts and `concat`) run as one
  kernel, compiled at run time with hipRTC and cached on disk (the first run of a program
  compiles its kernels, a fraction of a second each); `HOMURA_JIT=0` turns this off. F32, F64,
  integer and Bool results keep their bits. F16 and BF16 values stay in `f32` inside such a
  kernel and are rounded only where they are written to memory and where a cast reads them,
  so results may differ from 0.5.x and from the CPU in the last bits. The grouping follows
  from the program alone, so results stay the same in every run, provided no thread reads a
  tensor whose computation another thread recorded and hasn't waited for, and
  `Device::synchronize` isn't called while other threads record.
- **Numeric contract (ROCm):** floating point reductions (`sum`, `mean`, `prod`, `max`, `min`,
  `var`, `std`) and `softmax` / `log_softmax` run in the same kernel as the elementwise
  operations before them and, for reductions, the ones on their result, so `rms_norm` and
  `layer_norm` take one kernel each (more for fewer than 512 rows of 8192 elements or more,
  whose sums are split over several blocks) and an attention's scaling, mask and softmax one.
  F32 and F64 results have the bits of the separate operations; F16 and BF16 values stay in
  `f32` inside the kernel, as above. F64 divisions, roots and transcendental functions before a
  reduction keep a kernel of their own, as the reduction would compute them several times.
- **Numeric contract (ROCm):** `erf`, the exact `gelu` and its gradient use the device's `erff`
  for F32, F16 and BF16 tensors, as the other transcendental functions do, instead of the CPU's
  `f64` series: about 400x faster on large tensors, with F32 values of `erf` within 2 ulp
  of the CPU's. F64 tensors keep the series.
- **Numeric contract (ROCm):** `nll_loss`, which `cross_entropy` applies to `log_softmax`, and its
  gradient are one kernel each instead of about ten operations and a sort (the sum or mean of 8192
  targets or more takes a second kernel; `create_graph`, label smoothing and probability targets
  still use the general operations). F32 and F64 results keep their bits; F16 and
  BF16 are computed in `f32` and rounded once, and a mean over more than 65504 F16 targets no
  longer divides by infinity. Together they take a tenth of the time for a classifier's batch, and
  a quarter to a half over a vocabulary of 32000 classes.
- `cross_entropy` of logits whose classes are next to each other in memory but not the last
  dimension, such as `logits.transpose(1, 2)` for `[batch, sequence, classes]`, computes its
  intermediate results and gradients in that layout instead of scattering them over memory. On
  ROCm it now takes as long as with `logits.reshape([-1, classes])`, a third (F32) to a quarter
  (F16) of the time before for `[8, 128, 32000]`. The gradient of the transposed tensor itself, as hooks
  and `autograd::grad` see it, is no longer contiguous; `.grad` is.
- `cross_entropy` of such logits with label smoothing or probability targets multiplies and sums in
  the logits' layout too, with the bits of the flattened form; F32 and F64 losses may differ from
  0.5.x in the last bits, as the terms are added in another order. Probability targets laid out
  otherwise are copied into that layout first.
- **Numeric contract (ROCm):** an elementwise operation of a softmax's result and another tensor
  laid out like it, such as `x.log_softmax(-1) * target`, runs in the kernel of the sum that follows
  instead of the softmax's, and a cast to a wider dtype no longer runs in the kernel of a sum split
  over several blocks. F32 and F64 results keep their bits; F16 and BF16 ones may change in the last
  bits. With both changes a training step of `cross_entropy` with probability targets of
  `[8, 128, 32000]` takes a fifth of the time before for transposed logits, and 15% less for
  flattened ones; one with label smoothing and class targets less than a third for transposed ones.
- On ROCm, operations that check positions (`nll_loss`, `cross_entropy`, `embedding`,
  `index_select`, `gather` and the other indexing) no longer wait for the device when the
  positions came from the host in an upload of up to 4 MiB and are known to be in range: homura
  remembers the range of uploaded integers, and that of their copies and conversions to other
  integer dtypes, until they are written again. The training step of a small network takes a third
  less time.
- `rms_norm` is one autograd node (`FusedRmsNormBackward0`) that keeps the reciprocal root mean
  square from the forward pass, and the first-order gradient of `layer_norm` uses the forward
  pass's mean and deviation instead of computing them again. Gradients of `rms_norm` can differ
  from 0.5.x in the last bits, on the CPU too; those of `layer_norm` keep their bits on the CPU.
- On ROCm, `sum`, `mean`, `var`, `softmax`, batch normalization and the other reductions read
  several elements ahead, and conversions between F16, BF16, F32 and F64 use the device's
  instructions, with the same bits: up to 1.5x faster reductions of rows.
- On ROCm, reductions of long columns into up to 128 outputs (a sum over the rows of an `[n, 8]`
  tensor) use every thread of a block and combine their partial results faster, with the same
  bits: two to three times faster sums of `[4000000, 8]` and `[100000, 8]`.
- On ROCm, `pow(2)` of F32 and F64 tensors (and of F16 and BF16 ones, computed in `f32`) is
  `x * x`, correctly rounded: about a fifth of the F32 results change in the last bit, towards
  the CPU's, and so do the results of `rms_norm`, which squares its input.
- **Numeric contract (ROCm):** the fused SGD, Adam and AdamW steps compute each element in `f32`
  (`f64` for F64) and round every written value (parameter, moments, momentum buffer) to the
  dtype once, like PyTorch's `fused=True`. F32 and F64 results keep their bits; F16 and BF16
  parameters and states are now exactly the F32 step rounded once, instead of being rounded
  after each operation.
- On ROCm, the optimizer steps load and store 16 bytes per lane when the parameter, gradient
  and state buffers share their alignment.
- On ROCm, `max_pool2d` uses a tiled kernel with 32-bit index arithmetic when the geometry
  allows (64-bit otherwise), instead of per-element 64-bit division: about 1.8x faster on the
  first pooling layer of ResNet-50.
- The first gradient that reaches a leaf is stored without a copy when nothing else can see
  it (no grad mode, sole owner of a dense buffer), like PyTorch's `AccumulateGrad`. Retained
  gradients of non-leaf tensors are still copied.
- The weight gradient of a matrix product whose second factor is a transposed (column-major)
  matrix, such as a linear layer's weight, is computed as `(gᵀ @ x)ᵀ`, so it arrives in the
  weight's own layout and is stored without a transposition. On ROCm the kernel chosen for the
  transposed product may order the sums differently, so these gradients can differ from 0.5.x
  in the last bits.

## [0.5.1] - 2026-12-05

### Added

- A "Why homura" section in the README and a benchmark report (`docs/benchmarks.md`, with the
  full tables in `docs/benchmark-results.md`) comparing homura's ROCm backend with PyTorch (eager
  and `torch.compile`) and Burn on one GPU: start-up, first calls, new shapes, inference and
  training of ResNet and a Llama decoder layer, matrix products, convolutions, memory,
  deployment size and reproducibility, including where homura is slower and why. The programs
  are in `benches/compare` (outside the workspace and the published packages).

### Changed

- On ROCm, copies that exchange the last two dimensions (such as `t().contiguous()`, and the
  weight gradient of a linear layer) use a tiled transposition kernel, with the same bits.
- On ROCm, F32, F16 and BF16 matrix products with both factors transposed transpose the smaller
  factor into a temporary buffer and use the kernels of the other layouts, except for small
  products. When a layout's preferred kernel can't take a shape, an any-shape kernel of the same
  layout is tried before the generic one.
- On ROCm, F32 matrix products with `M <= 64` (and tall products with `N <= 32`, or `N <= 64`
  from `K = 256`, `NT` from `K = 1024`) use a new wave-split family (`fs_*`) without a workspace;
  single-batch F32 products with `64 < M < 128` and a long `K` use the split-K `s09v2` kernels.
- On ROCm, F16 and BF16 matrix products with few rows or narrow `N` (`M <= 64`, `M <= 128` with
  `N <= 1024`, or tall products with `M <= 8192` and `N <= 64` / `128`) use a new wave-split WMMA
  family (`hs_*`) without a workspace; F16 and BF16 `NT` products with `16 < M <= 1024` (when `N`
  is a multiple of 128 and `K` of 64) use a new 64 x 128 double-buffered WMMA kernel (`hnt64`).
- A ROCm matrix product that now takes another kernel (the TT, split-K, `fs_*`, `hs_*` and
  `hnt64` paths above) adds in another order, so its rounded result bits can differ from 0.5.0's
  (while remaining bit-identical across runs of the same build).
- On ROCm, matrix products with a bias or coefficients (`addmm`, a linear layer with a bias)
  write more of their results with vector stores, with the same bits.
- On ROCm, eligible in-place elementwise operations write directly into their target. SGD,
  Adam and AdamW update disjoint, contiguous parameters and their moments in one kernel per
  parameter, preserving the rounding of the individual operations.
- On ROCm, negative log-likelihood loss reuses checked targets, max-pool backward reuses
  unchanged forward indices, and small host uploads can finish asynchronously.

## [0.5.0] - 2026-12-02

### Added

- The `rocm` feature (also on homura-models, forwarded to homura), off by default: builds
  homura's ROCm layer from `csrc/` with `hipcc` into a static library and links the HIP
  runtime. GPU architectures are chosen with `HOMURA_OFFLOAD_ARCH` (gfx1201 by default, the only
  one tested; gfx1200 is compile-only), and `HOMURA_ROCM_CHECK_ONLY=1` skips the native build.
  It needs ROCm 10.2 or later, the version homura is developed and tested with. See "Building
  with ROCm" in the README, and the crate documentation for how results on a GPU differ from
  PyTorch's; the documentation on docs.rs is built with the feature.
- `Device::rocm_count`, `Device::properties` (`DeviceProperties`: name, architecture, compute
  units, wave size, memory) and `Device::mem_get_info` (`MemInfo`); `Device::synchronize` waits
  for a ROCm device's work. On the CPU and meta devices the queries return `None`.
- ROCm device memory, from a caching allocator in the style of PyTorch's: requests up to 1 MiB
  round up to 512 bytes and share 2 MiB segments, larger ones round up to 2 MiB; freed memory
  is cached for reuse, and released (then tried again) when the GPU runs out. New memory isn't
  zeroed when an operation writes all of it (its result), which saves a pass over the memory;
  debug builds fill it with NaN (-1 for integers) instead, so that an element left unwritten
  shows. `zeros_with` and the other creation functions give the same values as on the CPU. A
  request the GPU can't hold panics with a message like PyTorch's ("ROCm out of memory. Tried to
  allocate ...").
- `Device::memory_stats` (`MemoryStats`: allocated, reserved and peak bytes),
  `Device::reset_peak_memory_stats` and `Device::empty_cache`. The CPU counts the buffers homura
  allocates (not file mappings); the meta device reports zeros.
- Data on ROCm GPUs: `to` moves tensors between the CPU and a GPU (through pageable host memory,
  returning when the data has arrived) and between GPUs (through the host), and converts dtypes
  on the GPU with exactly the CPU's results, NaN payloads included. `copy_` (also from another
  device), `fill_`, the creation functions, `to_vec`, `item` and `Display` work on GPU tensors,
  and so do the backward passes of `to` and `copy_` between devices and `Module::to`.
- Elementwise operations on ROCm GPUs: the unary and binary operations, comparisons, logic,
  `where_`, `masked_fill`, `clamp`, `triu` / `tril` and `flip`, their in-place forms, and their
  gradients where these need no reduction (a broadcast operand's does). They compute what the CPU
  computes, in the same order and types; the results are the CPU's bit for bit except for exp, log,
  sin, cos, tanh, erf, pow and the functions built from them, which use the GPU's math library and
  may differ in the last places (relative to their largest intermediate value, so more where they
  cancel, as gelu does for large negative inputs). A scalar operand (`x + 2`, `x > 0`,
  `clamp_min(0)`, `where_(c, x, 0.0)`, `masked_fill(m, 0.0)`) goes to the kernel as a constant,
  without a tensor of its own; a single element broadcast against the other operands (a
  0-dimensional tensor, `masked_fill`'s tensor value, `expand(...).contiguous()`) is read once,
  so contiguous operands keep their vector loads. The steps of `Sgd`, `Adam` and `AdamW` on GPU
  parameters give the CPU's (and PyTorch's) bits, with the coefficient checks of the CPU.
- Random sampling on ROCm GPUs runs there with the same generator: `rand`, `uniform_`,
  `randint` and `dropout` give the CPU's samples bit for bit for the same seed, also when calls
  on both devices alternate; `randn` and `normal_` use the GPU's log, cos and sin.
- Reductions on ROCm GPUs: `sum`, `mean`, `prod`, `max`, `min`, `all`, `any`, `var`, `std`
  (over all elements and over dimensions), the arg reductions, `max_dim` / `min_dim`,
  `softmax` and `log_softmax`, and the gradients built from them. Integer sums and products, `all`, `any`, `max`, `min` and the
  indices give the CPU's bits (the first of equal values, or the first NaN, wins). Float sums,
  products, variances and softmax accumulate in f64 like the CPU's, where PyTorch's GPU kernels
  use f32, in an order that depends only on the shape and strides: the same bits on every run,
  and the CPU's up to that order (and the GPU's exp and log in softmax).
- Indexing and pooling on ROCm GPUs, with the CPU's bits: `index_select`, `gather`,
  `index_add`, `scatter_add`, advanced indexing with integer tensors and masks (indices on the
  CPU or on the GPU), `index_put` and `index_put_accumulate`, `embedding`, `nll_loss`,
  `max_pool2d` (and its indices), `adaptive_avg_pool2d`, and their gradients, including those of
  `max_dim`, `min_dim` and `unfold`. Repeated positions add up in the CPU's order and type (no
  atomic additions), and overwrite with the last value; the gradient of `max_pool2d` is gathered
  at each input position from the windows that cover it. Positions are checked on the GPU, which
  reports the position the CPU reports, with its message, from a few bytes read back (one
  synchronization per call that takes an index tensor).
- Matrix products on ROCm GPUs (`matmul`, `addmm`, `addmv`, `baddbmm`, `addbmm`, and so
  `linear`) of every dtype but `Bool`, with homura's own kernels (WMMA instructions for `F16`
  and `BF16`). Integer products give the CPU's bits (wrapping in i64); float products accumulate
  with fused multiply-adds in f32 (f64 for `F64`), as PyTorch's GPU kernels do, where the CPU
  accumulates in f64, so they can differ from the CPU's in the last places. The coefficients and
  the input are applied with the product, with the CPU's steps and roundings (half precision in
  f32, rounded to the dtype once), and the kernel is chosen by fixed rules, so the
  same inputs give the same bits in every process (`HOMURA_ROCM_GEMM_LOG=1` prints the
  choices). Batches that share the right factor, as in `linear` without a bias on 3-D input,
  are computed as one product of all their rows, as PyTorch's `matmul` does. `addr` is one elementwise kernel on both devices, for every dtype, with the steps
  and roundings of the separate operations it was computed with before.
- 2-D convolutions on ROCm GPUs (`conv2d`, and so `Conv2d`) of every dtype but `Bool`, with
  homura's own kernels, every stride, padding (also `Same` with even kernels), dilation and
  group count, and inputs in any layout (copied into contiguous memory first). On the GPU a
  convolution is recorded as one `ConvolutionBackward0` and its gradients as
  `ConvolutionBackwardBackward0`, as in PyTorch, made of the same three kernels (the forward
  pass and the gradients of the input and of the weight), so derivatives of every order work;
  gradients nobody needs aren't computed. Floats accumulate with fused multiply-adds in f32
  (f64 for `F64`) and are rounded once; integers wrap like the CPU's, with its bits. The kernel
  is chosen by fixed rules (`HOMURA_ROCM_CONV_LOG=1` prints the choices), and long weight
  gradients are summed in chunks of a length the shape fixes, so the same inputs give the same
  bits in every process. `F16` and `BF16` convolutions of one group with square 1 x 1 or 3 x 3
  kernels (stride 1 or 2) and the 7 x 7 stride 2 stem run on WMMA kernels (some through
  internal copies in another layout, some with sums split into f32 parts added in a fixed
  order), still rounded once, where their size and alignment conditions hold (unaligned
  half-precision inputs are copied first); `F32` dense 1 x 1, 3 x 3 and 7 x 7 direct paths,
  `F32` 3 x 3 Winograd paths (`F(2, 3)` and its stride-2 polyphase form, fused or over batched
  matrix products, with results that aren't finite recomputed by the direct sum), depthwise
  3 x 3 (`F16` / `BF16` / `F32`), and grouped 3 x 3 (`F16` / `BF16` WMMA and `F32` VALU) run on
  dedicated kernels too; the remaining shapes use a generic kernel. The CPU keeps
  its composite convolution and graph.
- Batch normalization on ROCm GPUs (`batch_norm`, and so `BatchNorm2d`) with dedicated kernels:
  the training statistics with the update of the running ones, the evaluation statistics, the
  normalization, and the gradients of the input, the weight and the bias without
  `create_graph`. Each value is computed with the operations, dtypes and roundings of the
  composite implementation the CPU runs, and the sums with the plans of the GPU's reductions, so
  the results are those of the composite implementation on the GPU bit for bit (up to NaN
  payloads) and differ from the CPU's only in the order of the f64 additions (evaluation mode's
  output and input gradient are the CPU's bits). The graph is the same `NativeBatchNormBackward0`;
  in training on the GPU it also keeps the saved mean and invstd (C values each), so the
  backward pass doesn't compute them again. With `create_graph` the backward pass runs the
  composite operations, as before. A ResNet layer of 32 × 64 × 112 × 112 in F32 normalizes about
  3 times as fast as with the composite operations, and with its gradients about 4 times; half
  precision 5 to 7 times.
- `Tensor::try_to`, `try_zeros_with`, `try_ones_with` and `try_full_with` return
  `Error::OutOfMemory` (`OutOfMemoryError`: the device, the requested bytes and a message like
  PyTorch's) when a device refuses memory, including the staging of a transfer and a GPU's first
  use, instead of panicking.
- `Module::try_to`: `Module::to` all or nothing. It makes the new data of every parameter,
  buffer and `.grad` first and returns `Error::OutOfMemory` with the module unchanged if any
  memory is refused (on the target, the source or the host staging, or at a GPU's first use);
  only then does it replace the data. While it runs the module needs its memory on both devices;
  `to` keeps converting one tensor at a time.
- Saving ROCm tensors: `homura::save`, `io::save_value` (with optimizers' state dicts on the
  GPU) and the safetensors writers copy their data to the host one storage or tensor at a time,
  and write the file that saving the same values from the CPU writes. `.pt` files record CPU
  storages, so `torch.load` reads them on any machine (`torch.save` records `cuda:0`).
- Optimizers' state dicts move between devices: a GPU optimizer's state dict, saved and loaded
  into a CPU optimizer (or the other way round), continues the training bit for bit; per-parameter
  state goes to the parameter's device, and Adam's step count stays on the CPU, as in PyTorch.
- homura-models: `PretrainedOptions::device` moves the loaded model to a device, converting the
  dtype on the way with one `Module::try_to` (the host copies are released when all tensors are
  on the device); `PretrainedError::OutOfMemory` reports a device that can't hold the model.
- `homura::set_num_threads` and `homura::num_threads`: the number of threads CPU operations use,
  by default the available parallelism or the `HOMURA_NUM_THREADS` environment variable.

### Changed

- The CPU backend runs on several threads. Large operations (elementwise operations,
  reductions along dimensions, softmax, matrix products, pooling, `gather`, `flip`, `triu` /
  `tril` and the gradient of `unfold`) split their outputs between threads; every element is
  computed as before, so results are the same bits for every number of threads. Sums over a whole
  tensor, `index_add`, `scatter_add` and `index_put` run on the calling thread. Matrix products
  are also several times faster on one thread (same results). Operations on different tensors no
  longer wait for each other: a process-wide lock that serialized all CPU work is replaced by a
  lock per storage, shared by readers, so concurrent threads, and copies to and from a GPU, only
  wait for operations on the same memory.
- Conversions to `f16` and `bf16` round through `f32`, as PyTorch does, on every host: a double
  or an integer is rounded to `f32` first. `half`'s `from_f64` was used before, which made
  `f64 -> f16` depend on the CPU (F16C) and rounded some ties differently from PyTorch for
  `bf16`: `1 + 2^-8 + 2^-21` as `f32` became `1.0` instead of PyTorch's `1.0078125`.
  The kernels that compute in f64 and round once (sums, means, products, `var` / `std`,
  softmax, matrix products, `index_add`, `scatter_add`, `index_put_accumulate`, normal samples)
  still rounded half results with `half`'s `from_f64` and now round through `f32` too.
- Copies and conversions between the CPU and ROCm devices are no longer refused; only data out
  of a meta tensor is. `Module::to` a device that doesn't exist panics at the first allocation
  (before changing anything).
- Every operation now goes through a dispatch layer that picks the backend by device: on a ROCm
  tensor it runs homura's GPU kernels, and in a build without the `rocm` feature it panics
  saying so. CPU behaviour is unchanged.

## [0.4.0] - 2026-10-27

### Added

- Shape, dimension and index arguments take `i32` and `usize` as well as `i64`, through the new
  sealed `DimSize` trait: `IntoShapeSpec` (`view`, `reshape`, `expand`) and `Dims` (`permute`,
  `sum_dim`, `squeeze_dim`, `flip`, …) accept `[T; N]`, `&[T; N]`, `&[T]` and `Vec<T>` of each,
  `Dims` and `IndexItem` (`index`) accept single values of each, and `IndexItem` accepts every
  range and `step_by` range of each, except open stepped ranges (`(a..).step_by(n)`), which stay
  `i64` only: advancing an open range of a narrower type past its largest value overflows inside
  the standard library. Sizes from `size()` or `shape()` need no `as i64`:
  `x.view([batch * seq, hidden])`, `x.index((.., ..n))`. `IntoShapeSpec` also accepts tuples of
  up to 8 sizes whose types may differ, as in `x.view((batch, seq, -1))`, and `()` for a
  zero-dimensional shape. A `usize` above `i64::MAX` panics.
- `optim::Optimizer` is object safe: a training loop, and later learning rate schedules and
  gradient clipping, can drive any optimizer through `&mut dyn Optimizer` or `Box<dyn Optimizer>`,
  also several of different types in one `Vec`. It has new methods for the groups:
  `num_param_groups`, `params(group)`, `lr(group)` and `set_lr(group, lr)`, which changes the
  learning rate of that group only, after checking the group's options with it like
  `add_param_group` (the group is unchanged if they are invalid). `Box<O>` and `&mut O` implement
  `Optimizer` and `TypedOptimizer` for an `O` that does, trait objects included.
- `autograd::grad_array`: `autograd::grad` for a fixed number of inputs, which returns an array
  to destructure: `let [dx, dw] = autograd::grad_array(&[&loss], [&x, &w], options)`. The
  inputs are an array literal of `&Tensor`, so `&Parameter`s dereference as with `grad`, whose
  signature is unchanged. `Function::apply_array` does the same for the outputs of a custom
  function, `let [y] = MyFunction.apply_array(&[&x])`, and panics if `forward` returns another
  number of outputs (checked after the call, which is then recorded).
- Closure forms of the scopes: `with_no_grad(|| ..)`, `with_enable_grad`, `with_grad_enabled`
  and `with_device(device, || ..)` run a closure with that grad mode or default device and
  return its value; the previous state is restored also when the closure panics. Unlike the
  guards of `no_grad` and `device_scope`, they can't be ended early by `let _ = ..`.
- `Tensor::index_put_accumulate` and `index_put_accumulate_` (PyTorch's `accumulate=True`), now
  that `index_put` / `index_put_` have no `accumulate` argument.
- `Module::load_state_dict_with(&sd, options)` with `nn::LoadOptions`, which is built from its
  default with setters, `LoadOptions::default().strict(false)` (PyTorch's `strict=False`), and
  read with getters such as `is_strict()`. Its fields are private, so that later options (such
  as `assign`) can be added without breaking callers.
- `ValuesAndIndices { values, indices }`, which `max_dim` and `min_dim` now return (PyTorch's
  `torch.return_types.max`); `into()` converts it to the former tuple.
- `Sum` and `Product` for `Tensor`, over tensors and references to them:
  `losses.iter().sum::<Tensor>()` is Python's `sum(losses)`. The start is a plain integer 0 or 1,
  so the dtype and device of the result come from the tensors (an `I32` sum stays `I32`; one
  tensor gives a new tensor recorded as `AddBackward0` / `MulBackward0`). Without tensors, the
  result is a zero-dimensional `I64` tensor on the default device.
- `Module::display()`, PyTorch's `print(model)`: `println!("{}", model.display())` prints the
  module tree in PyTorch's format, with each module's type name and settings, a submodule shared
  through an `Arc` under each of its names, and runs of equal elements of a `Vec` or an array
  grouped as by `nn.ModuleList` (`(0-2): 3 x Linear(...)`). The built-in layers print PyTorch's
  settings (`Linear(in_features=4, out_features=8, bias=True)`) under homura's type names
  (`Relu`, `RmsNorm`). `nn::ModuleDisplay::new(&dyn Module)` prints the modules that
  `named_modules` lists.
- `Module::extra_repr` and `Module::type_name`, which `display` prints, and the struct attribute
  `#[module(extra_repr = Self::describe)]` of `#[derive(Module)]`, which implements
  `extra_repr` with the given function. `Box`, `Arc` and `Option` give the name and settings of
  the module they hold; `Vec` and arrays are named `ModuleList`, `BTreeMap` `ModuleDict`.
- `Module::num_parameters()`: the number of elements of the parameters, each parameter once
  (`sum(p.numel() for p in model.parameters())`).

  The new provided methods of `Module` (`display`, `extra_repr`, `type_name`, `num_parameters`,
  and `version` and `added_in` below) can make a call of a method of the same name from another
  trait in scope ambiguous; inherent methods of the same name keep precedence.
- Loading by assignment, PyTorch's `load_state_dict(sd, assign=True)`:
  `LoadOptions::default().assign(true)` (read with `is_assign()`) gives the parameters and
  buffers the dtype, device, layout and storage of the entries instead of copying, so a model
  built on the meta device (`with_device(Device::Meta, ..)`) loads without allocating twice.
  Unlike PyTorch, the parameters and buffers stay the same objects: optimizers and shared
  names see the new data, a parameter keeps whether it requires grad and loses its `.grad`, and
  graphs and views of the old data panic instead of using it. Targets that are views or have a
  history, and integer entries for parameters that require grad, are load errors.
- Module versions, PyTorch's `_version` and `state_dict._metadata`: `Module::version()` (1 by
  default, set with the struct attribute `#[module(version = N)]`), recorded by `state_dict()`
  for every module path in the new `nn::ModuleVersions`, read and changed with
  `StateDict::versions`, `versions_mut`, `module_version` and `set_module_version`. State dicts
  collected from entries (from safetensors, for example) have none.
- Old state dicts without a buffer that a module added in a later version: the field attribute
  `#[module(added_in = N)]` (`Module::added_in`), for zero-dimensional integer buffers. When such
  a key is missing and the state dict's version of the module is lower or absent, loading keeps
  the buffer (on the meta device, assignment gives it a 0 on the CPU). `BatchNorm2d` is version 2
  with `num_batches_tracked` added in 2, so it loads PyTorch state dicts saved before the count
  existed and plain state dicts without it, as PyTorch does; a state dict of version 2 without
  the count still reports it missing.
- Key transforms on `StateDict`: `consume_prefix` (PyTorch's
  `consume_prefix_in_state_dict_if_present`, for `module.*` keys), `add_prefix`, `sub(prefix)`,
  the state dict of a submodule, and `map_keys(f)`, which renames or drops each key (and drops
  the versions). Versions follow the prefixes.
- `homura::load(path)` and `homura::save(&state_dict, path)` for model files. `load` tells the
  format from the content: a safetensors file, a PyTorch `.pt` file (see below), or a sharded
  checkpoint's JSON index (`model.safetensors.index.json` or `pytorch_model.bin.index.json`),
  whose shards it reads in `weight_map` order after checking that the index and the shards agree
  and that shard names stay in the index's directory. `save` picks the format by the extension
  (`.safetensors`, or `.pt`, `.pth` and `.bin` for PyTorch's format, see below).
- The module `homura::io` is public, with `io::save_sharded(&sd, dir, ShardOptions)`, which
  splits a state dict into shards and an index in the Hugging Face layout (or one file if it
  fits) and replaces an earlier checkpoint with the same prefix in that directory: it removes
  the entry point of the other layout, which loaders could pick instead of the new files, and
  the old shards that the earlier index lists. `ShardOptions::prefix` refuses prefixes that end
  like a numbered shard (`model-00001-of-00002`), so different prefixes never share file names;
  `io::safetensors_metadata(path)` and `io::save_safetensors_with_metadata(&sd, path,
  &metadata)` for `__metadata__`, and the four existing safetensors functions, which keep their
  signatures and stay at the crate root.
- safetensors files are read from the file straight into each tensor's storage instead of being
  read into memory as a whole first, so loading needs about the size of the tensors, not twice
  that. Saving writes one tensor at a time.
- `unsafe fn io::load_mmap(path)`, like `torch.load(path, mmap=True)`: loads a safetensors file or
  a sharded checkpoint's index as `load` does, but the tensors use a private copy-on-write
  mapping of the files instead of copies (new dependency `memmap2`). Writes to the tensors stay
  in the process; a file is unmapped when the last tensor using it is dropped. It is `unsafe`
  because the files must not change while any tensor using them is alive; `load` and the other
  safe functions never map files. Tensors whose data isn't aligned to their element size in the
  file or is in another byte order than the host's are copied, and BOOL data is checked as for
  `load` (safetensors) or copied (`.pt`).
- `io::load_index(index, shard_dir)` and `unsafe fn io::load_index_mmap(index, shard_dir)` load
  a sharded checkpoint whose shards aren't in the index's directory, such as the shards at a
  Hugging Face repository's root of an index in a subdirectory, with the checks of `load`.
  Shard names in an index, like the prefixes of `ShardOptions`, can't contain `:` (a Windows
  drive such as `C:x` would replace the directory they are joined to).
- Reading PyTorch's `.pt` format, as `torch.load(path, map_location="cpu", weights_only=True)`
  does: `load` and `load_mmap` read state dicts, including `pytorch_model.bin`, and the new
  `io::load_value(path)` and `io::load_value_from_bytes(bytes)` read any checkpoint of the
  supported objects (for example `{"model": .., "optimizer": .., "epoch": 3}`) as an `io::Value`.
  Tensors keep the file's views: tensors that share a storage in the file share it after
  loading (with its version counter), with the file's offsets and strides; a tensor referenced
  several times is the same handle; each storage is read once, straight into its memory, and
  swapped if the file's byte order isn't the host's. Tensors keep the `requires_grad` saved with
  them, a `Parameter` becomes a plain tensor, and BOOL bytes other than 0 and 1, which PyTorch
  writes and reads as `True`, are read as 1. Everything is checked before a tensor is made:
  storage records must exist and have the declared size, a storage declared twice must be
  declared alike, views must lie inside their storage, and only floating point tensors can
  require grad. The zip archive is checked too (stored entries, ZIP64, the data descriptors that
  `torch.save` writes, CRCs unless they are 0, which means the writer didn't compute them), and
  its layout (`version` 1 to 10, `byteorder`). The pickle is read with a restricted unpickler
  that runs no code: it accepts only `collections.OrderedDict`, PyTorch's tensor rebuild
  functions and storage classes, pickle protocols 2 to 5, and int and str dict keys, and limits
  how far objects referenced several times can expand, so a small file can't make it allocate
  without bound; cycles are an error. TorchScript archives and the format before PyTorch 1.6
  get errors that say so.
- `io::Value`, `io::Dict` and `io::Key`: the Python objects of checkpoints (None, bool, int,
  float, str, list, tuple, dict or `OrderedDict` with int or str keys, and tensors). An
  `OrderedDict` keeps the module versions of a state dict (PyTorch's `_metadata`), also inside a
  checkpoint: `Value::from(&state_dict)` and `StateDict::try_from(&value)` convert with them,
  and a plain dict gives a state dict without versions.
- Writing PyTorch's `.pt` format, as `torch.save` does: `homura::save(&sd, "model.pt")` (also
  `.pth` and `.bin`, such as `pytorch_model.bin`) writes a state dict as an `OrderedDict` with
  its versions as `_metadata`, and `io::save_value(&value, path)` and
  `io::save_value_to_bytes(&value)` write any `io::Value`, such as a checkpoint
  `{"model": .., "optimizer": .., "epoch": 3}`. `torch.load` reads the files with
  `weights_only=True` and with `mmap=True`, and `homura::load`, `io::load_mmap` and
  `io::load_value` read them back: the pickle (protocol 2) is the one Python's pickler writes for
  the same objects, with the same globals, dict and `OrderedDict` types, batches and integer
  opcodes; tensors keep their dtype, shape, strides, storage offset and `requires_grad`;
  tensors that share a storage refer to one record holding the whole storage, as in PyTorch, and
  the same tensor in several places is one object again when loaded. Every record is 64-byte
  aligned, so loading with `mmap` can avoid copying tensor data. The archive has no data
  descriptors and uses ZIP64 records only where sizes need them; its
  `.data/serialization_id` uses homura's content hash, so equal values give equal files.
  Everything is checked before the file is created: meta tensors, containers nested more than
  256 levels deep (which `load_value` doesn't read) and strings of 4 GiB or more are errors that
  say where in the value they are, and leave no file.
- Building `io::Value`s: `From` for `bool`, `i64`, `i32`, `f64`, `&str`, `String`,
  `Vec<Value>` (a list), `Dict`, `Tensor` and `&Tensor`, `Value::list(items)` and
  `Value::tuple(items)` of anything that converts, and `FromIterator` and `Extend` for `Dict`
  (a plain dict). `Dict::insert` takes any value that converts: `checkpoint.insert("epoch", 3)`.
- Saving and loading optimizer state, PyTorch's `optimizer.state_dict()` and
  `optimizer.load_state_dict(sd)`: `Optimizer::state_dict()` returns an
  `optim::OptimizerStateDict` with the options of each group (`optim::ParamGroupRecord`, with
  PyTorch 2.14's names and order) and the state of each parameter that has state, by its number
  across the groups; `Optimizer::load_state_dict(&sd)` loads one saved by homura or PyTorch, and
  `Value::from(&sd)` and `OptimizerStateDict::try_from(&value)` convert it to and from the
  objects of `.pt` files, so a checkpoint `{"model": .., "optimizer": .., "epoch": ..}` resumes
  training in either library. Training resumed from the reference's state dicts of SGD, Adam
  and AdamW gives its parameters and state bit for bit, and the reference resumes from homura's
  the same way (checked locally against PyTorch 2.14.1). Loading checks everything before it
  changes anything and returns an `optim::LoadError` listing every problem; it is stricter than
  PyTorch's: a state dict of another optimizer type, unknown options or state entries, state of
  the wrong shape, non-neutral values of options homura doesn't have (`fused`, `capturable`,
  `differentiable`) and step counts that aren't whole numbers from 0 to 2^53 are errors. It
  accepts what older versions of PyTorch saved: missing optional options, step counts saved as
  Python numbers, `None` momentum buffers, and the parameter names of optimizers made with
  named parameters. The loaded state is a copy, converted to each parameter's dtype and device
  (PyTorch shares it when the dtype matches); Adam's step count keeps its dtype.
- `nn::Identity`, PyTorch's `nn.Identity`: a layer that returns its input, for the places where
  a model has a layer in some configurations and none in others.
- The new workspace crate `homura-models`, released for the first time with this version: models
  whose module trees, keys and configuration files are those of transformers, so that Hugging Face
  repositories load as they are; one implementation per architecture, with the differences from
  transformers in its README and crate documentation. It has transformers' ResNet
  (`resnet::ResNetModel`, `ResNetForImageClassification` and their layers), built from a
  `resnet::ResNetConfig` read from `config.json` with transformers' defaults and label and dtype
  rules, the shared `config::CommonConfig`, and `activations::Activation` for the activation names
  of configurations. Small repositories written by transformers 5.20.2 give its outputs, batch
  norm statistics and gradients.
- `homura-models` loads Hugging Face repositories offline: `hub::Repo` is a local directory
  (`Repo::local`) or a repository of the Hugging Face cache at a revision (`Repo::cached`,
  `Repo::cached_in`; the cache directory, `hub::cache_dir`, and the resolution of revisions are
  huggingface_hub's), and `Repo::weight_files` picks the weight files as transformers does
  (`model.safetensors`, then its index, then `pytorch_model.bin`, then its index, or the
  configuration's `transformers_weights`, whose shards are at the repository's root even if
  it is in a subdirectory). `pretrained::FromPretrained`, implemented by both
  ResNet models, is `from_pretrained`: it reads the configuration, builds the model on the meta
  device, assigns it the weights with the base model's prefix (`resnet.`) removed or added key
  by key, converts it to the dtype of the options, the configuration or the weights, and returns
  it in eval mode; `from_pretrained_with_info` adds the configuration and a
  `PretrainedReport`. The weights are read into memory; only the unsafe `from_pretrained_mmap`
  maps them. Unlike transformers, missing weights (a classification head loaded from a base
  model's repository) are an error.
- `microsoft/resnet-18` and `microsoft/resnet-50` load from the Hugging Face cache through
  `model.safetensors`, `pytorch_model.bin` and the memory map, with the same logits in each
  case, and those logits agree with transformers 5.20.2 in F32 and F64 (checked by a local
  release test that needs the downloaded repositories). The example `resnet` of `homura-models`
  prints the five most likely labels of preprocessed images:
  `cargo run --release -p homura-models --example resnet -- microsoft/resnet-50 input.safetensors`.

### Changed

- Graphs recorded before `Module::to` stay refused after converting back to the original dtype
  and device: a backward pass that reaches a converted parameter's old accumulator panics, as
  one that unpacked it already did. It used to run a graph that didn't save the parameter.
  The messages also cover loading by assignment.
- **Breaking** for implementations of `optim::Optimizer` outside homura: the trait has the new
  required methods `num_param_groups`, `params`, `lr`, `set_lr`, `state_dict` and
  `load_state_dict`. Code that only calls the optimizers is unaffected by this item.
- **Breaking**: the methods of `optim::Optimizer` that use the optimizer's options type moved to
  the new trait `optim::TypedOptimizer: Optimizer`, which has the associated type `Options`:
  `defaults`, `param_groups`, `options_mut` and `add_param_group`. Code that calls them needs
  `use homura::optim::TypedOptimizer`, and `dyn Optimizer<Options = SgdOptions>` becomes
  `dyn TypedOptimizer<Options = SgdOptions>`, which converts to `dyn Optimizer`.
- **Breaking**: since shape, dimension and index arguments have several integer types to choose
  from, an unsuffixed integer literal in them now has the type `i32`, Rust's fallback, instead of
  `i64`, and a list without literals has no type to infer. Three kinds of code no longer compile:
  - a literal beyond the `i32` range, such as `x.index(..5_000_000_000)` or
    `x.expand([1 << 40, 4])`: add a suffix (`5_000_000_000i64`, `1i64 << 40`);
  - a variable whose type was inferred as `i64` from such an argument and is then used in a way
    that needs a known type, such as `let i = 3; x.index(i); i.pow(2)`: annotate it
    (`let i: i64 = 3`);
  - an empty list: `view([])`, `reshape(&[])`, `expand(Vec::new())`, `sum_dim([], false)`,
    `permute([])`: write `view(())` or `view(Shape::scalar())` for a zero-dimensional shape and
    `[] as [i64; 0]` for an empty list of dimensions. `zeros([])` and the other functions that
    take an `IntoShape` are not affected.
- **Breaking**: `Tensor::index_put(indices, values)` and `index_put_` lost their `accumulate`
  argument; `accumulate=True` is `index_put_accumulate` / `index_put_accumulate_`. Replace
  `x.index_put_(i, &v, false)` by `x.index_put_(i, &v)` and `x.index_put_(i, &v, true)` by
  `x.index_put_accumulate_(i, &v)`. The autograd node stays `IndexPutBackward0`.
- **Breaking**: `Module::load_state_dict(&sd)` is always strict (PyTorch's default) and lost its
  `strict` argument. Replace `load_state_dict(&sd, true)` by `load_state_dict(&sd)` and
  `load_state_dict(&sd, false)` by
  `load_state_dict_with(&sd, LoadOptions::default().strict(false))`. Both return
  `Result<LoadReport, LoadError>` as before.
- **Breaking**: `Tensor::max_dim` and `min_dim` return `ValuesAndIndices` instead of a tuple.
  Replace `.0` / `.1` by `.values` / `.indices`, and `let (v, i) = x.max_dim(..)` by
  `let ValuesAndIndices { values, indices } = x.max_dim(..)` or
  `let (v, i) = x.max_dim(..).into()`. The values, indices and gradients are unchanged.
  `max_pool2d_with_indices` still returns a tuple, as in PyTorch.

- A panic for an invalid argument (shape, dtype, device, dimension, index or option) now reports
  the location of the caller's code instead of a line inside homura: the public API carries
  `#[track_caller]`, including tensor methods and operators, the crate's free functions,
  `nn::functional`, layers and their `Forward` implementations, `Module` methods, optimizers
  (also through `dyn Optimizer`), `autograd::backward` / `grad`, `Tensor::backward`,
  `Function::apply` and `gradcheck`, and the internal checks they share, such as index and dtype
  checks in the CPU kernels and the rejection of a view whose base was modified in place after
  the view was created. Errors found while the backward pass runs (a saved tensor modified in
  place, a graph run twice) are still reported inside homura. Methods that homura calls on user
  implementations (`Function::forward` / `backward`, `Visitor`, `Member::visit_as`,
  `Module::visit`) don't carry the attribute, so panics in user code keep their own location.

## [0.3.0] - 2026-10-22

### Added

- The `nn` module's core: `Parameter`; the `Module` and `Member` traits, with `Visitor` and
  `SharedId`; PyTorch's traversals (`named_parameters`, `named_buffers`,
  `named_modules`, `named_children` and the unnamed versions), `train` / `eval` through
  `Training` flags, `zero_grad` and `requires_grad_`; `StateDict`, `state_dict` and
  `load_state_dict`, which checks every entry before it writes any; and `Module::to`, which
  converts parameters and buffers in place, keeping them the same tensors.
- `#[derive(Module)]` (`nn::Module`, from the new `homura-derive` crate) for structs with named
  fields or none, generic ones included, with the field attributes `rename`, `skip` and
  `non_persistent` and the struct attribute `crate`.
- `nn::Sequential` and the `nn::Forward` trait of its layers.
- `nn::init` with PyTorch's initializations (`uniform_`, `normal_`, `constant_`, `ones_`,
  `zeros_`, `kaiming_uniform_`, `kaiming_normal_`, `xavier_uniform_`, `xavier_normal_`) and
  `calculate_gain` / `calculate_fan_in_and_fan_out`.
- `nn::functional` with `linear`, which records the operations of PyTorch's `F.linear`, and the
  activations `relu`, `gelu`, `silu`, `tanh`, `sigmoid`, `softmax` and `log_softmax`.
- The layers `nn::Linear`, initialized like PyTorch's, and `nn::Relu`, `nn::Gelu`, `nn::Silu`,
  `nn::Tanh`, `nn::Sigmoid` and `nn::Softmax`.
- The losses `nn::functional::mse_loss`, `nll_loss`, `cross_entropy` (class and probability
  targets, `weight`, `ignore_index`, `label_smoothing`, through `CrossEntropyOptions`) and
  `binary_cross_entropy_with_logits` (`weight`, `pos_weight`), with a `Reduction`, recording
  PyTorch's backward nodes and gradient formulas.
- `Tensor::log_sigmoid` and `nn::functional::logsigmoid`, computed stably like PyTorch's kernel.
- `nn::functional::embedding` (`padding_idx`) and the `nn::Embedding` layer, a single
  `EmbeddingBackward0` node whose padding row gets no gradient, as in PyTorch.
- `nn::functional::layer_norm` and the `nn::LayerNorm` layer, a single
  `NativeLayerNormBackward0` node with PyTorch's CPU formulas (half precision inputs may have
  `F32` parameters); `nn::functional::rms_norm` and the `nn::RmsNorm` layer, which record the
  operations of PyTorch's CPU implementation (the default `eps` is the machine epsilon).
- `nn::functional::dropout` and the `nn::Dropout` layer (with a `Training` flag), computed like
  PyTorch's CPU implementation; the masks come from homura's random number generator.
- The `optim` module: the `Optimizer` trait with `ParamGroup`s, and `Sgd` (momentum, dampening,
  weight decay, Nesterov, maximize), `Adam` and `AdamW` (betas, eps, weight decay, AMSGrad,
  maximize), with PyTorch's defaults, checks and update order. Each compound operation of a step
  is computed like PyTorch's vectorized CPU kernels and rounded once, which matched the reference
  build bit for bit in the tested cases, except that F16 / BF16 scaled additions past the last
  multiple of 32 elements don't round after each operation as PyTorch's scalar loop does. Scalars
  that overflow their type are rejected as there. Only the options of a group can be changed
  afterwards (`options_mut`). Unlike PyTorch, a parameter listed twice in a group is an error, and
  `step` checks the options, the parameters and their state before it updates anything. Optimizer
  state can't be saved or loaded yet.
- Advanced indexing with `Tensor::index`: any number of `i64` / `i32` index tensors and `bool`
  masks, mixed with the other items and broadcast together, with PyTorch's rules for where the
  indexed dimensions go; `bool` items (`x.index(true)`). The backward graph holds a single
  `IndexBackward0`, as in PyTorch. Index tensors may be on the CPU for a tensor on any device.
- `Tensor::index_put` and `Tensor::index_put_` (with `accumulate`), taking index tensors, full
  slices `..` and an `Ellipsis`, recorded as `IndexPutBackward0`. Unlike PyTorch, the in-place
  version checks every position before it writes anything, and rejects a target whose elements
  may share memory instead of warning.
- Custom differentiable functions: the `autograd::Function` trait (`forward`, `backward` and the
  provided `apply`) with `ForwardContext` (`save_for_backward`, `mark_non_differentiable`,
  `needs_input_grad`) and `BackwardContext` (`saved_tensors`, `needs_input_grad`), recorded as
  one node named after the type (`MyReluBackward`), like PyTorch's `torch.autograd.Function`.
  Saved inputs and outputs are checked, freed and differentiable again like the tensors of
  built-in operations; other saved tensors keep their history, if any. Intermediates computed
  with grad mode off are constants. Unlike PyTorch, outputs that share
  memory with an input or another output, in-place modifications of the inputs and marking a
  tensor that isn't an output panic; outputs without a gradient give `backward` `None` instead of
  zeros, and `backward` isn't called when no output has one.
- `nn::functional::pad` in PyTorch's constant mode, with negative pads that crop, recorded as
  `ConstantPadNdBackward0` (its gradient pads again). The fill value is converted and checked
  like `fill_`, only when something is filled. Unlike PyTorch, the result is always contiguous.
- `Tensor::unfold`, a view of the windows along a dimension, recorded as `UnfoldBackward0`. Its
  gradient adds overlapping windows in the dtype in PyTorch's order and is recorded as
  `UnfoldBackwardBackward0`. Unlike PyTorch, in-place writes into overlapping windows panic.
- `nn::functional::conv2d` with `Conv2dOptions` (stride, `Conv2dPadding::Explicit` / `Valid` /
  `Same`, dilation, groups), for batched and unbatched inputs, floating point and integer
  dtypes, computed from padding, `unfold` and a matrix product, so it is differentiable to any
  order; half precision is computed in `F32` and rounded once, as in PyTorch. Unlike PyTorch,
  the graph holds those operations rather than one `ConvolutionBackward0`, and inputs without
  channels panic.
- `nn::functional::max_pool2d` and `max_pool2d_with_indices` with `MaxPool2dOptions` (kernel
  size, stride, padding, dilation, `ceil_mode`), with PyTorch's selection rules (the first of
  equal maxima, the last NaN, never the padding) and checks, recorded as
  `MaxPool2DWithIndicesBackward0`, whose gradient adds in PyTorch's order and is differentiable
  again. Unlike PyTorch, windows that cover only padding panic.
- `nn::functional::adaptive_avg_pool2d`, a mean over the last two dimensions for an output of
  `[1, 1]` and otherwise PyTorch's kernel, recorded as `AdaptiveAvgPool2DBackward0`, with
  PyTorch's order of operations in both directions.
- `nn::functional::batch_norm` with `BatchNormOptions` (`training`, `momentum`, `eps`), with or
  without running statistics, weight and bias, for inputs of 2 or more dimensions; half
  precision inputs may have `F32` parameters and statistics. It is a single
  `NativeBatchNormBackward0` node with PyTorch's CPU formulas, differentiable again. Unlike
  PyTorch, updating the running statistics increments their versions, so an evaluation graph
  that saved them can't run backward after an update, and statistics to update must be writable
  and share no memory with the input, the parameters or each other; parameters and statistics
  need only `C` elements, also in the backward pass; inputs without elements are checked like
  others.
- The layers `nn::Conv2d` (stride, padding, dilation, groups, bias), initialized like PyTorch's;
  `nn::BatchNorm2d` with PyTorch's buffers `running_mean`, `running_var` and
  `num_batches_tracked`, momentum or a cumulative average (`momentum(None)`), and the options
  `affine`, `bias` and `track_running_stats`; `nn::MaxPool2d` (with `forward_with_indices`),
  `nn::AdaptiveAvgPool2d` and `nn::Flatten`. Their options are set one after another
  (`Conv2d::new(3, 8, 3).padding(1)`), with sizes as a number or a pair (`nn::IntoPair`), and
  checked like PyTorch's constructors when they are set. Unlike PyTorch, a `BatchNorm2d` state
  dict without `num_batches_tracked` is missing a key.

### Changed

- A backward pass sums a gradient of a larger shape that its input's shape broadcasts to, as
  PyTorch's engine does, and panics like PyTorch on a gradient on another device unless it is
  zero-dimensional (which is moved there), also for the gradients given to `backward` and
  `autograd::grad`; it used to panic on any other shape and move any gradient. Built-in
  operations always return gradients of the input's shape and device.

- `Tensor::index` with an integer tensor no longer records an `UnsafeViewBackward0` on top of
  `IndexBackward0`. A zero-dimensional integer index tensor now selects, like PyTorch: the result
  is a view, recorded as `SelectBackward0`. Index tensors of dtypes other than `I64`, `I32` and
  `Bool` are rejected (`U8`, `I8` and `I16` used to index as integers; PyTorch takes `U8` tensors
  as deprecated masks and zero-dimensional `I8` / `I16` tensors as positions). Out-of-range
  messages name the position of the index tensor among the indexed dimensions, as PyTorch's do.

- Subtraction (`sub`, `sub_`, the `-` operator) panics like PyTorch when either operand is a bool
  tensor or scalar; it used to promote a single bool operand (`[2, 3] - [true, false]` gave
  `[1, 3]`). Meta tensors are checked too.
- `fill_`, `full` (with `full_with`, `new_full` and `full_like`), `masked_fill` and
  `masked_fill_` with a scalar panic like PyTorch when the value overflows the dtype (`300` for
  `U8`, `1e40` for `F32`), also for tensors without elements and for a zero-dimensional tensor
  `value` of `masked_fill`; they used to write a wrapped or infinite value. Meta tensors take
  any value. Unlike PyTorch, a single `F16` or `BF16` element is checked too.
- A backward pass panics instead of writing a gradient that doesn't match its leaf, when
  `Module::to` converted the leaf (or the tensor that is its `.grad`) after the graph was
  recorded; views whose base was converted are stale.

## [0.2.0] - 2026-10-17

### Added

- Automatic differentiation in the now public `autograd` module, following PyTorch's autograd:
  operations on tensors that require grad record a backward graph, which `autograd::backward`
  and `autograd::grad` (with `BackwardOptions` and `GradOptions`) run. `retain_graph` keeps the
  saved tensors for another pass, and `create_graph` records the pass itself, for gradients of
  gradients to any order. Backward passes on different threads can share leaves.
- `Tensor` methods `requires_grad_`, `is_leaf`, `grad`, `set_grad`, `grad_fn`, `retain_grad`,
  `retains_grad`, `detach`, `detach_`, `backward` and `backward_with`, and the `GradFn` handle
  (`name`, `next_functions`, `is_same`).
- Gradient formulas for every differentiable operation, with PyTorch's node names and saved
  tensors, following PyTorch's rules at NaN, infinities, ties and other boundaries. Floating
  point CPU reductions and inner products accumulate in f64, so extreme cancellation can produce
  different finite / infinity / NaN results. The gradient of `prod` for an input with zeros
  can't be differentiated again yet.
- In grad mode, the 17 in-place operations are recorded like their out-of-place versions, and
  backward passes check with version counters that the tensors they saved weren't modified, with
  PyTorch's errors. Recorded in-place operations on views, and views whose base was modified in
  place after they were created, are rejected with an error instead (not supported yet).
- `autograd::gradcheck` and `autograd::gradgradcheck`, with `GradcheckOptions` and
  `GradcheckError`, compare gradients with finite differences.
- New operations: `erf`, `sign`, `index_add`, `index_add_`, `gather`, `scatter_add`,
  `scatter_add_`, `select_scatter`, `slice_scatter` and `sum_to_size`.
- `Debug` output ends with `grad_fn=<Name>` or `requires_grad=True`, like PyTorch's `repr`.
- The minimum supported Rust version, 1.88, is declared in `rust-version` and checked in CI.

### Changed

- **Breaking:** `squeeze_dim` with an empty list of dimensions squeezes nothing, as in PyTorch;
  it squeezed every dimension of size 1.
- **Breaking:** an index expression that selects the whole tensor, such as `(.., ..)` or
  `Ellipsis`, returns a new view of it instead of another handle to the same tensor.
- **Breaking:** `squeeze_dim`, `sum_dim`, `mean_dim`, `var_dim`, `std_dim`, `all_dim`, `any_dim`
  and `flip` reject repeated dimensions of zero-dimensional tensors, such as `[0, -1]`, as
  PyTorch does.
- **Breaking:** `alpha` and `beta` of any scalar kind are converted to the type PyTorch's kernel
  takes them in, and finite values out of its range are rejected: f32 for f16, bf16 and f32
  inputs and f64 for f64 inputs in `addmm`, `baddbmm` and `addbmm` (so 1e39 is rejected for
  f32 inputs), the input dtype in `addmv` and `addr` (so an f16 `addmv` rejects 65505 and
  takes the integer 2049 as 2048).
- `requires_grad` reports whether gradients flow to the tensor instead of always `false`.
- `mul` and `div` of f16 and bf16 tensors by a scalar compute in f32 and round once, as
  PyTorch's CPU kernels do, so results can differ from earlier ones by a rounding step.
- `Debug` output wraps the line before its suffixes where PyTorch's `repr` does.

### Fixed

- For f32 and f64 `addmm`, `addmv`, `baddbmm` and `addbmm`, a zero `alpha` gives
  `beta * input` even where the product overflows. Their f16 and bf16 matrix products are
  kept in f32 until they have been scaled, then rounded to the output dtype (CPU inner
  products still accumulate in f64). `addr` multiplies `alpha` by `vec1` before `vec2`, so
  a tiny `alpha` no longer turns a finite result infinite. These rules are independent of
  size and layout; some PyTorch CPU kernel paths differ.
- `uniform_` and `normal_` check that the target can be written before drawing samples, so a
  rejected call doesn't advance the random number generator.
- Inclusive index ranges ending at `i64::MAX` reach the end of the dimension instead of
  panicking in debug builds and selecting nothing in release builds.
- `split` with a size of 0 and `chunk` of an empty dimension return a separate view for every
  piece instead of the input itself or one shared view.
- Empty tensors: `matmul` of `[0, 0]` and `[0, n]` could fail with a capacity overflow, and
  reductions, `softmax`, `log_softmax`, `triu`, `tril`, `matmul`, `index_select` and integer
  tensor indexing could overflow computing offsets from the strides of empty views.

## [0.1.1] - 2026-10-11

### Fixed

- `uniform_` requires both bounds and their difference to be finite values of the destination
  dtype, as PyTorch does.
- `randint` with a floating point dtype rejects intervals outside the range of exactly
  representable integers (±2^11 for f16, ±2^8 for bf16, ±2^24 for f32, ±2^53 for f64), where it
  could previously return values outside `[low, high)`. Rejected calls don't advance the random
  number generator.
- `addmm`, `addmv`, `baddbmm` and `addbmm` convert `beta` and `alpha` to the input dtype instead
  of promoting the result: integer inputs now give integer results, as in PyTorch, with floating
  point coefficients truncated toward zero and coefficients that overflow the dtype rejected.
- `addr` promotes all three inputs to a common dtype before computing, supports bool inputs, and
  rejects floating point coefficients for integer or bool results, as PyTorch does.
- The strided CPU iterator no longer overflows when constructed for empty views.
- JSON `\u` escapes (in safetensors headers) require exactly four hexadecimal digits.
- The documentation of float-to-integer casts states exactly where results match PyTorch.

## [0.1.0] - 2026-10-11

### Added

- First release: `Tensor` with reference semantics, dtypes and type promotion, views, indexing,
  broadcasting, forward operators on the CPU reference backend, the meta device, random number
  generation and minimal safetensors reading and writing.

[Unreleased]: https://github.com/TOBYYH/homura/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/TOBYYH/homura/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/TOBYYH/homura/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/TOBYYH/homura/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/TOBYYH/homura/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/TOBYYH/homura/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/TOBYYH/homura/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/TOBYYH/homura/releases/tag/v0.1.0
