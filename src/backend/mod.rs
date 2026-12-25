//! The backends and the dispatch layer in front of them.
//!
//! Operations call the free functions of this module, which have the signatures of the CPU
//! backend's kernels and pick the backend by device. The meta device has no data: callers return
//! before dispatching for meta tensors, which the dispatch functions treat as an internal error.
//! Every kernel has a ROCm counterpart. The convolution kernels exist only on ROCm: the CPU
//! computes convolutions from other operations (`nn::functional::conv2d`).

#[cfg(any(feature = "rocm", test))]
pub(crate) mod caching;
pub(crate) mod cpu;
pub(crate) mod locks;
#[cfg(feature = "rocm")]
pub(crate) mod rocm;

pub(crate) use cpu::{Branch, Fused};

#[cfg(test)]
mod dispatch_tests;

use crate::autograd::formulas::loss::NllLoss;
use crate::ops::{BinaryOp, Conv2dGeometry, Pool2d, ReduceOp, UnaryOp};
use crate::storage::AllocError;
use crate::tensor::{Tensor, TensorData};
use crate::{DType, Device, Element, Scalar, Shape};

/// Panics for a ROCm kernel in a build without the `rocm` feature (with it, every kernel has a
/// ROCm implementation since M4 step 5b).
#[cfg(not(feature = "rocm"))]
#[cold]
#[track_caller]
fn rocm_todo(kernel: &str, index: u32) -> ! {
    let _ = kernel;
    crate::device::without_rocm(index)
}

/// Panics for a kernel called on meta tensors, which callers must not do.
#[cold]
#[track_caller]
fn meta(kernel: &str) -> ! {
    panic!("internal error: {kernel} dispatched for meta tensors, which have no data")
}

/// `match` on the device of `$data`: the CPU kernel `cpu::$kernel($args)`, the ROCm kernel
/// `rocm::$kernel($args)` (which panics without the `rocm` feature), or the panic for meta tensors.
macro_rules! dispatch_rocm {
    ($data:expr, $kernel:ident($($arg:expr),* $(,)?)) => {
        match $data.device() {
            Device::Cpu => cpu::$kernel($($arg),*),
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => rocm::$kernel($($arg),*),
            #[cfg(not(feature = "rocm"))]
            Device::Rocm(i) => rocm_todo(stringify!($kernel), i),
            Device::Meta => meta(stringify!($kernel)),
        }
    };
}

/// `match` on the device of `$data` for a kernel that only the ROCm backend has: the ROCm kernel
/// `rocm::$kernel($args)` (which panics without the `rocm` feature), or an internal error for
/// the CPU and meta tensors.
macro_rules! dispatch_rocm_only {
    ($data:expr, $kernel:ident($($arg:expr),* $(,)?)) => {{
        // Used by the ROCm arm only, which a build without the `rocm` feature lacks.
        #[cfg(not(feature = "rocm"))]
        let _ = ($(&$arg),*);
        match $data.device() {
            Device::Cpu => panic!(
                "internal error: {} dispatched for CPU tensors, which have no such kernel",
                stringify!($kernel)
            ),
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => rocm::$kernel($($arg),*),
            #[cfg(not(feature = "rocm"))]
            Device::Rocm(i) => rocm_todo(stringify!($kernel), i),
            Device::Meta => meta(stringify!($kernel)),
        }
    }};
}

// Pointwise kernels can also write a caller's tensor. Return the submission failure so the
// caller can commit its version and autograd history only after a successful launch.
macro_rules! pointwise {
    ($out:ident, $kernel:ident($($arg:expr),* $(,)?)) => {{
        match $out.device() {
            Device::Cpu => {
                cpu::$kernel($($arg),*);
                Ok(())
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => rocm_result(rocm::$kernel($($arg),*), $out),
            #[cfg(not(feature = "rocm"))]
            Device::Rocm(i) => rocm_todo(stringify!($kernel), i),
            Device::Meta => meta(stringify!($kernel)),
        }
    }};
}

/// Runs `f`, which writes `dst` from `src`, while holding the execution locks it needs: on the
/// CPU those of both storages (see `cpu::exec`), on a ROCm device the device's. Writes and
/// version bumps in `f` are atomic. Meta tensors have no data and need no lock.
#[track_caller]
pub(crate) fn exec<R>(dst: &TensorData, src: Option<&TensorData>, f: impl FnOnce() -> R) -> R {
    match dst.device() {
        Device::Cpu => {
            let mut access = vec![cpu::Access::Write(dst)];
            access.extend(src.map(cpu::Access::Read));
            cpu::exec(&access, f)
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(i) => rocm::exec(i, f),
        #[cfg(not(feature = "rocm"))]
        Device::Rocm(i) => crate::device::without_rocm(i),
        Device::Meta => f(),
    }
}

#[track_caller]
pub(crate) fn write_host<T: Element>(dst: &TensorData, values: &[T]) {
    dispatch_rocm!(dst, write_host(dst, values))
}

#[track_caller]
pub(crate) fn read_bytes(src: &TensorData) -> Vec<u8> {
    dispatch_rocm!(src, read_bytes(src))
}

#[track_caller]
pub(crate) fn read_host<T: Element>(src: &TensorData) -> Vec<T> {
    dispatch_rocm!(src, read_host(src))
}

/// A device's failure to run a data operation, not reported yet. Operations inside the closure of
/// an execution lock return it, to be reported after the closure, where `#[track_caller]` still
/// names the caller: closures don't pass it on (review round 124, R149). Only ROCm devices fail.
#[cfg(feature = "rocm")]
#[derive(Debug)]
pub(crate) struct DeviceFailure {
    failure: rocm::Failure,
    device: Device,
    /// The bytes of the operation's device operand, reported if the device ran out of memory.
    requested: usize,
}

/// See the `rocm` variant: without ROCm, no device fails.
#[cfg(not(feature = "rocm"))]
#[derive(Debug)]
pub(crate) enum DeviceFailure {}

impl DeviceFailure {
    /// Running out of memory as the [`AllocError`] for the operand's bytes.
    ///
    /// # Panics
    ///
    /// Panics with the device's message for any other failure.
    #[track_caller]
    pub(crate) fn into_alloc_error(self) -> AllocError {
        #[cfg(feature = "rocm")]
        {
            // Deferred compilation/submission failures (even HMR_OUT_OF_MEMORY) are permanent
            // device failures under D34 / R228 and never convert to recoverable AllocError.
            if !self.failure.deferred && self.failure.status == rocm::OUT_OF_MEMORY {
                return AllocError::OutOfMemory {
                    device: self.device,
                    requested: self.requested,
                };
            }
            panic!("{}", self.failure.message)
        }
        #[cfg(not(feature = "rocm"))]
        match self {}
    }

    /// Panics for the failure: like a refused allocation for running out of memory, else with
    /// the device's message.
    #[track_caller]
    pub(crate) fn raise(self) -> ! {
        self.into_alloc_error().raise()
    }
}

/// `result` of a ROCm operation on `device_data` (the operand on the device).
#[cfg(feature = "rocm")]
fn rocm_result(
    result: Result<(), rocm::Failure>,
    device_data: &TensorData,
) -> Result<(), DeviceFailure> {
    result.map_err(|failure| DeviceFailure {
        failure,
        device: device_data.device(),
        requested: device_data.layout.num_elements() * device_data.dtype.size_in_bytes(),
    })
}

/// Copies `src` into `dst` on the same device, broadcasting and converting the dtype.
///
/// # Panics
///
/// Panics for any failure of the device, running out of memory included (see [`try_copy`]).
#[track_caller]
pub(crate) fn copy(dst: &TensorData, src: &TensorData) {
    if let Err(f) = copy_unreported(dst, src) {
        f.raise()
    }
}

/// [`copy`] for an elementwise operation that reads `dst` expanded to `shape`: ROCm's fusion
/// may do the copy in that operation's kernel.
#[track_caller]
pub(crate) fn copy_for(dst: &TensorData, src: &TensorData, shape: &Shape) {
    match dst.device() {
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            if let Err(f) = rocm_result(rocm::try_copy_for(dst, src, shape), dst) {
                f.raise()
            }
        }
        _ => {
            let _ = shape;
            copy(dst, src)
        }
    }
}

/// Writes `parts` one after another along `dim` into `out`, which has their shape except along
/// `dim`, where it has their total. No part is empty.
#[track_caller]
pub(crate) fn concat(out: &TensorData, parts: &[&TensorData], dim: usize) {
    match out.device() {
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            if let Err(f) = rocm_result(rocm::try_concat(out, parts, dim), out) {
                f.raise()
            }
        }
        _ => {
            let mut start = 0;
            for t in parts {
                let n = t.layout.shape[dim];
                // The part of the output along `dim` that `t` fills, as `narrow` would select it.
                let mut dst = out.clone();
                dst.layout.offset = dst.layout.offset_at(dim, start);
                dst.layout.shape[dim] = n;
                copy(&dst, t);
                start += n;
            }
        }
    }
}

/// [`copy`], returning the device's lack of memory instead of panicking for it.
#[track_caller]
pub(crate) fn try_copy(dst: &TensorData, src: &TensorData) -> Result<(), AllocError> {
    match copy_unreported(dst, src) {
        Ok(()) => Ok(()),
        Err(f) => Err(f.into_alloc_error()),
    }
}

/// [`copy`], returning every failure of the device unreported, for callers inside the closure of
/// an execution lock. Nothing is written when it fails.
#[track_caller]
pub(crate) fn copy_unreported(dst: &TensorData, src: &TensorData) -> Result<(), DeviceFailure> {
    match dst.device() {
        Device::Cpu => {
            cpu::copy(dst, src);
            Ok(())
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => rocm_result(rocm::try_copy(dst, src), dst),
        #[cfg(not(feature = "rocm"))]
        Device::Rocm(i) => rocm_todo("copy", i),
        Device::Meta => meta("copy"),
    }
}

/// Like [`copy_unreported`], atomically incrementing `dst`'s version on success (without taking
/// an outer reentrant ROCm lock; R224).
#[track_caller]
pub(crate) fn copy_unreported_in_place(
    dst: &TensorData,
    src: &TensorData,
) -> Result<(), DeviceFailure> {
    match dst.device() {
        Device::Cpu => exec(dst, Some(src), || {
            cpu::copy(dst, src);
            dst.storage.bump_version();
            Ok(())
        }),
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => rocm_result(
            rocm::try_copy_with_bump(dst, src, &[(dst.storage.as_ref(), 1)]),
            dst,
        ),
        #[cfg(not(feature = "rocm"))]
        Device::Rocm(i) => rocm_todo("copy", i),
        Device::Meta => meta("copy"),
    }
}

/// Sets every element of `dst` to `value`.
///
/// # Panics
///
/// Panics for any failure of the device, running out of memory included (see [`try_fill`]).
#[track_caller]
pub(crate) fn fill(dst: &TensorData, value: Scalar) {
    if let Err(f) = fill_unreported(dst, value) {
        f.raise()
    }
}

/// [`fill`], returning the device's lack of memory instead of panicking for it.
#[track_caller]
pub(crate) fn try_fill(dst: &TensorData, value: Scalar) -> Result<(), AllocError> {
    match fill_unreported(dst, value) {
        Ok(()) => Ok(()),
        Err(f) => Err(f.into_alloc_error()),
    }
}

/// [`fill`], returning every failure of the device unreported, see [`copy_unreported`].
#[track_caller]
pub(crate) fn fill_unreported(dst: &TensorData, value: Scalar) -> Result<(), DeviceFailure> {
    match dst.device() {
        Device::Cpu => {
            cpu::fill(dst, value);
            Ok(())
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => rocm_result(rocm::try_fill(dst, value), dst),
        #[cfg(not(feature = "rocm"))]
        Device::Rocm(i) => rocm_todo("fill", i),
        Device::Meta => meta("fill"),
    }
}

/// Like [`fill_unreported`], atomically incrementing `dst`'s version on success (without taking
/// an outer reentrant ROCm lock; R224).
#[track_caller]
pub(crate) fn fill_unreported_in_place(
    dst: &TensorData,
    value: Scalar,
) -> Result<(), DeviceFailure> {
    match dst.device() {
        Device::Cpu => exec(dst, None, || {
            cpu::fill(dst, value);
            dst.storage.bump_version();
            Ok(())
        }),
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => rocm_result(
            rocm::try_fill_with_bump(dst, value, &[(dst.storage.as_ref(), 1)]),
            dst,
        ),
        #[cfg(not(feature = "rocm"))]
        Device::Rocm(i) => rocm_todo("fill", i),
        Device::Meta => meta("fill"),
    }
}

/// `data` with its dtype and shape in new contiguous storage on `device`, another device than
/// its own (not meta), or why the memory couldn't be allocated. See [`try_transfer_into`].
#[track_caller]
pub(crate) fn try_transfer(data: &TensorData, device: Device) -> Result<TensorData, AllocError> {
    let dst = Tensor::try_uninit_on(data.layout.shape.clone(), data.dtype, device)?.data();
    try_transfer_into(&dst, data)?;
    Ok(dst)
}

/// Copies `src` into `dst`, a contiguous tensor with its dtype and shape on another device (not
/// meta), or reports why memory for the copy couldn't be allocated: a contiguous copy of `src` on
/// its device, or the host staging between two ROCm devices. CPU and ROCm data move through
/// pageable host memory, synchronously; data moves between two ROCm devices through the host,
/// one device's execution lock at a time.
///
/// # Panics
///
/// Panics for failures of the devices other than running out of memory.
#[track_caller]
pub(crate) fn try_transfer_into(dst: &TensorData, src: &TensorData) -> Result<(), AllocError> {
    debug_assert!(dst.layout.is_contiguous());
    debug_assert_eq!(
        (&dst.layout.shape, dst.dtype),
        (&src.layout.shape, src.dtype)
    );
    match (src.device(), dst.device()) {
        (Device::Cpu, Device::Rocm(_)) | (Device::Rocm(_), Device::Cpu) => {
            host_device_copy(dst, &contiguous(src)?)
        }
        (Device::Rocm(_), Device::Rocm(_)) => {
            host_device_copy(dst, &try_transfer(src, Device::Cpu)?)
        }
        (from, to) => panic!("internal error: a transfer from {from} to {to}"),
    }
}

/// `data`, or a contiguous copy of it on its device.
#[track_caller]
fn contiguous(data: &TensorData) -> Result<TensorData, AllocError> {
    if data.layout.is_contiguous() {
        Ok(data.clone())
    } else {
        crate::ops::try_clone_data(data)
    }
}

/// Copies the contiguous `src` into the contiguous `dst` of the same dtype and size, one on the
/// CPU and the other on a ROCm device.
#[cfg(feature = "rocm")]
#[track_caller]
fn host_device_copy(dst: &TensorData, src: &TensorData) -> Result<(), AllocError> {
    let (result, device_data) = if dst.device() == Device::Cpu {
        (rocm::download(dst, src), src)
    } else {
        (rocm::upload(dst, src), dst)
    };
    // HIP stages pageable copies through buffers of its own, which it may fail to allocate.
    match rocm_result(result, device_data) {
        Ok(()) => Ok(()),
        Err(f) => Err(f.into_alloc_error()),
    }
}

#[cfg(not(feature = "rocm"))]
#[track_caller]
fn host_device_copy(dst: &TensorData, src: &TensorData) -> Result<(), AllocError> {
    let (kernel, device) = if dst.device() == Device::Cpu {
        ("download", src.device())
    } else {
        ("upload", dst.device())
    };
    match device {
        Device::Rocm(i) => rocm_todo(kernel, i),
        d => unreachable!("a transfer to {d}"),
    }
}

#[track_caller]
pub(crate) fn unary(op: UnaryOp, out: &TensorData, src: &TensorData) -> Result<(), DeviceFailure> {
    pointwise!(out, unary(op, out, src))
}

#[track_caller]
pub(crate) fn binary(
    op: BinaryOp,
    out: &TensorData,
    a: &TensorData,
    b: &TensorData,
) -> Result<(), DeviceFailure> {
    pointwise!(out, binary(op, out, a, b))
}

/// `out = op(a, c)`, or `op(c, a)` if `constant_first`, with `c` the value converted to `a`'s
/// dtype as [`fill`] converts it.
#[track_caller]
pub(crate) fn binary_constant(
    op: BinaryOp,
    out: &TensorData,
    a: &TensorData,
    value: Scalar,
    constant_first: bool,
) -> Result<(), DeviceFailure> {
    pointwise!(out, binary_constant(op, out, a, value, constant_first))
}

#[track_caller]
pub(crate) fn binary_scalar(
    op: BinaryOp,
    out: &TensorData,
    a: &TensorData,
    s: f64,
    scalar_first: bool,
) -> Result<(), DeviceFailure> {
    pointwise!(out, binary_scalar(op, out, a, s, scalar_first))
}

#[track_caller]
pub(crate) fn fused(
    op: Fused,
    out: &TensorData,
    a: &TensorData,
    b: &TensorData,
    c: Option<&TensorData>,
) -> Result<(), DeviceFailure> {
    pointwise!(out, fused(op, out, a, b, c))
}

#[track_caller]
pub(crate) fn where_(
    out: &TensorData,
    cond: &TensorData,
    x: &TensorData,
    y: &TensorData,
) -> Result<(), DeviceFailure> {
    pointwise!(out, where_(out, cond, x, y))
}

/// `out = cond ? x : y` with a branch that may be a constant, converted to the output's dtype as
/// [`fill`] converts it.
#[track_caller]
pub(crate) fn where_constant(
    out: &TensorData,
    cond: &TensorData,
    x: Branch,
    y: Branch,
) -> Result<(), DeviceFailure> {
    pointwise!(out, where_constant(out, cond, x, y))
}

#[track_caller]
pub(crate) fn softmax(out: &TensorData, src: &TensorData, dim: usize, log: bool) {
    dispatch_rocm!(out, softmax(out, src, dim, log))
}

/// How an indexing kernel treats the positions in its index tensor, a tensor of `I32` or `I64`
/// positions along a dimension of `size`. The kernels check them with the device's execution lock
/// held, then use the same values: a check and its use can't see different data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bounds {
    /// In `0..size`, else the kernel panics with PyTorch's message.
    NonNegative,
    /// In `-size..size`, negative positions counting from the end; else the kernel panics.
    AllowNegative,
    /// Positions an earlier step made and checked (advanced indexing): in `0..size`, unchecked.
    Valid,
}

/// The message of a position out of range.
#[track_caller]
pub(crate) fn out_of_bounds(value: i64, dim: usize, size: usize) -> String {
    format!("index {value} is out of bounds for dimension {dim} with size {size}")
}

#[track_caller]
pub(crate) fn index_select(
    out: &TensorData,
    src: &TensorData,
    dim: usize,
    index: &TensorData,
    bounds: Bounds,
) {
    dispatch_rocm!(out, index_select(out, src, dim, index, bounds))
}

/// Copies slice `i` of `src` along `dim` into slice `index[i]` of `out`, the last of repeated
/// positions winning: the overwriting `index_put`. `index` holds [`Bounds::Valid`] positions.
#[track_caller]
pub(crate) fn index_overwrite(out: &TensorData, dim: usize, index: &TensorData, src: &TensorData) {
    dispatch_rocm!(out, index_overwrite(out, dim, index, src))
}

/// The coordinates of the true elements of the bool tensor `mask` in row-major order: one `I64`
/// vector per dimension, on the device of `mask`.
#[track_caller]
pub(crate) fn mask_coordinates(mask: &TensorData) -> Vec<TensorData> {
    dispatch_rocm!(mask, mask_coordinates(mask))
}

#[track_caller]
pub(crate) fn index_add(
    out: &TensorData,
    dim: usize,
    index: &TensorData,
    src: &TensorData,
    bounds: Bounds,
) {
    dispatch_rocm!(out, index_add(out, dim, index, src, bounds))
}

/// `out[.., index[p], ..] += src[p]` for every position `p` of `index`, whose values are checked
/// to be positions along `dim` (non-negative).
#[track_caller]
pub(crate) fn scatter_add(
    out: &TensorData,
    dim: usize,
    index: &TensorData,
    src: &TensorData,
    bounds: Bounds,
) {
    dispatch_rocm!(out, scatter_add(out, dim, index, src, bounds))
}

/// `out[p] = src[.., index[p], ..]`, the values of `index` checked to be positions along `dim`
/// (non-negative).
#[track_caller]
pub(crate) fn gather(
    out: &TensorData,
    src: &TensorData,
    dim: usize,
    index: &TensorData,
    bounds: Bounds,
) {
    dispatch_rocm!(out, gather(out, src, dim, index, bounds))
}

/// The positions of advanced indexing: checks each index of `coords` (`None` for one without
/// values, on the meta device), in order, to lie in `-size..size` for its size in `sizes`, and
/// returns the first position out of range as `(k, value)` for index `k`. Without one, and if
/// `out` is given, writes to `out` (`I64`, the shape the indices broadcast to) the linear
/// position in the indexed subspace (row-major over `sizes`) of every element, negative
/// coordinates counting from the end. The indices are on the device of `out`, and are checked
/// and read with its execution lock held.
#[track_caller]
pub(crate) fn index_positions(
    out: Option<&TensorData>,
    coords: &[Option<TensorData>],
    sizes: &[usize],
) -> Option<(usize, i64)> {
    let first = out.or(coords.iter().flatten().next())?;
    dispatch_rocm!(first, index_positions(out, coords, sizes))
}

/// The first value of the integer tensor `index`, in row-major order, outside `low..high` and,
/// if `exempt` is given, not equal to it.
#[track_caller]
pub(crate) fn out_of_range(
    index: &TensorData,
    low: i64,
    high: i64,
    exempt: Option<i64>,
) -> Option<i64> {
    dispatch_rocm!(index, out_of_range(index, low, high, exempt))
}

/// `nll_loss` in one or two kernels, on ROCm only (the other devices compose it): see `rocm::nll_loss`.
/// Returns the first target that is neither a class nor ignored.
#[track_caller]
pub(crate) fn nll_loss(
    out: &TensorData,
    total: Option<&TensorData>,
    input: &TensorData,
    target: &TensorData,
    weight: Option<&TensorData>,
    args: &NllLoss,
) -> Option<i64> {
    dispatch_rocm_only!(out, nll_loss(out, total, input, target, weight, args))
}

/// The gradient of [`nll_loss`] with respect to its input, on ROCm only.
#[track_caller]
pub(crate) fn nll_loss_backward(
    out: &TensorData,
    grad: &TensorData,
    total: Option<&TensorData>,
    target: &TensorData,
    weight: Option<&TensorData>,
    args: &NllLoss,
) {
    dispatch_rocm_only!(
        out,
        nll_loss_backward(out, grad, total, target, weight, args)
    )
}

#[track_caller]
pub(crate) fn triangle(out: &TensorData, src: &TensorData, diagonal: i64, upper: bool) {
    dispatch_rocm!(out, triangle(out, src, diagonal, upper))
}

#[track_caller]
pub(crate) fn flip(out: &TensorData, src: &TensorData, mask: &[bool]) {
    dispatch_rocm!(out, flip(out, src, mask))
}

#[track_caller]
pub(crate) fn unfold_backward(
    out: &TensorData,
    grad: &TensorData,
    dim: usize,
    size: usize,
    step: usize,
) {
    dispatch_rocm!(out, unfold_backward(out, grad, dim, size, step))
}

#[track_caller]
pub(crate) fn max_pool2d(out: &TensorData, indices: &TensorData, input: &TensorData, g: &Pool2d) {
    dispatch_rocm!(out, max_pool2d(out, indices, input, g))
}

#[track_caller]
pub(crate) fn max_pool2d_backward(
    out: &TensorData,
    grad: &TensorData,
    indices: &TensorData,
    g: &Pool2d,
    forward_indices: Option<(usize, u64)>,
) {
    dispatch_rocm!(
        out,
        max_pool2d_backward(out, grad, indices, g, forward_indices)
    )
}

#[track_caller]
pub(crate) fn adaptive_avg_pool2d(out: &TensorData, input: &TensorData) {
    dispatch_rocm!(out, adaptive_avg_pool2d(out, input))
}

#[track_caller]
pub(crate) fn adaptive_avg_pool2d_backward(out: &TensorData, grad: &TensorData) {
    dispatch_rocm!(out, adaptive_avg_pool2d_backward(out, grad))
}

#[track_caller]
pub(crate) fn reduce(op: ReduceOp, out: &TensorData, src: &TensorData, mask: &[bool]) {
    dispatch_rocm!(out, reduce(op, out, src, mask))
}

#[track_caller]
pub(crate) fn var(
    out: &TensorData,
    src: &TensorData,
    mask: &[bool],
    correction: f64,
    take_sqrt: bool,
) {
    dispatch_rocm!(out, var(out, src, mask, correction, take_sqrt))
}

#[track_caller]
pub(crate) fn arg_reduce(
    values: Option<&TensorData>,
    indices: &TensorData,
    src: &TensorData,
    dim: usize,
    is_max: bool,
) {
    dispatch_rocm!(indices, arg_reduce(values, indices, src, dim, is_max))
}

#[track_caller]
pub(crate) fn exclusive_cumprod(out: &TensorData, src: &TensorData, dim: usize, reverse: bool) {
    dispatch_rocm!(out, exclusive_cumprod(out, src, dim, reverse))
}

/// A batched matrix product and its writeback: the kernel of `matmul` and of the scaled products
/// (`addmm`, `addmv`, `baddbmm`, `addbmm`), whose coefficients and input the operations check
/// and convert before (`src/ops/composite.rs`).
pub(crate) struct Gemm<'a> {
    /// `[B, M, K]`, any strides (a stride of 0 broadcasts).
    pub(crate) a: &'a TensorData,
    /// `[B, K, N]`, any strides.
    pub(crate) b: &'a TensorData,
    /// `addbmm`: the output is `[1, M, N]`, the sum of the `B` products, each rounded to the
    /// computation type first; otherwise it is `[B, M, N]`.
    pub(crate) sum_batches: bool,
    /// `beta * input + alpha * product`; the product itself when `None`.
    pub(crate) scale: Option<Scale<'a>>,
}

/// The writeback of a scaled product, in the CPU's order of operations (see `cpu::gemm`).
pub(crate) struct Scale<'a> {
    /// Converted as the operation's CPU kernel takes them (`src/ops/composite.rs`). `F32` and
    /// `F64` products with a zero `alpha` aren't computed by a kernel at all.
    pub(crate) alpha: Scalar,
    pub(crate) beta: Scalar,
    /// The input as a view of the output's shape (broadcasting with strides of 0), of the
    /// factors' dtype; not read when `beta` is zero.
    pub(crate) input: &'a TensorData,
}

/// The outer product of `addr` and its writeback, `out = beta * input + alpha * outer(v1, v2)`
/// (`out` is `[n, m]`), whose coefficients and input the operation checks and converts before
/// (`src/ops/composite.rs`).
///
/// The steps are those of the composite of elementwise operations `addr` was computed with
/// before (PyTorch's kernel for floats), each rounded to the dtype (half precision computes in
/// f32): `a = alpha * v1[i]` (skipped for `alpha == 1`), `p = a * v2[j]`, then, unless `beta`
/// is zero (when the input isn't read), `beta * c + p` (`beta * c` skipped for `beta == 1`).
/// Integers wrap and apply `alpha` to the product instead, which gives the same values; bools
/// use and for products and or for sums.
pub(crate) struct Outer<'a> {
    /// `[n]` and `[m]`, any strides.
    pub(crate) v1: &'a TensorData,
    pub(crate) v2: &'a TensorData,
    /// Of the dtype (floats: rounded to it), see `Coefficients::Strict` in the operation.
    pub(crate) alpha: Scalar,
    pub(crate) beta: Scalar,
    /// The input as a view of the output's shape (broadcasting with strides of 0); not read when
    /// `beta` is zero.
    pub(crate) input: &'a TensorData,
}

#[track_caller]
pub(crate) fn addr(out: &TensorData, o: &Outer) {
    dispatch_rocm!(out, addr(out, o))
}

#[track_caller]
pub(crate) fn gemm(out: &TensorData, g: &Gemm) {
    dispatch_rocm!(out, gemm(out, g))
}

/// `out = F(x, w) + bias`, the 2-D convolution of `x` (`[N, C, H, W]`) with `w`
/// (`[O, C / groups, kh, kw]`) and `bias` (`[O]`) into the new `out` (`[N, O, OH, OW]`), all of
/// one dtype; see `ops::convolution`. ROCm only.
#[track_caller]
pub(crate) fn conv2d(
    out: &TensorData,
    x: &TensorData,
    w: &TensorData,
    bias: Option<&TensorData>,
    g: &Conv2dGeometry,
) {
    dispatch_rocm_only!(out, conv2d(out, x, w, bias, g))
}

/// `out = D(grad, w)`, the gradient of a convolution's input (the new `out`, of the input's
/// shape) for the output gradient `grad`. ROCm only.
#[track_caller]
pub(crate) fn conv2d_backward_input(
    out: &TensorData,
    grad: &TensorData,
    w: &TensorData,
    g: &Conv2dGeometry,
) {
    dispatch_rocm_only!(out, conv2d_backward_input(out, grad, w, g))
}

/// `out = W(x, grad)`, the gradient of a convolution's weight (the new `out`, of the weight's
/// shape) for the input `x` and the output gradient `grad`. ROCm only.
#[track_caller]
pub(crate) fn conv2d_backward_weight(
    out: &TensorData,
    x: &TensorData,
    grad: &TensorData,
    g: &Conv2dGeometry,
) {
    dispatch_rocm_only!(out, conv2d_backward_weight(out, x, grad, g))
}

/// The per-channel tensors and options of the batch norm kernels (ROCm only; `csrc/norm.hip`),
/// besides the input and the output gradient. Per-channel tensors are contiguous with C
/// elements: in opmath (F32 for half precision inputs, else the input's dtype) for the
/// statistics and coefficients, in `param_dtype` for the parameters and their gradients; the
/// running statistics (in `param_dtype`) may have any layout.
// Read by the ROCm backend only.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) struct BatchNormKernel<'a> {
    pub(crate) param_dtype: DType,
    pub(crate) training: bool,
    pub(crate) eps: f64,
    pub(crate) momentum: f64,
    pub(crate) weight: Option<&'a TensorData>,
    pub(crate) bias: Option<&'a TensorData>,
    /// Read in evaluation mode; updated by a training pass's statistics.
    pub(crate) running: Option<(&'a TensorData, &'a TensorData)>,
    /// The batch mean when the statistics don't compute it, or the backward pass's mean.
    pub(crate) mean: Option<&'a TensorData>,
    /// The backward pass's invstd.
    pub(crate) invstd: Option<&'a TensorData>,
    /// The sum of the output gradient when the backward sums don't compute it.
    pub(crate) sum: Option<&'a TensorData>,
    /// Outputs: the saved mean and invstd.
    pub(crate) saved: Option<[&'a TensorData; 2]>,
    /// Outputs: alpha and beta of the forward pass, k and grad_mean of the backward pass.
    pub(crate) coef: Option<[&'a TensorData; 2]>,
    pub(crate) grad_weight: Option<&'a TensorData>,
    pub(crate) grad_bias: Option<&'a TensorData>,
}

impl BatchNormKernel<'_> {
    pub(crate) fn new(param_dtype: DType, training: bool, eps: f64, momentum: f64) -> Self {
        BatchNormKernel {
            param_dtype,
            training,
            eps,
            momentum,
            weight: None,
            bias: None,
            running: None,
            mean: None,
            invstd: None,
            sum: None,
            saved: None,
            coef: None,
            grad_weight: None,
            grad_bias: None,
        }
    }
}

/// Whether batch norms of tensors on `device` run the batch norm kernels below: on ROCm, unless
/// a test forced the composite implementation there (`hmr_test_force_batch_norm_composite`).
#[track_caller]
pub(crate) fn batch_norm_kernels(device: Device) -> bool {
    match device {
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => rocm::batch_norm_kernels(),
        _ => false,
    }
}

/// A training pass's statistics of the contiguous `x`: the saved mean and invstd, alpha and beta
/// (`k.saved`, `k.coef`), and the update of `k.running`, whose versions change. ROCm only.
#[track_caller]
pub(crate) fn batch_norm_stats(x: &TensorData, k: &BatchNormKernel<'_>) {
    dispatch_rocm_only!(x, batch_norm_stats(x, k))
}

/// An evaluation pass's statistics from `k.running`: alpha and beta into `k.coef`, or with
/// `backward` the backward pass's mean and invstd into `k.saved`. ROCm only.
#[track_caller]
pub(crate) fn batch_norm_eval_stats(x: &TensorData, k: &BatchNormKernel<'_>, backward: bool) {
    dispatch_rocm_only!(x, batch_norm_eval_stats(x, k, backward))
}

/// `out = x * alpha + beta` per channel into the new `out`. ROCm only.
#[track_caller]
pub(crate) fn batch_norm_apply(
    out: &TensorData,
    x: &TensorData,
    alpha: &TensorData,
    beta: &TensorData,
) {
    dispatch_rocm_only!(out, batch_norm_apply(out, x, alpha, beta))
}

/// The backward pass's sums over the contiguous `x` and `grad`: the parameters' gradients and,
/// with `input`, the coefficients of the input's gradient (`k.coef`). ROCm only.
#[track_caller]
pub(crate) fn batch_norm_backward_reduce(
    x: &TensorData,
    grad: &TensorData,
    k: &BatchNormKernel<'_>,
    input: bool,
) {
    dispatch_rocm_only!(x, batch_norm_backward_reduce(x, grad, k, input))
}

/// The input's gradient into the new `out`. ROCm only.
#[track_caller]
pub(crate) fn batch_norm_backward_input(
    out: &TensorData,
    grad: &TensorData,
    x: &TensorData,
    k: &BatchNormKernel<'_>,
) {
    dispatch_rocm_only!(out, batch_norm_backward_input(out, grad, x, k))
}
