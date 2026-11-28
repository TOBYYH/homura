//! Batch normalization on ROCm (`csrc/norm.hip`): the training statistics with the update of the
//! running ones, the evaluation statistics, the normalization, and the sums and input gradient of
//! the backward pass, which only this backend has as kernels (the CPU computes batch norms from
//! other operations, `nn::functional::batch_norm`). See `ops::batch_norm` for how they combine.
//!
//! The reductions take a contiguous source, described as `reduce` describes it, so that their
//! plans (`csrc/reduce.hpp`) are those of the reductions of the composite implementation; the
//! per-channel tensors are contiguous, the running statistics of any layout.

use super::context::exec;
use super::copy::{buffer, descs, device_index, dtype_code};
use super::reduce::describe;
use super::{call, expect, ffi, workspace};
use crate::backend::BatchNormKernel;
use crate::tensor::TensorData;

/// The address of the element at the layout's offset of `data`.
fn address(kernel: &str, data: &TensorData) -> *mut std::ffi::c_void {
    buffer(kernel, data)
        .ptr()
        .wrapping_add(data.layout.offset * data.dtype.size_in_bytes())
        .cast()
}

fn address_of(kernel: &str, data: Option<&TensorData>) -> *mut std::ffi::c_void {
    data.map_or(std::ptr::null_mut(), |d| address(kernel, d))
}

/// The reduced dimensions of a batch norm's input: all but the channels.
fn mask(x: &TensorData) -> Vec<bool> {
    (0..x.layout.shape.len()).map(|d| d != 1).collect()
}

/// The library's description of a batch norm of `x` with `k`, with the reduction of `x` (which
/// must then be contiguous) if `reduce`.
#[track_caller]
fn describe_kernel(
    kernel: &str,
    x: &TensorData,
    k: &BatchNormKernel<'_>,
    reduce: bool,
) -> ffi::hmr_batch_norm_desc {
    // SAFETY: all-zero bytes are a valid description (null pointers, no dimensions).
    let mut d: ffi::hmr_batch_norm_desc = unsafe { std::mem::zeroed() };
    let shape = &x.layout.shape;
    d.dtype = dtype_code(x.dtype);
    d.param_dtype = dtype_code(k.param_dtype);
    d.channels = shape[1] as i64;
    d.count = x.layout.num_elements().checked_div(shape[1]).unwrap_or(0) as i64;
    d.eps = k.eps;
    d.momentum = k.momentum;
    let flag = |on: bool, f: i32| if on { f } else { 0 };
    d.flags = flag(k.weight.is_some(), ffi::HMR_BN_HAS_WEIGHT)
        | flag(k.bias.is_some(), ffi::HMR_BN_HAS_BIAS)
        | flag(k.training, ffi::HMR_BN_TRAINING)
        | flag(k.training && k.running.is_some(), ffi::HMR_BN_UPDATE)
        | flag(k.grad_weight.is_some(), ffi::HMR_BN_GRAD_WEIGHT)
        | flag(k.grad_bias.is_some(), ffi::HMR_BN_GRAD_BIAS);
    if reduce {
        assert!(
            x.layout.is_contiguous(),
            "internal error: {kernel} of a strided tensor"
        );
        let r =
            describe(kernel, x, &mask(x)).expect("internal error: a batch norm without channels");
        d.kept = r.kept;
        d.red = r.red;
    }
    d.mean = address_of(kernel, k.mean);
    d.invstd = address_of(kernel, k.invstd);
    d.sum = address_of(kernel, k.sum);
    d.weight = address_of(kernel, k.weight);
    d.bias = address_of(kernel, k.bias);
    if let Some((mean, var)) = k.running {
        let one = |t: &TensorData| expect(descs(kernel, [t])).map(|[t]| t);
        let (Some(m), Some(v)) = (one(mean), one(var)) else {
            panic!("internal error: running statistics without elements");
        };
        d.running_mean = m;
        d.running_var = v;
    }
    if let Some([mean, invstd]) = k.saved {
        d.saved_mean = address(kernel, mean);
        d.saved_invstd = address(kernel, invstd);
    }
    if let Some([a, b]) = k.coef {
        d.coef_a = address(kernel, a);
        d.coef_b = address(kernel, b);
    }
    d.grad_weight = address_of(kernel, k.grad_weight);
    d.grad_bias = address_of(kernel, k.grad_bias);
    d
}

/// The workspace of a batch norm's reduction of `x`.
#[track_caller]
fn reduction_workspace(
    kernel: &str,
    d: &ffi::hmr_batch_norm_desc,
    x: &TensorData,
    backward: bool,
) -> (Option<crate::Tensor>, *mut std::ffi::c_void, i64) {
    let mut bytes = 0i64;
    // SAFETY: the descriptions are valid; the call only reads their sizes and strides.
    expect(call(unsafe {
        ffi::hmr_batch_norm_workspace(&d.kept, &d.red, backward as i32, &mut bytes)
    }));
    let ws = workspace(bytes, x.device());
    let ptr = ws.as_ref().map_or(std::ptr::null_mut(), |w| {
        buffer(kernel, &w.data()).ptr().cast()
    });
    (ws, ptr, bytes)
}

/// Queues `launch` with the context of `data`'s device inside its execution lock, bumps the
/// versions of `written` (the running statistics) there if it succeeded, then reports a failure.
#[track_caller]
fn run(
    kernel: &str,
    data: &TensorData,
    written: &[&TensorData],
    launch: impl FnOnce(ffi::hmr_context_t) -> ffi::hmr_status,
) {
    let ctx = buffer(kernel, data).context();
    expect(exec(device_index(data), || {
        let r = call(launch(ctx.raw()));
        if r.is_ok() {
            for t in written {
                t.storage.bump_version();
            }
        }
        r
    }));
}

/// Whether batch norms run the kernels (not forced to the composite implementation by
/// `hmr_test_force_batch_norm_composite`).
#[track_caller]
pub(crate) fn batch_norm_kernels() -> bool {
    // SAFETY: reads a thread-local value.
    unsafe { ffi::hmr_batch_norm_composite_forced() == 0 }
}

/// The training statistics of the contiguous `x`: `k.saved` and `k.coef` (alpha, beta), and the
/// update of `k.running`, whose versions change.
#[track_caller]
pub(crate) fn batch_norm_stats(x: &TensorData, k: &BatchNormKernel<'_>) {
    let d = describe_kernel("batch_norm_stats", x, k, true);
    let (_ws, ptr, bytes) = reduction_workspace("batch_norm_stats", &d, x, false);
    let written: Vec<&TensorData> = match k.running {
        Some((m, v)) => vec![m, v],
        None => vec![],
    };
    // SAFETY: the description's pointers lie in device memory of `x`'s device (the per-channel
    // tensors hold C elements of their dtypes) and the workspace holds `bytes` bytes there.
    run("batch_norm_stats", x, &written, |ctx| unsafe {
        ffi::hmr_batch_norm_stats(ctx, &d, ptr, bytes)
    });
}

/// The evaluation statistics from `k.running`: alpha and beta into `k.coef`, or with `backward`
/// the backward pass's mean and invstd into `k.saved`.
#[track_caller]
pub(crate) fn batch_norm_eval_stats(x: &TensorData, k: &BatchNormKernel<'_>, backward: bool) {
    let d = describe_kernel("batch_norm_eval_stats", x, k, false);
    // SAFETY: as in `batch_norm_stats`.
    run("batch_norm_eval_stats", x, &[], |ctx| unsafe {
        ffi::hmr_batch_norm_eval_stats(ctx, &d, backward as i32)
    });
}

/// `out = x * alpha + beta` for the channel of each element (the new `out`, of `x`'s shape).
#[track_caller]
pub(crate) fn batch_norm_apply(
    out: &TensorData,
    x: &TensorData,
    alpha: &TensorData,
    beta: &TensorData,
) {
    let [o, xd] = full_descs("batch_norm_apply", [out, x]);
    let (a, b) = (
        address("batch_norm_apply", alpha),
        address("batch_norm_apply", beta),
    );
    let channels = x.layout.shape[1] as i64;
    // SAFETY: the descriptions and the coefficients (C opmath elements) lie in device memory of
    // `out`'s device; `out` is a new tensor.
    run("batch_norm_apply", out, &[], |ctx| unsafe {
        ffi::hmr_batch_norm_apply(ctx, &o, &xd, a, b, channels)
    });
}

/// The sums of the backward pass over the contiguous `x` and `grad`: `k.grad_weight`,
/// `k.grad_bias`, and with `input` (in training) the coefficients of the input's gradient into
/// `k.coef`.
#[track_caller]
pub(crate) fn batch_norm_backward_reduce(
    x: &TensorData,
    grad: &TensorData,
    k: &BatchNormKernel<'_>,
    input: bool,
) {
    assert!(
        grad.layout.is_contiguous() && grad.layout.shape == x.layout.shape,
        "internal error: a batch norm's gradient of another layout"
    );
    let mut d = describe_kernel("batch_norm_backward_reduce", x, k, true);
    d.grad = address("batch_norm_backward_reduce", grad);
    if input {
        d.flags |= ffi::HMR_BN_GRAD_INPUT;
    }
    let (_ws, ptr, bytes) = reduction_workspace("batch_norm_backward_reduce", &d, x, true);
    // SAFETY: as in `batch_norm_stats`; `grad` has x's shape and layout.
    run("batch_norm_backward_reduce", x, &[], |ctx| unsafe {
        ffi::hmr_batch_norm_backward_reduce(ctx, &d, ptr, bytes)
    });
}

/// The input's gradient (the new `out`, of `x`'s shape) for the output gradient `grad`, with the
/// per-channel tensors of `k` (`mean`, `invstd`, in training `coef`, and `weight`).
#[track_caller]
pub(crate) fn batch_norm_backward_input(
    out: &TensorData,
    grad: &TensorData,
    x: &TensorData,
    k: &BatchNormKernel<'_>,
) {
    let d = describe_kernel("batch_norm_backward_input", x, k, false);
    let [o, g, xd] = full_descs("batch_norm_backward_input", [out, grad, x]);
    // SAFETY: as in `batch_norm_apply`.
    run("batch_norm_backward_input", out, &[], |ctx| unsafe {
        ffi::hmr_batch_norm_backward_input(ctx, &o, &g, &xd, &d)
    });
}

/// Descriptions of operands of one shape with dimensions 0 (batch) and 1 (channels) kept separate
/// and any inner dimensions (`2..`) merged where contiguous or size 1, so high-rank tensors fit
/// `MAX_DIMS` and strided kernels decompose fewer dimensions.
#[track_caller]
fn full_descs<const N: usize>(
    kernel: &str,
    operands: [&TensorData; N],
) -> [ffi::hmr_tensor_desc; N] {
    let shape = &operands[0].layout.shape;
    let mut dims: Vec<(usize, [i64; N])> = (0..shape.len().min(2))
        .map(|j| (shape[j], operands.map(|t| t.layout.strides[j] as i64)))
        .collect();
    if shape.len() > 2 {
        let tail_strides: [&[usize]; N] = std::array::from_fn(|k| &operands[k].layout.strides[2..]);
        if let Some(merged) = super::copy::merge_dims(&shape[2..], tail_strides) {
            dims.extend(
                merged
                    .into_iter()
                    .map(|(size, st)| (size, st.map(|s| s as i64))),
            );
        } else {
            dims.extend(
                (2..shape.len()).map(|j| (shape[j], operands.map(|t| t.layout.strides[j] as i64))),
            );
        }
    }
    let offsets = operands.map(|t| t.layout.offset as i64);
    expect(super::copy::descs_with_dims(
        kernel, operands, offsets, &dims,
    ))
}
