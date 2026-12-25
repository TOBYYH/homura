//! Batch normalization on ROCm (`csrc/norm.hip`): the training statistics with the update of the
//! running ones, the evaluation statistics, the normalization, and the sums and input gradient of
//! the backward pass, which only this backend has as kernels (the CPU computes batch norms from
//! other operations, `nn::functional::batch_norm`). See `ops::batch_norm` for how they combine.
//!
//! The reductions take a contiguous source, described as `reduce` describes it, so that their
//! plans (`csrc/reduce.hpp`) are those of the reductions of the composite implementation; the
//! per-channel tensors are contiguous, the running statistics of any layout.

use super::copy::{buffer, descs, descs_with_dims, device_index, dtype_code};
use super::fusion::PwInfo;
use super::ir::{BufferAccess, CompactDesc, FusibleOp, InlineVec, OutputSlot};
use super::queue::{record_fusible, run_opaque};
use super::reduce::describe;
use super::{call, expect, ffi, workspace};
use crate::backend::BatchNormKernel;
use crate::storage::Storage;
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

/// Runs a batch-norm opaque kernel through the coordinator, flushing its dependency cone and
/// atomically bumping the versions of `written` (the running statistics) on success.
#[track_caller]
fn run(
    data: &TensorData,
    reads: &[BufferAccess],
    writes: &[BufferAccess],
    written: &[&TensorData],
    launch: impl FnOnce(ffi::hmr_context_t) -> ffi::hmr_status,
) {
    let bumps: Vec<(&Storage, usize)> = written.iter().map(|t| (t.storage.as_ref(), 1)).collect();
    expect(run_opaque(
        device_index(data),
        reads,
        writes,
        &bumps,
        |ctx| call(launch(ctx.raw())),
    ));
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
    let mut reads = Vec::with_capacity(6);
    let mut writes = Vec::with_capacity(6);
    reads.push(BufferAccess::from_tensor("batch_norm_stats", x));
    if let Some(m) = k.mean {
        reads.push(BufferAccess::from_tensor("batch_norm_stats", m));
    }
    if let Some(w) = k.weight {
        reads.push(BufferAccess::from_tensor("batch_norm_stats", w));
    }
    if let Some(b) = k.bias {
        reads.push(BufferAccess::from_tensor("batch_norm_stats", b));
    }
    if let Some([m, s]) = k.saved {
        writes.push(BufferAccess::from_tensor("batch_norm_stats", m));
        writes.push(BufferAccess::from_tensor("batch_norm_stats", s));
    }
    if let Some([a, b]) = k.coef {
        writes.push(BufferAccess::from_tensor("batch_norm_stats", a));
        writes.push(BufferAccess::from_tensor("batch_norm_stats", b));
    }
    let written: Vec<&TensorData> = match k.running {
        Some((m, v)) => {
            reads.push(BufferAccess::from_tensor("batch_norm_stats", m));
            reads.push(BufferAccess::from_tensor("batch_norm_stats", v));
            writes.push(BufferAccess::from_tensor("batch_norm_stats", m));
            writes.push(BufferAccess::from_tensor("batch_norm_stats", v));
            vec![m, v]
        }
        None => vec![],
    };
    // SAFETY: the description's pointers lie in device memory of `x`'s device (the per-channel
    // tensors hold C elements of their dtypes) and the workspace holds `bytes` bytes there.
    run(x, &reads, &writes, &written, |ctx| unsafe {
        ffi::hmr_batch_norm_stats(ctx, &d, ptr, bytes)
    });
}

/// The evaluation statistics from `k.running`: alpha and beta into `k.coef`, or with `backward`
/// the backward pass's mean and invstd into `k.saved`.
#[track_caller]
pub(crate) fn batch_norm_eval_stats(x: &TensorData, k: &BatchNormKernel<'_>, backward: bool) {
    let d = describe_kernel("batch_norm_eval_stats", x, k, false);
    let mut reads = Vec::with_capacity(4);
    let mut writes = Vec::with_capacity(4);
    if let Some((m, v)) = k.running {
        reads.push(BufferAccess::from_tensor("batch_norm_eval_stats", m));
        reads.push(BufferAccess::from_tensor("batch_norm_eval_stats", v));
    }
    if let Some(w) = k.weight {
        reads.push(BufferAccess::from_tensor("batch_norm_eval_stats", w));
    }
    if let Some(b) = k.bias {
        reads.push(BufferAccess::from_tensor("batch_norm_eval_stats", b));
    }
    if let Some([m, s]) = k.saved {
        writes.push(BufferAccess::from_tensor("batch_norm_eval_stats", m));
        writes.push(BufferAccess::from_tensor("batch_norm_eval_stats", s));
    }
    if let Some([a, b]) = k.coef {
        writes.push(BufferAccess::from_tensor("batch_norm_eval_stats", a));
        writes.push(BufferAccess::from_tensor("batch_norm_eval_stats", b));
    }
    // SAFETY: as in `batch_norm_stats`.
    run(x, &reads, &writes, &[], |ctx| unsafe {
        ffi::hmr_batch_norm_eval_stats(ctx, &d, backward as i32)
    });
}

/// `out = x * alpha + beta` for the channel of each element (the new `out`, of `x`'s shape). One
/// IR node, which elementwise operations on `out` join in one kernel; alone it runs the
/// precompiled kernel (`csrc/norm.hip`), with the same bits.
#[track_caller]
pub(crate) fn batch_norm_apply(
    out: &TensorData,
    x: &TensorData,
    alpha: &TensorData,
    beta: &TensorData,
) {
    const NAME: &str = "batch_norm_apply";
    let [o, xd] = full_descs(NAME, [out, x]);
    let shape = &x.layout.shape;
    let per_channel = |t: &TensorData| {
        debug_assert!(t.layout.is_contiguous() && t.layout.shape[..] == [shape[1]]);
        let dims = [(shape[1], [1])];
        let [d] = expect(descs_with_dims(NAME, [t], [t.layout.offset as i64], &dims));
        CompactDesc::from_ffi(&d)
    };
    let mut reads = InlineVec::new();
    for t in [x, alpha, beta] {
        reads.push(BufferAccess::from_tensor(NAME, t));
    }
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor(NAME, out));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor(NAME, out));
    // The coefficients broadcast to the shape of `x`.
    let [a, b] = [alpha, beta].map(|t| {
        let mut l = x.layout.clone();
        l.strides.iter_mut().for_each(|s| *s = 0);
        l.strides[1] = t.layout.strides[0];
        l.offset = t.layout.offset;
        TensorData {
            layout: l,
            ..t.clone()
        }
    });
    let pw = PwInfo::new(NAME, out, &[x, &a, &b]);
    let op = FusibleOp::ChannelAffine {
        out: CompactDesc::from_ffi(&o),
        x: CompactDesc::from_ffi(&xd),
        alpha: per_channel(alpha),
        beta: per_channel(beta),
        channels: shape[1] as i64,
    };
    expect(record_fusible(
        device_index(out),
        op,
        reads,
        writes,
        outputs,
        pw,
        &[],
    ));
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
    let mut reads = Vec::with_capacity(5);
    let mut writes = Vec::with_capacity(5);
    reads.push(BufferAccess::from_tensor("batch_norm_backward_reduce", x));
    reads.push(BufferAccess::from_tensor(
        "batch_norm_backward_reduce",
        grad,
    ));
    if let Some(m) = k.mean {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_reduce", m));
    }
    if let Some(s) = k.invstd {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_reduce", s));
    }
    if let Some(w) = k.weight {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_reduce", w));
    }
    if let Some(sum) = k.sum {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_reduce", sum));
    }
    if let Some(gw) = k.grad_weight {
        writes.push(BufferAccess::from_tensor("batch_norm_backward_reduce", gw));
    }
    if let Some(gb) = k.grad_bias {
        writes.push(BufferAccess::from_tensor("batch_norm_backward_reduce", gb));
    }
    if let Some([a, b]) = k.coef {
        writes.push(BufferAccess::from_tensor("batch_norm_backward_reduce", a));
        writes.push(BufferAccess::from_tensor("batch_norm_backward_reduce", b));
    }
    // SAFETY: as in `batch_norm_stats`; `grad` has x's shape and layout.
    run(x, &reads, &writes, &[], |ctx| unsafe {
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
    let mut reads = Vec::with_capacity(7);
    reads.push(BufferAccess::from_tensor("batch_norm_backward_input", grad));
    reads.push(BufferAccess::from_tensor("batch_norm_backward_input", x));
    if let Some(m) = k.mean {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", m));
    }
    if let Some(s) = k.invstd {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", s));
    }
    if let Some(w) = k.weight {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", w));
    }
    if let Some([a, b]) = k.coef {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", a));
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", b));
    }
    if let Some(sum) = k.sum {
        reads.push(BufferAccess::from_tensor("batch_norm_backward_input", sum));
    }
    let writes = [BufferAccess::from_tensor("batch_norm_backward_input", out)];
    // SAFETY: as in `batch_norm_apply`.
    run(out, &reads, &writes, &[], |ctx| unsafe {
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
