//! `nll_loss` and its gradient on ROCm (`csrc/loss.hip`), one kernel each, or two for the sum or
//! mean of 8192 positions or more. The other devices compute them from general operations
//! (`nn::functional::nll_loss`, `NllLossBackward0`), whose values these kernels have: the bits for
//! F32 and F64, while F16 and BF16 are rounded once.

use super::copy::{descs_with_dims, device_index, merge_dims};
use super::index::{Check, checked, first_element, flat_desc, raw, status};
use super::ir::BufferAccess;
use super::queue::run_opaque;
use super::{Failure, call, expect, ffi, workspace};
use crate::autograd::formulas::loss::NllLoss;
use crate::nn::functional::Reduction;
use crate::tensor::TensorData;

/// The sizes of the positions of a loss: those of `input` (or of its gradient) without the classes.
fn position_sizes(input: &TensorData, class_dim: usize) -> Vec<usize> {
    let mut sizes = input.layout.shape.to_vec();
    sizes.remove(class_dim);
    sizes
}

/// The descriptions of `target` and `other` over the positions `sizes`, which aren't empty, merged
/// together. `strides` are those of `other`; a target of one element may have another shape.
#[track_caller]
fn over_positions(
    kernel: &str,
    sizes: &[usize],
    target: &TensorData,
    (other, strides): (&TensorData, &[usize]),
) -> Result<[ffi::hmr_tensor_desc; 2], Failure> {
    let single = vec![0; sizes.len()];
    let target_strides = if target.layout.num_elements() == 1 {
        &single[..]
    } else {
        &target.layout.strides[..]
    };
    let dims: Vec<(usize, [i64; 2])> = merge_dims(sizes, [target_strides, strides])
        .expect("a loss with positions")
        .into_iter()
        .map(|(n, st)| (n, st.map(|s| s as i64)))
        .collect();
    let offsets = [target, other].map(|d| d.layout.offset as i64);
    descs_with_dims(kernel, [target, other], offsets, &dims)
}

/// The description of the weights, one per class in one dimension.
#[track_caller]
fn class_weights(
    kernel: &str,
    weight: Option<&TensorData>,
) -> Result<Option<ffi::hmr_tensor_desc>, Failure> {
    match weight {
        Some(w) => flat_desc(kernel, w),
        None => Ok(None),
    }
}

fn as_ptr(d: &Option<ffi::hmr_tensor_desc>) -> *const ffi::hmr_tensor_desc {
    d.as_ref().map_or(std::ptr::null(), |d| d)
}

/// `nll_loss` of `input`, which has classes and positions, for the I64 or U8 `target`: the loss of
/// each position, or their sum or mean, into the contiguous `out`. The mean also writes the total
/// weight of the positions to `total`, one element of the computation type. Writes nothing and
/// returns the first target that is neither a class nor ignored, if there is one.
#[track_caller]
pub(crate) fn nll_loss(
    out: &TensorData,
    total: Option<&TensorData>,
    input: &TensorData,
    target: &TensorData,
    weight: Option<&TensorData>,
    args: &NllLoss,
) -> Option<i64> {
    const KERNEL: &str = "nll_loss";
    let classes = input.layout.shape[args.class_dim] as i64;
    let class_stride = input.layout.strides[args.class_dim] as i64;
    let sizes = position_sizes(input, args.class_dim);
    let mut strides = input.layout.strides.to_vec();
    strides.remove(args.class_dim);
    let [t, x] = expect(over_positions(KERNEL, &sizes, target, (input, &strides)));
    let w = expect(class_weights(KERNEL, weight));
    let o = expect(flat_desc(KERNEL, out)).expect("a loss with positions");
    let reduction = match args.reduction {
        Reduction::None => ffi::HMR_NLL_NONE,
        Reduction::Sum => ffi::HMR_NLL_SUM,
        Reduction::Mean => ffi::HMR_NLL_MEAN,
    };
    let mut bytes = 0;
    if args.reduction != Reduction::None {
        let n = sizes.iter().product::<usize>() as i64;
        // SAFETY: a valid output location.
        expect(call(unsafe { ffi::hmr_nll_loss_workspace(n, &mut bytes) }));
    }
    let ws = workspace(bytes, out.device());
    let (ptr, len) = raw(KERNEL, &ws);
    let access = |d: &TensorData| BufferAccess::from_tensor(KERNEL, d);
    let mut reads = vec![access(input), access(target)];
    reads.extend(weight.map(access));
    let mut writes = vec![access(out)];
    writes.extend(total.map(access));
    let total = total.map_or(std::ptr::null_mut(), |d| first_element(KERNEL, d));
    let check = expect(Check::new(
        KERNEL,
        target,
        0,
        classes,
        Some(args.ignore_index),
    ));
    let slots = status(1, out.device());
    let then = |ctx: &super::context::Context| {
        // SAFETY: the descriptions lie inside device memory of this device, and `total` and the
        // workspace are as large as the entry asks; the targets were checked in the same critical
        // section.
        call(unsafe {
            ffi::hmr_nll_loss(
                ctx.raw(),
                &o,
                total,
                &x,
                classes,
                class_stride,
                &t,
                as_ptr(&w),
                args.ignore_index,
                reduction,
                ptr,
                len,
            )
        })
    };
    expect(checked(
        KERNEL,
        out,
        &reads,
        &writes,
        &slots,
        &[check],
        then,
    ))
    .err()
    .map(|(_, v)| v)
}

/// The gradient of [`nll_loss`] into the contiguous `out` of the shape of its input, for the
/// gradient `grad` of the result and, for the mean, the forward pass's `total`.
#[track_caller]
pub(crate) fn nll_loss_backward(
    out: &TensorData,
    grad: &TensorData,
    total: Option<&TensorData>,
    target: &TensorData,
    weight: Option<&TensorData>,
    args: &NllLoss,
) {
    const KERNEL: &str = "nll_loss_backward";
    let classes = out.layout.shape[args.class_dim] as i64;
    let sizes = position_sizes(out, args.class_dim);
    let inner = sizes[args.class_dim..].iter().product::<usize>() as i64;
    // A reduced loss has one gradient for all positions.
    let strides = if args.reduction == Reduction::None {
        grad.layout.strides.to_vec()
    } else {
        vec![0; sizes.len()]
    };
    let [t, g] = expect(over_positions(KERNEL, &sizes, target, (grad, &strides)));
    let w = expect(class_weights(KERNEL, weight));
    let o = expect(flat_desc(KERNEL, out)).expect("a loss with positions");
    let access = |d: &TensorData| BufferAccess::from_tensor(KERNEL, d);
    let mut reads = vec![access(grad), access(target)];
    reads.extend(total.map(access));
    reads.extend(weight.map(access));
    let writes = [access(out)];
    let total = total.map_or(std::ptr::null(), |d| {
        first_element::<std::ffi::c_void>(KERNEL, d).cast_const()
    });
    expect(run_opaque(device_index(out), &reads, &writes, &[], |ctx| {
        // SAFETY: the descriptions and `total` lie inside device memory of this device; the kernel
        // is safe for any targets.
        call(unsafe {
            ffi::hmr_nll_loss_backward(
                ctx.raw(),
                &o,
                classes,
                inner,
                &g,
                total,
                &t,
                as_ptr(&w),
                args.ignore_index,
            )
        })
    }));
}
