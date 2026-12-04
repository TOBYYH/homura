//! One ROCm launch for a parameter and its optimizer state.

use super::context::exec;
use super::copy::{buffer, device_index, dtype_code};
use super::{call, ffi};
use crate::Device;
use crate::backend::{DeviceFailure, rocm_result};
use crate::tensor::TensorData;
use std::ffi::c_void;

pub(crate) use ffi::{hmr_adam_options as AdamStep, hmr_sgd_options as SgdStep};

/// A fused step reads every operand at each position and writes the parameter and moments at
/// that position. Intersecting views could observe intermediate writes in the existing step.
fn compatible(p: &TensorData, g: &TensorData, states: &[Option<&TensorData>]) -> bool {
    if !matches!(p.device(), Device::Rocm(_)) || !p.dtype.is_floating_point() {
        return false;
    }
    let matches = |d: &TensorData| {
        p.device() == d.device()
            && p.dtype == d.dtype
            && p.layout.shape == d.layout.shape
            && d.layout.is_contiguous()
    };
    if !matches(p) || !matches(g) || p.may_share_memory(g) {
        return false;
    }
    for (i, state) in states.iter().enumerate() {
        let Some(s) = state else { continue };
        if !matches(s)
            || s.may_share_memory(p)
            || s.may_share_memory(g)
            || states[..i].iter().flatten().any(|t| s.may_share_memory(t))
        {
            return false;
        }
    }
    true
}

fn ptr(d: &TensorData) -> *mut c_void {
    if d.layout.num_elements() == 0 {
        return std::ptr::null_mut();
    }
    let offset = d.layout.offset * d.dtype.size_in_bytes();
    // SAFETY: the first element of this nonempty layout lies inside its device buffer.
    unsafe { buffer("optimizer step", d).ptr().add(offset).cast() }
}

/// A successful launch commits the same version increments as the individual tensor writes.
#[track_caller]
fn submit(
    kernel: &str,
    p: &TensorData,
    written: &[(Option<&TensorData>, usize)],
    launch: impl FnOnce(ffi::hmr_context_t, i32, i64) -> ffi::hmr_status,
) -> Result<bool, DeviceFailure> {
    let ctx = buffer(kernel, p).context();
    exec(device_index(p), || {
        let status = launch(
            ctx.raw(),
            dtype_code(p.dtype),
            p.layout.num_elements() as i64,
        );
        rocm_result(call(status), p)?;
        for &(data, count) in written {
            if let Some(d) = data {
                for _ in 0..count {
                    d.storage.bump_version();
                }
            }
        }
        Ok(true)
    })
}

/// Whether `sgd_step` can take these operands directly (checked before allocating a new momentum
/// buffer on the first step).
#[track_caller]
pub(crate) fn sgd_compatible(p: &TensorData, g: &TensorData, buf: Option<&TensorData>) -> bool {
    compatible(p, g, &[buf])
}

/// Returns false if the storage layout requires the sequence of individual operations.
#[track_caller]
pub(crate) fn sgd_step(
    p: &TensorData,
    g: &TensorData,
    buf: Option<&TensorData>,
    o: SgdStep,
) -> Result<bool, DeviceFailure> {
    if !compatible(p, g, &[buf]) {
        return Ok(false);
    }
    submit(
        "sgd_step",
        p,
        &[(Some(p), 1), (buf, if o.initialize == 0 { 2 } else { 0 })],
        |ctx, dt, n| {
            // SAFETY: all operands are disjoint contiguous ranges of n elements of dtype dt
            // on ctx's device. A null momentum pointer disables that update.
            unsafe {
                ffi::hmr_sgd_step(
                    ctx,
                    dt,
                    n,
                    ptr(p),
                    ptr(g),
                    buf.map_or(std::ptr::null_mut(), ptr),
                    &o,
                )
            }
        },
    )
}

/// Returns false if the storage layout requires the sequence of individual operations.
#[track_caller]
pub(crate) fn adam_step(
    p: &TensorData,
    g: &TensorData,
    avg: &TensorData,
    sq: &TensorData,
    max: Option<&TensorData>,
    o: AdamStep,
) -> Result<bool, DeviceFailure> {
    if !compatible(p, g, &[Some(avg), Some(sq), max]) {
        return Ok(false);
    }
    let param_writes = 1 + usize::from(o.decoupled != 0 && o.weight_decay != 0.0);
    submit(
        "adam_step",
        p,
        &[
            (Some(p), param_writes),
            (Some(avg), 1),
            (Some(sq), 2),
            (max, 1),
        ],
        |ctx, dt, n| {
            // SAFETY: all operands are disjoint contiguous ranges of n elements of dtype dt
            // on ctx's device. A null max pointer disables the AMSGrad update.
            unsafe {
                ffi::hmr_adam_step(
                    ctx,
                    dt,
                    n,
                    ptr(p),
                    ptr(g),
                    ptr(avg),
                    ptr(sq),
                    max.map_or(std::ptr::null_mut(), ptr),
                    &o,
                )
            }
        },
    )
}
