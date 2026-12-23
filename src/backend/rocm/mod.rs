//! The ROCm backend: safe wrappers around the C ABI of `libhomura_rocm.a` (`csrc/`).
//!
//! Every entry into the library goes through [`call`], which turns a failed status into a
//! [`Failure`] carrying the library's thread-local message, copied before anything else can
//! call into the library on this thread.

mod context;
mod conv;
mod copy;
mod elementwise;
#[allow(clippy::all, unsafe_op_in_unsafe_fn)]
mod ffi;
mod fusion;
mod index;
mod ir;
mod jit;
mod loss;
mod matmul;
mod memory;
mod norm;
pub(crate) mod optim;
mod pool;
mod queue;
pub(crate) mod random;
mod reduce;

use std::ffi::CStr;
use std::sync::OnceLock;

#[cfg(test)]
pub(super) use context::context;
pub(crate) use context::exec;
pub(crate) use conv::{conv2d, conv2d_backward_input, conv2d_backward_weight};
pub(crate) use copy::{
    download, read_bytes, read_host, try_concat, try_copy, try_copy_for, try_copy_with_bump,
    try_fill, try_fill_with_bump, upload, write_host,
};
pub(crate) use elementwise::{
    addr, binary, binary_constant, binary_scalar, flip, fused, pointwise_layout_supported,
    triangle, unary, where_, where_constant,
};
pub(crate) use index::{
    gather, index_add, index_overwrite, index_positions, index_select, mask_coordinates,
    max_pool2d_backward, out_of_range, scatter_add,
};
pub(crate) use loss::{nll_loss, nll_loss_backward};
pub(crate) use matmul::gemm;
pub(crate) use memory::{
    DeviceBuffer, allocate, empty_cache, memory_stats, out_of_memory_message,
    reset_peak_memory_stats,
};
pub(crate) use norm::{
    batch_norm_apply, batch_norm_backward_input, batch_norm_backward_reduce, batch_norm_eval_stats,
    batch_norm_kernels, batch_norm_stats,
};
pub(crate) use pool::{
    adaptive_avg_pool2d, adaptive_avg_pool2d_backward, max_pool2d, unfold_backward,
};
pub(crate) use queue::record_with_bump;
pub(crate) use reduce::{arg_reduce, exclusive_cumprod, reduce, softmax, var};

use crate::device::{DeviceProperties, MemInfo};

/// The status of a failure for lack of memory.
pub(crate) const OUT_OF_MEMORY: ffi::hmr_status = ffi::HMR_OUT_OF_MEMORY;

/// A failed call into the ROCm layer.
#[derive(Debug)]
pub(crate) struct Failure {
    /// The `HMR_*` status; distinguishes running out of memory from other failures.
    pub status: ffi::hmr_status,
    pub message: String,
    /// `true` if this failure originated from a deferred compilation/submission (or permanent
    /// failed-device state); per D34 / R228 such failures always panic and never convert into
    /// recoverable `Error::OutOfMemory`.
    pub deferred: bool,
}

/// Checks the status of a call into the library.
fn call(status: ffi::hmr_status) -> Result<(), Failure> {
    if status == ffi::HMR_OK {
        return Ok(());
    }
    // SAFETY: the library returns a NUL-terminated string valid until this thread's next call
    // into it, which can only come after the copy.
    let message = unsafe { CStr::from_ptr(ffi::hmr_last_error()) }
        .to_string_lossy()
        .into_owned();
    Err(Failure {
        status,
        message,
        deferred: false,
    })
}

/// Panics with the message of a failed call.
#[track_caller]
fn expect<T>(result: Result<T, Failure>) -> T {
    match result {
        Ok(v) => v,
        Err(f) => panic!("{}", f.message),
    }
}

/// A workspace of `bytes` bytes on `device`, if any are needed. `bytes` is what a sizing entry of
/// the library reported, which fails rather than report a size that overflows (review round 131,
/// R154), so it is never negative.
#[track_caller]
fn workspace(bytes: i64, device: crate::Device) -> Option<crate::Tensor> {
    assert!(
        bytes >= 0,
        "internal error: a negative workspace size {bytes}"
    );
    // Not `bool::then`: a closure would hide the caller's location from an allocation failure.
    if bytes > 0 {
        Some(crate::Tensor::uninit_on(
            crate::Shape::new(&[bytes as usize]),
            crate::DType::U8,
            device,
        ))
    } else {
        None
    }
}

/// The number of ROCm devices, counted once.
///
/// # Panics
///
/// Panics if the HIP runtime fails to count them (other than finding no device or driver).
#[track_caller]
pub(crate) fn device_count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    if let Some(&n) = COUNT.get() {
        return n;
    }
    // Counted outside `get_or_init`, whose closure would hide the caller's location from a
    // panic; racing threads count the same devices.
    let mut n = 0;
    // SAFETY: `n` is a valid output location.
    expect(call(unsafe { ffi::hmr_device_count(&mut n) }));
    *COUNT.get_or_init(|| n as usize)
}

/// Panics unless `rocm:index` exists.
#[track_caller]
pub(crate) fn check_index(index: u32) {
    let n = device_count();
    if index as usize >= n {
        let s = if n == 1 { "" } else { "s" };
        panic!("rocm:{index} is not available: {n} ROCm device{s} found");
    }
}

/// The properties of `rocm:index`, which exists.
#[track_caller]
pub(crate) fn properties(index: u32) -> DeviceProperties {
    check_index(index);
    expect(try_properties(index))
}

/// The properties of `rocm:index`, or why the library couldn't query them.
fn try_properties(index: u32) -> Result<DeviceProperties, Failure> {
    // SAFETY: all-zero bytes are a valid `hmr_device_properties`.
    let mut p: ffi::hmr_device_properties = unsafe { std::mem::zeroed() };
    // SAFETY: `p` is a valid output location.
    call(unsafe { ffi::hmr_device_properties_get(index as i32, &mut p) })?;
    let text = |chars: &[std::ffi::c_char]| {
        // SAFETY: the library NUL-terminates both arrays, which `zeroed` already filled with NULs.
        unsafe { CStr::from_ptr(chars.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };
    Ok(DeviceProperties {
        name: text(&p.name),
        arch: text(&p.arch),
        // HIP counts workgroup processors on RDNA GPUs, each of which has two compute units
        // (rocminfo's "Compute Unit"). homura only supports RDNA (gfx12) GPUs.
        compute_units: 2 * p.multiprocessor_count as u32,
        warp_size: p.warp_size as u32,
        total_memory: p.total_memory,
    })
}

/// Free and total memory of `rocm:index`, which exists.
#[track_caller]
pub(crate) fn mem_get_info(index: u32) -> MemInfo {
    check_index(index);
    let (mut free, mut total) = (0, 0);
    // SAFETY: valid output locations.
    expect(call(unsafe {
        ffi::hmr_mem_get_info(index as i32, &mut free, &mut total)
    }));
    MemInfo { free, total }
}

/// Waits for the work queued on `rocm:index`, creating its context if needed.
#[track_caller]
pub(crate) fn synchronize(index: u32) {
    check_index(index);
    expect(queue::synchronize_device(index));
}

#[cfg(test)]
mod tests;
