//! 2-D convolutions on ROCm (`csrc/conv.hip`): the forward pass and the gradients of the input
//! and of the weight, which only this backend has as kernels (the CPU computes convolutions from
//! other operations).
//!
//! The kernels take contiguous tensors: other layouts are copied into contiguous memory first,
//! so there is one set of kernels (rocm-exp K9c-1); so are half-precision tensors that don't start
//! at a 16-byte aligned address (the WMMA paths' 128-bit loads, M4 step 8). The library chooses a path for each
//! description by fixed rules (no timing), so the same description takes the same path, and
//! gives the same bits, in every process. With `HOMURA_ROCM_CONV_LOG=1` the choice is printed to
//! standard error once per description.

use std::collections::HashSet;
use std::ffi::CStr;
use std::sync::{Mutex, OnceLock};

use super::copy::{buffer, device_index};
use super::ir::BufferAccess;
use super::queue::run_opaque;
use super::{call, expect, ffi, workspace};
use crate::DType;
use crate::ops::Conv2dGeometry;
use crate::tensor::{Layout, TensorData};

/// Whether `data` (contiguous) starts at a 16-byte aligned address, as the half-precision paths
/// need for their 128-bit loads (review/M4.md step 8, decision 8-3). Without elements nothing is
/// read.
fn aligned(data: &TensorData) -> bool {
    if data.layout.num_elements() == 0 {
        return true;
    }
    let b = buffer("conv2d", data);
    (b.ptr() as usize + data.layout.offset * data.dtype.size_in_bytes()).is_multiple_of(16)
}

/// Whether this convolution's geometry and dtype can enter the half-precision WMMA paths, which
/// require 16-byte aligned operand addresses (the generic path and scalar bias loads do not).
fn needs_half_alignment(dtype: DType, w: &TensorData, g: &Conv2dGeometry) -> bool {
    if !matches!(dtype, DType::F16 | DType::BF16) {
        return false;
    }
    let kh = w.layout.shape[2];
    let kw = w.layout.shape[3];
    let p = g.padding[0][0];
    let symmetric_pad = g.padding[0][1] == p && g.padding[1][0] == p && g.padding[1][1] == p;
    let s = g.stride[0];
    g.groups == 1
        && g.dilation == [1, 1]
        && kh == kw
        && g.stride[1] == s
        && symmetric_pad
        && ((kh == 1 && p == 0 && (s == 1 || s == 2))
            || (kh == 3 && p == 1 && (s == 1 || s == 2))
            || (kh == 7 && p == 3 && s == 2))
}

/// `data`, or a contiguous copy of it on its device: when `align16` is true, also for a tensor
/// whose first element isn't 16-byte aligned (a view at an offset), so that the half-precision
/// WMMA paths take it (new allocations are aligned).
#[track_caller]
fn packed(data: &TensorData, align16: bool) -> TensorData {
    if data.layout.is_contiguous() && (!align16 || aligned(data)) {
        return data.clone();
    }
    let copy = crate::Tensor::uninit_on(data.layout.shape.clone(), data.dtype, data.device());
    let out = copy.data();
    crate::backend::copy(&out, data);
    out
}

/// The address of the element at the layout's offset of `data` (contiguous).
fn address(kernel: &str, data: &TensorData) -> *mut std::ffi::c_void {
    let b = buffer(kernel, data);
    // Without elements the layout may name an offset past an empty buffer; nothing is read.
    b.ptr()
        .wrapping_add(data.layout.offset * data.dtype.size_in_bytes())
        .cast()
}

fn dims(layout: &Layout) -> [i64; 4] {
    let s = &layout.shape;
    [s[0], s[1], s[2], s[3]].map(|d| d as i64)
}

/// The tensors of one operation: the input, the weight, the output (or their gradients, one of
/// them written) and the bias.
struct Operands<'a> {
    x: &'a TensorData,
    w: &'a TensorData,
    y: &'a TensorData,
    bias: Option<&'a TensorData>,
}

/// The description of the operation of `direction` on `ops` for the library.
fn describe(
    kernel: &str,
    direction: i32,
    ops: &Operands<'_>,
    g: &Conv2dGeometry,
) -> ffi::hmr_conv_desc {
    let [n, c, h, w] = dims(&ops.x.layout);
    let [k, _, kh, kw] = dims(&ops.w.layout);
    let [_, _, oh, ow] = dims(&ops.y.layout);
    let p = g.padding.map(|d| d.map(|v| v as i64));
    ffi::hmr_conv_desc {
        dtype: ops.y.dtype as i32,
        direction,
        has_bias: ops.bias.is_some() as i32,
        reserved: 0,
        n,
        c,
        h,
        w,
        k,
        kh,
        kw,
        oh,
        ow,
        groups: g.groups as i64,
        stride: g.stride.map(|v| v as i64),
        dilation: g.dilation.map(|v| v as i64),
        padding: [p[0][0], p[0][1], p[1][0], p[1][1]],
        x: address(kernel, ops.x),
        weight: address(kernel, ops.w),
        y: address(kernel, ops.y),
        bias: match ops.bias {
            Some(b) => address(kernel, b).cast_const(),
            None => std::ptr::null(),
        },
    }
}

/// The path the library chooses for `desc`.
#[track_caller]
pub(super) fn select(desc: &ffi::hmr_conv_desc) -> i32 {
    let mut path = 0;
    // SAFETY: valid pointers; the call only reads the description's sizes and geometry.
    expect(call(unsafe { ffi::hmr_conv_select(desc, &mut path) }));
    path
}

/// The name of a path, as the selection rules and `HOMURA_ROCM_CONV_LOG` call it.
pub(super) fn path_name(path: i32) -> String {
    let mut name = std::ptr::null();
    // SAFETY: a valid output location.
    expect(call(unsafe { ffi::hmr_conv_path_name(path, &mut name) }));
    // SAFETY: the library returns a static NUL-terminated string.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

/// The bytes of workspace `path` needs for `desc`.
#[track_caller]
pub(super) fn workspace_bytes(desc: &ffi::hmr_conv_desc, path: i32) -> i64 {
    let mut bytes = 0;
    // SAFETY: a valid description; the call only reads its sizes and geometry.
    expect(call(unsafe {
        ffi::hmr_conv_workspace(desc, path, &mut bytes)
    }));
    bytes
}

fn direction_name(direction: i32) -> &'static str {
    match direction {
        ffi::HMR_CONV_FORWARD => "forward",
        ffi::HMR_CONV_BACKWARD_DATA => "backward_data",
        _ => "backward_weight",
    }
}

/// What the selection depends on: the description without its addresses.
type Key = ([i32; 3], [i64; 10], [i64; 8], i32);

fn key(d: &ffi::hmr_conv_desc, path: i32) -> Key {
    (
        [d.dtype, d.direction, d.has_bias],
        [d.n, d.c, d.h, d.w, d.k, d.kh, d.kw, d.oh, d.ow, d.groups],
        [
            d.stride[0],
            d.stride[1],
            d.dilation[0],
            d.dilation[1],
            d.padding[0],
            d.padding[1],
            d.padding[2],
            d.padding[3],
        ],
        path,
    )
}

/// Prints the choice for `desc` once, with `HOMURA_ROCM_CONV_LOG=1`.
fn log(desc: &ffi::hmr_conv_desc, dtype: DType, path: i32) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("HOMURA_ROCM_CONV_LOG").as_deref() == Ok("1")) {
        return;
    }
    static SEEN: Mutex<Option<HashSet<Key>>> = Mutex::new(None);
    let new = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(key(desc, path));
    if new {
        let d = desc;
        eprintln!(
            "homura: conv2d {} {dtype} n={} c={} h={} w={} k={} kernel={}x{} stride={}x{} \
             padding={},{},{},{} dilation={}x{} groups={} bias={} -> {}",
            direction_name(d.direction),
            d.n,
            d.c,
            d.h,
            d.w,
            d.k,
            d.kh,
            d.kw,
            d.stride[0],
            d.stride[1],
            d.padding[0],
            d.padding[1],
            d.padding[2],
            d.padding[3],
            d.dilation[0],
            d.dilation[1],
            d.groups,
            d.has_bias,
            path_name(path)
        );
    }
}

/// Runs the operation of `direction`, which writes `out`, one of the operands.
#[track_caller]
fn run(kernel: &str, direction: i32, out: &TensorData, ops: &Operands<'_>, g: &Conv2dGeometry) {
    let dtype = out.dtype;
    if dtype == DType::Bool {
        panic!("conv2d is not implemented for bool tensors");
    }
    assert!(
        out.layout.is_contiguous(),
        "internal error: {kernel} writes a new contiguous tensor"
    );
    if out.layout.num_elements() == 0 {
        return;
    }
    let desc = describe(kernel, direction, ops, g);
    let path = select(&desc);
    log(&desc, dtype, path);
    let bytes = workspace_bytes(&desc, path);
    let ws = workspace(bytes, out.device());
    let (ws_ptr, ws_bytes) = match &ws {
        Some(w) => (address(kernel, &w.data()), bytes),
        None => (std::ptr::null_mut(), 0),
    };
    let mut reads = Vec::with_capacity(3);
    match direction {
        ffi::HMR_CONV_FORWARD => {
            reads.push(BufferAccess::from_tensor(kernel, ops.x));
            reads.push(BufferAccess::from_tensor(kernel, ops.w));
            if let Some(b) = ops.bias {
                reads.push(BufferAccess::from_tensor(kernel, b));
            }
        }
        ffi::HMR_CONV_BACKWARD_DATA => {
            reads.push(BufferAccess::from_tensor(kernel, ops.y));
            reads.push(BufferAccess::from_tensor(kernel, ops.w));
        }
        ffi::HMR_CONV_BACKWARD_WEIGHT => {
            reads.push(BufferAccess::from_tensor(kernel, ops.x));
            reads.push(BufferAccess::from_tensor(kernel, ops.y));
        }
        _ => unreachable!("unknown conv direction {direction}"),
    }
    let writes = [BufferAccess::from_tensor(kernel, out)];
    expect(run_opaque(device_index(out), &reads, &writes, &[], |ctx| {
        // SAFETY: the description's addresses are the operands' device memory, alive until the
        // call returns (the work is queued in stream order before any of it is freed); the
        // written operand is a new tensor that overlaps none of the others.
        call(unsafe { ffi::hmr_conv(ctx.raw(), &desc, path, ws_ptr, ws_bytes) })
    }));
}

/// See `backend::conv2d`.
#[track_caller]
pub(crate) fn conv2d(
    out: &TensorData,
    x: &TensorData,
    w: &TensorData,
    bias: Option<&TensorData>,
    g: &Conv2dGeometry,
) {
    if out.layout.num_elements() == 0 {
        return;
    }
    let align16 = needs_half_alignment(out.dtype, w, g);
    let (x, w) = (packed(x, align16), packed(w, align16));
    // Not `Option::map`: a closure would lose the caller's location. Bias is read element-wise, so
    // it only needs to be contiguous.
    #[allow(clippy::manual_map)]
    let bias = match bias {
        Some(b) => Some(packed(b, false)),
        None => None,
    };
    let ops = Operands {
        x: &x,
        w: &w,
        y: out,
        bias: bias.as_ref(),
    };
    run("conv2d", ffi::HMR_CONV_FORWARD, out, &ops, g);
}

/// See `backend::conv2d_backward_input`.
#[track_caller]
pub(crate) fn conv2d_backward_input(
    out: &TensorData,
    grad: &TensorData,
    w: &TensorData,
    g: &Conv2dGeometry,
) {
    if out.layout.num_elements() == 0 {
        return;
    }
    let align16 = needs_half_alignment(out.dtype, w, g);
    let (grad, w) = (packed(grad, align16), packed(w, align16));
    let ops = Operands {
        x: out,
        w: &w,
        y: &grad,
        bias: None,
    };
    run(
        "conv2d_backward_input",
        ffi::HMR_CONV_BACKWARD_DATA,
        out,
        &ops,
        g,
    );
}

/// See `backend::conv2d_backward_weight`. With an empty batch the gradient is zero.
#[track_caller]
pub(crate) fn conv2d_backward_weight(
    out: &TensorData,
    x: &TensorData,
    grad: &TensorData,
    g: &Conv2dGeometry,
) {
    if out.layout.num_elements() == 0 {
        return;
    }
    let align16 = needs_half_alignment(out.dtype, out, g);
    let (x, grad) = (packed(x, align16), packed(grad, align16));
    let ops = Operands {
        x: &x,
        w: out,
        y: &grad,
        bias: None,
    };
    run(
        "conv2d_backward_weight",
        ffi::HMR_CONV_BACKWARD_WEIGHT,
        out,
        &ops,
        g,
    );
}

/// Makes the selection on this thread choose `path` (`None`: its own rules), for tests.
#[cfg(test)]
pub(super) fn force_path(path: Option<i32>) {
    // SAFETY: sets a thread-local value.
    unsafe { ffi::hmr_test_force_conv_path(path.unwrap_or(-1)) };
}

/// The `hmr_conv` calls of this thread that queued work, per direction, for tests.
#[cfg(test)]
pub(super) fn calls() -> [i64; 3] {
    let mut counts = [0; 3];
    // SAFETY: room for the three counts.
    unsafe { ffi::hmr_test_conv_calls(counts.as_mut_ptr()) };
    counts
}
