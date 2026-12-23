//! Reductions on ROCm (`csrc/reduce.hip`, plans in `csrc/reduce.hpp`): the counterparts of the
//! CPU backend's `reduce`, `var`, `arg_reduce`, `softmax` and `exclusive_cumprod`, with the same
//! arguments. Floating point sums, products, variances and softmax are accumulated in the
//! computation type (f32 for F16, BF16 and F32, f64 for F64; decision D34), where the CPU
//! accumulates in f64, in an order that depends only on the shape and strides; the other
//! reductions give the CPU's bits.
//!
//! A reduction is described by the kept dimensions (with the source's and the outputs' strides)
//! and the reduced ones, each merged where they are contiguous with each other. A plan that cuts
//! the reduced range into chunks needs a workspace for the partial results, allocated here at
//! record time and owned by the IR node until submission (R215).

use std::sync::Arc;

use super::copy::{buffer_arc, descs_with_dims, device_index, dtype_code, merge_dims};
use super::fusion::{PwInfo, RedOp, is_float};
use super::ir::{BufferAccess, CompactDesc, FusibleOp, InlineVec, OutputSlot};
use super::memory::DeviceBuffer;
use super::queue::{record_fusible, run_opaque};
use super::{call, expect, ffi, workspace};
use crate::Tensor;
use crate::backend::cpu::walk_strides;
use crate::ops::ReduceOp;
use crate::shape::contiguous_strides;
use crate::tensor::TensorData;

fn reduce_code(op: ReduceOp) -> i32 {
    match op {
        ReduceOp::Sum => ffi::HMR_REDUCE_SUM,
        ReduceOp::Prod => ffi::HMR_REDUCE_PROD,
        ReduceOp::Mean => ffi::HMR_REDUCE_MEAN,
        ReduceOp::Max => ffi::HMR_REDUCE_MAX,
        ReduceOp::Min => ffi::HMR_REDUCE_MIN,
        ReduceOp::All => ffi::HMR_REDUCE_ALL,
        ReduceOp::Any => ffi::HMR_REDUCE_ANY,
    }
}

/// The descriptions of a reduction of `src` over the dimensions in `mask`.
pub(super) struct Reduction {
    /// The merged kept dimensions: sizes, and the strides of the outputs and of the source.
    dims: Vec<(usize, [i64; 2])>,
    pub(super) kept: ffi::hmr_tensor_desc,
    pub(super) red: ffi::hmr_tensor_desc,
}

/// The descriptions of a reduction, or `None` when it has no outputs.
#[track_caller]
pub(super) fn describe(kernel: &str, src: &TensorData, mask: &[bool]) -> Option<Reduction> {
    let l = &src.layout;
    // The kept dimensions of an empty source may be nonempty; it isn't read.
    let strides = walk_strides(l);
    let (mut kept_shape, mut kept_strides, mut red_shape, mut red_strides) =
        (vec![], vec![], vec![], vec![]);
    for ((&size, &stride), &reduced) in l.shape.iter().zip(strides.iter()).zip(mask) {
        if reduced {
            red_shape.push(size);
            red_strides.push(stride);
        } else {
            kept_shape.push(size);
            kept_strides.push(stride);
        }
    }
    let out_strides = contiguous_strides(&kept_shape);
    let dims: Vec<(usize, [i64; 2])> =
        merge_dims(&kept_shape, [&out_strides[..], &kept_strides[..]])?
            .into_iter()
            .map(|(size, st)| (size, st.map(|s| s as i64)))
            .collect();
    let red_dims: Vec<(usize, [i64; 1])> = match merge_dims(&red_shape, [&red_strides]) {
        Some(d) => d
            .into_iter()
            .map(|(size, st)| (size, st.map(|s| s as i64)))
            .collect(),
        // Nothing to fold.
        None => vec![(0, [0])],
    };
    let src_dims: Vec<(usize, [i64; 1])> = dims.iter().map(|&(n, st)| (n, [st[1]])).collect();
    let [kept] = expect(descs_with_dims(kernel, [src], [l.offset as i64], &src_dims));
    let [red] = expect(descs_with_dims(kernel, [src], [0], &red_dims));
    Some(Reduction { dims, kept, red })
}

/// The plan of a reduction (`csrc/reduce.hpp`): workspace bytes (for a variance with `var`),
/// lanes per output, chunks of the reduced range, elements per chunk, fold row.
#[track_caller]
fn reduce_plan(r: &Reduction, var: bool) -> [i64; 5] {
    let mut plan = [0i64; 5];
    // SAFETY: the descriptions are valid; the call only reads their sizes and strides and
    // writes the five plan entries.
    expect(call(unsafe {
        ffi::hmr_reduce_plan(&r.kept, &r.red, var as i32, plan.as_mut_ptr())
    }));
    plan
}

/// The plan of a reduction: lanes per output, chunks, elements per chunk.
#[cfg(test)]
pub(super) fn plan(r: &Reduction) -> (i64, i64, i64) {
    let p = reduce_plan(r, false);
    (p[1], p[2], p[3])
}

/// The layouts of a reduction a fused kernel may compute (§24.3): float source and result, and
/// no split for a variance (whose split plan needs the precompiled kernel's mean pass).
/// `plan` is [`reduce_plan`]'s.
#[track_caller]
fn red_layouts(
    kernel: &str,
    out: &TensorData,
    src: &TensorData,
    mask: &[bool],
    op: RedOp,
    plan: [i64; 5],
) -> Option<PwInfo> {
    let [_, group, splits, chunk, row] = plan;
    let float = is_float(dtype_code(src.dtype)) && is_float(dtype_code(out.dtype));
    if !float || (splits > 1 && matches!(op, RedOp::Var { .. })) {
        return None;
    }
    PwInfo::new_reduction(kernel, out, src, mask, op, [group, row, splits, chunk, 0])
}

fn red_op(op: ReduceOp) -> Option<RedOp> {
    match op {
        ReduceOp::Sum => Some(RedOp::Sum),
        ReduceOp::Prod => Some(RedOp::Prod),
        ReduceOp::Mean => Some(RedOp::Mean),
        ReduceOp::Max => Some(RedOp::Max),
        ReduceOp::Min => Some(RedOp::Min),
        ReduceOp::All | ReduceOp::Any => None,
    }
}

/// The description of a contiguous output of `r`.
#[track_caller]
fn output(kernel: &str, r: &Reduction, out: &TensorData) -> ffi::hmr_tensor_desc {
    assert!(
        out.layout.is_contiguous(),
        "internal error: {kernel} into a strided tensor"
    );
    let dims: Vec<(usize, [i64; 1])> = r.dims.iter().map(|&(n, st)| (n, [st[0]])).collect();
    let [d] = expect(descs_with_dims(
        kernel,
        [out],
        [out.layout.offset as i64],
        &dims,
    ));
    d
}

/// The workspace of a reduction's plan (from [`reduce_plan`]) on the device of `src`, if it
/// needs one.
#[track_caller]
fn plan_workspace(plan: &[i64; 5], src: &TensorData) -> Option<Tensor> {
    workspace(plan[0], src.device())
}

/// Extracts the owned `Arc<DeviceBuffer>` and byte count from an optional workspace tensor.
fn workspace_buf(kernel: &str, ws: Option<Tensor>) -> (Option<Arc<DeviceBuffer>>, i64) {
    match ws {
        Some(w) => {
            let data = w.data();
            let bytes = data.layout.num_elements() as i64;
            let buf = buffer_arc(kernel, &data);
            (Some(buf), bytes)
        }
        None => (None, 0),
    }
}

/// Reduces the dimensions of `src` selected by `mask` into the contiguous `out`, as
/// `cpu::reduce` (output dtypes and empty reductions alike).
#[track_caller]
pub(crate) fn reduce(op: ReduceOp, out: &TensorData, src: &TensorData, mask: &[bool]) {
    let Some(r) = describe("reduce", src, mask) else {
        return;
    };
    let o = output("reduce", &r, out);
    let plan = reduce_plan(&r, false);
    let pw = red_op(op).and_then(|f| red_layouts("reduce", out, src, mask, f, plan));
    let (ws, ws_bytes) = workspace_buf("reduce", plan_workspace(&plan, src));
    let mut reads = InlineVec::new();
    reads.push(BufferAccess::from_tensor("reduce", src));
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("reduce", out));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("reduce", out));
    expect(record_fusible(
        device_index(out),
        FusibleOp::Reduce {
            op,
            op_code: reduce_code(op),
            out: CompactDesc::from_ffi(&o),
            src_kept: CompactDesc::from_ffi(&r.kept),
            src_red: CompactDesc::from_ffi(&r.red),
            ws,
            ws_bytes,
        },
        reads,
        writes,
        outputs,
        pw,
        &[],
    ));
}

/// Variance (or standard deviation) over the dimensions selected by `mask`, as `cpu::var`.
#[track_caller]
pub(crate) fn var(
    out: &TensorData,
    src: &TensorData,
    mask: &[bool],
    correction: f64,
    take_sqrt: bool,
) {
    let Some(r) = describe("var", src, mask) else {
        return;
    };
    let o = output("var", &r, out);
    let plan = reduce_plan(&r, true);
    let op = RedOp::Var {
        correction,
        take_sqrt,
    };
    let pw = red_layouts("var", out, src, mask, op, plan);
    let (ws, ws_bytes) = workspace_buf("var", plan_workspace(&plan, src));
    let mut reads = InlineVec::new();
    reads.push(BufferAccess::from_tensor("var", src));
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("var", out));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("var", out));
    expect(record_fusible(
        device_index(out),
        FusibleOp::Var {
            out: CompactDesc::from_ffi(&o),
            src_kept: CompactDesc::from_ffi(&r.kept),
            src_red: CompactDesc::from_ffi(&r.red),
            correction,
            take_sqrt,
            ws,
            ws_bytes,
        },
        reads,
        writes,
        outputs,
        pw,
        &[],
    ));
}

/// Index (and optionally value) of the maximum or minimum along `dim`, as `cpu::arg_reduce`.
#[track_caller]
pub(crate) fn arg_reduce(
    values: Option<&TensorData>,
    indices: &TensorData,
    src: &TensorData,
    dim: usize,
    is_max: bool,
) {
    let nd = src.layout.shape.len();
    let mask: Vec<bool> = (0..nd).map(|d| d == dim).collect();
    if nd > 0 {
        assert!(
            src.layout.shape[dim] > 0,
            "cannot compute the arg reduction of an empty dimension"
        );
    }
    let Some(r) = describe("arg_reduce", src, &mask) else {
        return;
    };
    let i = output("arg_reduce", &r, indices);
    let v = values.map(|v| CompactDesc::from_ffi(&output("arg_reduce", &r, v)));
    let plan = reduce_plan(&r, false);
    let (ws, ws_bytes) = workspace_buf("arg_reduce", plan_workspace(&plan, src));
    let mut reads = InlineVec::new();
    reads.push(BufferAccess::from_tensor("arg_reduce", src));
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("arg_reduce", indices));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("arg_reduce", indices));
    if let Some(val) = values {
        writes.push(BufferAccess::from_tensor("arg_reduce", val));
        outputs.push(OutputSlot::from_tensor("arg_reduce", val));
    }
    expect(record_fusible(
        device_index(indices),
        FusibleOp::ArgReduce {
            values: v,
            indices: CompactDesc::from_ffi(&i),
            src_kept: CompactDesc::from_ffi(&r.kept),
            src_red: CompactDesc::from_ffi(&r.red),
            is_max,
            ws,
            ws_bytes,
        },
        reads,
        writes,
        outputs,
        None,
        &[],
    ));
}

/// The descriptions of the lines of `out` and `src` along `dim` (the other dimensions, merged),
/// the line length, and the strides along the line; `None` without elements.
#[track_caller]
fn lines(
    kernel: &str,
    out: &TensorData,
    src: &TensorData,
    dim: usize,
    out_strides: &[usize],
) -> Option<([ffi::hmr_tensor_desc; 2], usize, usize, usize)> {
    let (ls, lo) = (&src.layout, &out.layout);
    assert_eq!(
        ls.shape, lo.shape,
        "kernel operands must have the same shape"
    );
    if ls.num_elements() == 0 {
        return None;
    }
    let shape = &ls.shape;
    let others = |v: &[usize]| -> Vec<usize> {
        v.iter()
            .enumerate()
            .filter(|&(d, _)| d != dim)
            .map(|(_, &s)| s)
            .collect()
    };
    let (n, so, si) = if shape.is_empty() {
        (1, 0, 0)
    } else {
        (shape[dim], out_strides[dim], ls.strides[dim])
    };
    let dims: Vec<(usize, [i64; 2])> =
        merge_dims(&others(shape), [&others(out_strides), &others(&ls.strides)])?
            .into_iter()
            .map(|(size, st)| (size, st.map(|s| s as i64)))
            .collect();
    let d = expect(descs_with_dims(
        kernel,
        [out, src],
        [lo.offset as i64, ls.offset as i64],
        &dims,
    ));
    Some((d, n, so, si))
}

/// Softmax (or log-softmax) of `src` along `dim` into `out`, as `cpu::softmax`. Few long rows
/// are split across blocks, with a workspace for their maxima, sums and partial results.
#[track_caller]
pub(crate) fn softmax(out: &TensorData, src: &TensorData, dim: usize, log: bool) {
    let out_strides = out.layout.strides.clone();
    let Some(([o, s], n, so, si)) = lines("softmax", out, src, dim, &out_strides) else {
        return;
    };
    let [bytes, split, group, cache] = softmax_lines_plan(&s, n, si);
    let mask: Vec<bool> = (0..src.layout.shape.len()).map(|d| d == dim).collect();
    let float = is_float(dtype_code(src.dtype)) && is_float(dtype_code(out.dtype));
    // A split plan needs the precompiled kernel's passes over its workspace.
    let pw = (float && split == 0).then(|| {
        let plan = [group, n as i64, 1, n as i64, cache];
        PwInfo::new_reduction("softmax", out, src, &mask, RedOp::Softmax { log }, plan)
    });
    let (ws, ws_bytes) = workspace_buf("softmax", workspace(bytes, src.device()));
    let mut reads = InlineVec::new();
    reads.push(BufferAccess::from_tensor("softmax", src));
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("softmax", out));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("softmax", out));
    expect(record_fusible(
        device_index(out),
        FusibleOp::Softmax {
            out_rows: CompactDesc::from_ffi(&o),
            src_rows: CompactDesc::from_ffi(&s),
            n: n as i64,
            out_stride: so as i64,
            src_stride: si as i64,
            log,
            ws,
            ws_bytes,
        },
        reads,
        writes,
        outputs,
        pw.flatten(),
        &[],
    ));
}

/// The plan of a softmax over the lines `s` of `n` elements `si` apart (`csrc/reduce.hip`):
/// workspace bytes, whether it splits its rows, the lanes per row, and the elements a lane
/// keeps in registers (0: none).
#[track_caller]
fn softmax_lines_plan(s: &ffi::hmr_tensor_desc, n: usize, si: usize) -> [i64; 4] {
    let mut plan = [0i64; 4];
    // SAFETY: the description is valid; the call only reads its sizes and strides and writes
    // the four plan entries.
    expect(call(unsafe {
        ffi::hmr_softmax_plan(s, n as i64, si as i64, plan.as_mut_ptr())
    }));
    plan
}

/// The plan of a softmax of `src` along `dim`: whether it splits its rows, the lanes per row,
/// and the elements a lane keeps in registers (0: none).
#[cfg(test)]
pub(super) fn softmax_plan(src: &TensorData, dim: usize) -> (bool, i32, i32) {
    let strides = src.layout.strides.clone();
    let ([_, s], n, _, si) = lines("test", src, src, dim, &strides).expect("elements");
    let [_, split, group, cache] = softmax_lines_plan(&s, n, si);
    (split != 0, group as i32, cache as i32)
}

/// The exclusive cumulative product of `src` along `dim` into the contiguous `out`, as
/// `cpu::exclusive_cumprod`.
#[track_caller]
pub(crate) fn exclusive_cumprod(out: &TensorData, src: &TensorData, dim: usize, reverse: bool) {
    assert!(out.layout.is_contiguous() && out.layout.shape == src.layout.shape);
    assert_eq!(out.dtype, src.dtype);
    let out_strides = contiguous_strides(&out.layout.shape);
    let Some(([o, s], n, so, si)) = lines("exclusive_cumprod", out, src, dim, &out_strides) else {
        return;
    };
    let reads = [BufferAccess::from_tensor("exclusive_cumprod", src)];
    let writes = [BufferAccess::from_tensor("exclusive_cumprod", out)];
    expect(run_opaque(device_index(out), &reads, &writes, &[], |ctx| {
        // SAFETY: descriptions reference live buffers on this device.
        call(unsafe {
            ffi::hmr_exclusive_cumprod(
                ctx.raw(),
                &o,
                &s,
                n as i64,
                so as i64,
                si as i64,
                reverse as i32,
            )
        })
    }));
}
