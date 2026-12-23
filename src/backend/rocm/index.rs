//! Indexing on ROCm (`csrc/index.hip`): the counterparts of the CPU backend's `index_select`,
//! `gather`, `index_overwrite`, `index_add`, `scatter_add`, `mask_coordinates`,
//! `index_positions` and `out_of_range`, and of `max_pool2d_backward`, which gathers its gradient
//! (`csrc/pool.hip`) or, for indices outside their windows, scatters it.
//!
//! The positions in an index tensor are checked on the device: the check kernels leave the first
//! position out of range (in row-major order of the index's logical positions) and its value in
//! a small status buffer, which is read back once (a synchronization). The check, the read-back
//! and the kernels that use the positions run in one critical section of the device's execution
//! lock, so they see the same index data. The messages are the CPU's, reported at the caller.
//! An index whose values the host knows to be in range, because it uploaded them, is neither checked
//! nor waited for (`memory::ValueRange`).
//!
//! Scatters that add group their elements by target with a stable radix sort on the device and
//! add each group in the CPU's order, so the results are the CPU's bits. The workspaces they need
//! are allocated here before the execution lock is taken (that of `max_pool2d_backward`'s
//! fallback, only when it is taken, inside it).

use std::sync::Arc;

use super::context::Context;
use super::copy::{buffer, buffer_arc, descs_with_dims, device_index, merge_dims};
use super::ir::BufferAccess;
use super::memory::DeviceBuffer;
use super::queue::{run_immediate, run_opaque};
use super::{Failure, call, expect, ffi, workspace};
use crate::backend::cpu::walk_strides;
use crate::backend::{Bounds, out_of_bounds};
use crate::ops::Pool2d;
use crate::tensor::{Tensor, TensorData};
use crate::{DType, Device, Shape};

/// A check of an index tensor: its description and the range its values must lie in.
pub(super) struct Check {
    index: ffi::hmr_tensor_desc,
    /// The buffer of the index, for the range of its values.
    buffer: Arc<DeviceBuffer>,
    low: i64,
    high: i64,
    exempt: Option<i64>,
}

impl Check {
    /// The check that the elements of `index` lie in `low..high` or are `exempt`; `None` if it has
    /// no elements.
    #[track_caller]
    pub(super) fn new(
        kernel: &str,
        index: &TensorData,
        low: i64,
        high: i64,
        exempt: Option<i64>,
    ) -> Result<Option<Check>, Failure> {
        Ok(flat_desc(kernel, index)?.map(|d| Check {
            index: d,
            buffer: buffer_arc(kernel, index),
            low,
            high,
            exempt,
        }))
    }

    /// Whether the host knows that the check finds nothing. Call it inside the execution lock.
    fn holds(&self) -> bool {
        let values = self.buffer.values();
        values.within(self.low, self.high, self.exempt)
    }
}

/// The description of `data` with its own dimensions merged where they are contiguous (the
/// row-major order of its elements doesn't change), or `None` if it has no elements.
#[track_caller]
pub(super) fn flat_desc(
    kernel: &str,
    data: &TensorData,
) -> Result<Option<ffi::hmr_tensor_desc>, Failure> {
    let l = &data.layout;
    let Some(dims) = merge_dims(&l.shape, [&l.strides[..]]) else {
        return Ok(None);
    };
    let dims: Vec<(usize, [i64; 1])> = dims.into_iter().map(|(n, [s])| (n, [s as i64])).collect();
    descs_with_dims(kernel, [data], [l.offset as i64], &dims).map(|[d]| Some(d))
}

/// The description of `data` with all its dimensions, none merged: for the kernels that need the
/// coordinates themselves (the planes of pooling, the coordinates of a mask).
#[track_caller]
pub(super) fn full_desc(kernel: &str, data: &TensorData) -> Result<ffi::hmr_tensor_desc, Failure> {
    let l = &data.layout;
    let strides = walk_strides(l);
    let dims: Vec<(usize, [i64; 1])> = l
        .shape
        .iter()
        .zip(strides.iter())
        .map(|(&n, &s)| (n, [s as i64]))
        .collect();
    descs_with_dims(kernel, [data], [l.offset as i64], &dims).map(|[d]| d)
}

/// The descriptions of `operands`, walked over `shape` (which all share but along `dim`), with
/// the dimensions before `dim` and those after it merged as the CPU merges them, and `dim` kept
/// in between; and the position of `dim` among them. `shape` has elements.
#[track_caller]
fn around<const N: usize>(
    kernel: &str,
    operands: [&TensorData; N],
    shape: &[usize],
    dim: usize,
) -> Result<([ffi::hmr_tensor_desc; N], usize), Failure> {
    let strides: [&[usize]; N] = std::array::from_fn(|k| &operands[k].layout.strides[..]);
    let part = |range: std::ops::Range<usize>| {
        let st: [&[usize]; N] = std::array::from_fn(|k| &strides[k][range.clone()]);
        merge_dims(&shape[range.clone()], st).expect("a nonempty shape")
    };
    let mut dims: Vec<(usize, [i64; N])> = vec![];
    let to_i64 = |(n, st): (usize, [usize; N])| (n, st.map(|s| s as i64));
    dims.extend(part(0..dim).into_iter().map(to_i64));
    let at = dims.len();
    dims.push((shape[dim], std::array::from_fn(|k| strides[k][dim] as i64)));
    dims.extend(part(dim + 1..shape.len()).into_iter().map(to_i64));
    let offsets = operands.map(|d| d.layout.offset as i64);
    Ok((descs_with_dims(kernel, operands, offsets, &dims)?, at))
}

/// The address of a contiguous tensor's first element.
pub(super) fn first_element<T>(kernel: &str, data: &TensorData) -> *mut T {
    // SAFETY: the offset lies inside the storage.
    unsafe {
        buffer(kernel, data)
            .ptr()
            .add(data.layout.offset * data.dtype.size_in_bytes())
            .cast()
    }
}

/// A workspace's pointer and size for the C ABI.
pub(super) fn raw(kernel: &str, ws: &Option<Tensor>) -> (*mut std::ffi::c_void, i64) {
    match ws {
        Some(w) => {
            let data = w.data();
            (
                first_element(kernel, &data),
                data.layout.num_elements() as i64,
            )
        }
        None => (std::ptr::null_mut(), 0),
    }
}

#[cfg(test)]
thread_local! {
    /// How often a check of this thread read its status back, waiting for the device.
    pub(super) static CHECKS_READ_BACK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The status buffer of `n` checks on `device`: two words per check.
#[track_caller]
pub(super) fn status(n: usize, device: Device) -> Tensor {
    Tensor::uninit_on(Shape::new(&[2 * n.max(1)]), DType::I64, device)
}

/// Inside the execution lock of `data`'s device: queues `checks` (each writing its slot of
/// `slots`), reads the slots back, and returns the first check that found a position out of
/// range with its value; without one, queues `then`. Checks of empty indices find nothing, and
/// those the host knows to hold are left out, without a read-back if none is left.
/// Reports failures of the device in the outer result, at the caller.
#[track_caller]
pub(super) fn checked<R>(
    kernel: &str,
    data: &TensorData,
    reads: &[BufferAccess],
    writes: &[BufferAccess],
    slots: &Tensor,
    checks: &[Option<Check>],
    then: impl FnOnce(&Context) -> Result<R, Failure>,
) -> Result<Result<R, (usize, i64)>, Failure> {
    let slots = slots.data();
    let base: *mut u64 = first_element(kernel, &slots);
    run_immediate(device_index(data), reads, writes, |ctx| {
        let checks: Vec<Option<&Check>> = checks
            .iter()
            .map(|c| c.as_ref().filter(|c| !c.holds()))
            .collect();
        for (k, check) in checks.iter().enumerate() {
            let Some(c) = check else { continue };
            // SAFETY: the description lies inside device memory of this device; slot `k` is two
            // words of the status buffer, which has two per check.
            call(unsafe {
                ffi::hmr_index_check(
                    ctx.raw(),
                    &c.index,
                    c.low,
                    c.high,
                    c.exempt.is_some() as i32,
                    c.exempt.unwrap_or(0),
                    base.add(2 * k),
                )
            })?;
        }
        if checks.iter().any(Option::is_some) {
            let mut bytes = vec![0u8; 16 * checks.len()];
            ctx.copy_to_host(&mut bytes, base.cast())?;
            #[cfg(test)]
            CHECKS_READ_BACK.set(CHECKS_READ_BACK.get() + 1);
            let present: Vec<bool> = checks.iter().map(Option::is_some).collect();
            if let Some(found) = first_violation(&bytes, &present) {
                return Ok(Err(found));
            }
        }
        then(ctx).map(Ok)
    })
}

/// The first check, in order, among those `present`, whose slot in the status bytes `slots` (two
/// native-endian words per check: the first offending logical position, `u64::MAX` for none, and
/// its value) found a position out of range: its number and the value.
pub(super) fn first_violation(slots: &[u8], present: &[bool]) -> Option<(usize, i64)> {
    let word = |i: usize| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&slots[8 * i..8 * i + 8]);
        u64::from_ne_bytes(w)
    };
    (0..present.len())
        .find_map(|k| (present[k] && word(2 * k) != u64::MAX).then(|| (k, word(2 * k + 1) as i64)))
}

/// The check of `index`'s positions along a dimension of `size` that `bounds` asks for.
#[track_caller]
fn bounds_check(
    kernel: &str,
    index: &TensorData,
    size: usize,
    bounds: Bounds,
) -> Result<Option<Check>, Failure> {
    let n = size as i64;
    let low = match bounds {
        Bounds::Valid => return Ok(None),
        Bounds::NonNegative => 0,
        Bounds::AllowNegative => -n,
    };
    Check::new(kernel, index, low, n, None)
}

/// Runs an indexing kernel whose single index tensor `index` is checked against a dimension
/// `dim` of `size` (as `bounds` says), panicking with the CPU's message for a position out of
/// range.
#[track_caller]
#[allow(clippy::too_many_arguments)]
fn run_checked(
    kernel: &str,
    data: &TensorData,
    index: &TensorData,
    reads: &[BufferAccess],
    writes: &[BufferAccess],
    dim: usize,
    size: usize,
    bounds: Bounds,
    then: impl FnOnce(ffi::hmr_context_t) -> ffi::hmr_status,
) {
    let Some(check) = expect(bounds_check(kernel, index, size, bounds)) else {
        expect(run_opaque(device_index(data), reads, writes, &[], |ctx| {
            call(then(ctx.raw()))
        }));
        return;
    };
    let slots = status(1, data.device());
    match expect(checked(
        kernel,
        data,
        reads,
        writes,
        &slots,
        &[Some(check)],
        |ctx| call(then(ctx.raw())),
    )) {
        Ok(()) => {}
        Err((_, v)) => panic!("{}", out_of_bounds(v, dim, size)),
    }
}

/// See `cpu::index_select`.
#[track_caller]
pub(crate) fn index_select(
    out: &TensorData,
    src: &TensorData,
    dim: usize,
    index: &TensorData,
    bounds: Bounds,
) {
    let size = src.layout.shape[dim];
    let shape = out.layout.shape.clone();
    let descs = if shape.num_elements() == 0 {
        None
    } else {
        // The index walked along `dim` of out, its other strides 0.
        let mut strides = vec![0; shape.len()];
        strides[dim] = walk_strides(&index.layout).first().copied().unwrap_or(0);
        let walk = TensorData {
            layout: crate::tensor::Layout {
                shape: shape.clone(),
                strides: crate::Strides::new(&strides),
                offset: index.layout.offset,
            },
            ..index.clone()
        };
        let (mut d, at) = expect(around("index_select", [out, src, &walk], &shape, dim));
        d[1].sizes[at] = size as i64;
        Some((d, at))
    };
    let reads = [
        BufferAccess::from_tensor("index_select", src),
        BufferAccess::from_tensor("index_select", index),
    ];
    let writes = [BufferAccess::from_tensor("index_select", out)];
    run_checked(
        "index_select",
        out,
        index,
        &reads,
        &writes,
        dim,
        size,
        bounds,
        |ctx| {
            let Some(([o, s, w], at)) = descs else {
                return ffi::HMR_OK;
            };
            // The 1-D index: its walk along `dim`.
            let mut i = w;
            i.ndim = 1;
            i.sizes[0] = w.sizes[at];
            i.strides[0] = w.strides[at];
            // SAFETY: the descriptions lie inside device memory of this device; the positions were
            // checked in the same critical section.
            unsafe {
                ffi::hmr_index_select(
                    ctx,
                    &o,
                    &s,
                    &i,
                    at as i32,
                    (bounds == Bounds::AllowNegative) as i32,
                )
            }
        },
    );
}

/// See `cpu::gather`.
#[track_caller]
pub(crate) fn gather(
    out: &TensorData,
    src: &TensorData,
    dim: usize,
    index: &TensorData,
    bounds: Bounds,
) {
    let size = src.layout.shape[dim];
    let shape = out.layout.shape.clone();
    let descs = if shape.num_elements() > 0 {
        Some(expect(around("gather", [out, src, index], &shape, dim)))
    } else {
        None
    };
    let reads = [
        BufferAccess::from_tensor("gather", src),
        BufferAccess::from_tensor("gather", index),
    ];
    let writes = [BufferAccess::from_tensor("gather", out)];
    run_checked(
        "gather",
        out,
        index,
        &reads,
        &writes,
        dim,
        size,
        bounds,
        |ctx| {
            let Some(([o, s, i], at)) = descs else {
                return ffi::HMR_OK;
            };
            // SAFETY: as in `index_select`.
            unsafe { ffi::hmr_gather(ctx, &o, &s, &i, at as i32) }
        },
    );
}

/// See `cpu::index_overwrite`.
#[track_caller]
pub(crate) fn index_overwrite(out: &TensorData, dim: usize, index: &TensorData, src: &TensorData) {
    let shape = src.layout.shape.clone();
    if shape.num_elements() == 0 {
        return;
    }
    assert!(
        index.layout.is_contiguous() && index.dtype == DType::I64,
        "internal error: index_overwrite with positions that aren't contiguous I64"
    );
    let size = out.layout.shape[dim];
    let ([s, mut o], at) = expect(around("index_overwrite", [src, out], &shape, dim));
    o.sizes[at] = size as i64;
    // One dimension even for a single position, as the kernel expects.
    let m = index.layout.num_elements();
    let [p] = expect(descs_with_dims(
        "index_overwrite",
        [index],
        [index.layout.offset as i64],
        &[(m, [1])],
    ));
    let mut bytes = 0;
    // SAFETY: a valid output location.
    expect(call(unsafe {
        ffi::hmr_index_overwrite_workspace(size as i64, &mut bytes)
    }));
    let ws = workspace(bytes, out.device());
    let (ptr, len) = raw("index_overwrite", &ws);
    let reads = [
        BufferAccess::from_tensor("index_overwrite", src),
        BufferAccess::from_tensor("index_overwrite", index),
    ];
    let writes = [BufferAccess::from_tensor("index_overwrite", out)];
    expect(run_opaque(device_index(out), &reads, &writes, &[], |ctx| {
        // SAFETY: the descriptions and the workspace lie inside device memory of this device;
        // the positions are valid (`Bounds::Valid`).
        call(unsafe { ffi::hmr_index_overwrite(ctx.raw(), &o, &s, &p, at as i32, ptr, len) })
    }));
}

/// See `cpu::index_add`.
#[track_caller]
pub(crate) fn index_add(
    out: &TensorData,
    dim: usize,
    index: &TensorData,
    src: &TensorData,
    bounds: Bounds,
) {
    let size = out.layout.shape[dim];
    let m = index.layout.num_elements();
    let shape = out.layout.shape.clone();
    let work = src.layout.num_elements() > 0;
    let descs = if work {
        let ([o, mut s], at) = expect(around("index_add", [out, src], &shape, dim));
        s.sizes[at] = m as i64;
        Some(([o, s], at))
    } else {
        None
    };
    let index_desc = if work {
        expect(flat_desc("index_add", index))
    } else {
        None
    };
    let mut bytes = 0;
    if work {
        // SAFETY: a valid output location.
        expect(call(unsafe {
            ffi::hmr_index_add_workspace(m as i64, size as i64, &mut bytes)
        }));
    }
    let ws = workspace(bytes, out.device());
    let (ptr, len) = raw("index_add", &ws);
    let reads = [
        BufferAccess::from_tensor("index_add", out),
        BufferAccess::from_tensor("index_add", src),
        BufferAccess::from_tensor("index_add", index),
    ];
    let writes = [BufferAccess::from_tensor("index_add", out)];
    run_checked(
        "index_add",
        out,
        index,
        &reads,
        &writes,
        dim,
        size,
        bounds,
        |ctx| {
            let (Some(([o, s], at)), Some(i)) = (descs, index_desc) else {
                return ffi::HMR_OK;
            };
            // SAFETY: the descriptions and the workspace lie inside device memory of this device;
            // the positions were checked in the same critical section.
            unsafe { ffi::hmr_index_add(ctx, &o, &s, &i, at as i32, ptr, len) }
        },
    );
}

/// See `cpu::scatter_add`.
#[track_caller]
pub(crate) fn scatter_add(
    out: &TensorData,
    dim: usize,
    index: &TensorData,
    src: &TensorData,
    bounds: Bounds,
) {
    let size = out.layout.shape[dim];
    let shape = index.layout.shape.clone();
    let n = shape.num_elements();
    let descs = if n > 0 {
        let ([i, mut o, s], at) = expect(around("scatter_add", [index, out, src], &shape, dim));
        o.sizes[at] = size as i64;
        Some(([i, o, s], at))
    } else {
        None
    };
    let mut bytes = 0;
    // SAFETY: a valid output location.
    expect(call(unsafe {
        ffi::hmr_scatter_add_workspace(n as i64, &mut bytes)
    }));
    let ws = workspace(bytes, out.device());
    let (ptr, len) = raw("scatter_add", &ws);
    let reads = [
        BufferAccess::from_tensor("scatter_add", out),
        BufferAccess::from_tensor("scatter_add", src),
        BufferAccess::from_tensor("scatter_add", index),
    ];
    let writes = [BufferAccess::from_tensor("scatter_add", out)];
    run_checked(
        "scatter_add",
        out,
        index,
        &reads,
        &writes,
        dim,
        size,
        bounds,
        |ctx| {
            let Some(([i, o, s], at)) = descs else {
                return ffi::HMR_OK;
            };
            // SAFETY: as in `index_add`.
            unsafe { ffi::hmr_scatter_add(ctx, &o, &s, &i, at as i32, ptr, len) }
        },
    );
}

/// The two ways of `max_pool2d_backward`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolPath {
    /// Each input position gathers the gradient of the windows that cover it.
    Gather,
    /// The gradient is sorted by target and added, for indices outside their windows.
    Sort,
}

#[cfg(test)]
thread_local! {
    /// The path the tests force on `max_pool2d_backward` (`None`: chosen by the check).
    pub(super) static FORCE_POOL_PATH: std::cell::Cell<Option<PoolPath>> =
        const { std::cell::Cell::new(None) };
    /// The path the last `max_pool2d_backward` of this thread took.
    pub(super) static LAST_POOL_PATH: std::cell::Cell<Option<PoolPath>> =
        const { std::cell::Cell::new(None) };
}

/// The path of `max_pool2d_backward` when the check found the indices inside their windows
/// (`in_windows`) or not, unless a test forces one.
fn pool_path(in_windows: bool) -> PoolPath {
    let path = if in_windows {
        PoolPath::Gather
    } else {
        PoolPath::Sort
    };
    #[cfg(test)]
    let path = FORCE_POOL_PATH.get().unwrap_or(path);
    #[cfg(test)]
    LAST_POOL_PATH.set(Some(path));
    path
}

/// See `cpu::max_pool2d_backward`; `g` is the geometry of the forward pass. One kernel checks the
/// indices, read back once: one outside the plane fails as on the CPU. If each lies in the window
/// of `g` that selects it, as the forward pass gives them, each element of `out` gathers the
/// gradient of the windows that cover it (at most the kernel's size of them, review round 135,
/// R159), in the CPU's order, and every element is written.
/// Otherwise (only internal callers can give such indices: the saved ones are protected by their
/// version) `out` is zeroed and the gradient, sorted by target, added into it. Both give the
/// CPU's bits.
#[track_caller]
pub(crate) fn max_pool2d_backward(
    out: &TensorData,
    grad: &TensorData,
    indices: &TensorData,
    g: &Pool2d,
    forward_indices: Option<(usize, u64)>,
) {
    let n = grad.layout.num_elements();
    if n == 0 {
        return;
    }
    assert!(
        out.layout.is_contiguous(),
        "internal error: max_pool2d_backward into a strided tensor"
    );
    let nd = out.layout.shape.len();
    let [height, width] = [out.layout.shape[nd - 2], out.layout.shape[nd - 1]];
    let size = height * width;
    let [o, gr, i] = expect(full_desc("max_pool2d_backward", out).and_then(|o| {
        Ok([
            o,
            full_desc("max_pool2d_backward", grad)?,
            full_desc("max_pool2d_backward", indices)?,
        ])
    }));
    let geometry = super::pool::geometry_words(g);
    let device = out.device();
    let reads = [
        BufferAccess::from_tensor("max_pool2d_backward", grad),
        BufferAccess::from_tensor("max_pool2d_backward", indices),
    ];
    let writes = [BufferAccess::from_tensor("max_pool2d_backward", out)];
    let identity = std::sync::Arc::as_ptr(&indices.storage) as usize;
    let fast_provenance = forward_indices == Some((identity, indices.storage.version()))
        && pool_path(true) == PoolPath::Gather;
    if fast_provenance {
        let done = expect(run_opaque(device_index(out), &reads, &writes, &[], |ctx| {
            // Re-verify provenance under `RocmExec` so no concurrent write could race it.
            if forward_indices == Some((identity, indices.storage.version())) {
                // SAFETY: the descriptions lie inside device memory of this device. Provenance
                // guarantees all indices lie inside their forward pooling windows.
                call(unsafe {
                    ffi::hmr_max_pool2d_gather_backward(ctx.raw(), &o, &gr, &i, geometry.as_ptr())
                })?;
                Ok(true)
            } else {
                Ok(false)
            }
        }));
        if done {
            return;
        }
    }
    let result = expect(run_immediate(
        device_index(out),
        &reads,
        &writes,
        |ctx| -> Result<_, Failure> {
            let gather = || {
                // SAFETY: the descriptions lie inside device memory of this device. The check
                // below establishes their bounds under this lock.
                call(unsafe {
                    ffi::hmr_max_pool2d_gather_backward(ctx.raw(), &o, &gr, &i, geometry.as_ptr())
                })
            };
            // Three words: the first index outside the plane, its value, and the window flag.
            let slots = match Tensor::try_uninit_on(Shape::new(&[3]), DType::I64, device) {
                Ok(slots) => slots,
                Err(e) => return Ok(Err(Rejected::Memory(e))),
            };
            let slot: *mut u64 = first_element("max_pool2d_backward", &slots.data());
            // SAFETY: the description lies inside device memory of this device; `slot` is three
            // words of the status buffer.
            call(unsafe {
                ffi::hmr_max_pool2d_check(
                    ctx.raw(),
                    &i,
                    height as i64,
                    width as i64,
                    geometry.as_ptr(),
                    slot,
                )
            })?;
            let mut words = [0u8; 24];
            ctx.copy_to_host(&mut words, slot.cast())?;
            let word = |k: usize| {
                let mut w = [0u8; 8];
                w.copy_from_slice(&words[8 * k..8 * k + 8]);
                u64::from_ne_bytes(w)
            };
            if word(0) != u64::MAX {
                return Ok(Err(Rejected::Index(word(1) as i64)));
            }
            match pool_path(word(2) == 0) {
                PoolPath::Gather => gather()?,
                PoolPath::Sort => {
                    // Only this path needs the workspace, a few words per gradient element.
                    let mut bytes = 0;
                    // SAFETY: a valid output location.
                    call(unsafe { ffi::hmr_max_pool2d_backward_workspace(n as i64, &mut bytes) })?;
                    let shape = Shape::new(&[bytes as usize]);
                    let ws = match Tensor::try_uninit_on(shape, DType::U8, device) {
                        Ok(w) => Some(w),
                        Err(e) => return Ok(Err(Rejected::Memory(e))),
                    };
                    let (ptr, len) = raw("max_pool2d_backward", &ws);
                    // The sums start from zero; new outputs aren't zeroed (`Tensor::uninit_on`).
                    let target: *mut u8 = first_element("max_pool2d_backward", out);
                    ctx.memset(
                        target,
                        0,
                        out.layout.num_elements() * out.dtype.size_in_bytes(),
                    )?;
                    // SAFETY: as above; the indices were checked to lie in the plane.
                    call(unsafe {
                        ffi::hmr_max_pool2d_backward(ctx.raw(), &o, &gr, &i, ptr, len)
                    })?;
                }
            }
            Ok(Ok(()))
        },
    ));
    match result {
        Ok(()) => {}
        Err(Rejected::Index(index)) => {
            panic!("max_pool2d index {index} is outside a plane of {size} elements")
        }
        Err(Rejected::Memory(e)) => e.raise(),
    }
}

/// Why `max_pool2d_backward` stopped: an index outside the plane, or no memory for the sort.
enum Rejected {
    Index(i64),
    Memory(crate::storage::AllocError),
}

/// See `cpu::mask_coordinates`: counts the true elements, reads their number back, then
/// allocates and writes the coordinates, all in one critical section, so that both passes see
/// the same mask.
#[track_caller]
pub(crate) fn mask_coordinates(mask: &TensorData) -> Vec<TensorData> {
    let nd = mask.layout.shape.len();
    let n = mask.layout.num_elements();
    let device = mask.device();
    if n == 0 {
        let mut coords = vec![];
        for _ in 0..nd {
            coords.push(Tensor::uninit_on(Shape::new(&[0]), DType::I64, device).data());
        }
        return coords;
    }
    let desc = expect(full_desc("mask_coordinates", mask));
    let (mut bytes, mut total_word) = (0, 0);
    // SAFETY: valid output locations.
    expect(call(unsafe {
        ffi::hmr_mask_workspace(n as i64, &mut bytes, &mut total_word)
    }));
    let ws = workspace(bytes, device);
    let (ptr, len) = raw("mask_coordinates", &ws);
    let reads = [BufferAccess::from_tensor("mask_coordinates", mask)];
    let result = run_immediate(
        device_index(mask),
        &reads,
        &[],
        |ctx| -> Result<_, Failure> {
            // SAFETY: the description and the workspace lie inside device memory of this device.
            call(unsafe { ffi::hmr_mask_count(ctx.raw(), &desc, ptr, len) })?;
            let mut word = [0u8; 8];
            // SAFETY: word `total_word` lies inside the workspace.
            let total = unsafe { ptr.cast::<u64>().add(total_word as usize) };
            ctx.copy_to_host(&mut word, total.cast())?;
            let count = u64::from_ne_bytes(word) as usize;
            let coords = match Tensor::try_uninit_on(Shape::new(&[nd, count]), DType::I64, device) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let out = coords.data();
            let [o] = descs_with_dims(
                "mask_coordinates",
                [&out],
                [out.layout.offset as i64],
                &[(nd, [count as i64]), (count, [1])],
            )?;
            // SAFETY: as above; `out` is new device memory of this device.
            call(unsafe { ffi::hmr_mask_coordinates(ctx.raw(), &desc, ptr, len, &o) })?;
            Ok(Ok((coords, count)))
        },
    );
    let (coords, count) = match expect(result) {
        Ok(c) => c,
        Err(e) => e.raise(),
    };
    debug_assert_eq!(coords.shape(), [nd, count]);
    (0..nd).map(|d| coords.select(0, d as i64).data()).collect()
}

/// See `backend::index_positions`: the indices are checked and, without a position out of
/// range, `out` written, in one critical section.
#[track_caller]
pub(crate) fn index_positions(
    out: Option<&TensorData>,
    coords: &[Option<TensorData>],
    sizes: &[usize],
) -> Option<(usize, i64)> {
    let first = out
        .or(coords.iter().flatten().next())
        .expect("a tensor on the device");
    // Loops, not closures, around the calls that may panic: a closure would hide the caller's
    // location.
    let mut checks: Vec<Option<Check>> = vec![];
    for (c, &size) in coords.iter().zip(sizes) {
        let n = size as i64;
        checks.push(match c {
            Some(c) => expect(Check::new("index_positions", c, -n, n, None)),
            None => None,
        });
    }
    // The positions: one pass per index over the broadcast shape.
    let strides = crate::shape::contiguous_strides(sizes);
    let mut passes: Vec<([ffi::hmr_tensor_desc; 2], i64, i64)> = vec![];
    if let Some(o) = out
        && o.layout.num_elements() > 0
    {
        for (k, c) in coords.iter().enumerate() {
            let c = c.as_ref().expect("indices with values");
            let walked = c.expand_to(&o.layout.shape);
            let d = expect(super::copy::descs("index_positions", [o, &walked]))
                .expect("a nonempty shape");
            passes.push((d, sizes[k] as i64, strides[k] as i64));
        }
    }
    let slots = status(coords.len(), first.device());
    let mut reads = Vec::with_capacity(coords.len());
    for c in coords.iter().flatten() {
        reads.push(BufferAccess::from_tensor("index_positions", c));
    }
    let mut writes = Vec::with_capacity(1);
    if let Some(o) = out {
        writes.push(BufferAccess::from_tensor("index_positions", o));
    }
    let result = expect(checked(
        "index_positions",
        first,
        &reads,
        &writes,
        &slots,
        &checks,
        |ctx| {
            for (k, ([o, c], size, stride)) in passes.iter().enumerate() {
                // SAFETY: the descriptions lie inside device memory of this device; the coordinates
                // were checked in the same critical section.
                call(unsafe {
                    ffi::hmr_index_positions(ctx.raw(), o, c, *size, *stride, (k == 0) as i32)
                })?;
            }
            Ok(())
        },
    ));
    result.err()
}

/// See `cpu::out_of_range`.
#[track_caller]
pub(crate) fn out_of_range(
    index: &TensorData,
    low: i64,
    high: i64,
    exempt: Option<i64>,
) -> Option<i64> {
    let check = expect(Check::new("out_of_range", index, low, high, exempt));
    let slots = status(1, index.device());
    let reads = [BufferAccess::from_tensor("out_of_range", index)];
    expect(checked(
        "out_of_range",
        index,
        &reads,
        &[],
        &slots,
        &[check],
        |_| Ok(()),
    ))
    .err()
    .map(|(_, v)| v)
}
