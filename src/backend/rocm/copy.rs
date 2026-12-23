//! Moving ROCm tensor data: copies and conversions on a device, fills, and the transfers between
//! a device and host memory.

use std::sync::Arc;

use super::fusion::PwInfo;
use super::ir::{BufferAccess, CompactDesc, ConcatPart, FusibleOp, InlineVec, OutputSlot};
use super::memory::{DeviceBuffer, ValueRange};
use super::queue::{record_fusible, run_immediate, run_opaque};
use super::{Failure, expect, ffi};
use crate::backend::cpu::dispatch_all;
use crate::dtype::sealed::Sealed;
use crate::storage::Storage;
use crate::tensor::TensorData;
use crate::{DType, Device, Element, Scalar, Shape};

/// The most dimensions of a kernel operand, after merging (`HMR_MAX_DIMS`, PyTorch's limit too).
pub(crate) const MAX_DIMS: usize = ffi::HMR_MAX_DIMS as usize;

pub(super) fn dtype_code(dtype: DType) -> i32 {
    match dtype {
        DType::Bool => ffi::HMR_BOOL,
        DType::U8 => ffi::HMR_U8,
        DType::I8 => ffi::HMR_I8,
        DType::I16 => ffi::HMR_I16,
        DType::I32 => ffi::HMR_I32,
        DType::I64 => ffi::HMR_I64,
        DType::F16 => ffi::HMR_F16,
        DType::BF16 => ffi::HMR_BF16,
        DType::F32 => ffi::HMR_F32,
        DType::F64 => ffi::HMR_F64,
    }
}

/// `shape` and the strides of each operand with the dimensions merged as the CPU's `Plan` merges
/// them: size-1 dimensions dropped, and neighbours that are contiguous with each other in every
/// operand joined. `None` for an empty shape. Operands with the same strides merge to one
/// dimension when they are contiguous.
#[track_caller]
pub(crate) fn merge_dims<const N: usize>(
    shape: &[usize],
    strides: [&[usize]; N],
) -> Option<Vec<(usize, [usize; N])>> {
    if shape.contains(&0) {
        return None;
    }
    let mut dims: Vec<(usize, [usize; N])> = Vec::with_capacity(shape.len());
    for (i, &size) in shape.iter().enumerate() {
        if size == 1 {
            continue;
        }
        let st: [usize; N] = std::array::from_fn(|k| strides[k][i]);
        if let Some(outer) = dims.last_mut()
            && (0..N).all(|k| st[k].checked_mul(size) == Some(outer.1[k]))
        {
            outer.0 *= size;
            outer.1 = st;
            continue;
        }
        dims.push((size, st));
    }
    Some(dims)
}

/// The kernel descriptions of `operands`, which have the same shape and live on one device, or
/// `None` if they have no elements. Fails with `HMR_INVALID` if more than [`MAX_DIMS`]
/// dimensions remain after merging (the CPU has no limit): the caller reports it where the
/// user's call site is known, like the device's failures.
///
/// # Panics
///
/// Panics (an internal error) for storage without device memory.
#[track_caller]
pub(super) fn descs<const N: usize>(
    kernel: &str,
    operands: [&TensorData; N],
) -> Result<Option<[ffi::hmr_tensor_desc; N]>, Failure> {
    let shape = &operands[0].layout.shape;
    let offsets = operands.map(|d| d.layout.offset as i64);
    // Contiguous operands, the common case, merge to one dimension without the general walk (and
    // its allocation).
    if operands.iter().all(|d| d.layout.is_contiguous()) {
        return match operands[0].layout.num_elements() {
            0 => Ok(None),
            1 => descs_with_dims(kernel, operands, offsets, &[]).map(Some),
            n => descs_with_dims(kernel, operands, offsets, &[(n, [1; N])]).map(Some),
        };
    }
    let strides: [&[usize]; N] = std::array::from_fn(|k| &operands[k].layout.strides[..]);
    let Some(dims) = merge_dims(shape, strides) else {
        return Ok(None);
    };
    let dims: Vec<(usize, [i64; N])> = dims
        .into_iter()
        .map(|(size, st)| (size, st.map(|s| s as i64)))
        .collect();
    descs_with_dims(kernel, operands, offsets, &dims).map(Some)
}

/// The kernel descriptions of `operands` with the given element offsets and dimensions
/// (`(size, stride of each operand)`, outermost first). Fails like [`descs`] for more than
/// [`MAX_DIMS`] dimensions.
#[track_caller]
pub(super) fn descs_with_dims<const N: usize>(
    kernel: &str,
    operands: [&TensorData; N],
    offsets: [i64; N],
    dims: &[(usize, [i64; N])],
) -> Result<[ffi::hmr_tensor_desc; N], Failure> {
    if dims.len() > MAX_DIMS {
        return Err(Failure {
            status: ffi::HMR_INVALID,
            message: format!(
                "{kernel} on ROCm supports at most {MAX_DIMS} dimensions that can't be merged, \
                 got {}",
                dims.len()
            ),
            deferred: false,
        });
    }
    Ok(std::array::from_fn(|k| {
        let d = operands[k];
        // SAFETY: all-zero bytes are a valid description.
        let mut desc: ffi::hmr_tensor_desc = unsafe { std::mem::zeroed() };
        desc.data = buffer(kernel, d).ptr().cast();
        desc.offset = offsets[k];
        desc.dtype = dtype_code(d.dtype);
        desc.ndim = dims.len() as i32;
        for (j, (size, st)) in dims.iter().enumerate() {
            desc.sizes[j] = *size as i64;
            desc.strides[j] = st[k];
        }
        desc
    }))
}

/// The device memory of `data`'s storage.
///
/// # Panics
///
/// Panics (an internal error) for storage without device memory: the placeholders of the unit
/// tests (`storage::fake_rocm`), which reach kernels without being able to run them.
#[track_caller]
pub(super) fn buffer<'a>(kernel: &str, data: &'a TensorData) -> &'a super::DeviceBuffer {
    match data.storage.try_rocm_buffer() {
        Some(b) => b,
        None => panic!("internal error: {kernel} on ROCm storage without device memory"),
    }
}

/// Shared handle to `data`'s ROCm device buffer (keeps the block alive without touching
/// `Arc<Storage>`'s strong count).
#[track_caller]
pub(super) fn buffer_arc(kernel: &str, data: &TensorData) -> Arc<DeviceBuffer> {
    match data.storage.try_rocm_buffer_arc() {
        Some(b) => b,
        None => panic!("internal error: {kernel} on ROCm storage without device memory"),
    }
}

pub(super) fn device_index(data: &TensorData) -> u32 {
    match data.device() {
        Device::Rocm(i) => i,
        d => panic!("internal error: a ROCm kernel got a {d} tensor"),
    }
}

/// The address of the first element of a contiguous `data`, and its size in bytes.
#[track_caller]
fn contiguous_bytes(kernel: &str, data: &TensorData) -> (*mut u8, usize) {
    assert!(data.layout.is_contiguous());
    let size = data.dtype.size_in_bytes();
    let b = buffer(kernel, data);
    // SAFETY: the layout lies inside the storage, so its offset is inside the buffer.
    let ptr = unsafe { b.ptr().add(data.layout.offset * size) };
    (ptr, data.layout.num_elements() * size)
}

/// What `data`'s buffer holds once the contiguous `data` has the values of `bytes`: their range if
/// `data` is the whole buffer, else unknown.
fn uploaded_values(data: &TensorData, bytes: &[u8]) -> ValueRange {
    if covers_buffer(data) {
        ValueRange::of_bytes(bytes, data.dtype)
    } else {
        ValueRange::UNKNOWN
    }
}

/// Whether the elements of `data`, which are distinct, are its whole buffer.
fn covers_buffer(data: &TensorData) -> bool {
    data.layout.num_elements() * data.dtype.size_in_bytes() == data.storage.nbytes()
}

/// Writes host values into a contiguous ROCm tensor in stream order.
///
/// The failures of this and the other functions here are reported outside the closures of
/// `exec`, which don't pass `#[track_caller]` on (review round 124, R149).
#[track_caller]
pub(crate) fn write_host<T: Element>(dst: &TensorData, values: &[T]) {
    assert!(dst.layout.is_contiguous() && dst.layout.num_elements() == values.len());
    if values.is_empty() {
        return;
    }
    let (ptr, nbytes) = contiguous_bytes("write_host", dst);
    // SAFETY: `T` has no padding (it is a number or `bool`), so its bytes are initialized.
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), nbytes) };
    let writes = [BufferAccess::from_tensor("write_host", dst)];
    let values = uploaded_values(dst, bytes);
    expect(run_immediate(device_index(dst), &[], &writes, |ctx| {
        ctx.copy_from_host(ptr, bytes)?;
        writes[0].buf.set_values(values);
        Ok(())
    }));
}

/// The raw element bytes of a contiguous ROCm tensor.
#[track_caller]
pub(crate) fn read_bytes(src: &TensorData) -> Vec<u8> {
    let mut out = vec![0u8; src.layout.num_elements() * src.dtype.size_in_bytes()];
    if !out.is_empty() {
        read_into(src, &mut out);
    }
    out
}

/// Copies the bytes of a contiguous, nonempty ROCm tensor into `out`, which has their size.
#[track_caller]
fn read_into(src: &TensorData, out: &mut [u8]) {
    let (ptr, nbytes) = contiguous_bytes("read_host", src);
    assert_eq!(nbytes, out.len());
    let reads = [BufferAccess::from_tensor("read_host", src)];
    expect(run_immediate(device_index(src), &reads, &[], |ctx| {
        ctx.copy_to_host(out, ptr)
    }));
}

/// Every element in row-major order, converted to `T` on the host as the CPU's `read_host`
/// converts them.
#[track_caller]
pub(crate) fn read_host<T: Element>(src: &TensorData) -> Vec<T> {
    let n = src.layout.num_elements();
    if n == 0 {
        return vec![];
    }
    let contiguous;
    let src = if src.layout.is_contiguous() {
        src
    } else {
        contiguous = crate::ops::clone_data(src);
        &contiguous
    };
    let bytes = read_bytes(src);
    dispatch_all!(src.dtype, S => {
        let size = std::mem::size_of::<S>();
        (0..n)
            .map(|i| {
                // SAFETY: `bytes` holds `n` elements of `S` read from a tensor of that dtype;
                // `Bool` bytes are 0 or 1 (the invariant of `Bool` data).
                let v: S = unsafe { std::ptr::read_unaligned(bytes.as_ptr().add(i * size).cast()) };
                v.to_element::<T>()
            })
            .collect()
    })
}

/// Copies `src` into `dst` on the same device, broadcasting and converting the dtype as the CPU's
/// `copy` does, or returns why the device didn't queue the copy (nothing was written then).
#[track_caller]
pub(crate) fn try_copy(dst: &TensorData, src: &TensorData) -> Result<(), Failure> {
    try_copy_with_bump(dst, src, &[])
}

/// Like [`try_copy`], additionally applying `bumps` atomically with recording inside `RocmExec`.
#[track_caller]
pub(crate) fn try_copy_with_bump(
    dst: &TensorData,
    src: &TensorData,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    record_copy(dst, src, bumps, None)
}

/// [`try_copy`] into a `dst` that an elementwise operation reads expanded to `shape`. The copy
/// itself has `dst`'s shape, but its fusion layouts are those of the expanded views, so that it
/// can join the group of its reader (§24.13): a register of the reader's thread holds each
/// element, and `dst` is written only if something outside the group reads it.
#[track_caller]
pub(crate) fn try_copy_for(
    dst: &TensorData,
    src: &TensorData,
    shape: &Shape,
) -> Result<(), Failure> {
    record_copy(dst, src, &[], Some(shape))
}

#[track_caller]
fn record_copy(
    dst: &TensorData,
    src: &TensorData,
    bumps: &[(&Storage, usize)],
    read_as: Option<&Shape>,
) -> Result<(), Failure> {
    assert_eq!(
        dst.device(),
        src.device(),
        "internal error: copy between devices"
    );
    let src = src.expand_to(&dst.layout.shape);
    let Some([d, s]) = descs("copy", [dst, &src])? else {
        for &(st, count) in bumps {
            for _ in 0..count {
                st.bump_version();
            }
        }
        return Ok(());
    };
    let index = device_index(dst);
    let flat = |x: &ffi::hmr_tensor_desc| x.ndim == 0 || (x.ndim == 1 && x.strides[0] == 1);
    if dst.dtype == src.dtype && flat(&d) && flat(&s) {
        let size = dst.dtype.size_in_bytes();
        let n = dst.layout.num_elements() * size;
        // SAFETY: both offsets are inside their buffers (the layouts lie inside them).
        let (to, from) = unsafe {
            (
                d.data.cast::<u8>().add(d.offset as usize * size),
                s.data.cast::<u8>().add(s.offset as usize * size),
            )
        };
        let reads = [BufferAccess::from_tensor("copy", &src)];
        let writes = [BufferAccess::from_tensor("copy", dst)];
        let whole = covers_buffer(dst);
        run_opaque(index, &reads, &writes, bumps, |ctx| {
            ctx.copy_device(to, from, n)?;
            if whole {
                writes[0].buf.set_values(reads[0].buf.values());
            }
            Ok(())
        })
    } else {
        let mut reads = InlineVec::new();
        reads.push(BufferAccess::from_tensor("copy", &src));
        let mut writes = InlineVec::new();
        writes.push(BufferAccess::from_tensor("copy", dst));
        let mut outputs = InlineVec::new();
        outputs.push(OutputSlot::from_tensor("copy", dst));
        record_fusible(
            index,
            FusibleOp::CopyCast {
                dst: CompactDesc::from_ffi(&d),
                src: CompactDesc::from_ffi(&s),
                whole: covers_buffer(dst),
            },
            reads,
            writes,
            outputs,
            match read_as {
                Some(shape) => PwInfo::new("copy", &dst.expand_to(shape), &[&src.expand_to(shape)]),
                None => PwInfo::new("copy", dst, &[&src]),
            },
            bumps,
        )
    }
}

/// Writes `parts` one after another along `dim` into `out` (which has their shape except along
/// `dim`, where it has their total; no part is empty), or returns why the device didn't queue
/// it. With fusion on, up to [`MAX_CONCAT_PARTS`](super::fusion::MAX_CONCAT_PARTS) parts of
/// `out`'s dtype are one node, which may absorb the producers of its parts (§21.5); alone it
/// queues the copies [`try_copy`] would.
#[track_caller]
pub(crate) fn try_concat(
    out: &TensorData,
    parts: &[&TensorData],
    dim: usize,
) -> Result<(), Failure> {
    let slice = |start: usize, n: usize| {
        let mut d = out.clone();
        d.layout.offset = d.layout.offset_at(dim, start);
        d.layout.shape[dim] = n;
        d
    };
    // The entry is `concat` whichever path follows (the dispatch tests' fake storage stops here).
    let all = || std::iter::once(out).chain(parts.iter().copied());
    for t in all().filter(|t| t.layout.num_elements() > 0) {
        buffer("concat", t);
    }
    // An empty part (or output) takes the copies, which skip it.
    let pw = if parts.iter().all(|p| p.dtype == out.dtype)
        && all().all(|t| t.layout.num_elements() > 0)
    {
        PwInfo::new_concat(out, parts, dim)
    } else {
        None
    };
    let Some(pw) = pw else {
        let mut start = 0;
        for p in parts {
            let n = p.layout.shape[dim];
            try_copy(&slice(start, n), p)?;
            start += n;
        }
        return Ok(());
    };
    let flat = |x: &ffi::hmr_tensor_desc| x.ndim == 0 || (x.ndim == 1 && x.strides[0] == 1);
    let size = out.dtype.size_in_bytes();
    let mut copies = InlineVec::new();
    let mut reads = InlineVec::new();
    let mut start = 0;
    for p in parts {
        let n = p.layout.shape[dim];
        let dst = slice(start, n);
        let [d, s] = descs("concat", [&dst, p])?.expect("concat of an empty part");
        let memcpy = (flat(&d) && flat(&s)).then(|| {
            let bytes = dst.layout.num_elements() * size;
            (
                d.data as usize + d.offset as usize * size,
                s.data as usize + s.offset as usize * size,
                bytes,
            )
        });
        copies.push(ConcatPart {
            dst: CompactDesc::from_ffi(&d),
            src: CompactDesc::from_ffi(&s),
            memcpy,
        });
        reads.push(BufferAccess::from_tensor("concat", p));
        start += n;
    }
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("concat", out));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("concat", out));
    record_fusible(
        device_index(out),
        FusibleOp::Concat {
            parts: Box::new(copies),
        },
        reads,
        writes,
        outputs,
        Some(pw),
        &[],
    )
}

/// `value` converted to `dtype` as the CPU's `fill` converts it, its bytes in the low bytes of
/// the result (as `hmr_fill` and `hmr_binary_constant` read it).
#[track_caller]
pub(crate) fn scalar_bits(value: Scalar, dtype: DType) -> u64 {
    dispatch_all!(dtype, T => {
        let v = T::from_scalar(value);
        let mut bits = [0u8; 8];
        // SAFETY: `T` is at most 8 bytes and has no padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v as *const T).cast::<u8>(),
                bits.as_mut_ptr(),
                std::mem::size_of::<T>(),
            )
        };
        u64::from_le_bytes(bits)
    })
}

/// Sets every element of `dst` to `value`, converted as the CPU's `fill` converts it, or returns
/// why the device didn't queue the fill (nothing was written then).
#[track_caller]
pub(crate) fn try_fill(dst: &TensorData, value: Scalar) -> Result<(), Failure> {
    try_fill_with_bump(dst, value, &[])
}

/// Like [`try_fill`], additionally applying `bumps` atomically with recording inside `RocmExec`.
#[track_caller]
pub(crate) fn try_fill_with_bump(
    dst: &TensorData,
    value: Scalar,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    let Some([d]) = descs("fill", [dst])? else {
        for &(st, count) in bumps {
            for _ in 0..count {
                st.bump_version();
            }
        }
        return Ok(());
    };
    let bits = scalar_bits(value, dst.dtype);
    let reads = InlineVec::new();
    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("fill", dst));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("fill", dst));
    record_fusible(
        device_index(dst),
        FusibleOp::Fill {
            dst: CompactDesc::from_ffi(&d),
            bits,
        },
        reads,
        writes,
        outputs,
        PwInfo::new("fill", dst, &[]),
        bumps,
    )
}

/// Copies the contiguous CPU tensor `src` into the contiguous ROCm tensor `dst` of the same
/// dtype and number of elements, holding the execution lock of the CPU storage and then the
/// device's.
#[track_caller]
pub(crate) fn upload(dst: &TensorData, src: &TensorData) -> Result<(), super::Failure> {
    assert!(src.layout.is_contiguous() && src.device() == Device::Cpu);
    assert_eq!(
        (src.dtype, src.layout.num_elements()),
        (dst.dtype, dst.layout.num_elements())
    );
    if src.layout.num_elements() == 0 {
        return Ok(());
    }
    let (ptr, nbytes) = contiguous_bytes("upload", dst);
    let writes = [BufferAccess::from_tensor("upload", dst)];
    crate::backend::cpu::exec(&[crate::backend::cpu::Access::Read(src)], || {
        // SAFETY: `src` is contiguous with `nbytes` bytes from its offset, read inside its CPU
        // execution lock.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                src.storage
                    .cpu_ptr()
                    .add(src.layout.offset * src.dtype.size_in_bytes()),
                nbytes,
            )
        };
        let values = uploaded_values(dst, bytes);
        run_immediate(device_index(dst), &[], &writes, |ctx| {
            ctx.copy_from_host(ptr, bytes)?;
            writes[0].buf.set_values(values);
            Ok(())
        })
    })
}

/// Copies the contiguous ROCm tensor `src` into the contiguous CPU tensor `dst` of the same
/// dtype and number of elements, holding the execution lock of the CPU storage and then the
/// device's.
#[track_caller]
pub(crate) fn download(dst: &TensorData, src: &TensorData) -> Result<(), super::Failure> {
    assert!(dst.layout.is_contiguous() && dst.device() == Device::Cpu);
    assert_eq!(
        (src.dtype, src.layout.num_elements()),
        (dst.dtype, dst.layout.num_elements())
    );
    if src.layout.num_elements() == 0 {
        return Ok(());
    }
    let (ptr, nbytes) = contiguous_bytes("download", src);
    let reads = [BufferAccess::from_tensor("download", src)];
    crate::backend::cpu::exec(&[crate::backend::cpu::Access::Write(dst)], || {
        // SAFETY: `dst` is contiguous with `nbytes` bytes from its offset, written inside its CPU
        // execution lock (exclusive); nothing else holds a reference to them.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.storage
                    .cpu_ptr()
                    .add(dst.layout.offset * dst.dtype.size_in_bytes()),
                nbytes,
            )
        };
        run_immediate(device_index(src), &reads, &[], |ctx| {
            ctx.copy_to_host(bytes, ptr)
        })
    })
}
