//! Device memory: each ROCm device's caching allocator (`backend::caching`) over `hipMalloc`,
//! and the buffers it hands out.

use std::ffi::c_void;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::context::{Context, exec, holds_exec, try_context};
use super::{call, check_index, device_count, ffi, mem_get_info};
use crate::backend::caching::{CachingAllocator, MallocError, Memory, PoolError};
use crate::device::MemoryStats;
use crate::storage::AllocError;
use crate::{DType, Device};

/// The device memory of `rocm:index`.
struct Hip {
    index: u32,
}

impl Memory for Hip {
    fn malloc(&mut self, size: usize) -> Result<usize, MallocError> {
        #[cfg(test)]
        if take_injected_malloc_failure() {
            return Err(MallocError::OutOfMemory);
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid output location.
        match call(unsafe { ffi::hmr_malloc(self.index as i32, size as u64, &mut ptr) }) {
            Ok(()) => Ok(ptr as usize),
            Err(f) if f.status == ffi::HMR_OUT_OF_MEMORY => Err(MallocError::OutOfMemory),
            Err(f) => Err(MallocError::Failed(f.message)),
        }
    }

    fn free(&mut self, addr: usize) -> Result<(), String> {
        // SAFETY: `addr` came from `hmr_malloc` on this device, and no buffer uses it any more.
        call(unsafe { ffi::hmr_free(self.index as i32, addr as *mut c_void) })
            .map_err(|f| f.message)
    }

    fn synchronize(&mut self) -> Result<(), String> {
        // The allocator has memory, so the context exists: this only looks it up.
        try_context(self.index)
            .and_then(|ctx| ctx.try_synchronize())
            .map_err(|f| f.message)
    }
}

fn allocators() -> &'static [CachingAllocator<Hip>] {
    static ALLOCATORS: OnceLock<Vec<CachingAllocator<Hip>>> = OnceLock::new();
    ALLOCATORS.get_or_init(|| {
        (0..device_count() as u32)
            .map(|index| CachingAllocator::new(Hip { index }))
            .collect()
    })
}

/// Unique identity of a `DeviceBuffer` allocation, monotonic across the process so recycled
/// caching-allocator addresses can never alias in dependency tracking.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) struct BufferId(u64);

#[cfg(test)]
impl BufferId {
    /// An identity for the layouts of a test that has no buffers.
    pub(super) fn of_test(id: u64) -> BufferId {
        BufferId(id)
    }
}

fn next_buffer_id() -> BufferId {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    BufferId(NEXT.fetch_add(1, Ordering::Relaxed))
}

/// Bounds of the integers in a buffer, known to the host without reading them back: of the
/// negative values and of the others apart, so that a marker like the `-100` of ignored targets
/// doesn't hide the range of the classes. An empty side has its first bound above its second.
///
/// Uploads record the values they write (`copy::upload`, `copy::write_host`), copies on the device
/// and conversions between integer dtypes pass the record on, and every other write of the buffer
/// forgets it. The index checks (`index::checked`) skip the check on the device, and with it the
/// wait for the device, for an index whose record proves that it is in range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ValueRange {
    negative: (i64, i64),
    other: (i64, i64),
}

impl ValueRange {
    /// Any values: what is known of a buffer without a record.
    pub(super) const UNKNOWN: ValueRange = ValueRange {
        negative: (i64::MIN, -1),
        other: (0, i64::MAX),
    };

    /// The most bytes [`of_bytes`](ValueRange::of_bytes) looks at, which takes 0.1 to 0.2 ms: less
    /// than the check on the device that it saves, and that check also makes the host wait. Larger
    /// uploads are more often data than the indices of one step, and stay as fast as the copy.
    pub(super) const MAX_SCANNED: usize = 1 << 22;

    /// The range of the elements of `dtype` in `bytes`; unknown for dtypes other than integers, for
    /// more than [`MAX_SCANNED`](ValueRange::MAX_SCANNED) bytes, and with an I64 beyond the range
    /// of an I32, which is hardly an index.
    pub(super) fn of_bytes(bytes: &[u8], dtype: DType) -> ValueRange {
        // `$read` gives an element as a `$t`, and bits that are 0 if it is one.
        macro_rules! scan {
            ($t:ty, $size:expr, $read:expr) => {{
                // The extremes of the values, and those of the values as unsigned numbers, where
                // the negative ones are above the others: the largest negative value and the
                // smallest other one. With the sign bit flipped, signed comparisons give that
                // order.
                const SIGN: $t = <$t>::MIN;
                let (mut min, mut max) = (<$t>::MAX, <$t>::MIN);
                let (mut low, mut high) = (<$t>::MAX, <$t>::MIN);
                // Folds without branches on the values, of at most 32 bits, which the compiler
                // vectorizes for every x86-64: a scan takes the same time wherever the ignored
                // targets are. The second one, only for chunks with both signs, reads the cache.
                for chunk in bytes.chunks(8192) {
                    let values = || chunk.chunks_exact($size).map($read);
                    let (a, b, beyond) = values()
                        .fold((<$t>::MAX, <$t>::MIN, 0), |(a, b, beyond), (v, bits)| {
                            (a.min(v), b.max(v), beyond | bits)
                        });
                    if beyond != 0 {
                        return ValueRange::UNKNOWN;
                    }
                    (min, max) = (min.min(a), max.max(b));
                    let (l, h) = if (a as i64) < 0 && b as i64 >= 0 {
                        values().fold((<$t>::MAX, <$t>::MIN), |(l, h), (v, _)| {
                            (l.min(v ^ SIGN), h.max(v ^ SIGN))
                        })
                    } else {
                        (a ^ SIGN, b ^ SIGN)
                    };
                    (low, high) = (low.min(l), high.max(h));
                }
                let (min, max) = (min as i64, max as i64);
                const EMPTY: (i64, i64) = (1, 0);
                if min > max {
                    ValueRange {
                        negative: EMPTY,
                        other: EMPTY,
                    }
                } else if min >= 0 {
                    ValueRange {
                        negative: EMPTY,
                        other: (min, max),
                    }
                } else if max < 0 {
                    ValueRange {
                        negative: (min, max),
                        other: EMPTY,
                    }
                } else {
                    ValueRange {
                        negative: (min, (high ^ SIGN) as i64),
                        other: ((low ^ SIGN) as i64, max),
                    }
                }
            }};
        }
        if bytes.len() > ValueRange::MAX_SCANNED {
            return ValueRange::UNKNOWN;
        }
        match dtype {
            DType::U8 => scan!(u8, 1, |v: &[u8]| (v[0], 0)),
            DType::I8 => scan!(i8, 1, |v: &[u8]| (v[0] as i8, 0)),
            DType::I16 => scan!(i16, 2, |v: &[u8]| (
                i16::from_ne_bytes(v.try_into().unwrap()),
                0
            )),
            DType::I32 => scan!(i32, 4, |v: &[u8]| (
                i32::from_ne_bytes(v.try_into().unwrap()),
                0
            )),
            // As two halves (hosts with a ROCm GPU are little-endian): the upper one of an I32 only
            // repeats the sign of the lower one.
            DType::I64 => scan!(i32, 8, |v: &[u8]| {
                let half = |k: usize| i32::from_le_bytes(v[k..k + 4].try_into().unwrap());
                (half(0), half(4) ^ (half(0) >> 31))
            }),
            _ => ValueRange::UNKNOWN,
        }
    }

    /// Whether every value lies in `low..high` or is `exempt`.
    pub(super) fn within(&self, low: i64, high: i64, exempt: Option<i64>) -> bool {
        [self.negative, self.other]
            .iter()
            .all(|&(a, b)| a > b || (a >= low && b < high) || (a == b && exempt == Some(a)))
    }

    /// The range after converting the values to `dtype` (`HMR_*`): the same if the dtype holds them
    /// all, else unknown.
    pub(super) fn converted(self, dtype: i32) -> ValueRange {
        let (low, high) = match dtype {
            ffi::HMR_U8 => (0, u8::MAX as i64),
            ffi::HMR_I8 => (i8::MIN as i64, i8::MAX as i64),
            ffi::HMR_I16 => (i16::MIN as i64, i16::MAX as i64),
            ffi::HMR_I32 => (i32::MIN as i64, i32::MAX as i64),
            ffi::HMR_I64 => return self,
            _ => return ValueRange::UNKNOWN,
        };
        let holds = |(a, b): (i64, i64)| a > b || (a >= low && b <= high);
        if holds(self.negative) && holds(self.other) {
            self
        } else {
            ValueRange::UNKNOWN
        }
    }
}

/// The ROCm memory of a storage: a block of its device's caching allocator, filled as asked
/// when allocated and returned to the cache when dropped. The device pointer is only kept as a raw
/// pointer: no Rust reference to device memory is ever formed.
#[derive(Debug)]
pub(crate) struct DeviceBuffer {
    /// Monotonic identity of this buffer allocation.
    id: BufferId,
    /// The context whose stream uses the memory; it outlives the buffer.
    ctx: Arc<Context>,
    index: u32,
    /// Null for 0 bytes, which take no block.
    ptr: *mut u8,
    nbytes: usize,
    /// The block's rounded size, 0 without a block.
    size: usize,
    /// The [`ValueRange`] of the elements after all work recorded so far. Read and written only
    /// inside the device's execution lock, which orders the accesses like the work itself.
    values: [AtomicI64; 4],
}

// SAFETY: the buffer is a device address that any thread may use with HIP; its bytes are only
// accessed by work queued on the context's stream, inside the device's execution lock.
unsafe impl Send for DeviceBuffer {}
// SAFETY: see above.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub(crate) fn id(&self) -> BufferId {
        self.id
    }

    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// The device address; null for 0 bytes.
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// What is known of the integers in the buffer. Call it inside the device's execution lock.
    pub(super) fn values(&self) -> ValueRange {
        debug_assert!(
            holds_exec(self.index),
            "values() outside the execution lock"
        );
        let [a, b, c, d] = std::array::from_fn(|k| self.values[k].load(Ordering::Relaxed));
        ValueRange {
            negative: (a, b),
            other: (c, d),
        }
    }

    /// Records the range of the values that the work recorded last leaves in the whole buffer
    /// ([`ValueRange::UNKNOWN`] for work whose results the host doesn't know). Call it inside the
    /// device's execution lock.
    pub(super) fn set_values(&self, r: ValueRange) {
        debug_assert!(
            holds_exec(self.index),
            "set_values() outside the execution lock"
        );
        let parts = [r.negative.0, r.negative.1, r.other.0, r.other.1];
        for (slot, v) in self.values.iter().zip(parts) {
            slot.store(v, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub fn block_size(&self) -> usize {
        self.size
    }

    /// The context of the buffer's device, whose stream all work on the buffer is queued on.
    #[cfg(test)]
    pub fn context(&self) -> &Context {
        &self.ctx
    }
}

impl Drop for DeviceBuffer {
    /// Returns the block to the cache. Work that still uses it was queued on the stream before,
    /// and work that reuses it will be queued after.
    fn drop(&mut self) {
        if self.size > 0 {
            allocators()[self.index as usize].release(self.ptr as usize);
        }
    }
}

fn unknown_values() -> [AtomicI64; 4] {
    let ValueRange { negative, other } = ValueRange::UNKNOWN;
    [negative.0, negative.1, other.0, other.1].map(AtomicI64::new)
}

/// `nbytes` of memory on `rocm:index`, which exists, creating its context if needed: every byte
/// set to `fill`, or left as the block held them without it.
///
/// # Panics
///
/// Panics for failures other than running out of memory (when creating the context, allocating
/// or filling).
#[track_caller]
pub(crate) fn allocate(
    index: u32,
    nbytes: usize,
    fill: Option<u8>,
) -> Result<Arc<DeviceBuffer>, AllocError> {
    let out_of_memory = AllocError::OutOfMemory {
        device: Device::Rocm(index),
        requested: nbytes,
    };
    let ctx = match try_context(index) {
        Ok(ctx) => ctx,
        Err(f) if f.status == ffi::HMR_OUT_OF_MEMORY => return Err(out_of_memory),
        Err(f) => panic!("{}", f.message),
    };
    ctx.check_failed();
    let id = next_buffer_id();
    if nbytes == 0 {
        return Ok(Arc::new(DeviceBuffer {
            id,
            ctx,
            index,
            ptr: std::ptr::null_mut(),
            nbytes,
            size: 0,
            values: unknown_values(),
        }));
    }
    let block = match allocators()[index as usize].allocate(nbytes) {
        Ok(block) => block,
        Err(PoolError::OutOfMemory) => return Err(out_of_memory),
        Err(PoolError::Failed(m)) => panic!("{m}"),
    };
    let buffer = Arc::new(DeviceBuffer {
        id,
        ctx,
        index,
        ptr: block.addr as *mut u8,
        nbytes,
        size: block.size,
        values: unknown_values(),
    });
    let Some(value) = fill else {
        return Ok(buffer);
    };
    // The fill is queued before any work that uses the buffer, and after any that used the
    // block before (its previous `Arc<DeviceBuffer>` only dropped after all stream submissions
    // referencing it finished, so no pending IR node can reference this physical block).
    let filled = exec(index, || {
        if let Some(msg) = buffer.ctx.failed_message() {
            return Err(super::Failure {
                status: ffi::HMR_HIP_ERROR,
                message: msg.to_string(),
                deferred: true,
            });
        }
        #[cfg(test)]
        if take_injected_memset_failure() {
            return Err(super::Failure {
                status: ffi::HMR_OUT_OF_MEMORY,
                message: "hipMemsetAsync: out of memory (injected for testing)".into(),
                deferred: false,
            });
        }
        buffer.ctx.memset(buffer.ptr, value, nbytes)
    });
    match filled {
        Ok(()) => Ok(buffer),
        // Queuing the fill can need memory too. Dropping the buffer returns the block to the
        // cache (review round 122, R146).
        Err(f) if f.status == ffi::HMR_OUT_OF_MEMORY => Err(out_of_memory),
        Err(f) => panic!("{}", f.message),
    }
}

/// The statistics of `rocm:index`'s allocator, without creating its context.
#[track_caller]
pub(crate) fn memory_stats(index: u32) -> MemoryStats {
    check_index(index);
    allocators()[index as usize].counters().stats()
}

#[track_caller]
pub(crate) fn reset_peak_memory_stats(index: u32) {
    check_index(index);
    allocators()[index as usize].counters().reset_peak();
}

/// Frees the cached memory of `rocm:index` that no buffer uses.
#[track_caller]
pub(crate) fn empty_cache(index: u32) {
    check_index(index);
    match allocators()[index as usize].empty_cache() {
        Ok(()) => {}
        Err(PoolError::Failed(m)) => panic!("{m}"),
        Err(PoolError::OutOfMemory) => unreachable!("releasing memory doesn't allocate"),
    }
}

/// The panic message for a request of `requested` bytes that `rocm:index` refused, after its
/// cache was released, in the style of PyTorch's.
#[track_caller]
pub(crate) fn out_of_memory_message(index: u32, requested: usize) -> String {
    const MIB: f64 = (1u64 << 20) as f64;
    const GIB: f64 = (1u64 << 30) as f64;
    let info = mem_get_info(index);
    let stats = memory_stats(index);
    format!(
        "ROCm out of memory. Tried to allocate {:.2} MiB. rocm:{index} has a total capacity of \
         {:.2} GiB of which {:.2} MiB is free. Of the allocated memory {:.2} MiB is allocated by \
         homura, and {:.2} MiB is reserved but unallocated.",
        requested as f64 / MIB,
        info.total as f64 / GIB,
        info.free as f64 / MIB,
        stats.allocated as f64 / MIB,
        stats.reserved.saturating_sub(stats.allocated) as f64 / MIB,
    )
}

#[cfg(test)]
thread_local! {
    /// `hipMalloc` calls on this thread that report running out of memory without trying.
    static INJECTED_MALLOC_FAILURES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Fills of new buffers on this thread that report running out of memory without being
    /// queued.
    static INJECTED_MEMSET_FAILURES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Makes the next `n` segment allocations (`hipMalloc`) on this thread fail for lack of memory.
#[cfg(test)]
pub(super) fn inject_malloc_failures(n: u32) {
    INJECTED_MALLOC_FAILURES.set(n);
}

/// Makes the fill of the next `n` new buffers that are filled on this thread fail for lack of
/// memory.
#[cfg(test)]
pub(super) fn inject_memset_failures(n: u32) {
    INJECTED_MEMSET_FAILURES.set(n);
}

#[cfg(test)]
fn take(failures: &'static std::thread::LocalKey<std::cell::Cell<u32>>) -> bool {
    let n = failures.get();
    if n > 0 {
        failures.set(n - 1);
    }
    n > 0
}

#[cfg(test)]
fn take_injected_malloc_failure() -> bool {
    take(&INJECTED_MALLOC_FAILURES)
}

#[cfg(test)]
fn take_injected_memset_failure() -> bool {
    take(&INJECTED_MEMSET_FAILURES)
}
