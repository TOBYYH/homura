//! The registry of ROCm device contexts and their execution locks.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::queue::DeviceQueue;
use super::{Failure, call, check_index, device_count, expect, ffi};
use crate::backend::locks::{self, Held, Rank};

/// A device's execution context: its stream and lazy execution queue, created on first use and
/// kept until the process exits (destroying it at exit could race with the HIP runtime's own
/// teardown, so the registry is never dropped).
#[derive(Debug)]
pub(crate) struct Context {
    index: u32,
    raw: ffi::hmr_context_t,
    /// The first permanent asynchronous failure observed on this device, if any. Once set, every
    /// subsequent operation on this device fails with the same message.
    failed: OnceLock<String>,
    /// Serializes queue mutations and submissions to the stream (Rank::RocmExec).
    queue: Mutex<DeviceQueue>,
}

// SAFETY: the context holds a device index, a HIP stream (which HIP lets any thread use), and a
// small-upload staging ring mutated only by `hmr_copy_from_host`, which callers serialize with
// `exec`.
unsafe impl Send for Context {}
// SAFETY: see above.
unsafe impl Sync for Context {}

#[allow(dead_code)]
impl Context {
    /// Waits until all work queued on the stream has finished.
    #[cfg(test)]
    #[track_caller]
    pub fn synchronize(&self) {
        expect(self.try_synchronize());
    }

    /// Like [`synchronize`](Context::synchronize), reporting a failure instead of panicking.
    pub fn try_synchronize(&self) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context.
        call(unsafe { ffi::hmr_context_synchronize(self.raw) })
    }

    /// Queues setting `nbytes` of device memory at `ptr` to the byte `value` on the stream.
    /// Call it inside the device's execution lock.
    pub(super) fn memset(&self, ptr: *mut u8, value: u8, nbytes: usize) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context, and the caller passes device memory of this device
        // that the bytes fit in.
        call(unsafe { ffi::hmr_memset(self.raw, ptr.cast(), value, nbytes as u64) })
    }

    /// Copies `dst.len()` bytes of device memory at `src` into `dst`, after the work queued
    /// before, and returns when they are there.
    pub(super) fn copy_to_host(&self, dst: &mut [u8], src: *const u8) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context; `src` holds `dst.len()` bytes of this device.
        call(unsafe {
            ffi::hmr_copy_to_host(
                self.raw,
                dst.as_mut_ptr().cast(),
                src.cast(),
                dst.len() as u64,
            )
        })
    }

    /// Copies `src` into device memory at `dst` in stream order. The source is released when
    /// this returns. Small copies can still be in flight. Call inside the device's execution lock.
    pub(super) fn copy_from_host(&self, dst: *mut u8, src: &[u8]) -> Result<(), Failure> {
        debug_assert!(
            holds_exec(self.index),
            "internal error: copy_from_host called without the execution lock of rocm:{}",
            self.index
        );
        // SAFETY: `raw` is a live context serialized by `exec`; `dst` holds `src.len()` bytes of
        // this device.
        call(unsafe {
            ffi::hmr_copy_from_host(self.raw, dst.cast(), src.as_ptr().cast(), src.len() as u64)
        })
    }

    /// Queues `hmr_copy` (a strided copy with conversion). Call it inside the device's execution
    /// lock, with descriptions of this device's memory.
    pub(super) fn copy(
        &self,
        dst: &ffi::hmr_tensor_desc,
        src: &ffi::hmr_tensor_desc,
    ) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context; the descriptions lie inside device memory of this
        // device, and `dst`'s elements are distinct and don't partially overlap `src`'s.
        call(unsafe { ffi::hmr_copy(self.raw, dst, src) })
    }

    /// Queues `hmr_fill`. Call it inside the device's execution lock.
    pub(super) fn fill(&self, dst: &ffi::hmr_tensor_desc, bits: u64) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context; the description lies inside device memory of this
        // device, with distinct elements.
        call(unsafe { ffi::hmr_fill(self.raw, dst, bits) })
    }

    /// Queues copying `nbytes` from `src` to `dst`, device memory of this device that doesn't
    /// overlap. Call it inside the device's execution lock.
    pub(super) fn copy_device(
        &self,
        dst: *mut u8,
        src: *const u8,
        nbytes: usize,
    ) -> Result<(), Failure> {
        // SAFETY: `raw` is a live context; both ranges are device memory of this device.
        call(unsafe { ffi::hmr_copy_device(self.raw, dst.cast(), src.cast(), nbytes as u64) })
    }

    /// The library's handle, for the kernel wrappers that call the library themselves. Calls
    /// that queue work on the stream belong inside the device's execution lock.
    pub(super) fn raw(&self) -> ffi::hmr_context_t {
        self.raw
    }

    pub(crate) fn index(&self) -> u32 {
        self.index
    }

    /// Returns the permanent device failure message if a deferred compilation or submission on
    /// this device has failed.
    pub(crate) fn failed_message(&self) -> Option<&str> {
        self.failed.get().map(String::as_str)
    }

    /// Records the first permanent device failure; later calls keep the original error.
    pub(crate) fn record_permanent_failure(&self, message: String) -> &str {
        self.failed.get_or_init(|| message).as_str()
    }

    /// Panics if this device has entered the permanent failed state.
    #[track_caller]
    pub(crate) fn check_failed(&self) {
        if let Some(msg) = self.failed_message() {
            panic!("{msg}");
        }
    }
}

impl Drop for Context {
    /// Destroys the stream. Contexts in the registry live until the process exits (statics are
    /// never dropped), so this only runs for contexts that tests create outside it.
    fn drop(&mut self) {
        // SAFETY: `raw` is a live context, and nothing uses it after this.
        let _ = call(unsafe { ffi::hmr_context_destroy(self.raw) });
    }
}

type Slot = Mutex<Option<Arc<Context>>>;

struct RegistrySlot {
    ready: OnceLock<Arc<Context>>,
    init: Slot,
}

fn registry() -> &'static [RegistrySlot] {
    static SLOTS: OnceLock<Vec<RegistrySlot>> = OnceLock::new();
    SLOTS.get_or_init(|| {
        (0..device_count())
            .map(|_| RegistrySlot {
                ready: OnceLock::new(),
                init: Mutex::new(None),
            })
            .collect()
    })
}

/// Returns a static reference to `rocm:index`'s context without locking or cloning `Arc` once
/// initialized (hot path of the lazy queue coordinator).
#[track_caller]
pub(crate) fn try_context_ref(index: u32) -> Result<&'static Context, Failure> {
    let slot = &registry()[index as usize];
    if let Some(ctx) = slot.ready.get() {
        return Ok(ctx);
    }
    let ctx = get_or_create(&slot.init, index)?;
    let _ = slot.ready.set(ctx);
    Ok(slot.ready.get().unwrap())
}

/// Static reference to `rocm:index`'s context.
#[track_caller]
pub(crate) fn context_ref(index: u32) -> &'static Context {
    check_index(index);
    expect(try_context_ref(index))
}

/// The context of `rocm:index`, which exists, created on first use. A failed creation is not
/// cached: the next call tries again.
pub(crate) fn try_context(index: u32) -> Result<Arc<Context>, Failure> {
    let slot = &registry()[index as usize];
    if let Some(ctx) = slot.ready.get() {
        return Ok(Arc::clone(ctx));
    }
    let ctx = get_or_create(&slot.init, index)?;
    let _ = slot.ready.set(Arc::clone(&ctx));
    Ok(ctx)
}

fn get_or_create(slot: &Slot, index: u32) -> Result<Arc<Context>, Failure> {
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ctx) = &*slot {
        return Ok(ctx.clone());
    }
    let mut raw = std::ptr::null_mut();
    // SAFETY: `raw` is a valid output location.
    call(unsafe { ffi::hmr_context_create(index as i32, &mut raw) })?;
    // The context owns the stream from here on: on a failure below, dropping it destroys the
    // stream, and the error is returned rather than raised (review round 120, R142).
    let ctx = Arc::new(Context {
        index,
        raw,
        failed: OnceLock::new(),
        queue: Mutex::new(DeviceQueue::new()),
    });
    let arch = super::try_properties(index)?.arch;
    warn_if_untested(index, &arch);
    *slot = Some(ctx.clone());
    Ok(ctx)
}

/// The context of `rocm:index`.
///
/// # Panics
///
/// Panics if the device doesn't exist or its context can't be created.
#[cfg(test)]
#[track_caller]
pub(crate) fn context(index: u32) -> Arc<Context> {
    check_index(index);
    expect(try_context(index))
}

/// Warns once per process when a context is created on a GPU homura has only been compiled for.
fn warn_if_untested(index: u32, arch: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if arch != "gfx1201" && !WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "warning: homura has not been tested on {arch} GPUs (rocm:{index}); only gfx1201 is \
             supported"
        );
    }
}

thread_local! {
    /// Bitmask of devices (0..64) whose execution lock this thread holds (at most one, see `locks`).
    static HOLDS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn device_bit(index: u32) -> u64 {
    if index < 64 { 1u64 << index } else { 0 }
}

/// Initializes this thread's `HOLDS` TLS slot so that thread-exit guards registered afterward
/// are destroyed before `HOLDS` in normal LIFO teardown.
pub(super) fn touch_tls() {
    let _ = HOLDS.try_with(|_| {});
}

/// Whether the calling thread currently holds the execution lock of `rocm:index`.
/// Returns `false` if TLS has already been torn down during thread exit.
#[inline]
pub(super) fn holds_exec(index: u32) -> bool {
    let bit = device_bit(index);
    HOLDS
        .try_with(|cell| (cell.get() & bit) != 0)
        .unwrap_or(false)
}

/// Non-reentrant RAII guard holding `Rank::RocmExec(index)`, `ctx.queue`, and the thread-local
/// `HOLDS` entry. Used exclusively by the top-level coordinator in `queue.rs`.
pub(super) struct QueueGuard<'a> {
    bit: u64,
    guard: MutexGuard<'a, DeviceQueue>,
    _rank: Held,
}

impl QueueGuard<'_> {
    #[inline]
    pub(super) fn queue_mut(&mut self) -> &mut DeviceQueue {
        &mut self.guard
    }

    #[inline]
    pub(super) fn queue(&self) -> &DeviceQueue {
        &self.guard
    }
}

impl Drop for QueueGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let bit = self.bit;
        let _ = HOLDS.try_with(|cell| cell.set(cell.get() & !bit));
    }
}

/// Acquires `ctx`'s queue and execution lock non-reentrantly.
#[inline]
pub(super) fn lock_queue(ctx: &Context) -> QueueGuard<'_> {
    let index = ctx.index;
    debug_assert!(
        !holds_exec(index),
        "internal error: lock_queue called while already holding RocmExec({index})"
    );
    let rank = locks::acquire(Rank::RocmExec(index));
    let guard = ctx.queue.lock().unwrap_or_else(|e| e.into_inner());
    let bit = device_bit(index);
    let _ = HOLDS.try_with(|cell| cell.set(cell.get() | bit));
    QueueGuard {
        bit,
        guard,
        _rank: rank,
    }
}

/// Runs `f` while holding the execution lock of `rocm:index`. Reentrant per device; kept for
/// low-level tests and `allocate`'s stream memset. Coordinator paths use `lock_queue` directly.
///
/// # Panics
///
/// Panics if the device doesn't exist or its context can't be created, and in debug builds if
/// this thread holds a lock that comes after it in the lock order (`locks`).
#[track_caller]
pub(crate) fn exec<R>(index: u32, f: impl FnOnce() -> R) -> R {
    if holds_exec(index) {
        return f();
    }
    let ctx = context_ref(index);
    let _guard = lock_queue(ctx);
    f()
}

/// Creates a context in a slot of its own, outside the registry, for tests of the creation.
#[cfg(test)]
pub(super) fn create_in(slot: &Slot, index: u32) -> Result<Arc<Context>, Failure> {
    get_or_create(slot, index)
}

#[cfg(test)]
pub(super) type TestSlot = Slot;
