//! Tests of the ROCm layer itself. They need a ROCm GPU.

use std::ffi::CString;
use std::mem::{align_of, offset_of, size_of};
use std::sync::{Arc, Barrier, Condvar, Mutex};

use super::context::{TestSlot, create_in};
use super::*;

#[test]
fn the_abi_matches_the_library() {
    // SAFETY: all-zero bytes are a valid `hmr_abi_info`.
    let mut abi: ffi::hmr_abi_info = unsafe { std::mem::zeroed() };
    // SAFETY: `abi` is a valid output location.
    unsafe { ffi::hmr_abi_check(&mut abi) };
    type P = ffi::hmr_device_properties;
    assert_eq!(abi.abi_info_size as usize, size_of::<ffi::hmr_abi_info>());
    assert_eq!(abi.properties_size as usize, size_of::<P>());
    assert_eq!(abi.properties_align as usize, align_of::<P>());
    let offsets = [
        offset_of!(P, name),
        offset_of!(P, arch),
        offset_of!(P, multiprocessor_count),
        offset_of!(P, warp_size),
        offset_of!(P, total_memory),
    ];
    assert_eq!(abi.properties_offsets.map(|o| o as usize), offsets);
    let statuses = [
        ffi::HMR_OK,
        ffi::HMR_OUT_OF_MEMORY,
        ffi::HMR_INVALID,
        ffi::HMR_HIP_ERROR,
        ffi::HMR_INTERNAL_ERROR,
    ];
    assert_eq!(abi.status_values, statuses);
    assert_eq!(
        (abi.name_len, abi.arch_len),
        (ffi::HMR_NAME_LEN, ffi::HMR_ARCH_LEN)
    );
    type D = ffi::hmr_tensor_desc;
    assert_eq!(abi.desc_size as usize, size_of::<D>());
    assert_eq!(abi.desc_align as usize, align_of::<D>());
    let offsets = [
        offset_of!(D, data),
        offset_of!(D, offset),
        offset_of!(D, dtype),
        offset_of!(D, ndim),
        offset_of!(D, sizes),
        offset_of!(D, strides),
    ];
    assert_eq!(abi.desc_offsets.map(|o| o as usize), offsets);
    // The dtype codes are homura's DType order.
    let codes: Vec<i32> = crate::DType::ALL.iter().map(|&d| d as i32).collect();
    assert_eq!(abi.dtype_values.to_vec(), codes);
    assert_eq!(abi.max_dims, ffi::HMR_MAX_DIMS);
    type G = ffi::hmr_gemm_desc;
    assert_eq!(abi.gemm_desc_size as usize, size_of::<G>());
    assert_eq!(abi.gemm_desc_align as usize, align_of::<G>());
    type C = ffi::hmr_conv_desc;
    assert_eq!(abi.conv_desc_size as usize, size_of::<C>());
    assert_eq!(abi.conv_desc_align as usize, align_of::<C>());
    type B = ffi::hmr_batch_norm_desc;
    assert_eq!(abi.batch_norm_desc_size as usize, size_of::<B>());
    assert_eq!(abi.batch_norm_desc_align as usize, align_of::<B>());
    type S = ffi::hmr_sgd_options;
    assert_eq!(abi.sgd_options_size as usize, size_of::<S>());
    assert_eq!(abi.sgd_options_align as usize, align_of::<S>());
    type A = ffi::hmr_adam_options;
    assert_eq!(abi.adam_options_size as usize, size_of::<A>());
    assert_eq!(abi.adam_options_align as usize, align_of::<A>());
}

#[test]
fn the_library_was_built_for_the_configured_architectures() {
    // SAFETY: a static NUL-terminated string.
    let archs = unsafe { CStr::from_ptr(ffi::hmr_built_archs()) };
    // The list `build.rs` compiled for, after trimming and removing duplicates, not the raw
    // `HOMURA_OFFLOAD_ARCH` (review round 118, R138).
    assert_eq!(archs.to_str().unwrap(), env!("HOMURA_ROCM_OFFLOAD_ARCHS"));
    if option_env!("HOMURA_OFFLOAD_ARCH").is_none() {
        assert_eq!(archs.to_str().unwrap(), "gfx1201");
    }
    // An expectation independent of `build.rs`, which tools/check_rocm_build.py sets for the
    // lists it builds with (review round 119, R141): read when the test runs, not compiled in.
    if let Ok(expected) = std::env::var("HOMURA_TEST_EXPECTED_ARCHS") {
        assert_eq!(archs.to_str().unwrap(), expected);
    }
}

#[test]
fn devices_and_their_properties() {
    let n = device_count();
    assert!(n >= 1, "these tests need a ROCm GPU");
    for i in 0..n as u32 {
        let p = properties(i);
        assert!(!p.name.is_empty());
        assert!(p.arch.starts_with("gfx12"), "{}", p.arch);
        assert!(!p.arch.contains(':'), "{}", p.arch);
        assert_eq!(p.warp_size, 32);
        assert!(p.compute_units > 0 && p.compute_units.is_multiple_of(2));
        let m = mem_get_info(i);
        assert_eq!(m.total, p.total_memory);
        assert!(0 < m.free && m.free <= m.total);
    }
}

#[test]
fn a_missing_device_is_an_error_with_a_message() {
    // SAFETY: all-zero bytes are a valid `hmr_device_properties`.
    let mut p: ffi::hmr_device_properties = unsafe { std::mem::zeroed() };
    // SAFETY: `p` is a valid output location.
    let f = call(unsafe { ffi::hmr_device_properties_get(99, &mut p) }).unwrap_err();
    assert_eq!(f.status, ffi::HMR_INVALID);
    let n = device_count();
    let s = if n == 1 { "" } else { "s" };
    assert_eq!(
        f.message,
        format!("rocm:99 is not available: {n} ROCm device{s} found")
    );
}

#[test]
fn error_messages_are_per_thread() {
    let barrier = Arc::new(Barrier::new(2));
    let threads: Vec<_> = ["first", "second"]
        .into_iter()
        .map(|text| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let message = CString::new(text).unwrap();
                // SAFETY: a NUL-terminated string.
                let status = unsafe { ffi::hmr_test_fail(message.as_ptr()) };
                // Both threads have failed before either reads its message.
                barrier.wait();
                let f = call(status).unwrap_err();
                assert_eq!((f.status, f.message.as_str()), (ffi::HMR_INVALID, text));
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}

fn current_device() -> i32 {
    let mut d = -1;
    // SAFETY: `d` is a valid output location.
    call(unsafe { ffi::hmr_test_current_device(&mut d) }).unwrap();
    d
}

#[test]
fn entry_points_leave_the_current_device_alone() {
    // A new thread works on its first call, whatever its current device.
    std::thread::spawn(|| {
        let before = current_device();
        synchronize(0);
        properties(0);
        mem_get_info(0);
        exec(0, || ());
        assert_eq!(current_device(), before);
    })
    .join()
    .unwrap();
    // With a single GPU there is no other device to switch to: the guard must not fail or
    // change anything either way.
    if device_count() > 1 {
        std::thread::spawn(|| {
            // SAFETY: plain HIP call.
            call(unsafe { ffi::hmr_test_set_current_device(1) }).unwrap();
            synchronize(0);
            mem_get_info(0);
            assert_eq!(current_device(), 1);
        })
        .join()
        .unwrap();
    }
}

fn live_streams() -> i32 {
    // SAFETY: reads a counter of this thread.
    unsafe { ffi::hmr_test_live_streams() }
}

#[test]
fn a_failed_context_creation_is_not_cached() {
    let slot: TestSlot = Mutex::new(None);
    // SAFETY: affects this thread's next stream creation only.
    unsafe { ffi::hmr_test_fail_stream_create(1) };
    let f = create_in(&slot, 0).unwrap_err();
    assert_eq!(f.status, ffi::HMR_OUT_OF_MEMORY);
    assert!(f.message.contains("injected for testing"), "{}", f.message);
    assert!(slot.lock().unwrap().is_none());
    let ctx = create_in(&slot, 0).unwrap();
    assert_eq!(ctx.index(), 0);
    ctx.synchronize();
    // The second call finds it.
    assert!(Arc::ptr_eq(&create_in(&slot, 0).unwrap(), &ctx));
}

/// A failure after the stream was created and the probe kernel ran (review round 118, R136)
/// destroys the stream, on the creating device; a retry then succeeds, and destroying that
/// context destroys its stream too.
#[test]
fn a_late_failure_destroys_the_stream() {
    let slot: TestSlot = Mutex::new(None);
    let before = live_streams();
    let device = current_device();
    // SAFETY: affects this thread's next context creation only.
    unsafe { ffi::hmr_test_fail_after_probe(1) };
    let f = create_in(&slot, 0).unwrap_err();
    assert_eq!(
        (f.status, f.message.as_str()),
        (ffi::HMR_OUT_OF_MEMORY, "host allocation failed")
    );
    assert!(slot.lock().unwrap().is_none());
    assert_eq!(live_streams(), before);
    assert_eq!(current_device(), device);
    let ctx = create_in(&slot, 0).unwrap();
    assert_eq!(live_streams(), before + 1);
    ctx.synchronize();
    drop(ctx);
    *slot.lock().unwrap() = None;
    assert_eq!(live_streams(), before);
}

/// A failure after the context exists but before it is registered (the architecture query for
/// the warning) is returned, not raised, and destroys the stream (review round 120, R142).
#[test]
fn a_failure_after_creation_destroys_the_context() {
    let slot: TestSlot = Mutex::new(None);
    let before = live_streams();
    let device = current_device();
    // SAFETY: affects this thread's next property query only.
    unsafe { ffi::hmr_test_fail_properties(1) };
    let f = create_in(&slot, 0).unwrap_err();
    assert_eq!(
        (f.status, f.message.as_str()),
        (
            ffi::HMR_HIP_ERROR,
            "hipGetDeviceProperties(&p, device): invalid resource handle (injected for testing)"
        )
    );
    assert!(slot.lock().unwrap().is_none());
    assert_eq!(live_streams(), before);
    assert_eq!(current_device(), device);
    let ctx = create_in(&slot, 0).unwrap();
    assert_eq!(live_streams(), before + 1);
    assert!(Arc::ptr_eq(&ctx, slot.lock().unwrap().as_ref().unwrap()));
    ctx.synchronize();
    drop(ctx);
    *slot.lock().unwrap() = None;
    assert_eq!(live_streams(), before);
}

#[test]
fn the_execution_lock_is_reentrant_per_device() {
    let value = exec(0, || exec(0, || 7));
    assert_eq!(value, 7);
    // CPU storages' locks come first in the lock order.
    let cpu = crate::zeros([2]).data();
    let access = [crate::backend::cpu::Access::Read(&cpu)];
    assert_eq!(crate::backend::cpu::exec(&access, || exec(0, || 8)), 8);
}

#[cfg(debug_assertions)]
#[test]
fn taking_the_cpu_lock_inside_a_rocm_lock_is_a_lock_order_violation() {
    let cpu = crate::zeros([2]).data();
    let access = [crate::backend::cpu::Access::Write(&cpu)];
    let r = std::panic::catch_unwind(|| exec(0, || crate::backend::cpu::exec(&access, || ())));
    let message = *r.unwrap_err().downcast::<String>().unwrap();
    assert!(message.contains("lock order violation"), "{message}");
    // Nothing stays held: both locks work afterwards.
    exec(0, || ());
    crate::backend::cpu::exec(&access, || ());
}

/// The memory tests share rocm:0's allocator; they run one at a time so that each sees its own
/// effect on the statistics and the cache.
static MEMORY: Mutex<()> = Mutex::new(());

pub(super) struct MemoryGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Drop for MemoryGuard {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = super::queue::synchronize_device(0);
        }
    }
}

pub(super) fn memory_lock() -> MemoryGuard {
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let _ = super::queue::synchronize_device(0);
    MemoryGuard(guard)
}

fn rocm_storage(nbytes: usize) -> crate::storage::Storage {
    crate::storage::Storage::new(nbytes, crate::Device::Rocm(0), crate::storage::Fill::Zero)
}

fn read_back(s: &crate::storage::Storage) -> Vec<u8> {
    let b = s.rocm_buffer();
    let mut out = vec![0x5a; b.nbytes()];
    b.context().copy_to_host(&mut out, b.ptr()).unwrap();
    out
}

/// New storage reads as zero, also when its block is one that earlier data was written to.
#[test]
fn rocm_storage_is_zeroed_also_when_its_block_is_reused() {
    let _lock = memory_lock();
    let first = rocm_storage(4096);
    let (ptr, size) = (first.rocm_buffer().ptr(), first.rocm_buffer().block_size());
    assert_eq!(size, 4096);
    assert_eq!(read_back(&first), vec![0; 4096]);
    let b = first.rocm_buffer();
    super::exec(0, || b.context().copy_from_host(b.ptr(), &[0xab; 4096])).unwrap();
    assert_eq!(read_back(&first), vec![0xab; 4096]);
    drop(first);
    // 4000 bytes round to the same 4 KiB, which the freed block fits best.
    let second = rocm_storage(4000);
    assert_eq!(second.rocm_buffer().ptr(), ptr);
    assert_eq!(read_back(&second), vec![0; 4000]);
}

/// Unset storage queues nothing in release builds (the block keeps what it held) and the poison
/// byte in debug builds; zeroed storage on the same block reads as zero again.
#[test]
fn unset_rocm_storage_is_poisoned_in_debug_builds_and_left_as_it_was_otherwise() {
    use crate::storage::{Fill, Storage};
    let _lock = memory_lock();
    let first = rocm_storage(4096);
    let ptr = first.rocm_buffer().ptr();
    let b = first.rocm_buffer();
    super::exec(0, || b.context().copy_from_host(b.ptr(), &[0xab; 4096])).unwrap();
    drop(first);
    let unset = Storage::new(4096, crate::Device::Rocm(0), Fill::Unset { poison: 0xcd });
    assert_eq!(unset.rocm_buffer().ptr(), ptr);
    let expected = if cfg!(debug_assertions) { 0xcd } else { 0xab };
    assert_eq!(read_back(&unset), vec![expected; 4096]);
    drop(unset);
    let zeroed = rocm_storage(4096);
    assert_eq!(zeroed.rocm_buffer().ptr(), ptr);
    assert_eq!(read_back(&zeroed), vec![0; 4096]);
}

/// `Tensor::uninit_on` poisons by dtype in debug builds: NaN for floats, -1 / 255 for
/// integers, `true` for Bool (a valid bool byte).
#[test]
fn uninit_tensors_are_poisoned_by_dtype_in_debug_builds() {
    use crate::{DType, Device, Shape, Tensor};
    if !cfg!(debug_assertions) {
        return;
    }
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let new = |dtype| Tensor::uninit_on(Shape::new(&[3]), dtype, gpu);
    assert!(new(DType::F32).to_vec::<f32>().iter().all(|v| v.is_nan()));
    assert!(new(DType::F64).to_vec::<f64>().iter().all(|v| v.is_nan()));
    assert!(
        new(DType::F16)
            .to_vec::<half::f16>()
            .iter()
            .all(|v| v.is_nan())
    );
    assert!(
        new(DType::BF16)
            .to_vec::<half::bf16>()
            .iter()
            .all(|v| v.is_nan())
    );
    assert_eq!(new(DType::I64).to_vec::<i64>(), vec![-1; 3]);
    assert_eq!(new(DType::I32).to_vec::<i32>(), vec![-1; 3]);
    assert_eq!(new(DType::U8).to_vec::<u8>(), vec![255; 3]);
    assert_eq!(new(DType::Bool).to_vec::<bool>(), vec![true; 3]);
}

/// Creating zeros never relies on what a reused block held: `zeros` and `full(0)` skip the fill
/// on zeroed memory, `full(-0.0)` keeps its sign.
#[test]
fn zeros_are_zero_on_blocks_that_held_data() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [DType::F32, DType::F16, DType::I64, DType::U8, DType::Bool] {
        let dirty = crate::full_with([1024], 1, (dtype, gpu));
        let ptr = dirty.data().storage.rocm_buffer().ptr();
        // Flush the lazy fill so `dirty`'s block returns to the allocator on drop.
        gpu.synchronize();
        drop(dirty);
        let z = crate::zeros_with([1024], (dtype, gpu));
        assert_eq!(z.data().storage.rocm_buffer().ptr(), ptr, "{dtype}");
        assert!(
            z.to(DType::F64).to_vec::<f64>().iter().all(|&v| v == 0.0),
            "{dtype}"
        );
        drop(z);
        let f = crate::full_with([1024], 0, (dtype, gpu));
        assert!(
            f.to(DType::F64).to_vec::<f64>().iter().all(|&v| v == 0.0),
            "{dtype}"
        );
    }
    let n = crate::full_with([1024], -0.0, (DType::F32, gpu)).to_vec::<f32>();
    assert!(n.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
}

/// Non-zero values are written over memory that isn't zeroed first (poisoned in debug builds):
/// every element of a reused block holds the value, and `-0.0` its sign.
#[test]
fn nonzero_creation_overwrites_every_element_of_a_reused_block() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F64,
        DType::I64,
        DType::U8,
    ] {
        let dirty = crate::full_with([1000], 7, (dtype, gpu));
        let ptr = dirty.data().storage.rocm_buffer().ptr();
        // Flush the lazy fill so `dirty`'s block returns to the allocator on drop.
        gpu.synchronize();
        drop(dirty);
        let t = crate::full_with([1000], 3, (dtype, gpu));
        assert_eq!(t.data().storage.rocm_buffer().ptr(), ptr, "{dtype}");
        assert_eq!(t.to(DType::F64).to_vec::<f64>(), vec![3.0; 1000], "{dtype}");
        drop(t);
        let ones = crate::ones_with([1000], (dtype, gpu));
        assert_eq!(
            ones.to(DType::F64).to_vec::<f64>(),
            vec![1.0; 1000],
            "{dtype}"
        );
    }
    let dirty = crate::full_with([1000], false, (DType::Bool, gpu));
    drop(dirty);
    assert_eq!(
        crate::full_with([1000], true, (DType::Bool, gpu)).to_vec::<bool>(),
        vec![true; 1000]
    );
    drop(crate::full_with([1000], 5.0, (DType::F32, gpu)));
    let n = crate::full_with([1000], -0.0, (DType::F32, gpu)).to_vec::<f32>();
    assert!(n.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
}

#[test]
fn zero_bytes_take_no_block() {
    let _lock = memory_lock();
    let before = memory_stats(0);
    let s = rocm_storage(0);
    assert_eq!((s.nbytes(), s.rocm_buffer().block_size()), (0, 0));
    assert!(s.rocm_buffer().ptr().is_null());
    assert_eq!(memory_stats(0), before);
}

/// When `hipMalloc` reports no memory, the cached segments are freed and the request is tried
/// again.
#[test]
fn a_refused_segment_releases_the_cache_and_retries() {
    let _lock = memory_lock();
    empty_cache(0);
    let base = memory_stats(0).reserved;
    drop(rocm_storage(64 << 20));
    assert_eq!(memory_stats(0).reserved, base + (64 << 20));
    // 128 MiB don't fit the cached 64 MiB block: a new segment is needed, whose first hipMalloc
    // fails. The cached segment is freed, and the second hipMalloc succeeds.
    memory::inject_malloc_failures(1);
    let s = rocm_storage(128 << 20);
    assert_eq!(memory_stats(0).reserved, base + (128 << 20));
    assert!(memory_stats(0).allocated >= 128 << 20);
    drop(s);
    empty_cache(0);
    assert_eq!(memory_stats(0).reserved, base);
}

/// A request larger than the device is refused (not a panic from `try_new`), and leaves the
/// device usable and the statistics as they were.
#[test]
fn a_request_larger_than_the_device_is_out_of_memory() {
    let _lock = memory_lock();
    let total = properties(0).total_memory as usize;
    let before = memory_stats(0);
    let r = crate::storage::Storage::try_new(
        2 * total,
        crate::Device::Rocm(0),
        crate::storage::Fill::Zero,
    );
    assert_eq!(
        r.map(drop),
        Err(crate::storage::AllocError::OutOfMemory {
            device: crate::Device::Rocm(0),
            requested: 2 * total
        })
    );
    let after = memory_stats(0);
    assert_eq!(
        (after.allocated, after.peak),
        (before.allocated, before.peak)
    );
    assert_eq!(read_back(&rocm_storage(512)), vec![0; 512]);
    // The refused hipMalloc doesn't linger as this thread's last HIP error, which the probe of a
    // new context (a kernel launch, checked with hipGetLastError) would otherwise report.
    let _ = crate::storage::Storage::try_new(
        2 * total,
        crate::Device::Rocm(0),
        crate::storage::Fill::Zero,
    );
    let slot: TestSlot = Mutex::new(None);
    let ctx = create_in(&slot, 0).unwrap();
    ctx.synchronize();
}

/// Queuing the zeroing of a new buffer can run out of memory too: the allocation reports it like
/// any other, the block goes back to the cache, and the next allocation works (review round 122,
/// R146).
#[test]
fn a_zeroing_that_runs_out_of_memory_is_out_of_memory() {
    let _lock = memory_lock();
    drop(rocm_storage(8192));
    let before = memory_stats(0);
    memory::inject_memset_failures(1);
    let r =
        crate::storage::Storage::try_new(8192, crate::Device::Rocm(0), crate::storage::Fill::Zero);
    assert_eq!(
        r.map(drop),
        Err(crate::storage::AllocError::OutOfMemory {
            device: crate::Device::Rocm(0),
            requested: 8192
        })
    );
    assert_eq!(memory_stats(0).allocated, before.allocated);
    assert_eq!(memory_stats(0).reserved, before.reserved);
    let s = rocm_storage(8192);
    assert_eq!(memory_stats(0).reserved, before.reserved);
    assert_eq!(read_back(&s), vec![0; 8192]);
    drop(s);
    // Unset storage queues no fill in release builds, so it can't fail this way there.
    memory::inject_memset_failures(1);
    let unset = crate::storage::Fill::Unset { poison: 0xff };
    let r = crate::storage::Storage::try_new(8192, crate::Device::Rocm(0), unset);
    assert_eq!(r.is_err(), cfg!(debug_assertions));
    memory::inject_memset_failures(0);
}

/// The injected failures of `alloc_faults` apply to real ROCm allocations too.
#[test]
fn injected_allocation_failures_reach_rocm() {
    let _lock = memory_lock();
    crate::storage::alloc_faults::fail_nth(crate::Device::Rocm(0), 2);
    let first =
        crate::storage::Storage::try_new(512, crate::Device::Rocm(0), crate::storage::Fill::Zero);
    let second =
        crate::storage::Storage::try_new(512, crate::Device::Rocm(0), crate::storage::Fill::Zero);
    assert!(first.is_ok());
    assert!(matches!(
        second,
        Err(crate::storage::AllocError::OutOfMemory { requested: 512, .. })
    ));
}

/// Allocating zeroes the memory inside the device's execution lock, which may already be held
/// by this thread (reentrant), and after a CPU storage's lock (the lock order).
#[test]
fn allocation_follows_the_lock_order() {
    let _lock = memory_lock();
    let a = exec(0, || rocm_storage(512));
    let cpu = crate::zeros([2]).data();
    let access = [crate::backend::cpu::Access::Write(&cpu)];
    let b = crate::backend::cpu::exec(&access, || rocm_storage(512));
    assert_eq!((read_back(&a), read_back(&b)), (vec![0; 512], vec![0; 512]));
}

/// Dimensions merge as the CPU's `Plan` merges them.
#[test]
fn kernel_dimensions_merge_like_the_cpu_plan() {
    use super::copy::merge_dims;
    // Contiguous: one dimension; size-1 dimensions dropped.
    assert_eq!(
        merge_dims(&[2, 1, 3, 4], [&[12, 12, 4, 1]]),
        Some(vec![(24, [1])])
    );
    // Transposed in one operand only: nothing merges.
    assert_eq!(
        merge_dims(&[2, 3], [&[3, 1], &[1, 2]]),
        Some(vec![(2, [3, 1]), (3, [1, 2])])
    );
    // Broadcast (stride 0) merges with stride 0 neighbours.
    assert_eq!(merge_dims(&[4, 3, 5], [&[0, 0, 0]]), Some(vec![(60, [0])]));
    assert_eq!(merge_dims(&[0, 3], [&[3, 1]]), None);
    assert_eq!(merge_dims::<1>(&[], [&[]]), Some(vec![]));
    // `stride * size` doesn't fit in `usize`: not merged.
    let half = usize::MAX / 2 + 1;
    assert_eq!(merge_dims(&[2, 2], [&[0, half]]).unwrap().len(), 2);
}

/// More than 25 dimensions that can't be merged are refused, with the operation's name.
#[test]
#[should_panic(
    expected = "copy on ROCm supports at most 25 dimensions that can't be merged, got 26"
)]
fn too_many_dimensions_are_refused() {
    let _lock = memory_lock();
    let x = crate::zeros_with(vec![2usize; 26], crate::Device::Rocm(0));
    // Every other dimension reversed: no two neighbours are contiguous.
    let perm: Vec<i64> = (0..26).rev().collect();
    let _ = x.permute(perm).contiguous();
}

fn assert_out_of_memory(result: crate::Result<crate::Tensor>, device: crate::Device) {
    match result {
        Err(crate::Error::OutOfMemory(e)) => assert_eq!(e.device(), device),
        Err(e) => panic!("not out of memory: {e}"),
        Ok(_) => panic!("no failure"),
    }
}

/// `try_to` returns the refusal of every allocation it makes (the target, the contiguous copy on
/// the source device, the host staging of a conversion), leaves the source unchanged and leaks
/// nothing (M4.5 step 2b, item 7).
#[test]
fn try_to_returns_every_refused_allocation() {
    use crate::storage::alloc_faults::{clear, fail_nth};
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let before = memory_stats(0).allocated;
    // A strided CPU tensor.
    let x = crate::arange(12).reshape([3, 4]).transpose(0, 1);
    let values = x.to_vec::<i64>();
    // CPU -> GPU: the target, then the contiguous copy (or the cast) on the CPU.
    fail_nth(gpu, 1);
    assert_out_of_memory(x.try_to(gpu), gpu);
    fail_nth(Device::Cpu, 1);
    assert_out_of_memory(x.try_to(gpu), Device::Cpu);
    fail_nth(Device::Cpu, 1);
    assert_out_of_memory(x.try_to((DType::F32, gpu)), Device::Cpu);
    clear();
    // GPU -> CPU: the target, then the contiguous copy on the GPU; with a cast, the staging.
    let g = x.to(gpu).transpose(0, 1);
    let g_values = x.transpose(0, 1).to_vec::<i64>();
    assert!(!g.is_contiguous());
    fail_nth(Device::Cpu, 1);
    assert_out_of_memory(g.try_to(Device::Cpu), Device::Cpu);
    fail_nth(gpu, 1);
    assert_out_of_memory(g.try_to(Device::Cpu), gpu);
    fail_nth(Device::Cpu, 2);
    assert_out_of_memory(g.try_to((DType::F16, Device::Cpu)), Device::Cpu);
    // On the GPU: the converted copy.
    fail_nth(gpu, 1);
    assert_out_of_memory(g.try_to(DType::F16), gpu);
    clear();
    // Nothing changed, everything still works, and the failures leaked no memory.
    assert_eq!(x.to_vec::<i64>(), values);
    assert_eq!(g.to_vec::<i64>(), g_values);
    assert_eq!(
        g.try_to((DType::F64, Device::Cpu))
            .unwrap()
            .to_vec::<f64>()
            .len(),
        12
    );
    drop(g);
    assert_eq!(memory_stats(0).allocated, before);
}

/// Between two ROCm devices, data goes through host staging, one device lock at a time. With one
/// GPU, the same device stands for both (the lock-order checker of debug builds would panic if
/// both locks were held).
#[test]
fn transfers_between_rocm_devices_go_through_the_host() {
    use crate::storage::alloc_faults::{clear, fail_nth};
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let src = crate::arange_with(12, (DType::F32, gpu))
        .reshape([3, 4])
        .transpose(0, 1);
    let dst = Tensor::uninit_on(src.data().layout.shape.clone(), DType::F32, gpu).data();
    crate::backend::try_transfer_into(&dst, &src.data()).unwrap();
    assert_eq!(
        Tensor::from_data(dst.clone()).to_vec::<f32>(),
        src.to_vec::<f32>()
    );
    // The staging is CPU memory: its refusal is returned.
    fail_nth(Device::Cpu, 1);
    assert!(matches!(
        crate::backend::try_transfer_into(&dst, &src.data()),
        Err(crate::storage::AllocError::OutOfMemory {
            device: Device::Cpu,
            ..
        })
    ));
    clear();
}

/// Makes the calling thread's next `n` data operations of the ROCm layer fail before queueing
/// anything: out of memory, or with another HIP error (`hmr_test_fail_data`).
fn fail_data(n: i32, out_of_memory: bool) {
    // SAFETY: a testing hook without preconditions.
    unsafe { ffi::hmr_test_fail_data(n, i32::from(out_of_memory)) };
}

#[track_caller]
fn assert_out_of_memory_for(result: crate::Result<crate::Tensor>, requested: usize) {
    match result {
        Err(crate::Error::OutOfMemory(e)) => {
            assert_eq!(
                (e.device(), e.requested()),
                (crate::Device::Rocm(0), requested)
            )
        }
        Err(e) => panic!("not out of memory: {e}"),
        Ok(_) => panic!("no failure"),
    }
}

/// The message of the panic of `f`, which must panic.
#[track_caller]
fn panic_message(f: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("no panic");
    match payload.downcast::<String>() {
        Ok(s) => *s,
        Err(p) => p
            .downcast_ref::<&str>()
            .map_or_else(String::new, |s| s.to_string()),
    }
}

/// Runs a unit test in an isolated child process with `HOMURA_ROCM_TEST_CASE=case` so tests
/// that trigger permanent device failure under D34 / R228 / R231 cannot affect other tests.
fn run_isolated_test(test_name: &str, case: &str, extra_env: &[(&str, &str)]) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test_name, "--nocapture", "--test-threads=1"])
        .env("HOMURA_ROCM_TEST_CASE", case);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = {
        // At most four at a time: ROCm takes very long to load code objects while many processes
        // do (`run_child` in tests/common/rocm.rs).
        static FREE: Mutex<usize> = Mutex::new(4);
        static FREED: Condvar = Condvar::new();
        struct Slot;
        impl Drop for Slot {
            fn drop(&mut self) {
                *FREE.lock().unwrap() += 1;
                FREED.notify_one();
            }
        }
        *FREED.wait_while(FREE.lock().unwrap(), |n| *n == 0).unwrap() -= 1;
        let _slot = Slot;
        cmd.output().unwrap()
    };
    assert!(
        out.status.success(),
        "isolated test `{test_name}` (case `{case}`) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

/// `TestJit` nodes model off-lock compilation, which `HOMURA_JIT=0` never performs: there a
/// `TestJit` node is submitted when it is recorded, without calling its compile closure, so a
/// test that waits inside that closure would hang. Under `HOMURA_JIT=0` this runs `test` again in
/// a child process with `HOMURA_JIT=1` and returns `false`; the caller then returns.
fn runs_with_jit(test: &str) -> bool {
    if super::jit::jit_enabled() {
        return true;
    }
    run_isolated_test(test, "jit_on", &[("HOMURA_JIT", "1")]);
    false
}

/// The `try_` functions return `Error::OutOfMemory` when allocation or immediate host-device
/// transfer staging runs out of memory (D22 / D34); deferred submission failures (even OOM)
/// panic at flush and permanently fail the device (R228, verified in a child process).
#[test]
fn try_functions_return_a_kernel_that_runs_out_of_memory() {
    use crate::{DType, Device};
    if let Ok(case) = std::env::var("HOMURA_ROCM_TEST_CASE") {
        let gpu = Device::Rocm(0);
        let src = crate::arange_with(6, (DType::F32, gpu));
        let strided = src.reshape([2, 3]).transpose(0, 1);
        match case.as_str() {
            "deferred_try_ones_oom" => {
                fail_data(1, true);
                let msg = panic_message(|| {
                    let t = crate::try_ones_with([5], (DType::F32, gpu)).unwrap();
                    drop(t.to_vec::<f32>());
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed"),
                    "{msg}"
                );
                assert!(msg.contains("out of memory"), "{msg}");
                assert!(
                    panic_message(|| drop(src.to_vec::<f32>()))
                        .contains("an earlier asynchronous operation failed")
                );
            }
            "deferred_try_to_f64_oom" => {
                fail_data(1, true);
                let msg = panic_message(|| {
                    let t = src.try_to(DType::F64).unwrap();
                    drop(t.to_vec::<f64>());
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed"),
                    "{msg}"
                );
                assert!(msg.contains("out of memory"), "{msg}");
            }
            "deferred_strided_try_to_cpu_oom" => {
                // `strided.try_to(Cpu)` records a fusible copy then flushes it on download:
                // the deferred copy failure panics instead of returning `Err(OutOfMemory)` (R228).
                fail_data(1, true);
                let msg = panic_message(|| drop(strided.try_to(Device::Cpu)));
                assert!(
                    msg.contains("an earlier asynchronous operation failed"),
                    "{msg}"
                );
                assert!(msg.contains("out of memory"), "{msg}");
            }
            other => panic!("unknown case {other}"),
        }
        return;
    }

    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let src = crate::arange_with(6, (DType::F32, gpu));
    let before = memory_stats(0).allocated;
    // Allocation-stage OOM (malloc / memset) is recoverable without poisoning the device.
    super::memory::inject_memset_failures(1);
    assert_out_of_memory_for(crate::try_zeros_with([5], (DType::F32, gpu)), 20);
    // Immediate H2D / D2H transfers (HIP staging OOM) are recoverable without poisoning.
    fail_data(1, true);
    assert_out_of_memory_for(src.try_to(Device::Cpu), 24);
    fail_data(1, true);
    assert_out_of_memory_for(crate::arange(3).try_to(gpu), 24);
    fail_data(0, false);
    assert_eq!(memory_stats(0).allocated, before);

    assert_eq!(src.to_vec::<f32>(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let ones = crate::try_ones_with([5], (DType::F32, gpu)).unwrap();
    assert_eq!(ones.to_vec::<f32>(), [1.0; 5]);
    let full = crate::try_full_with([5], 3.0, (DType::F16, gpu)).unwrap();
    assert_eq!(full.to_vec::<f32>(), [3.0; 5]);
    let wide = src.try_to(DType::F64).unwrap();
    assert_eq!(wide.to_vec::<f64>(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let host = src
        .reshape([2, 3])
        .transpose(0, 1)
        .try_to(Device::Cpu)
        .unwrap();
    assert_eq!(host.to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    for case in [
        "deferred_try_ones_oom",
        "deferred_try_to_f64_oom",
        "deferred_strided_try_to_cpu_oom",
    ] {
        run_isolated_test(
            "backend::rocm::tests::try_functions_return_a_kernel_that_runs_out_of_memory",
            case,
            &[],
        );
    }
}

/// Immediate data failures panic without poisoning the device; deferred submission failures
/// (fill, copy, in-place writes) panic on flush with `"an earlier asynchronous operation failed"`
/// and poison the device (verified in isolated child processes; D34 / R214 / R228).
#[test]
fn failed_data_operations_panic_and_in_place_writes_keep_their_version() {
    use crate::{DType, Device};
    if let Ok(case) = std::env::var("HOMURA_ROCM_TEST_CASE") {
        let gpu = Device::Rocm(0);
        let t = crate::arange_with(4, (DType::F32, gpu));
        let other = crate::full_with([4], 9.0, (DType::F32, gpu));
        gpu.synchronize();
        let (oom, text) = if case.ends_with("_oom") {
            (true, "out of memory")
        } else {
            (false, "invalid resource handle")
        };
        let base = case.trim_end_matches("_oom");
        match base {
            "ones_flush" => {
                fail_data(1, oom);
                let msg = panic_message(|| {
                    let out = crate::ones_with([3], gpu);
                    drop(out.to_vec::<f32>());
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
                    "{msg}"
                );
                assert!(panic_message(|| drop(t.to_vec::<f32>())).contains(text));
            }
            "to_f64_flush" => {
                fail_data(1, oom);
                let msg = panic_message(|| {
                    let out = t.to(DType::F64);
                    drop(out.to_vec::<f64>());
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
                    "{msg}"
                );
            }
            "fill_in_place_flush" => {
                fail_data(1, oom);
                let msg = panic_message(|| {
                    t.fill_(5.0);
                    drop(t.to_vec::<f32>());
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
                    "{msg}"
                );
            }
            "copy_in_place_opaque" => {
                let v0 = t.data().storage.version();
                fail_data(1, oom);
                let msg = panic_message(|| {
                    t.copy_(&other);
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
                    "{msg}"
                );
                // Opaque copy failed before version commit.
                assert_eq!(t.data().storage.version(), v0);
                assert!(panic_message(|| drop(t.to_vec::<f32>())).contains(text));
            }
            "recorded_copy_opaque" => {
                let x = crate::ones([4]);
                x.requires_grad_(true);
                let y = x.to(gpu);
                fail_data(1, oom);
                let msg = panic_message(|| {
                    y.copy_(&other);
                });
                assert!(
                    msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
                    "{msg}"
                );
                assert_eq!(y.grad_fn().unwrap().name(), "ToCopyBackward0");
                assert_eq!(y.version(), 0);
            }
            other => panic!("unknown case {other}"),
        }
        return;
    }

    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let t = crate::arange_with(4, (DType::F32, gpu));
    let other = crate::full_with([4], 9.0, (DType::F32, gpu));
    gpu.synchronize();
    let version = t.data().storage.version();
    for (out_of_memory, text) in [(true, "out of memory"), (false, "invalid resource handle")] {
        // Immediate host readback and H2D upload do not poison the device.
        fail_data(1, out_of_memory);
        assert!(panic_message(|| drop(t.to_vec::<f32>())).contains(text));
        fail_data(1, out_of_memory);
        assert!(panic_message(|| drop(crate::arange_with(3, gpu))).contains(text));
    }
    fail_data(0, false);
    assert_eq!(t.data().storage.version(), version);
    assert_eq!(t.to_vec::<f32>(), [0.0, 1.0, 2.0, 3.0]);
    t.fill_(5.0);
    assert_eq!(t.data().storage.version(), version + 1);
    t.copy_(&other);
    assert_eq!(t.data().storage.version(), version + 2);
    assert_eq!(t.to_vec::<f32>(), [9.0; 4]);

    for case in [
        "ones_flush",
        "ones_flush_oom",
        "to_f64_flush",
        "fill_in_place_flush",
        "copy_in_place_opaque",
        "copy_in_place_opaque_oom",
        "recorded_copy_opaque",
    ] {
        run_isolated_test(
            "backend::rocm::tests::failed_data_operations_panic_and_in_place_writes_keep_their_version",
            case,
            &[],
        );
    }
}

#[test]
fn pointwise_in_place_handles_exact_and_shifted_aliases() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::arange_with(12, (DType::F32, gpu)).reshape([3, 4]);
    let t = x.transpose(0, 1);
    t.add_(&t);
    assert_eq!(x.version(), 1);
    assert_eq!(
        x.to_vec::<f32>(),
        (0..12).map(|i| 2.0 * i as f32).collect::<Vec<_>>()
    );
    let src = x.narrow(1, 0, 3);
    let dst = x.narrow(1, 1, 3);
    let expected = dst.add(&src);
    dst.add_(&src);
    assert_eq!(x.version(), 2);
    assert_eq!(dst.to_vec::<f32>(), expected.to_vec::<f32>());
    let broadcast = x.narrow(0, 0, 1).expand([3, 4]);
    let before = x.to_vec::<f32>();
    let _ = panic_message(|| {
        broadcast.add_(1.0);
    });
    assert_eq!(x.version(), 2);
    assert_eq!(x.to_vec::<f32>(), before);

    // A broadcast from the destination's first element would race with all later workgroups.
    let n = 65_537usize;
    let flat = crate::arange_with(n, (DType::F32, gpu));
    let first = flat.narrow(0, 0, 1);
    first.fill_(2.0);
    let expected = flat.add(&first);
    flat.add_(&first);
    assert_eq!(flat.to_vec::<f32>(), expected.to_vec::<f32>());
}

/// An operand converted for a broadcast reader (`try_copy_for`) is one element of memory: a
/// kernel that stores it, because something outside the group still holds it, writes nothing
/// after it (R252). Called directly, since the operations release the conversions they make.
#[test]
fn a_stored_broadcast_conversion_writes_one_element() {
    use crate::{DType, Device};
    if !runs_with_jit("backend::rocm::tests::a_stored_broadcast_conversion_writes_one_element") {
        return;
    }
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let src = crate::full_with([1], 2.0, (DType::F16, gpu));
    // Whole vectors of 4 elements, a tail alone, and both; one element read by many blocks.
    for n in [3usize, 4, 6, 256, 4099] {
        let x = crate::arange_with(n, (DType::F32, gpu));
        let block = crate::full_with([n + 64], 7.0, (DType::F32, gpu));
        gpu.synchronize();
        let dst = block.narrow(0, 32, 1);
        super::try_copy_for(&dst.data(), &src.data(), &x.shape()).unwrap();
        let y = dst.expand([n as i64]).add(&x);
        gpu.synchronize();
        let mut expected = vec![7.0; n + 64];
        expected[32] = 2.0;
        assert_eq!(block.to_vec::<f32>(), expected, "{n} elements");
        let sums: Vec<f32> = (0..n).map(|i| i as f32 + 2.0).collect();
        assert_eq!(y.to_vec::<f32>(), sums);
    }
}

#[test]
fn pointwise_in_place_keeps_the_value_saved_for_backward() {
    use crate::Device;
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::tensor([2.0f32, 3.0]).to(gpu);
    let other = crate::tensor([3.0f32, 4.0]).to(gpu);
    x.requires_grad_(true);
    other.requires_grad_(true);
    let y = x.add(1.0);
    y.mul_(&other);
    assert_eq!(y.version(), 1);
    y.sum().backward();
    assert_eq!(x.grad().unwrap().to_vec::<f32>(), [3.0, 4.0]);
    assert_eq!(other.grad().unwrap().to_vec::<f32>(), [3.0, 4.0]);
}

#[test]
fn optimizer_launch_failure_does_not_advance_adam_state() {
    use crate::Device;
    use crate::nn::Parameter;
    use crate::optim::{AdamW, Optimizer};
    if std::env::var("HOMURA_ROCM_TEST_CASE").as_deref() == Ok("fail_step") {
        let gpu = Device::Rocm(0);
        let p = Parameter::new(crate::tensor([2.0f32, 3.0]).to(gpu));
        p.set_grad(Some(crate::ones_with([2], gpu)));
        let mut opt = AdamW::new([p.clone()], 0.01).amsgrad(true);
        opt.step();
        let versions = |opt: &AdamW| {
            let s = opt.state(&p).unwrap();
            [
                p.version(),
                s.step().version(),
                s.exp_avg().version(),
                s.exp_avg_sq().version(),
                s.max_exp_avg_sq().unwrap().version(),
            ]
        };
        let step_before = opt.state(&p).unwrap().step().to_vec::<f32>();
        let v_before = versions(&opt);
        fail_data(1, false);
        let msg = panic_message(|| opt.step());
        assert!(
            msg.contains("an earlier asynchronous operation failed"),
            "{msg}"
        );
        assert!(msg.contains("invalid resource handle"), "{msg}");
        // Failed opaque submission commits neither the CPU step counter nor GPU state versions.
        assert_eq!(versions(&opt), v_before);
        assert_eq!(opt.state(&p).unwrap().step().to_vec::<f32>(), step_before);
        assert!(
            panic_message(|| drop(p.to_vec::<f32>()))
                .contains("an earlier asynchronous operation failed")
        );
        return;
    }
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let p = Parameter::new(crate::tensor([2.0f32, 3.0]).to(gpu));
    p.set_grad(Some(crate::ones_with([2], gpu)));
    let mut opt = AdamW::new([p.clone()], 0.01).amsgrad(true);
    opt.step();
    let snapshot = |opt: &AdamW| {
        let s = opt.state(&p).unwrap();
        [
            &*p,
            s.step(),
            s.exp_avg(),
            s.exp_avg_sq(),
            s.max_exp_avg_sq().unwrap(),
        ]
        .map(|t| (t.version(), t.to_vec::<f32>()))
    };
    let before = snapshot(&opt);
    opt.step();
    for ((version, _), ((previous, _), increment)) in snapshot(&opt)
        .into_iter()
        .zip(before.into_iter().zip([2, 1, 1, 2, 1]))
    {
        assert_eq!(version, previous + increment);
    }
    run_isolated_test(
        "backend::rocm::tests::optimizer_launch_failure_does_not_advance_adam_state",
        "fail_step",
        &[],
    );
}

#[test]
fn optimizer_c_abi_rejects_negative_size_and_null_options() {
    let _lock = memory_lock();
    let ctx = super::context(0);
    let sgd = ffi::hmr_sgd_options {
        lr: 0.01,
        weight_decay: 0.0,
        momentum: 0.0,
        dampening: 0.0,
        maximize: 0,
        nesterov: 0,
        initialize: 0,
    };
    let adam = ffi::hmr_adam_options {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        step_size: 0.01,
        bias_correction2_sqrt: 1.0,
        weight_decay: 0.0,
        decay_factor: 1.0,
        maximize: 0,
        decoupled: 0,
    };
    let null_mut = std::ptr::null_mut();
    let null = std::ptr::null();
    // SAFETY: invalid size / null options are rejected before dereferencing device pointers.
    unsafe {
        assert_eq!(
            ffi::hmr_sgd_step(ctx.raw(), ffi::HMR_F32, -1, null_mut, null, null_mut, &sgd),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_sgd_step(
                ctx.raw(),
                ffi::HMR_F32,
                0,
                null_mut,
                null,
                null_mut,
                std::ptr::null(),
            ),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_adam_step(
                ctx.raw(),
                ffi::HMR_F32,
                -1,
                null_mut,
                null,
                null_mut,
                null_mut,
                null_mut,
                &adam,
            ),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_adam_step(
                ctx.raw(),
                ffi::HMR_F32,
                0,
                null_mut,
                null,
                null_mut,
                null_mut,
                null_mut,
                std::ptr::null(),
            ),
            ffi::HMR_INVALID
        );
    }
}

/// Pseudo-random values of a float dtype on the CPU: a mix of magnitudes, signs, zeros and
/// values that overflow or vanish in F16.
fn mixed_floats(dtype: crate::DType, n: usize, seed: u64) -> crate::Tensor {
    let mut s = seed;
    let v: Vec<f64> = (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let e = ((s >> 3) % 40) as i32 - 20;
            match i % 17 {
                0 => 0.0,
                1 => -0.0,
                2 => 7e4,
                3 => 1e-7,
                _ => (u * 2.0 - 1.0) * 2f64.powi(e),
            }
        })
        .collect();
    crate::Tensor::from_slice(&v, [n]).to(dtype)
}

/// The same bits on both devices (a NaN only has to meet a NaN).
#[track_caller]
fn assert_same_bits(gpu: &crate::Tensor, cpu: &crate::Tensor, what: &str) {
    let (g, c) = (
        gpu.to((crate::DType::F64, crate::Device::Cpu))
            .to_vec::<f64>(),
        cpu.to(crate::DType::F64).to_vec::<f64>(),
    );
    for (i, (a, b)) in g.iter().zip(&c).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
            "{what}: element {i}: gpu {a:e}, cpu {b:e}"
        );
    }
}

/// `binary_scalar` in its three forms, `s / a` included (only the formulas use it), on every
/// float dtype, with scalars that round differently in f32 and in the dtype.
#[test]
fn scalar_products_and_quotients_match_the_cpu() {
    use crate::backend::cpu;
    use crate::ops::BinaryOp;
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let a = mixed_floats(dtype, 1031, 1);
        let ag = a.to(gpu);
        for s in [
            2.5,
            1.0 / 3.0,
            1e-5,
            70000.0,
            1e300,
            -0.0,
            f64::INFINITY,
            f64::NAN,
        ] {
            for (op, first) in [
                (BinaryOp::Mul, false),
                (BinaryOp::Div, false),
                (BinaryOp::Div, true),
            ] {
                let (out, outg) = (
                    Tensor::uninit_on(a.shape(), dtype, Device::Cpu),
                    Tensor::uninit_on(a.shape(), dtype, gpu),
                );
                cpu::binary_scalar(op, &out.data(), &a.data(), s, first);
                super::binary_scalar(op, &outg.data(), &ag.data(), s, first).unwrap();
                assert_same_bits(&outg, &out, &format!("{dtype} {op:?} {s} first={first}"));
            }
        }
    }
}

/// Every fused step on every float dtype, with coefficients on both sides of Lerp's 0.5 and
/// ones that round in the dtype (alpha) or only in f32 (the others): the FMA positions and the
/// coefficients' roundings are the CPU's.
#[test]
fn fused_steps_match_the_cpu() {
    use crate::backend::{Fused, cpu};
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let [a, b, c] = [2, 3, 4].map(|seed| mixed_floats(dtype, 1031, seed));
        let [ag, bg, cg] = [&a, &b, &c].map(|t| t.to(gpu));
        let coefficients = [
            0.1,
            -0.3,
            0.49999,
            0.5,
            0.9,
            1.0 + 1e-4,
            -1.7,
            1.0 / 3.0,
            1e-30,
        ];
        for v in coefficients {
            for op in [
                Fused::ScaledAdd(v),
                Fused::Lerp(v),
                Fused::Addcmul(v),
                Fused::Addcdiv(v),
            ] {
                let three = matches!(op, Fused::Addcmul(_) | Fused::Addcdiv(_));
                let out = Tensor::uninit_on(a.shape(), dtype, Device::Cpu);
                let outg = Tensor::uninit_on(a.shape(), dtype, gpu);
                let (cd, cgd) = (c.data(), cg.data());
                cpu::fused(op, &out.data(), &a.data(), &b.data(), three.then_some(&cd));
                super::fused(
                    op,
                    &outg.data(),
                    &ag.data(),
                    &bg.data(),
                    three.then_some(&cgd),
                )
                .unwrap();
                assert_same_bits(&outg, &out, &format!("{dtype} {op:?}"));
            }
        }
    }
}

/// In-place elementwise operations on the GPU bump the version as often as on the CPU, and an
/// operation whose kernel fails changes neither the data nor the version.
#[test]
fn in_place_elementwise_versions_match_the_cpu() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    for device in [Device::Cpu, Device::Rocm(0)] {
        let t = crate::arange_with(6, (DType::F32, device));
        let u = crate::ones_with([6], device);
        let v0 = t.data().storage.version();
        t.add_(&u)
            .mul_(2.0)
            .sub_(3.0)
            .relu_()
            .add_(2.0)
            .clamp_(0.0, 5.0);
        let bumps = t.data().storage.version() - v0;
        assert_eq!(bumps, 6, "{device}");
        assert_eq!(t.to_vec::<f32>(), [2.0, 3.0, 5.0, 5.0, 5.0, 5.0]);
    }
    let gpu = Device::Rocm(0);
    if std::env::var("HOMURA_ROCM_TEST_CASE").as_deref() == Ok("fail_add_") {
        let t = crate::arange_with(6, (DType::F32, gpu));
        fail_data(1, false);
        let msg = panic_message(|| {
            t.add_(1.0);
            drop(t.to_vec::<f32>());
        });
        assert!(
            msg.contains("an earlier asynchronous operation failed")
                && msg.contains("invalid resource handle"),
            "{msg}"
        );
        assert!(
            panic_message(|| gpu.synchronize())
                .contains("an earlier asynchronous operation failed")
        );
        return;
    }
    let t = crate::arange_with(6, (DType::F32, gpu));
    let v0 = t.data().storage.version();
    t.add_(1.0);
    assert_eq!(t.data().storage.version(), v0 + 1);
    assert_eq!(t.to_vec::<f32>(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    run_isolated_test(
        "backend::rocm::tests::in_place_elementwise_versions_match_the_cpu",
        "fail_add_",
        &[],
    );
}

/// The shapes of `PLAN_SHAPES` in `tests/rocm_reduce.rs` reach the plans they are meant to:
/// lanes per output, chunks, and grids of more than one round (65536 blocks).
#[test]
fn reduction_plans_cover_every_path() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let rounds = |shape: &[usize], group: i64, dims: &[i64]| {
        let nout: usize = shape
            .iter()
            .enumerate()
            .filter(|(d, _)| !dims.contains(&(*d as i64)))
            .map(|(_, &n)| n)
            .product();
        nout.div_ceil(256 / group as usize) > 1 << 16
    };
    // (shape, reduced dimensions, lanes per output, chunks, more than one round of the grid)
    type Case = (&'static [usize], &'static [i64], i64, i64, bool);
    let cases: [Case; 11] = [
        (&[300, 512], &[1], 256, 1, false),
        (&[4, 100000], &[1], 256, 24, false),
        (&[9, 2, 3000], &[0, 2], 256, 6, false),
        (&[5000, 100], &[1], 32, 1, false),
        (&[64, 3, 100], &[0, 2], 32, 12, false),
        (&[200000, 2], &[1], 1, 1, false),
        (&[100000, 3], &[0], 1, 4000, false),
        (&[7, 9, 11], &[0, 2], 1, 4, false),
        (&[70000, 256], &[1], 256, 1, true),
        (&[(1 << 24) + 1000, 2], &[1], 1, 1, true),
        (&[5, 1], &[1], 1, 1, false),
    ];
    for (shape, dims, group, splits, many_rounds) in cases {
        let t = crate::Tensor::uninit_on(crate::Shape::new(shape), DType::F32, Device::Rocm(0));
        let mask: Vec<bool> = (0..shape.len())
            .map(|d| dims.contains(&(d as i64)))
            .collect();
        let r = super::reduce::describe("test", &t.data(), &mask).expect("outputs");
        let (g, s, chunk) = super::reduce::plan(&r);
        assert_eq!((g, s), (group, splits), "{shape:?} {dims:?}");
        let nred: usize = shape
            .iter()
            .enumerate()
            .filter(|(d, _)| dims.contains(&(*d as i64)))
            .map(|(_, &n)| n)
            .product();
        assert!(
            chunk * s >= nred as i64 && chunk * (s - 1) < nred as i64,
            "{shape:?}"
        );
        assert_eq!(rounds(shape, group, dims), many_rounds, "{shape:?}");
    }
    // Chunks that cut rows: [9, 2, 3000] folds rows of 3000 in chunks of 4500, [64, 3, 100] rows
    // of 100 in chunks of 534.
    let t = crate::Tensor::uninit_on(
        crate::Shape::new(&[64, 3, 100]),
        DType::F32,
        Device::Rocm(0),
    );
    let r = super::reduce::describe("test", &t.data(), &[true, false, true]).unwrap();
    assert_eq!(super::reduce::plan(&r).2, 534);
}

/// The exclusive cumulative product (only the gradient of `prod` uses it) multiplies each line
/// in the CPU's order: the same bits on every float dtype, layout and direction.
#[test]
fn exclusive_cumprod_matches_the_cpu() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let base = mixed_floats(dtype, 2 * 3 * 50, 7).mul(3.0);
        let views = [
            base.reshape([6, 50]),
            base.reshape([50, 6]).transpose(0, 1),
            base.reshape([2, 3, 50]).narrow(2, 1, 40),
            base.narrow(0, 0, 1),
        ];
        for x in views {
            let xg = x.to(gpu);
            for dim in 0..x.num_dims() {
                for reverse in [false, true] {
                    let (c, g) = (
                        crate::ops::exclusive_cumprod(&x, dim, reverse),
                        crate::ops::exclusive_cumprod(&xg, dim, reverse),
                    );
                    assert_eq!(g.device(), gpu);
                    assert_same_bits(
                        &g,
                        &c,
                        &format!("{dtype} {:?} dim {dim} {reverse}", x.shape()),
                    );
                }
            }
        }
    }
}

/// The shapes of `SOFTMAX_PLAN_SHAPES` in `tests/rocm_reduce.rs` reach the softmax plans they
/// are meant to: rows kept in registers (up to 16 elements per lane) or not, for 256, 32 and 1
/// lanes per row, and rows split across blocks.
#[test]
fn softmax_plans_cover_every_path() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    // (shape, dimension, split, lanes per row, elements per lane in registers)
    type Case = (&'static [usize], usize, bool, i32, i32);
    let cases: [Case; 11] = [
        (&[300, 4096], 1, false, 256, 16),
        (&[300, 4097], 1, false, 256, 0),
        (&[3000, 1000], 1, false, 256, 4),
        (&[5000, 100], 1, false, 32, 4),
        (&[5000, 255], 1, false, 32, 8),
        (&[100000, 16], 1, false, 1, 16),
        (&[20, 7], 0, false, 1, 0),
        (&[4, 100000], 1, true, 256, 0),
        (&[100000, 3], 0, true, 1, 0),
        (&[1, 8192], 1, true, 256, 0),
        (&[], 0, false, 1, 1),
    ];
    for (shape, dim, split, group, cache) in cases {
        let t = crate::Tensor::uninit_on(crate::Shape::new(shape), DType::F32, Device::Rocm(0));
        let (s, g, c) = super::reduce::softmax_plan(&t.data(), dim);
        assert_eq!(s, split, "{shape:?} {dim}");
        assert_eq!(g, group, "{shape:?} {dim}");
        if !split {
            assert_eq!(c, cache, "{shape:?} {dim}");
        }
    }
}

/// The host picks the first check that found a position out of range, in the order of the
/// checks, whatever the positions: a slot holds a 64-bit position (`u64::MAX` for none), so
/// positions near 2^63 can't collide with the sentinel (review round 115, R132).
#[test]
fn the_first_check_with_a_violation_wins() {
    let slots = |words: &[u64]| -> Vec<u8> { words.iter().flat_map(|w| w.to_ne_bytes()).collect() };
    let none = u64::MAX;
    let big = (1u64 << 63) - 1;
    let s = slots(&[none, 0, 1 << 60, 7, 0, 9]);
    assert_eq!(
        index::first_violation(&s, &[true, true, true]),
        Some((1, 7))
    );
    // A check that didn't run (an empty index) doesn't count, whatever its slot holds.
    assert_eq!(
        index::first_violation(&s, &[true, false, true]),
        Some((2, 9))
    );
    let s = slots(&[big, -5i64 as u64, 0, 1]);
    assert_eq!(index::first_violation(&s, &[true, true]), Some((0, -5)));
    let s = slots(&[none, 3, none, 4]);
    assert_eq!(index::first_violation(&s, &[true, true]), None);
}

/// The workspace sizes of the sorts (index_add, scatter_add, max_pool2d backward), of
/// overwriting and of masks: exactly the C formula up to the largest size whose byte count fits
/// in an i64, and a failure beyond it rather than a wrapped or negative size (review round 131,
/// R154). The model recomputes the formula in i128.
#[test]
fn workspace_sizes_fail_instead_of_overflowing() {
    let ceil = |n: i128, d: i128| (n + d - 1) / d;
    // 4 words per pair, a count per digit and 2048-pair tile, the scan's words (two per chunk of
    // 4096 counts, and the total).
    let sort = |n: i128| -> i128 {
        if n == 0 {
            return 0;
        }
        let counts = 256 * ceil(n, 2048);
        8 * (4 * n + counts + 2 * ceil(counts, 4096) + 1)
    };
    let mask = |n: i128| -> i128 {
        let tiles = ceil(n, 16384);
        8 * (tiles + 2 * ceil(tiles, 4096) + 1)
    };
    let max = i64::MAX as i128;
    // The largest n whose sort workspace fits.
    let (mut lo, mut hi) = (0i128, max);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if sort(mid) <= max {
            lo = mid
        } else {
            hi = mid - 1
        }
    }
    let largest = lo as i64;
    type Sizing = fn(i64) -> Result<i64, Failure>;
    let sizings: [(&str, Sizing); 3] = [
        ("index_add", |n| {
            let mut b = -1;
            // SAFETY: a valid output location.
            call(unsafe { ffi::hmr_index_add_workspace(n, 0, &mut b) }).map(|()| b)
        }),
        ("scatter_add", |n| {
            let mut b = -1;
            // SAFETY: as above.
            call(unsafe { ffi::hmr_scatter_add_workspace(n, &mut b) }).map(|()| b)
        }),
        ("max_pool2d_backward", |n| {
            let mut b = -1;
            // SAFETY: as above.
            call(unsafe { ffi::hmr_max_pool2d_backward_workspace(n, &mut b) }).map(|()| b)
        }),
    ];
    let too_large = |name: &str, n: i64, r: Result<i64, Failure>| match r {
        Err(f) => assert_eq!(f.message, "the workspace is too large", "{name} {n}"),
        Ok(b) => panic!("{name} {n}: {b} bytes"),
    };
    for (name, sizing) in sizings {
        for n in [
            0,
            1,
            2047,
            2048,
            2049,
            (1 << 20) + 1,
            1 << 40,
            largest - 1,
            largest,
        ] {
            assert_eq!(
                sizing(n).map(i128::from).ok(),
                Some(sort(n.into())),
                "{name} {n}"
            );
        }
        for n in [largest + 1, 1 << 58, 1 << 59, 1 << 61, 1 << 62, i64::MAX] {
            too_large(name, n, sizing(n));
        }
    }
    let overwrite = |size: i64| {
        let mut b = -1;
        // SAFETY: a valid output location.
        call(unsafe { ffi::hmr_index_overwrite_workspace(size, &mut b) }).map(|()| b)
    };
    assert_eq!(overwrite(i64::MAX / 8).ok(), Some(i64::MAX / 8 * 8));
    too_large(
        "index_overwrite",
        i64::MAX / 8 + 1,
        overwrite(i64::MAX / 8 + 1),
    );
    too_large("index_overwrite", i64::MAX, overwrite(i64::MAX));
    for n in [0, 1, 16384, 16385, 1 << 40, i64::MAX] {
        let (mut b, mut total) = (-1, -1);
        // SAFETY: valid output locations.
        call(unsafe { ffi::hmr_mask_workspace(n, &mut b, &mut total) }).unwrap();
        assert_eq!(i128::from(b), mask(n.into()), "mask {n}");
    }
}

/// The value at a logical position of an index tensor, read by the second step of a check, for
/// positions as large as a tensor's logical shape allows (below 2^63), in views of two elements
/// with zero strides; the kernels compute offsets in 64 bits.
#[test]
fn values_are_read_at_large_logical_positions() {
    let _lock = memory_lock();
    use crate::tensor::{Layout, TensorData};
    let base = crate::tensor([11i64, 22]).to(crate::Device::Rocm(0));
    let data = base.data();
    let view = |shape: &[usize], strides: &[usize]| TensorData {
        layout: Layout {
            shape: crate::Shape::new(shape),
            strides: crate::Strides::new(strides),
            offset: 0,
        },
        ..data.clone()
    };
    let cases: [(&[usize], &[usize], u64, i64); 5] = [
        (&[2, 1 << 60], &[1, 0], 1 << 60, 22),
        (&[2, 1 << 60], &[1, 0], (1 << 60) - 1, 11),
        (&[2, 1 << 60], &[1, 0], (1 << 61) - 1, 22),
        (&[1 << 62, 2], &[0, 1], (1 << 63) - 1, 22),
        (&[1 << 62, 2], &[0, 1], (1 << 63) - 2, 11),
    ];
    let slots = crate::Tensor::uninit_on(crate::Shape::new(&[2]), crate::DType::I64, base.device());
    for (shape, strides, position, expected) in cases {
        let index = view(shape, strides);
        let [desc] = expect(copy::descs_with_dims(
            "test",
            [&index],
            [0],
            &shape
                .iter()
                .zip(strides)
                .map(|(&n, &s)| (n, [s as i64]))
                .collect::<Vec<_>>(),
        ));
        write_host(&slots.data(), &[position as i64, 0]);
        let ctx = copy::buffer("test", &data).context();
        let slot = copy::buffer("test", &slots.data()).ptr().cast();
        // SAFETY: the description lies inside `base`'s two elements (zero strides elsewhere);
        // `slot` is two words of device memory.
        expect(call(unsafe {
            ffi::hmr_test_index_value(ctx.raw(), &desc, slot)
        }));
        let got = read_host::<i64>(&slots.data());
        assert_eq!(got, [position as i64, expected], "{shape:?} at {position}");
    }
}

/// The geometry of a max pooling of `input` with these options (no ceil mode).
fn pool_geometry(
    input: &crate::Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
) -> crate::ops::Pool2d {
    let o = crate::nn::functional::MaxPool2dOptions {
        stride: Some(stride),
        padding,
        dilation,
        ..crate::nn::functional::MaxPool2dOptions::new(kernel)
    };
    crate::nn::functional::max_pool2d_geometry(input, &o)
}

/// The backward of max_pool2d checks the indices on the GPU and reports the first offending one
/// in row-major order, with the CPU's message.
#[test]
fn max_pool2d_backward_checks_its_indices() {
    let _lock = memory_lock();
    for device in [crate::Device::Cpu, crate::Device::Rocm(0)] {
        let grad = crate::ones_with([1, 2, 2, 2], device);
        let input = crate::zeros_with([1, 2, 4, 4], device);
        let indices = crate::tensor([0i64, 5, 16, 3, 1, -1, 2, 99])
            .reshape([1, 2, 2, 2])
            .to(device);
        let g = pool_geometry(&input, [2, 2], [2, 2], [0, 0], [1, 1]);
        let message = panic_message(|| {
            drop(crate::ops::max_pool2d_backward(
                &grad, &input, &indices, &g, None,
            ))
        });
        assert_eq!(
            message, "max_pool2d index 16 is outside a plane of 16 elements",
            "{device}"
        );
    }
}

#[test]
fn max_pool2d_forward_proof_requires_the_same_storage_and_version() {
    use crate::Device;
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::ones_with([1, 4, 4], gpu);
    let g = crate::ops::Pool2d {
        kernel: [2, 2],
        stride: [2, 2],
        padding: [0, 0],
        dilation: [1, 1],
        output: [2, 2],
    };
    let (y, indices) = crate::ops::max_pool2d_with_indices(&x, g);
    let storage = indices.data().storage;
    let proof = Some((std::sync::Arc::as_ptr(&storage) as usize, storage.version()));
    let grad = crate::ones_like(&y);
    let out = crate::ops::max_pool2d_backward(&grad, &x, &indices, &g, proof);
    assert_eq!(
        out.to_vec::<f32>(),
        [
            1., 0., 1., 0., 0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 0., 0.
        ]
    );
    let bad = crate::full_with(indices.shape(), 16i64, (indices.dtype(), gpu));
    for wrong_indices in [&bad, &indices] {
        if wrong_indices.is_same(&indices) {
            indices.fill_(16i64);
        }
        let msg = panic_message(|| {
            drop(crate::ops::max_pool2d_backward(
                &grad,
                &x,
                wrong_indices,
                &g,
                proof,
            ));
        });
        assert_eq!(msg, "max_pool2d index 16 is outside a plane of 16 elements");
    }
}

/// Checked `max_pool2d_backward` (`forward_indices: None`) still exercises `pool_check_kernel`
/// across the 65536-thread dispatch window after O3 bypasses the check for forward-owned indices.
#[test]
fn max_pool2d_check_kernel_in_dispatch_window() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for (c, h, w) in [(16usize, 32usize, 128usize), (16, 64, 128), (241, 8, 32)] {
        let x_cpu = crate::arange_with(c * h * w, DType::F32).reshape([1, c, h, w]);
        let x_gpu = x_cpu.to(gpu);
        let g = pool_geometry(&x_cpu, [2, 2], [2, 2], [0, 0], [1, 1]);
        let (y_cpu, idx_cpu) = crate::ops::max_pool2d_with_indices(&x_cpu, g);
        let (_, idx_gpu) = crate::ops::max_pool2d_with_indices(&x_gpu, g);
        let grad_cpu = crate::arange_with(y_cpu.num_elements(), DType::F32).reshape(y_cpu.shape());
        let grad_gpu = grad_cpu.to(gpu);
        let expected = crate::ops::max_pool2d_backward(&grad_cpu, &x_cpu, &idx_cpu, &g, None);
        let actual = crate::ops::max_pool2d_backward(&grad_gpu, &x_gpu, &idx_gpu, &g, None);
        assert_same_bits(&actual, &expected, &format!("pool_check ({c},{h},{w})"));
    }
}

/// The backward of max_pool2d takes the gather path for the indices of the forward pass, and the
/// sort path for indices inside the plane but outside their windows, which only
/// internal callers can give; forced on the same input, both paths give the CPU's bits (step
/// 4c). The check and the gather, and the forward tile kernel, are run with both their
/// coordinate types.
#[test]
fn max_pool2d_backward_chooses_its_path() {
    for wide in [false, true] {
        // SAFETY: a testing hook without preconditions.
        unsafe { ffi::hmr_test_wide_pool(wide as i32) };
        let result = std::panic::catch_unwind(pool_paths);
        // SAFETY: as above.
        unsafe { ffi::hmr_test_wide_pool(0) };
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    }
}

fn pool_paths() {
    use super::index::{FORCE_POOL_PATH, LAST_POOL_PATH, PoolPath};
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let bits = |t: &Tensor| t.to(Device::Cpu).to(DType::F64).to_vec::<f64>();
    let run = |grad: &Tensor, x: &Tensor, indices: &Tensor, g: &crate::ops::Pool2d, force| {
        FORCE_POOL_PATH.set(force);
        LAST_POOL_PATH.set(None);
        let out = crate::ops::max_pool2d_backward(grad, x, indices, g, None);
        FORCE_POOL_PATH.set(None);
        (bits(&out), LAST_POOL_PATH.get())
    };
    let geometries = [
        ([3, 3], [2, 2], [1, 1], [1, 1]),
        ([2, 3], [1, 2], [1, 0], [2, 1]),
        ([3, 3], [2, 2], [0, 0], [2, 2]),
        ([2, 2], [3, 3], [0, 0], [1, 1]),
    ];
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        for (kernel, stride, padding, dilation) in geometries {
            let what = format!("{dtype} {kernel:?} {stride:?} {padding:?} {dilation:?}");
            // Few distinct values: ties, so windows overlap on the same maxima.
            let x = crate::randint_with(0, 3, [2, 3, 11, 13], gpu).to(dtype);
            let g = pool_geometry(&x, kernel, stride, padding, dilation);
            let (y, indices) = crate::ops::max_pool2d_with_indices(&x, g);
            // The forward tile kernel, with this coordinate type, picks the CPU's maxima.
            let (y_cpu, indices_cpu) = crate::ops::max_pool2d_with_indices(&x.to(Device::Cpu), g);
            assert_eq!(bits(&y), bits(&y_cpu), "{what}: forward");
            assert_eq!(
                indices.to(Device::Cpu).to_vec::<i64>(),
                indices_cpu.to_vec::<i64>(),
                "{what}: forward indices"
            );
            let grad = crate::randn_with(y.shape(), gpu).to(dtype);
            let cpu = crate::ops::max_pool2d_backward(
                &grad.to(Device::Cpu),
                &x.to(Device::Cpu),
                &indices.to(Device::Cpu),
                &g,
                None,
            );
            let (chosen, path) = run(&grad, &x, &indices, &g, None);
            assert_eq!(path, Some(PoolPath::Gather), "{what}");
            assert_eq!(chosen, bits(&cpu), "{what}");
            let (sorted, path) = run(&grad, &x, &indices, &g, Some(PoolPath::Sort));
            assert_eq!(path, Some(PoolPath::Sort), "{what}");
            assert_eq!(sorted, chosen, "{what}");
            // The gather writes every element from zero: it doesn't need a zero-filled output.
            let out = crate::full_with(x.shape(), f64::NAN, (dtype, gpu));
            crate::backend::max_pool2d_backward(
                &out.data(),
                &grad.data(),
                &indices.data(),
                &g,
                None,
            );
            assert_eq!(LAST_POOL_PATH.get(), Some(PoolPath::Gather), "{what}");
            assert_eq!(bits(&out), chosen, "{what}: into NaNs");
        }
    }
    // One index inside the plane but outside its window, before or after it along the
    // rows or the columns (the windows of 2 x 2 / 2 over 4 x 8 start at 0, 2, 4, 6 and 16 to
    // 22): the check sends it to the sort path, which matches the CPU; gathering would drop it,
    // unless it is among the four neighbours of a row that one thread computes.
    for device in [Device::Cpu, gpu] {
        let x = crate::zeros_with([1, 1, 4, 8], device);
        let g = pool_geometry(&x, [2, 2], [2, 2], [0, 0], [1, 1]);
        let grad = crate::tensor([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .reshape([1, 1, 2, 4])
            .to(device);
        for picked in [
            [4i64, 2, 4, 6, 16, 18, 20, 22],
            [0, 2, 3, 6, 16, 18, 20, 22],
            [16, 2, 4, 6, 16, 18, 20, 22],
            [0, 2, 4, 6, 8, 18, 20, 22],
        ] {
            let indices = crate::tensor(picked).reshape([1, 1, 2, 4]).to(device);
            let mut expected = vec![0.0; 32];
            for (k, i) in picked.into_iter().enumerate() {
                expected[i as usize] += (k + 1) as f64;
            }
            if device == Device::Cpu {
                let out = crate::ops::max_pool2d_backward(&grad, &x, &indices, &g, None);
                assert_eq!(bits(&out), expected, "{picked:?}");
                continue;
            }
            let (chosen, path) = run(&grad, &x, &indices, &g, None);
            assert_eq!(path, Some(PoolPath::Sort), "{picked:?}");
            assert_eq!(chosen, expected, "{picked:?}");
            let (gathered, _) = run(&grad, &x, &indices, &g, Some(PoolPath::Gather));
            assert_ne!(
                gathered, expected,
                "{picked:?}: the case must tell the paths apart"
            );
        }
        if device == Device::Cpu {
            continue;
        }
        // Between the positions of a dilated window (0, 2, 4): the gather visits only the
        // windows that cover a position, so this goes to the sort too (review round 135, R159).
        let row = crate::zeros_with([1, 1, 1, 5], device);
        let dilated = pool_geometry(&row, [1, 3], [1, 1], [0, 0], [1, 2]);
        let one = crate::tensor([5.0f32]).reshape([1, 1, 1, 1]);
        let between = crate::tensor([1i64]).reshape([1, 1, 1, 1]);
        let (got, path) = run(&one.to(device), &row, &between.to(device), &dilated, None);
        assert_eq!(path, Some(PoolPath::Sort));
        assert_eq!(got, [0.0, 5.0, 0.0, 0.0, 0.0]);
        let cpu =
            crate::ops::max_pool2d_backward(&one, &row.to(Device::Cpu), &between, &dilated, None);
        assert_eq!(bits(&cpu), got);
        let (gathered, _) = run(
            &one.to(device),
            &row,
            &between.to(device),
            &dilated,
            Some(PoolPath::Gather),
        );
        assert_ne!(gathered, got, "the case must tell the paths apart");
        // With an index outside the plane as well, that one is reported, as on the CPU.
        let x = crate::zeros_with([1, 1, 4, 4], device);
        let g = pool_geometry(&x, [2, 2], [2, 2], [0, 0], [1, 1]);
        let grad = crate::ones_with([1, 1, 2, 2], device);
        let bad = crate::tensor([15i64, 16, 5, 10])
            .reshape([1, 1, 2, 2])
            .to(device);
        let message =
            panic_message(|| drop(crate::ops::max_pool2d_backward(&grad, &x, &bad, &g, None)));
        assert_eq!(
            message,
            "max_pool2d index 16 is outside a plane of 16 elements"
        );
    }
}

/// The gather visits exactly the windows that cover each input position, however large the
/// dilation (review round 135, R159): its own walk, counted on the host over a plane, against the
/// windows of `Pool2d::window` that hold each position. The span of a dilated window would visit
/// 4,328,587,264 pairs for 512 x 512 with kernel 2 and dilation 256, against 262,144.
#[test]
fn max_pool2d_gather_visits_only_covering_windows() {
    let covering = |g: &crate::ops::Pool2d, d: usize, n: usize| -> i64 {
        (0..g.output[d])
            .map(|o| {
                let (first, end) = g.window(d, o, n);
                (first..end).step_by(g.dilation[d]).count() as i64
            })
            .sum()
    };
    let mut cases = vec![
        (
            [512, 512],
            [2, 2],
            [1, 1],
            [0, 0],
            [256, 256],
            Some(262_144),
        ),
        ([64, 64], [3, 3], [1, 1], [0, 0], [16, 16], Some(9_216)),
        ([9, 9], [3, 3], [2, 2], [0, 0], [2, 2], Some(81)),
        ([112, 112], [3, 3], [2, 2], [1, 1], [1, 1], Some(27_889)),
        ([9, 17], [2, 3], [1, 2], [1, 1], [1, 3], None),
        ([20, 30], [5, 4], [3, 2], [2, 1], [7, 1], None),
    ];
    for kernel in [[2, 2], [3, 2], [3, 3]] {
        for stride in [[1, 2], [2, 1], [3, 3]] {
            for padding in [[0, 0], [1, 0], [1, 1]] {
                for dilation in [[1, 1], [2, 1], [3, 4]] {
                    cases.push(([9, 11], kernel, stride, padding, dilation, None));
                }
            }
        }
    }
    let mut counted = 0;
    for (shape, kernel, stride, padding, dilation, expected) in cases {
        let what = format!("{shape:?} {kernel:?} {stride:?} {padding:?} {dilation:?}");
        let x = crate::zeros_with([1, 1, shape[0], shape[1]], crate::Device::Meta);
        let o = crate::nn::functional::MaxPool2dOptions {
            stride: Some(stride),
            padding,
            dilation,
            ..crate::nn::functional::MaxPool2dOptions::new(kernel)
        };
        // Geometries PyTorch rejects, or with windows of only padding, are skipped.
        let Ok(g) = std::panic::catch_unwind(|| crate::nn::functional::max_pool2d_geometry(&x, &o))
        else {
            assert!(expected.is_none(), "{what}: rejected");
            continue;
        };
        let exact = covering(&g, 0, shape[0]) * covering(&g, 1, shape[1]);
        if let Some(e) = expected {
            assert_eq!(exact, e, "{what}");
        }
        let words = super::pool::geometry_words(&g);
        let mut count = 0;
        // SAFETY: valid pointers; a host-only testing hook.
        expect(call(unsafe {
            ffi::hmr_test_pool_candidates(
                words.as_ptr(),
                shape[0] as i64,
                shape[1] as i64,
                g.output[0] as i64,
                g.output[1] as i64,
                &mut count,
            )
        }));
        assert_eq!(count, exact, "{what}");
        counted += 1;
    }
    assert!(counted >= 60, "{counted} geometries counted");
}

/// The coordinates of a mask with more tiles than one chunk of the device scan (4096 tiles of
/// 16384 elements), against a mask whose true elements are known: every 7th.
#[test]
fn masks_beyond_one_chunk_of_the_scan_compact_in_order() {
    let _lock = memory_lock();
    let (rows, cols) = (10_000usize, 7_000usize);
    let mask = crate::zeros_with([rows, cols], (crate::DType::Bool, crate::Device::Rocm(0)));
    mask.reshape([-1, 7]).select(1, 0).fill_(true);
    let coords = mask_coordinates(&mask.data());
    assert_eq!(coords.len(), 2);
    let r = read_host::<i64>(&coords[0]);
    let c = read_host::<i64>(&coords[1]);
    assert_eq!(r.len(), rows * cols / 7);
    for (k, (&r, &c)) in r.iter().zip(&c).enumerate() {
        let linear = 7 * k;
        assert_eq!(
            (r as usize, c as usize),
            (linear / cols, linear % cols),
            "{k}"
        );
    }
}

/// Timings of the indexing kernels on representative shapes (M4.14 item 13: the synchronization
/// of the device checks), printed; run on demand with
/// `cargo test --release --features rocm --lib -- --ignored indexing_timings --nocapture`.
#[test]
#[ignore = "a measurement, run on demand"]
fn indexing_timings() {
    use crate::backend::Bounds;
    use crate::{DType, Device, Shape, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let time = |name: &str, f: &dyn Fn()| {
        for _ in 0..3 {
            f();
        }
        synchronize(0);
        let reps = 20;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            f();
        }
        synchronize(0);
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        println!("{name:<64} {us:>10.1} us");
    };
    let tokens = crate::randint_with(0, 32000, [2048], gpu);
    // Embedding lookup: Llama's table, 2048 tokens.
    let table = crate::zeros_with([32000, 4096], (DType::F16, gpu));
    let picked = Tensor::uninit_on(Shape::new(&[2048, 4096]), DType::F16, gpu);
    for bounds in [Bounds::NonNegative, Bounds::Valid] {
        time(
            &format!("index_select [32000, 4096] f16, 2048 rows, {bounds:?}"),
            &|| {
                crate::backend::index_select(
                    &picked.data(),
                    &table.data(),
                    0,
                    &tokens.data(),
                    bounds,
                )
            },
        );
    }
    time(
        "out_of_range of 2048 tokens (check + read-back only)",
        &|| {
            let _ = crate::backend::out_of_range(&tokens.data(), 0, 32000, None);
        },
    );
    // Its backward: 2048 rows added into the table, f32.
    let table32 = crate::zeros_with([32000, 4096], (DType::F32, gpu));
    let rows = crate::ones_with([2048, 4096], (DType::F32, gpu));
    for bounds in [Bounds::NonNegative, Bounds::Valid] {
        time(
            &format!("index_add 2048 rows into [32000, 4096] f32, {bounds:?}"),
            &|| crate::backend::index_add(&table32.data(), 0, &tokens.data(), &rows.data(), bounds),
        );
    }
    // NLL over Llama's logits: gather and its backward, a scatter_add.
    let logits = crate::zeros_with([2048, 32000], (DType::F32, gpu));
    let target = tokens.reshape([2048, 1]);
    let one = Tensor::uninit_on(Shape::new(&[2048, 1]), DType::F32, gpu);
    time("gather [2048, 32000] f32 at [2048, 1]", &|| {
        crate::backend::gather(
            &one.data(),
            &logits.data(),
            1,
            &target.data(),
            crate::backend::Bounds::NonNegative,
        )
    });
    time("scatter_add [2048, 1] into [2048, 32000] f32", &|| {
        crate::backend::scatter_add(
            &logits.data(),
            1,
            &target.data(),
            &one.data(),
            crate::backend::Bounds::NonNegative,
        )
    });
    // The max pooling of ResNet-50's stem (3x3, stride 2, padding 1; batch 32) and of
    // ResNet-18's at batch 1, and its backward on both paths.
    use super::index::{FORCE_POOL_PATH, PoolPath};
    let o = crate::nn::functional::MaxPool2dOptions {
        stride: Some([2, 2]),
        padding: [1, 1],
        ..crate::nn::functional::MaxPool2dOptions::new([3, 3])
    };
    // And the case of review round 135 (R159): a dilation far larger than the kernel.
    let r159 = crate::nn::functional::MaxPool2dOptions {
        stride: Some([1, 1]),
        dilation: [256, 256],
        ..crate::nn::functional::MaxPool2dOptions::new([2, 2])
    };
    for (shape, o, name) in [
        ([32usize, 64, 112, 112], o, "3x3/2"),
        ([1, 64, 112, 112], o, "3x3/2"),
        ([1, 1, 512, 512], r159, "2x2/1, dilation 256"),
    ] {
        let x = crate::randn_with(shape, gpu);
        let (y, indices) = crate::nn::functional::max_pool2d_with_indices(&x, o);
        let geometry = crate::nn::functional::max_pool2d_geometry(&x, &o);
        time(&format!("max_pool2d {shape:?} f32 {name}"), &|| {
            drop(crate::nn::functional::max_pool2d_with_indices(&x, o))
        });
        let g = crate::randn_with(y.shape(), gpu);
        for (path, name) in [
            (PoolPath::Gather, "check, gather"),
            (PoolPath::Sort, "check, sort, add"),
        ] {
            FORCE_POOL_PATH.set(Some(path));
            time(&format!("  its backward ({name})"), &|| {
                drop(crate::ops::max_pool2d_backward(
                    &g, &x, &indices, &geometry, None,
                ))
            });
            FORCE_POOL_PATH.set(None);
        }
    }
    time("adaptive_avg_pool2d [32, 2048, 7, 7] -> [2, 3]", &|| {
        drop(crate::nn::functional::adaptive_avg_pool2d(
            &crate::zeros_with([32, 2048, 7, 7], gpu),
            [2, 3],
        ))
    });
    // Masks of 2^20 to 2^26 elements, half true.
    for e in [20, 24, 26] {
        let m = crate::rand_with([1usize << e], gpu).less(0.5);
        time(&format!("mask coordinates of 2^{e} elements"), &|| {
            drop(mask_coordinates(&m.data()))
        });
    }
}

/// The description of `x @ y` (3-D GPU tensors) for the library.
fn gemm_desc(x: &crate::Tensor, y: &crate::Tensor) -> ffi::hmr_gemm_desc {
    let out = crate::Tensor::uninit_on(
        crate::Shape::new(&[x.size(0), x.size(1), y.size(2)]),
        x.dtype(),
        x.device(),
    );
    let g = crate::backend::Gemm {
        a: &x.data(),
        b: &y.data(),
        sum_batches: false,
        scale: None,
    };
    super::matmul::describe(&out.data(), &g)
}

#[test]
fn gemm_selection_classifies_the_layouts() {
    let _lock = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let t = |shape: &[usize]| crate::zeros_with(shape.to_vec(), gpu);
    // [B, M, K] and [B, K, N], each stored row-major (N) or transposed (T), or neither.
    let n = |b: usize, r: usize, c: usize| t(&[b, r, c]);
    let tr = |b: usize, r: usize, c: usize| t(&[b, c, r]).transpose(1, 2);
    let strided = |b: usize, r: usize, c: usize| t(&[b, r, c, 2]).select(3, 1);
    let cases = [
        (n(2, 3, 4), n(2, 4, 5), ffi::HMR_GEMM_NN),
        (n(2, 3, 4), tr(2, 4, 5), ffi::HMR_GEMM_NT),
        (tr(2, 3, 4), n(2, 4, 5), ffi::HMR_GEMM_TN),
        (tr(2, 3, 4), tr(2, 4, 5), ffi::HMR_GEMM_TT),
        (strided(2, 3, 4), n(2, 4, 5), ffi::HMR_GEMM_STRIDED),
        (n(2, 3, 4), strided(2, 4, 5), ffi::HMR_GEMM_STRIDED),
        // A dimension of 1 has any stride: a column of B is both N and T, a row of A with a
        // stride of 2 along k is T (not N).
        (tr(1, 3, 4), n(1, 4, 1), ffi::HMR_GEMM_TN),
        // A column of B stored transposed (column stride 4) is N too.
        (n(1, 3, 4), tr(1, 4, 1), ffi::HMR_GEMM_NN),
        (strided(1, 1, 4), tr(1, 4, 5), ffi::HMR_GEMM_TT),
    ];
    for (i, (x, y, layout)) in cases.iter().enumerate() {
        let d = gemm_desc(x, y);
        assert_eq!(super::matmul::select(&d).1, *layout, "case {i}");
    }
    assert_eq!(super::matmul::path_name(ffi::HMR_GEMM_GENERIC), "generic");
}

#[test]
fn gemm_paths_can_be_forced_and_refuse_what_they_dont_take() {
    let _lock = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let x = crate::zeros_with([1, 2, 3], gpu);
    let y = crate::zeros_with([1, 3, 4], gpu);
    let d = gemm_desc(&x, &y);
    let message = |f: &dyn Fn()| {
        let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("panics");
        e.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    super::matmul::force_path(Some(ffi::HMR_GEMM_GENERIC));
    assert_eq!(super::matmul::select(&d).0, ffi::HMR_GEMM_GENERIC);
    super::matmul::force_path(Some(ffi::HMR_GEMM_PATHS));
    let m = message(&|| {
        let _ = super::matmul::select(&d);
    });
    super::matmul::force_path(None);
    assert_eq!(
        m,
        format!(
            "matrix product path {0} can't take this description: unknown path {0}",
            ffi::HMR_GEMM_PATHS
        )
    );
    assert!(message(&|| drop(super::matmul::path_name(ffi::HMR_GEMM_PATHS))).contains("unknown"));
    // Bool has no path; the library refuses it with the CPU's message.
    let mut h = d;
    h.dtype = crate::DType::Bool as i32;
    assert_eq!(
        message(&|| {
            let _ = super::matmul::select(&h);
        }),
        "matmul is not supported for Bool tensors"
    );
}

/// A description of a contiguous F32 product `[batch, m, k] @ [batch, k, n]` in `layout` (only
/// the sizes, strides and alignment matter to the selection; nothing is read).
fn sized_desc(layout: i32, [batch, m, k, n]: [i64; 4]) -> ffi::hmr_gemm_desc {
    // SAFETY: all-zero bytes are a valid description.
    let mut d: ffi::hmr_gemm_desc = unsafe { std::mem::zeroed() };
    d.dtype = crate::DType::F32 as i32;
    (d.batch, d.m, d.n, d.k) = (batch, m, n, k);
    let fake = 256 as *const std::ffi::c_void;
    (d.a, d.b, d.c, d.out) = (fake, fake, fake, fake.cast_mut());
    d.a_strides = match layout {
        ffi::HMR_GEMM_TN | ffi::HMR_GEMM_TT => [m * k, 1, m],
        _ => [m * k, k, 1],
    };
    d.b_strides = match layout {
        ffi::HMR_GEMM_NT | ffi::HMR_GEMM_TT => [k * n, 1, k],
        _ => [k * n, n, 1],
    };
    d.out_strides = [m * n, n, 1];
    d
}

/// The selection rules: rocm-exp's measured preferences (LOG.md, the S and V2 S9v2 configuration
/// tables) where the S paths take the description, the generic path otherwise.
#[test]
fn gemm_selection_follows_the_measured_rules() {
    use ffi::*;
    let (nn, nt, tn) = (HMR_GEMM_NN, HMR_GEMM_NT, HMR_GEMM_TN);
    let cases = [
        // NN, NT (from M = 2) and TN with M <= 64 take FS (M4-Perf step 2) where it takes the
        // description; M >= 128, N >= 128, K >= 64 take S9v2 (M4 step 5d, rocm-exp V2); the shapes
        // between keep S8/S7 (K < 64 or N < 128 tile, else split-K).
        (nn, [1, 1, 4096, 4096], HMR_GEMM_FS_NN),
        (nn, [1, 16, 11008, 4096], HMR_GEMM_FS_NN),
        (nn, [1, 64, 4096, 4096], HMR_GEMM_FS_NN),
        (nn, [1, 64, 1, 1], HMR_GEMM_FS_NN),
        (nn, [3, 64, 4096, 4096], HMR_GEMM_FS_NN),
        (nn, [1, 65, 4096, 4096], HMR_GEMM_S09V2_PWS4_BXS_NN),
        // 64 < M < 128, one batch ([batch, M, K, N]): S9v2's split-K from K = 1024 on, and from
        // K = 256 on up to N = 1024 or M = 32 (M4-Perf step 1; M <= 32 now only where FS refuses
        // a factor spanning 2^31 bytes or more).
        (nn, [1, 127, 4096, 4096], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 127, 11008, 4096], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 65, 1024, 11008], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 65, 1023, 1024], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 65, 1023, 1025], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 65, 1024, 1025], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 65, 255, 64], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 32, 256, 1 << 21], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 32, 255, 1 << 23], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 127, 256, 1024], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [2, 127, 4096, 4096], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 128, 63, 4096], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 128, 4096, 127], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 128, 4096, 4096], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 128, 11008, 4096], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 128, 4095, 4096], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 128, 4096, 4097], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 128, 4096, 6144], HMR_GEMM_S09V2_PWS4_BXS_NN),
        (nn, [1, 128, 4096, 6145], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 128, 4096, 11008], HMR_GEMM_S09V2_PH_BXS_NN),
        // Single-wave (<= 32 128x128 blocks) NN with N % 4 != 0 keeps s08a_s7a5_unal for short
        // K < 192 (R172); above 32 blocks, s08a spills to a second wave while ph stays faster.
        (nn, [1, 128, 64, 129], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 128, 64, 132], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 128, 191, 255], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 128, 192, 255], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 512, 64, 1023], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 129, 64, 2049], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 385, 64, 1791], HMR_GEMM_S09V2_PH_BXS_NN),
        // Wave-quantization selection between ph and pw (round 147, R176):
        // - <= 32 wide blocks (e.g. 1024^3, 129x4096, 4096x256, 385x2048) prefer ph;
        // - tail-wave shapes where ph saves > 4% wave steps (385x2049, 385x3072, 6144x256)
        //   prefer ph; equal-wave shapes (385x3073, 6272x256, 2048^3) and large squares where
        //   the saving is <= 4% (4097^3, 8193^3, 100352x256) take pw.
        (nn, [1, 1024, 64, 1023], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 1024, 1024, 1024], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 129, 4096, 4096], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 385, 256, 2048], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 385, 256, 2049], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 385, 256, 3072], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 385, 256, 3073], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 25088, 1152, 128], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 25088, 1152, 255], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 6144, 64, 256], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 6272, 2304, 256], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 100352, 64, 256], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 1568, 4608, 512], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 3968, 64, 256], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 4096, 64, 256], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 1000, 1000, 1000], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [1, 2048, 2048, 2048], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 4096, 4096, 4096], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 4097, 4097, 4097], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 8192, 8192, 8192], HMR_GEMM_S09V2_PW_BXS_NN),
        (nn, [1, 8193, 8193, 8193], HMR_GEMM_S09V2_PW_BXS_NN),
        // Batches: no split-K (measured with one batch only); total grid blocks = tiles * batch.
        (nn, [2, 1, 4096, 4096], HMR_GEMM_FS_NN),
        (nn, [2, 127, 11008, 4096], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [2, 128, 11008, 4096], HMR_GEMM_S09V2_PH_BXS_NN),
        (nn, [2, 1024, 1024, 1024], HMR_GEMM_S09V2_PW_BXS_NN),
        // NT.
        (nt, [1, 1, 4096, 4096], HMR_GEMM_S08B_NARROW_NT),
        (nt, [3, 16, 4096, 11008], HMR_GEMM_FS_NT),
        (nt, [1, 127, 11008, 4096], HMR_GEMM_S09V2_PWS4_BXS_NT),
        (nt, [1, 127, 4096, 4096], HMR_GEMM_S09V2_PWS4_BXS_NT),
        (nt, [1, 127, 255, 4096], HMR_GEMM_S08B_S7G1_NT),
        (nt, [1, 128, 63, 4096], HMR_GEMM_S08B_S7G1_NT),
        (nt, [1, 128, 4096, 127], HMR_GEMM_S08B_S7G1_NT),
        (nt, [1, 128, 4096, 4096], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [1, 128, 4097, 4096], HMR_GEMM_S09V2_PWS4_BXS_NT),
        (nt, [1, 128, 4097, 6144], HMR_GEMM_S09V2_PWS4_BXS_NT),
        (nt, [1, 128, 4097, 6145], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [1, 128, 11008, 4096], HMR_GEMM_S09V2_PWS4_BXS_NT),
        (nt, [1, 128, 4096, 11008], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [2, 128, 11008, 4096], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [1, 385, 256, 2049], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [1, 385, 256, 3073], HMR_GEMM_S09V2_PW_BXS_NT),
        (nt, [1, 1024, 1024, 1024], HMR_GEMM_S09V2_PH_BXS_NT),
        (nt, [1, 2048, 2048, 2048], HMR_GEMM_S09V2_PW_BXS_NT),
        (nt, [1, 4097, 4097, 4097], HMR_GEMM_S09V2_PW_BXS_NT),
        // The narrow paths need k >= 32 M (NN) or 16 M (TN); NT needs the bound of its table for
        // the r rows of its instance (M rounded up to a power of two) and n < 4096, < 8192 or
        // larger (round 138, R161); below, the layout's tile path. FS takes these shapes except NT
        // at M = 1, so the other bounds are checked where FS refuses (a factor of 2^31 bytes or
        // more: N = 2^25).
        (nn, [1, 1, 32, 1 << 25], HMR_GEMM_S08C_NARROW_T256),
        (nn, [1, 1, 31, 1 << 25], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 4, 128, 1 << 25], HMR_GEMM_S08C_NARROW_T256),
        (nn, [1, 4, 127, 1 << 25], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 16, 512, 1 << 25], HMR_GEMM_S08C_NARROW_T256),
        (nn, [1, 16, 511, 1 << 25], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 4, 127, 4096], HMR_GEMM_FS_NN),
        (nt, [1, 1, 16, 4096], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 1, 15, 4096], HMR_GEMM_S08B_S8A1_NT),
        (nt, [1, 1, 15, 256], HMR_GEMM_S08B_S8A1_NT),
        (nt, [1, 1, 16, 8192], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 2, 16, 4096], HMR_GEMM_FS_NT),
        (nt, [1, 2, 15, 256], HMR_GEMM_FS_NT),
        (nt, [1, 3, 24, 1 << 25], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 3, 23, 1 << 25], HMR_GEMM_S08B_S8A1_NT),
        (nt, [1, 5, 80, 1 << 25], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 5, 79, 1 << 25], HMR_GEMM_S08B_S8A1_NT),
        (nt, [1, 9, 256, 1 << 25], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 9, 255, 1 << 25], HMR_GEMM_S08B_S8A1_NT),
        (nt, [1, 16, 255, 11008], HMR_GEMM_FS_NT),
        (nt, [3, 16, 351, 4096], HMR_GEMM_FS_NT),
        (nt, [1, 64, 4096, 4096], HMR_GEMM_FS_NT),
        // NT keeps the S paths at M <= 8 from K = 8192 on, and past M = 32 for K <= 128 with
        // N times the batches from 4096 on.
        (nt, [1, 8, 8192, 4096], HMR_GEMM_S08B_NARROW_NT),
        (nt, [1, 8, 8191, 4096], HMR_GEMM_FS_NT),
        (nt, [1, 9, 8192, 4096], HMR_GEMM_FS_NT),
        (nt, [32, 33, 64, 128], HMR_GEMM_S08B_S7G1_NT),
        (nt, [32, 32, 64, 128], HMR_GEMM_FS_NT),
        (nt, [31, 64, 64, 128], HMR_GEMM_FS_NT),
        (nt, [32, 64, 129, 128], HMR_GEMM_FS_NT),
        (nt, [1, 64, 128, 4096], HMR_GEMM_S08B_S7G1_NT),
        (nt, [1, 64, 128, 4095], HMR_GEMM_FS_NT),
        // Past M = 64, the swapped forms for N <= 32, and for N <= 64 from K = 256 on (NT: 1024).
        (nn, [1, 65, 64, 16], HMR_GEMM_FS_NN_SWAP),
        (nn, [1, 8192, 64, 32], HMR_GEMM_FS_NN_SWAP),
        (nn, [1, 8192, 64, 33], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 8192, 256, 64], HMR_GEMM_FS_NN_SWAP),
        (nn, [1, 8192, 255, 64], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [1, 8192, 4096, 65], HMR_GEMM_S08A_S7A5_UNAL),
        (nn, [32, 512, 512, 64], HMR_GEMM_FS_NN_SWAP),
        (nt, [1, 8192, 64, 32], HMR_GEMM_FS_NT_SWAP),
        (nt, [1, 8192, 1024, 64], HMR_GEMM_FS_NT_SWAP),
        (nt, [1, 8192, 1023, 64], HMR_GEMM_S08B_S8A1_NT),
        (tn, [1, 8192, 64, 32], HMR_GEMM_FS_TN_SWAP),
        (tn, [1, 8192, 256, 64], HMR_GEMM_FS_TN_SWAP),
        (tn, [1, 8192, 255, 64], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 16, 256, 1 << 25], HMR_GEMM_S08B_NARROW_TN),
        (tn, [1, 16, 255, 1 << 25], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 2, 32, 1 << 25], HMR_GEMM_S08B_NARROW_TN),
        (tn, [1, 2, 31, 1 << 25], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 2, 31, 4096], HMR_GEMM_FS_TN),
        // TN.
        (tn, [1, 16, 4096, 4096], HMR_GEMM_FS_TN),
        (tn, [2, 16, 4096, 4096], HMR_GEMM_FS_TN),
        (tn, [1, 127, 4096, 4096], HMR_GEMM_S09V2_PWS4_B_TN),
        (tn, [1, 127, 255, 4096], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 128, 63, 4096], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 128, 4096, 127], HMR_GEMM_S08B_S7G1_TN),
        (tn, [1, 128, 4095, 4096], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 128, 4096, 4096], HMR_GEMM_S09V2_PWS4_B_TN),
        (tn, [1, 128, 4096, 6144], HMR_GEMM_S09V2_PWS4_B_TN),
        (tn, [1, 128, 4096, 6145], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 128, 11008, 4096], HMR_GEMM_S09V2_PWS4_B_TN),
        (tn, [1, 128, 4096, 11008], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [2, 128, 11008, 4096], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 255, 64, 4096], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 255, 64, 8192], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 256, 64, 3968], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 256, 64, 4096], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 256, 64, 6144], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 256, 64, 6272], HMR_GEMM_S09V2_P_B_TN),
        (tn, [1, 256, 64, 8192], HMR_GEMM_S09V2_P_B_TN),
        (tn, [1, 385, 256, 2049], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 385, 256, 3073], HMR_GEMM_S09V2_P_B_TN),
        (tn, [1, 1024, 1024, 1024], HMR_GEMM_S09V2_PH_B_TN),
        (tn, [1, 2048, 2048, 2048], HMR_GEMM_S09V2_P_B_TN),
        (tn, [1, 4097, 4097, 4097], HMR_GEMM_S09V2_P_B_TN),
        // TT ([batch, M, K, N]): from K = 128 and 2^22 multiply-adds on, the smaller factor is
        // transposed (A at a tie).
        (HMR_GEMM_TT, [1, 64, 256, 256], HMR_GEMM_TT_A_NT),
        (HMR_GEMM_TT, [1, 256, 128, 128], HMR_GEMM_TT_B_TN),
        (HMR_GEMM_TT, [1, 128, 256, 128], HMR_GEMM_TT_A_NT),
        (HMR_GEMM_TT, [1, 127, 256, 128], HMR_GEMM_GENERIC),
        (HMR_GEMM_TT, [1, 512, 127, 512], HMR_GEMM_GENERIC),
        // Sizes past the S series' int / grid range: the generic path.
        (nn, [1, 1 << 31, 1, 1], HMR_GEMM_GENERIC),
        (nn, [1, 1, 1 << 31, 1], HMR_GEMM_GENERIC),
        (nn, [1, 65536 * 128, 64, 256], HMR_GEMM_GENERIC),
        (tn, [1, 65535 * 256, 64, 128], HMR_GEMM_S09V2_P_B_TN),
        (tn, [1, 65536 * 256, 64, 128], HMR_GEMM_GENERIC),
        // Only K past the range (TN keeps both leading dimensions small).
        (tn, [1, 2, 1 << 31, 2], HMR_GEMM_GENERIC),
    ];
    for (layout, size, path) in cases {
        let d = sized_desc(layout, size);
        let (got, l) = super::matmul::select(&d);
        assert_eq!(l, layout, "{size:?}");
        assert_eq!(
            super::matmul::path_name(got),
            super::matmul::path_name(path),
            "{size:?}"
        );
    }
    // What the S series doesn't take: other dtypes, k == 0, sums of batches.
    let mut d = sized_desc(nn, [1, 64, 64, 64]);
    d.dtype = crate::DType::F64 as i32;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_GENERIC);
    let d = sized_desc(nn, [1, 64, 0, 64]);
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_GENERIC);
    let mut d = sized_desc(nn, [3, 64, 64, 64]);
    d.sum_batches = 1;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_GENERIC);
    d.batch = 1;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_FS_NN);
    // S9v2 split-K workspace uses only non-empty slices: K <= 16 needs 0 bytes (1 slice),
    // K = 65 and K = 80 with per = 32 use 3 slices (never 4 with an empty trailing slice), while
    // K = 64 (per = 16) and K = 97 (per = 32) use 4 slices.
    for (k, want_slices) in [
        (16, 0i64),
        (17, 2),
        (48, 3),
        (64, 4),
        (65, 3),
        (80, 3),
        (97, 4),
    ] {
        let d = sized_desc(nn, [1, 128, k, 256]);
        let mut bytes: i64 = 0;
        // SAFETY: `d` is a valid F32 NN descriptor and `bytes` is a valid out-pointer.
        super::expect(super::call(unsafe {
            ffi::hmr_gemm_workspace(&d, HMR_GEMM_S09V2_PWS4_BXS_NN, &mut bytes)
        }));
        assert_eq!(bytes, want_slices * 128 * 256 * 4, "s9v2 workspace K={k}");
    }
}

/// Where a preferred kernel refuses a description, the rules take the any-shape kernel of its
/// layout: here an odd span of A, which `h06ntw32` doesn't read.
#[test]
fn gemm_selection_falls_back_from_a_refused_preference() {
    use ffi::*;
    let mut d = sized_desc(HMR_GEMM_NT, [1, 16, 256, 32]);
    d.dtype = crate::DType::F16 as i32;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_H06NTW32);
    d.a_strides[1] = 257;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_H06FK_NT4A);
}

/// A TT path's workspace holds the transposed factor and then what the product on it needs:
/// here 96 x 2048 F32 elements and S9v2's four split-K slices of 96 x 256.
#[test]
fn gemm_tt_workspace_includes_the_inner_paths() {
    use ffi::*;
    let d = sized_desc(HMR_GEMM_TT, [1, 96, 2048, 256]);
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_TT_A_NT);
    let mut bytes = 0i64;
    // SAFETY: a valid description and out-pointer; nothing at the addresses is read.
    super::expect(super::call(unsafe {
        hmr_gemm_workspace(&d, HMR_GEMM_TT_A_NT, &mut bytes)
    }));
    assert_eq!(bytes, (96 * 2048 + 4 * 96 * 256) * 4);
}

/// When the smaller TT factor's path is refused, the rules try transposing the other factor
/// before falling back to the generic path: here B has zero column stride (overlapping rows in
/// F16) or an unaligned address (F32), so keeping B intact refuses `tt_a_nt` while transposing B
/// into the workspace succeeds via `tt_b_tn`.
#[test]
fn gemm_tt_selection_tries_the_other_factor_when_preferred_is_refused() {
    use ffi::*;
    let mut half = sized_desc(HMR_GEMM_TT, [1, 128, 256, 256]);
    half.dtype = crate::DType::F16 as i32;
    assert_eq!(super::matmul::select(&half).0, HMR_GEMM_TT_A_NT);
    half.b_strides[2] = 0;
    assert_eq!(super::matmul::select(&half).0, HMR_GEMM_TT_B_TN);

    let mut f32d = sized_desc(HMR_GEMM_TT, [1, 128, 256, 256]);
    assert_eq!(super::matmul::select(&f32d).0, HMR_GEMM_TT_A_NT);
    f32d.b = 4097usize as *const std::ffi::c_void;
    assert_eq!(super::matmul::select(&f32d).0, HMR_GEMM_TT_B_TN);
}

/// Passing an unaligned workspace to a F32 TT path must fail cleanly rather than silently
/// dropping the inner kernel launch.
#[test]
fn gemm_tt_rejects_an_unaligned_workspace() {
    use ffi::*;
    let d = sized_desc(HMR_GEMM_TT, [1, 64, 256, 256]);
    let mut bytes = 0i64;
    // SAFETY: valid description and out-pointer; nothing at the addresses is read.
    super::expect(super::call(unsafe {
        hmr_gemm_workspace(&d, HMR_GEMM_TT_A_NT, &mut bytes)
    }));
    let ctx = super::context::context(0);
    let unaligned = 4097usize as *mut std::ffi::c_void;
    // SAFETY: `ctx` and `d` are valid; `hmr_gemm` refuses the unaligned workspace before
    // queueing any kernel, so no device address is dereferenced.
    let err = super::call(unsafe { hmr_gemm(ctx.raw(), &d, HMR_GEMM_TT_A_NT, unaligned, bytes) })
        .expect_err("unaligned workspace must be rejected");
    assert_eq!(err.status, HMR_INVALID);
    assert!(
        err.message.contains("matrix product path"),
        "unexpected message: {}",
        err.message
    );
}

/// Empty descriptions (`m == 0` or `n == 0`) must not divide by zero in `fs::config`, and huge
/// broadcast batches must not overflow signed 64-bit block counts in `h_preferred` (`hnt64`) or
/// `hs::config`.
#[test]
fn gemm_selection_handles_empty_dims_and_huge_batches() {
    use ffi::*;
    // Empty F32 NT (m = 0, k = 4096, n = 4096): FS refuses empty products instead of dividing by
    // zero in `fs::config`.
    let empty_nt = sized_desc(HMR_GEMM_NT, [1, 0, 4096, 4096]);
    let (path, layout) = super::matmul::select(&empty_nt);
    assert_eq!(layout, HMR_GEMM_NT);
    assert_ne!(path, HMR_GEMM_FS_NT);
    let mut bytes = -1i64;
    // SAFETY: valid descriptor and out-pointer; nothing at the addresses is read.
    let err = super::call(unsafe { hmr_gemm_workspace(&empty_nt, HMR_GEMM_FS_NT, &mut bytes) })
        .expect_err("FS must refuse empty products");
    assert_eq!(err.status, HMR_INVALID);

    // Huge broadcast batch on F16 NT (128 x 64 x 128): must not wrap negative and drop `hnt64`.
    let mut big_nt = sized_desc(HMR_GEMM_NT, [1, 128, 64, 128]);
    big_nt.dtype = crate::DType::F16 as i32;
    big_nt.batch = 1i64 << 62;
    big_nt.a_strides[0] = 0;
    big_nt.b_strides[0] = 0;
    assert_eq!(super::matmul::select(&big_nt).0, HMR_GEMM_HNT64);

    // Huge broadcast batch on F16 NN (64 x 4096 x 4096): must select HS cleanly without UB.
    let mut big_nn = sized_desc(HMR_GEMM_NN, [1, 64, 4096, 4096]);
    big_nn.dtype = crate::DType::F16 as i32;
    big_nn.batch = 1i64 << 60;
    big_nn.a_strides[0] = 0;
    big_nn.b_strides[0] = 0;
    assert_eq!(super::matmul::select(&big_nn).0, HMR_GEMM_HS_NN);
}

/// The half precision rules: the HS family's measured preferences (M4-Perf step 2), then
/// rocm-exp's (LOG-H.md, the H series' configuration table, F32 accumulation), where the paths
/// take the description.
#[test]
fn gemm_half_selection_follows_the_measured_rules() {
    use ffi::*;
    let (nn, nt, tn) = (HMR_GEMM_NN, HMR_GEMM_NT, HMR_GEMM_TN);
    let cases = [
        // NN ([batch, M, N, K]). HS (M4-Perf step 2) for M <= 64, except N >= 12288 at
        // K <= 4096 (the edge kernel).
        (nn, [1, 1, 4096, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 1, 896, 4096], HMR_GEMM_HS_NN),
        (nn, [2, 1, 4096, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 1, 11008, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 1, 14336, 4096], HMR_GEMM_H06C_4A),
        (nn, [1, 1, 14336, 4097], HMR_GEMM_HS_NN),
        (nn, [1, 16, 4096, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 64, 4096, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 64, 12288, 4096], HMR_GEMM_H06C_4A),
        (nn, [1, 65, 4096, 4096], HMR_GEMM_H06C_4A),
        // M of 65-128 with N <= 1024, one batch.
        (nn, [1, 128, 1024, 4096], HMR_GEMM_HS_NN),
        (nn, [1, 128, 1025, 4096], HMR_GEMM_H06C_4A),
        (nn, [2, 128, 1024, 4096], HMR_GEMM_H06NNG_4X),
        // N <= 64 up to M = 8192 (N <= 128 with one batch up to M = 2048); swapped from
        // M = 8192 with K >= 4096.
        (nn, [1, 2048, 128, 512], HMR_GEMM_HS_NN),
        (nn, [32, 2048, 64, 2048], HMR_GEMM_HS_NN),
        (nn, [1, 8192, 64, 2048], HMR_GEMM_HS_NN),
        (nn, [1, 8192, 64, 4096], HMR_GEMM_HS_NN_SWAP),
        (nn, [1, 8192, 128, 4096], HMR_GEMM_HS_NN_SWAP),
        (nn, [32, 128, 128, 128], HMR_GEMM_H06NNG_4X),
        (nn, [1, 128, 4096, 4096], HMR_GEMM_H06NNG_4X),
        (nn, [1, 128, 4096, 11008], HMR_GEMM_H06NNG_4X),
        (nn, [1, 128, 11008, 4096], HMR_GEMM_H04A),
        (nn, [1, 1000, 1000, 1000], HMR_GEMM_H06C_4A),
        (nn, [1, 1024, 1024, 1024], HMR_GEMM_H04A),
        (nn, [1, 4096, 4096, 4096], HMR_GEMM_H02N256),
        (nn, [1, 4095, 4095, 4095], HMR_GEMM_H06C_N256),
        (nn, [1, 8192, 8192, 8192], HMR_GEMM_H02N256),
        // Round 142 / step 5c H1: N < 2048 with N mod 256 in 1..128 takes the 128-wide edge
        // kernel (beyond 1024^2 outputs); N >= 2048 (2049^3, 4097^3, 8193^3) takes the 256-wide
        // edge kernel (NN only; up to 1.5x faster), and 192, 256, 512 keep the 256-wide kernels.
        (nn, [1, 131072, 64, 256], HMR_GEMM_H06C_4A),
        (nn, [1, 16384, 128, 2048], HMR_GEMM_H06C_4A),
        (nn, [1, 131072, 384, 2048], HMR_GEMM_H06C_4A),
        (nn, [1, 16384, 640, 2048], HMR_GEMM_H06C_4A),
        (nn, [1, 16384, 1152, 2048], HMR_GEMM_H06C_4A),
        (nn, [1, 2049, 2049, 2049], HMR_GEMM_H06C_N256),
        (nn, [1, 4097, 4097, 4097], HMR_GEMM_H06C_N256),
        (nn, [1, 8193, 8193, 8193], HMR_GEMM_H06C_N256),
        (nn, [1, 131072, 192, 256], HMR_GEMM_H06C_N256),
        (nn, [1, 131072, 512, 256], HMR_GEMM_H02N256),
        // NT.
        (nt, [1, 1, 4096, 4096], HMR_GEMM_H06NTW32),
        (nt, [1, 16, 4096, 11008], HMR_GEMM_H06NTW32),
        (nt, [1, 16, 4096, 100], HMR_GEMM_HS_NT),
        (nt, [1, 16, 4096, 128], HMR_GEMM_HS_NT),
        (nt, [1, 16, 4080, 4096], HMR_GEMM_HS_NT),
        (nt, [1, 8192, 64, 4096], HMR_GEMM_HS_NT_SWAP),
        (nt, [1, 8192, 64, 2048], HMR_GEMM_HS_NT),
        // hnt64 (M4-Perf step 2b) for N a multiple of 128 and K of 64: M 17-128 from 32 blocks
        // of 64 x 128 ...
        (nt, [1, 17, 4096, 4096], HMR_GEMM_HNT64),
        (nt, [1, 32, 4096, 4096], HMR_GEMM_HNT64),
        (nt, [1, 64, 4096, 4096], HMR_GEMM_HNT64),
        (nt, [1, 64, 3968, 4096], HMR_GEMM_HS_NT),
        (nt, [2, 64, 2048, 4096], HMR_GEMM_HNT64),
        (nt, [2, 64, 1920, 4096], HMR_GEMM_HS_NT),
        (nt, [1, 65, 2048, 4096], HMR_GEMM_HNT64),
        (nt, [1, 128, 1920, 4096], HMR_GEMM_H06NTGP_4X),
        (nt, [1, 128, 4096, 4096], HMR_GEMM_HNT64),
        (nt, [1, 128, 11008, 4096], HMR_GEMM_HNT64),
        (nt, [1, 128, 4096, 11008], HMR_GEMM_HNT64),
        (nt, [1, 128, 4096, 4064], HMR_GEMM_H06NTGP_4X),
        (nt, [1, 128, 4032, 4096], HMR_GEMM_H06FK_NT4A),
        // ... any number up to M = 256 ...
        (nt, [1, 129, 128, 4096], HMR_GEMM_HNT64),
        (nt, [1, 256, 256, 1024], HMR_GEMM_HNT64),
        // ... up to 512 with N <= 2048 or K a multiple of 8192 ...
        (nt, [1, 257, 2048, 4096], HMR_GEMM_HNT64),
        (nt, [1, 257, 2176, 4096], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 512, 4096, 8192], HMR_GEMM_HNT64),
        (nt, [1, 512, 4096, 12288], HMR_GEMM_H06NTK_N256),
        (nt, [1, 513, 2048, 4096], HMR_GEMM_H06FK_NT256),
        // ... and up to 1024 with N <= 1024 or such K and N <= 16384.
        (nt, [1, 1024, 1024, 1024], HMR_GEMM_HNT64),
        (nt, [1, 1024, 1024, 4096], HMR_GEMM_HNT64),
        (nt, [1, 1024, 1152, 4096], HMR_GEMM_H06FK_NT256),
        (nt, [1, 1024, 16384, 8192], HMR_GEMM_HNT64),
        (nt, [1, 1024, 16512, 8192], HMR_GEMM_H06FK_NT256),
        (nt, [1, 1025, 1024, 4096], HMR_GEMM_H06FK_NT256),
        (nt, [1, 1000, 1000, 1000], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 2048, 2048, 2048], HMR_GEMM_H06NTK_N256),
        (nt, [1, 4096, 4096, 4096], HMR_GEMM_H06NTK_N256),
        (nt, [1, 2048, 2080, 2048], HMR_GEMM_H06FK_NT256),
        (nt, [1, 2048, 2048, 2080], HMR_GEMM_H06FK_NT256),
        (nt, [1, 4097, 4097, 4097], HMR_GEMM_H06FK_NT256),
        (nt, [1, 8192, 8192, 8192], HMR_GEMM_H06FK_NT256),
        (nt, [1, 8193, 8193, 8193], HMR_GEMM_H06FZ_N256),
        (nt, [2, 8193, 8193, 8193], HMR_GEMM_H06FK_NT256),
        // Narrow N for K < 1024 only.
        (nt, [1, 131072, 64, 768], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 16384, 384, 1023], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 16384, 384, 1024], HMR_GEMM_H06FK_NT256),
        (nt, [1, 4097, 4097, 512], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 16384, 3200, 256], HMR_GEMM_H06FK_NT4A),
        (nt, [1, 131072, 128, 2048], HMR_GEMM_H06FK_NT256),
        // TN (M = 1 is NN in memory).
        (tn, [1, 16, 4096, 4096], HMR_GEMM_HS_TN),
        (tn, [1, 16, 4096, 11008], HMR_GEMM_HS_TN),
        (tn, [1, 16, 11008, 4096], HMR_GEMM_HS_TN),
        (tn, [1, 16, 14336, 4096], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 5, 300, 77], HMR_GEMM_HS_TN),
        // Unswapped also at M = 8192, K >= 4096 (the swapped TN is up to 15% slower there).
        (tn, [1, 8192, 64, 4096], HMR_GEMM_HS_TN),
        (tn, [1, 128, 4096, 4096], HMR_GEMM_H06TNG_4X),
        (tn, [1, 128, 11008, 4096], HMR_GEMM_H06TN_4A),
        (tn, [1, 1000, 1000, 1000], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 1024, 1024, 1024], HMR_GEMM_H06TN_4A),
        (tn, [1, 2048, 2048, 2048], HMR_GEMM_H06TN_N256),
        // H1 is NN only: TN keeps the 128-wide edge kernel for N mod 256 in 1..128 at any N.
        (tn, [1, 2049, 2049, 2049], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 4097, 4097, 4097], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 8191, 8191, 8191], HMR_GEMM_H06FK_TN256),
        (tn, [1, 8193, 8193, 8193], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 16384, 3200, 512], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 131072, 64, 2048], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 131072, 384, 256], HMR_GEMM_H06FK_TN4A),
        (tn, [1, 131072, 512, 256], HMR_GEMM_H06TN_N256),
        // TT ([batch, M, N, K]): from 2^21 multiply-adds on, the smaller factor is transposed.
        (HMR_GEMM_TT, [1, 128, 128, 128], HMR_GEMM_TT_A_NT),
        (HMR_GEMM_TT, [1, 256, 128, 64], HMR_GEMM_TT_B_TN),
        (HMR_GEMM_TT, [1, 128, 127, 128], HMR_GEMM_GENERIC),
        // Factors spanning 2^31 bytes or more: the generic path.
        (nn, [1, 1 << 20, 1, 1 << 10], HMR_GEMM_GENERIC),
        (nn, [1, (1 << 20) - 1, 1, 1 << 10], HMR_GEMM_H06C_4A),
    ];
    // [batch, M, N, K], as the configuration table writes the shapes.
    for dtype in [crate::DType::F16, crate::DType::BF16] {
        for (layout, size, path) in cases {
            let [b, m, n, k] = size;
            let mut d = sized_desc(layout, [b, m, k, n]);
            d.dtype = dtype as i32;
            let (got, l) = super::matmul::select(&d);
            assert_eq!(l, layout, "{dtype} {size:?}");
            assert_eq!(
                super::matmul::path_name(got),
                super::matmul::path_name(path),
                "{dtype} {size:?}"
            );
        }
    }
    // BF16 2048^3: H2a-g4l.
    let mut d = sized_desc(nn, [1, 2048, 2048, 2048]);
    d.dtype = crate::DType::BF16 as i32;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_H02G_G4L);
    d.dtype = crate::DType::F16 as i32;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_H02N256);
    // Rows that overlap (a row stride below the row length): the generic path.
    let mut d = sized_desc(nn, [1, 256, 64, 256]);
    d.dtype = crate::DType::F16 as i32;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_H04A);
    d.a_strides[1] = 63;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_GENERIC);
}

/// `hmr_gemm_fold` of a description.
fn folded(mut d: ffi::hmr_gemm_desc) -> ffi::hmr_gemm_desc {
    // SAFETY: a valid description; the call only rewrites its sizes and strides.
    super::expect(super::call(unsafe { ffi::hmr_gemm_fold(&mut d) }));
    d
}

/// Batches that share b become the rows of one batch when the rows of a, the output and a read
/// input continue from batch to batch (PyTorch's folding of `[..., m, k] @ [k, n]` into one mm);
/// every other description is left as it is.
#[test]
fn gemm_fold_merges_batches_that_share_b() {
    use ffi::*;
    let size = |d: &hmr_gemm_desc| [d.batch, d.m, d.n, d.k];
    // [4, 3, 5] @ [5, 7] broadcast: one batch of 12 rows, b as it was.
    let mut d = sized_desc(HMR_GEMM_NN, [4, 3, 5, 7]);
    d.b_strides[0] = 0;
    let f = folded(d);
    assert_eq!(size(&f), [1, 12, 7, 5]);
    assert_eq!(
        (&f.a_strides[1..], &f.out_strides[1..]),
        (&[5, 1][..], &[7, 1][..])
    );
    assert_eq!(f.b_strides, d.b_strides);
    // Single rows: the batch stride is the row stride (here a row of a padded batch).
    let mut d = sized_desc(HMR_GEMM_NN, [6, 1, 8, 9]);
    (d.b_strides[0], d.a_strides) = (0, [10, 3, 1]);
    let f = folded(d);
    assert_eq!(size(&f), [1, 6, 9, 8]);
    assert_eq!(f.a_strides[1..], [10, 1][..]);
    // A read input: whole batches, or one row for all (a bias) fold; one [m, n] matrix for all
    // batches doesn't (its rows restart), nor does a description whose input isn't read.
    let mut d = sized_desc(HMR_GEMM_NN, [4, 3, 5, 7]);
    (d.b_strides[0], d.scaled, d.reads_input) = (0, 1, 1);
    d.c_strides = [21, 7, 1];
    assert_eq!((folded(d).m, folded(d).c_strides[1]), (12, 7));
    d.c_strides = [0, 0, 1];
    assert_eq!((folded(d).m, folded(d).c_strides[1]), (12, 0));
    d.c_strides = [0, 7, 1];
    assert_eq!(size(&folded(d)), size(&d));
    d.reads_input = 0;
    assert_eq!(folded(d).m, 12);
    // Left as they are: b not shared, a's batches not continuing (broadcast, padded, or TN),
    // a padded output, a sum of batches, one batch, and more rows than an i64 counts.
    let mut shared = sized_desc(HMR_GEMM_NN, [4, 3, 5, 7]);
    shared.b_strides[0] = 0;
    let unchanged = [
        sized_desc(HMR_GEMM_NN, [4, 3, 5, 7]),
        hmr_gemm_desc {
            a_strides: [0, 5, 1],
            ..shared
        },
        hmr_gemm_desc {
            a_strides: [16, 5, 1],
            ..shared
        },
        hmr_gemm_desc {
            b_strides: [0, 1, 5],
            a_strides: [15, 1, 3],
            ..shared
        },
        hmr_gemm_desc {
            out_strides: [22, 7, 1],
            ..shared
        },
        hmr_gemm_desc {
            sum_batches: 1,
            ..shared
        },
        hmr_gemm_desc { batch: 1, ..shared },
        hmr_gemm_desc {
            batch: 1 << 40,
            m: 1 << 40,
            ..shared
        },
    ];
    for d in unchanged {
        let f = folded(d);
        assert_eq!(
            (size(&f), f.a_strides, f.out_strides),
            (size(&d), d.a_strides, d.out_strides),
            "{:?} {:?}",
            size(&d),
            d.a_strides
        );
    }
    // The folded description is chosen for: four rows of a long k take the narrow path (with a
    // factor of 2^31 bytes, which FS refuses).
    let mut d = sized_desc(HMR_GEMM_NN, [4, 1, 4096, 1 << 17]);
    d.b_strides[0] = 0;
    assert_eq!(super::matmul::select(&d).0, HMR_GEMM_S08A_S7A5_UNAL);
    assert_eq!(
        super::matmul::select(&folded(d)).0,
        HMR_GEMM_S08C_NARROW_T256
    );
    // Sizes or strides the library refuses are refused here too.
    d.m = -1;
    let e = std::panic::catch_unwind(|| folded(d)).expect_err("refused");
    assert!(
        e.downcast_ref::<String>()
            .is_some_and(|m| m.contains("negative size"))
    );
}

/// `HMR_GEMM_H06FZ_N256` refuses columns that overflow its 64x64 `transpose_any` grid.y.
#[test]
fn gemm_h06fz_refuses_transpose_grid_overflow() {
    use ffi::*;
    let _lock = memory_lock();
    // d.n = 65536 * 64 = 4_194_304, d.k = 2 -> span fits in 2^31 bytes, NT layout, but
    // transpose_any's grid.y = ceil_div(d.n, 64) = 65536 > 65535 -> refused.
    let mut big = sized_desc(HMR_GEMM_NT, [1, 1, 2, 65536 * 64]);
    big.dtype = crate::DType::F16 as i32;
    let mut ws = 0i64;
    // SAFETY: `big` is a valid descriptor and `ws` is a valid out-pointer; `hmr_gemm_workspace`
    // only reads metadata and writes `ws`.
    let err = super::call(unsafe { ffi::hmr_gemm_workspace(&big, HMR_GEMM_H06FZ_N256, &mut ws) })
        .expect_err("must refuse transpose grid overflow");
    assert!(
        err.message.contains("transpose grid"),
        "unexpected error: {err:?}"
    );
}

/// `HMR_GEMM_H06FZ_N256` produces exact CPU bits when both its transpose and GEMM launches hit
/// the dispatch window.
#[test]
fn gemm_h06fz_in_dispatch_window() {
    use ffi::*;
    let _lock = memory_lock();
    // Forced HMR_GEMM_H06FZ_N256:
    // - [1, 64] @ [64, 16384] (NT): transpose_any grid = (1, 256) * 256 = 65536 (k=1).
    // - [1024, 2] @ [2, 8192] (NT): kg::edge grid = (32, 8) * 256 = 65536 (k=1).
    struct ResetPath;
    impl Drop for ResetPath {
        fn drop(&mut self) {
            // SAFETY: thread-local test hook, restores automatic selection on exit or unwind.
            unsafe { ffi::hmr_test_force_gemm_path(-1) };
        }
    }
    // SAFETY: thread-local test hook, reset by `_reset`.
    unsafe { ffi::hmr_test_force_gemm_path(HMR_GEMM_H06FZ_N256) };
    let _reset = ResetPath;
    let gpu = crate::Device::Rocm(0);
    for (m, k, n) in [(1usize, 64usize, 16384usize), (1024, 2, 8192)] {
        for dtype in [crate::DType::F16, crate::DType::BF16] {
            let a_vals: Vec<f32> = (0..m * k)
                .map(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
                .collect();
            let b_vals: Vec<f32> = (0..n * k)
                .map(|i| if i % 13 == 0 { 1.0 } else { 0.0 })
                .collect();
            let a = crate::Tensor::from_slice(&a_vals, [m, k]).to(dtype);
            let b_base = crate::Tensor::from_slice(&b_vals, [n, k]).to(dtype);
            let want = a
                .matmul(&b_base.transpose(0, 1))
                .to(crate::DType::F32)
                .to_vec::<f32>();
            let got = a
                .to(gpu)
                .matmul(&b_base.to(gpu).transpose(0, 1))
                .to(crate::Device::Cpu)
                .to(crate::DType::F32)
                .to_vec::<f32>();
            assert_eq!(got, want);
        }
    }
}

/// Padded blocks in dispatch-window launches must never write past workspaces, counters, or output
/// buffers, and `kw1`'s atomic split-K counter must count only logical slices (not padded y blocks).
#[test]
fn dispatch_window_guards_protect_workspace_and_splitk() {
    use ffi::*;
    let _lock = memory_lock();
    let ctx = super::context(0);
    let canary_len = 1024usize;
    let canary_word = 0xDEAD_BEEF_CAFE_BABEu64;
    let canary_host = vec![canary_word; canary_len];
    let canary_bytes = (canary_len * 8) as u64;

    let dev_alloc = |bytes: usize| -> *mut std::ffi::c_void {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer for `hmr_malloc` on device 0.
        super::expect(super::call(unsafe {
            hmr_malloc(0, bytes as u64, &mut ptr)
        }));
        ptr
    };
    let dev_free = |ptr: *mut std::ffi::c_void| {
        // SAFETY: `ptr` was allocated on device 0 by `dev_alloc` and is freed once after sync.
        super::expect(super::call(unsafe { hmr_free(0, ptr) }));
    };
    let h2d = |dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize| {
        super::expect(super::exec(0, || {
            // SAFETY: `dst` and `src` hold at least `bytes` valid device/host bytes; serialized by exec.
            super::call(unsafe { hmr_copy_from_host(ctx.raw(), dst, src, bytes as u64) })
        }));
    };
    let d2h = |dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize| {
        // SAFETY: `dst` and `src` hold at least `bytes` valid host/device bytes.
        super::expect(super::call(unsafe {
            hmr_copy_to_host(ctx.raw(), dst, src, bytes as u64)
        }));
    };
    let sync = || {
        // SAFETY: `ctx.raw()` is a live ROCm context for device 0.
        super::expect(super::call(unsafe { hmr_context_synchronize(ctx.raw()) }));
    };

    // Allocate `main_bytes + canary_bytes` on device 0 and fill the tail with canary words.
    let alloc_with_canary = |main_bytes: usize| -> *mut std::ffi::c_void {
        let ptr = dev_alloc(main_bytes + canary_bytes as usize);
        // SAFETY: `ptr` was allocated for `main_bytes + canary_bytes` bytes.
        let tail = unsafe { (ptr as *mut u8).add(main_bytes) } as *mut std::ffi::c_void;
        h2d(
            tail,
            canary_host.as_ptr() as *const std::ffi::c_void,
            canary_bytes as usize,
        );
        ptr
    };
    let check_canary = |ptr: *mut std::ffi::c_void, main_bytes: usize, label: &str| {
        let mut got = vec![0u64; canary_len];
        // SAFETY: `ptr` was allocated for `main_bytes + canary_bytes` bytes.
        let tail = unsafe { (ptr as *const u8).add(main_bytes) } as *const std::ffi::c_void;
        d2h(
            got.as_mut_ptr() as *mut std::ffi::c_void,
            tail,
            canary_bytes as usize,
        );
        sync();
        assert_eq!(got, canary_host, "canary corrupted after {label}");
        dev_free(ptr);
    };

    // 1. reduce_kernel 2-D split (grid = (1, 256) * 256 = 65536 -> padded on y to (1, 281)):
    //    use arg_reduce on I64 whose Acc (`Best<HMR_I64>`) is the full 16-byte `kReducePartialBytes`,
    //    so any extra y block writes straight into the canary tail past `partials`.
    {
        let nred = 1_048_576i64;
        let mut src_host = vec![0i64; nred as usize];
        src_host[123_456] = 999;
        let src_dev = dev_alloc((nred * 8) as usize);
        let idx_dev = dev_alloc(8);
        h2d(
            src_dev,
            src_host.as_ptr() as *const std::ffi::c_void,
            (nred * 8) as usize,
        );
        let idx_d = hmr_tensor_desc {
            data: idx_dev,
            dtype: HMR_I64,
            ndim: 0,
            offset: 0,
            sizes: [0; 25],
            strides: [0; 25],
        };
        let kept_d = hmr_tensor_desc {
            data: src_dev,
            dtype: HMR_I64,
            ndim: 0,
            offset: 0,
            sizes: [0; 25],
            strides: [0; 25],
        };
        let mut red_d = kept_d;
        red_d.ndim = 1;
        red_d.sizes[0] = nred;
        red_d.strides[0] = 1;
        let mut ws_bytes = 0i64;
        // SAFETY: `kept_d`, `red_d` and `ws_bytes` are valid descriptors / out-pointer.
        super::expect(super::call(unsafe {
            hmr_reduce_workspace(&kept_d, &red_d, 0, &mut ws_bytes)
        }));
        assert_eq!(ws_bytes, 256 * 16);
        let ws = alloc_with_canary(ws_bytes as usize);
        // SAFETY: all device buffers match their descriptors and `ws` holds `ws_bytes` + canary.
        super::expect(super::call(unsafe {
            hmr_arg_reduce(
                ctx.raw(),
                std::ptr::null(),
                &idx_d,
                &kept_d,
                &red_d,
                1,
                ws,
                ws_bytes,
            )
        }));
        let mut best_idx = -1i64;
        d2h(
            &mut best_idx as *mut i64 as *mut std::ffi::c_void,
            idx_dev,
            8,
        );
        sync();
        assert_eq!(best_idx, 123_456);
        check_canary(ws, ws_bytes as usize, "reduce_kernel split y-pad");
        dev_free(src_dev);
        dev_free(idx_dev);
    }

    // 2. kw1 (HMR_GEMM_H06W1_NARROW) with y-axis padding: M = 1, N = 256, K = 16384 ->
    //    cols = 1, slices = 256, grid = (1, 256) * 256 = 65536 -> padded on y to (1, 281).
    //    Extra y blocks must not increment count[0], and finish() must compare against slices - 1.
    {
        let (m, n, k) = (1i64, 256i64, 16384i64);
        let mut a_host = vec![half::f16::from_f32(0.0); k as usize];
        for s in 0..256usize {
            a_host[s * 64] = half::f16::from_f32(1.0);
        }
        let b_host = vec![half::f16::from_f32(1.0); (k * n) as usize];
        let a_dev = dev_alloc((k * 2) as usize);
        let b_dev = dev_alloc((k * n * 2) as usize);
        let out_dev = alloc_with_canary((m * n * 2) as usize);
        h2d(
            a_dev,
            a_host.as_ptr() as *const std::ffi::c_void,
            (k * 2) as usize,
        );
        h2d(
            b_dev,
            b_host.as_ptr() as *const std::ffi::c_void,
            (k * n * 2) as usize,
        );
        let mut desc = sized_desc(HMR_GEMM_NN, [1, m, k, n]);
        desc.dtype = HMR_F16;
        desc.a = a_dev;
        desc.b = b_dev;
        desc.out = out_dev;
        let mut ws_bytes = 0i64;
        // SAFETY: `desc` and `ws_bytes` are valid; `hmr_gemm_workspace` only reads metadata.
        super::expect(super::call(unsafe {
            hmr_gemm_workspace(&desc, HMR_GEMM_H06W1_NARROW, &mut ws_bytes)
        }));
        let ws = alloc_with_canary(ws_bytes as usize);
        // SAFETY: `desc` buffers and `ws` are valid device allocations matching `ws_bytes`.
        super::expect(super::call(unsafe {
            hmr_gemm(ctx.raw(), &desc, HMR_GEMM_H06W1_NARROW, ws, ws_bytes)
        }));
        let mut out_host = vec![half::f16::from_f32(0.0); (m * n) as usize];
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            (m * n * 2) as usize,
        );
        // Also verify count[0] was reset cleanly to 0 (not incremented by padded y blocks after reset).
        let mut count0 = 0xFFFF_FFFFu32;
        // SAFETY: `ws` holds `ws_bytes >= 4` bytes; the counter sits in the last 4 bytes.
        let count_ptr =
            unsafe { (ws as *const u8).add(ws_bytes as usize - 4) } as *const std::ffi::c_void;
        d2h(
            &mut count0 as *mut u32 as *mut std::ffi::c_void,
            count_ptr,
            4,
        );
        sync();
        assert_eq!(count0, 0, "kw1 counter left non-zero by padded y blocks");
        assert!(
            out_host.iter().all(|v| v.to_f32() == 256.0),
            "kw1 output mismatch: first={}",
            out_host[0].to_f32()
        );
        check_canary(ws, ws_bytes as usize, "kw1 workspace y-pad");
        check_canary(out_dev, (m * n * 2) as usize, "kw1 output y-pad");
        dev_free(a_dev);
        dev_free(b_dev);
    }

    // 3. k4a (HMR_GEMM_H04A) with z-axis padding: batch = 128, M = 256, N = 256, K = 32 ->
    //    grid = (2, 2, 128) * 128 = 65536 -> padded on z to (2, 2, 141).
    //    Broadcast A/B across batches (`stride[0] = 0`) and allocate all 141 output batches with
    //    mapped canary tails so an unguarded extra z block deterministically corrupts the canary
    //    instead of causing an uncontrolled GPU memory fault (review round 144, R166).
    {
        let (batch, padded, m, k, n) = (128i64, 141i64, 256i64, 32i64, 256i64);
        let a_bytes = (m * k * 2) as usize;
        let b_bytes = (k * n * 2) as usize;
        let logical_elems = (batch * m * n) as usize;
        let padded_elems = (padded * m * n) as usize;
        let out_bytes = padded_elems * 2;
        let one = half::f16::from_f32(1.0).to_bits();
        let want = half::f16::from_f32(32.0).to_bits();
        let canary = 0xA5A5u16;
        let a_host = vec![one; (m * k) as usize];
        let b_host = vec![one; (k * n) as usize];
        let mut out_host = vec![0u16; padded_elems];
        out_host[logical_elems..].fill(canary);
        let a_dev = dev_alloc(a_bytes);
        let b_dev = dev_alloc(b_bytes);
        let out_dev = dev_alloc(out_bytes);
        h2d(a_dev, a_host.as_ptr() as *const std::ffi::c_void, a_bytes);
        h2d(b_dev, b_host.as_ptr() as *const std::ffi::c_void, b_bytes);
        h2d(
            out_dev,
            out_host.as_ptr() as *const std::ffi::c_void,
            out_bytes,
        );
        let mut desc = sized_desc(HMR_GEMM_NN, [batch, m, k, n]);
        desc.dtype = HMR_F16;
        desc.a = a_dev;
        desc.b = b_dev;
        desc.out = out_dev;
        desc.a_strides[0] = 0;
        desc.b_strides[0] = 0;
        // SAFETY: `desc` buffers are valid device allocations matching its sizes and strides.
        super::expect(super::call(unsafe {
            hmr_gemm(ctx.raw(), &desc, HMR_GEMM_H04A, std::ptr::null_mut(), 0)
        }));
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            out_bytes,
        );
        sync();
        let wrong = out_host[..logical_elems]
            .iter()
            .filter(|&&v| v != want)
            .count();
        let modified = out_host[logical_elems..]
            .iter()
            .filter(|&&v| v != canary)
            .count();
        assert_eq!(wrong, 0, "k4a batched z-pad logical output mismatch");
        assert_eq!(modified, 0, "k4a batched z-pad overwrote canary batches");
        dev_free(a_dev);
        dev_free(b_dev);
        dev_free(out_dev);
    }

    // 4. s8a (HMR_GEMM_S08A_S7A5_UNAL) with z-axis padding: batch = 16, M = 256, N = 256, K = 32 ->
    //    grid = (2, 2, 16) * 1024 = 65536 -> padded on z to (2, 2, 18).
    //    Uses the same broadcast A/B and mapped canary output tail as k4a above.
    {
        let (batch, padded, m, k, n) = (16i64, 18i64, 256i64, 32i64, 256i64);
        let a_bytes = (m * k * 4) as usize;
        let b_bytes = (k * n * 4) as usize;
        let logical_elems = (batch * m * n) as usize;
        let padded_elems = (padded * m * n) as usize;
        let out_bytes = padded_elems * 4;
        let want = 32.0f32.to_bits();
        let canary = 0xDEAD_BEEFu32;
        let a_host = vec![1.0f32; (m * k) as usize];
        let b_host = vec![1.0f32; (k * n) as usize];
        let mut out_host = vec![0u32; padded_elems];
        out_host[logical_elems..].fill(canary);
        let a_dev = dev_alloc(a_bytes);
        let b_dev = dev_alloc(b_bytes);
        let out_dev = dev_alloc(out_bytes);
        h2d(a_dev, a_host.as_ptr() as *const std::ffi::c_void, a_bytes);
        h2d(b_dev, b_host.as_ptr() as *const std::ffi::c_void, b_bytes);
        h2d(
            out_dev,
            out_host.as_ptr() as *const std::ffi::c_void,
            out_bytes,
        );
        let mut desc = sized_desc(HMR_GEMM_NN, [batch, m, k, n]);
        desc.dtype = HMR_F32;
        desc.a = a_dev;
        desc.b = b_dev;
        desc.out = out_dev;
        desc.a_strides[0] = 0;
        desc.b_strides[0] = 0;
        // SAFETY: `desc` buffers are valid device allocations matching its sizes and strides.
        super::expect(super::call(unsafe {
            hmr_gemm(
                ctx.raw(),
                &desc,
                HMR_GEMM_S08A_S7A5_UNAL,
                std::ptr::null_mut(),
                0,
            )
        }));
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            out_bytes,
        );
        sync();
        let wrong = out_host[..logical_elems]
            .iter()
            .filter(|&&v| v != want)
            .count();
        let modified = out_host[logical_elems..]
            .iter()
            .filter(|&&v| v != canary)
            .count();
        assert_eq!(wrong, 0, "s8a batched z-pad logical output mismatch");
        assert_eq!(modified, 0, "s8a batched z-pad overwrote canary batches");
        dev_free(a_dev);
        dev_free(b_dev);
        dev_free(out_dev);
    }

    // 5. radix_count_kernel (via hmr_scatter_add) with x-axis padding: n = 256 * 2048 = 524_288 ->
    //    tiles = 256, grid = (256) * 256 = 65536 -> padded on x to 281.
    //    Zero-initialize the workspace (plus mapped canary tail) so that removing radix_count's
    //    early return clobbers neighbor-digit counts without leaving uninitialized out-of-bounds
    //    indices in `vals_out` (which would otherwise cause a GPU page fault / hang in `run_add`).
    {
        let n = (256 * 2048) as i64;
        let out_len = 256i64;
        let idx_host: Vec<i64> = (0..n).map(|i| i % out_len).collect();
        let src_host = vec![1i32; n as usize];
        let mut out_host = vec![0i32; out_len as usize];
        let idx_dev = dev_alloc((n * 8) as usize);
        let src_dev = dev_alloc((n * 4) as usize);
        let out_dev = dev_alloc((out_len * 4) as usize);
        h2d(
            idx_dev,
            idx_host.as_ptr() as *const std::ffi::c_void,
            (n * 8) as usize,
        );
        h2d(
            src_dev,
            src_host.as_ptr() as *const std::ffi::c_void,
            (n * 4) as usize,
        );
        h2d(
            out_dev,
            out_host.as_ptr() as *const std::ffi::c_void,
            (out_len * 4) as usize,
        );
        let make_1d = |data: *mut std::ffi::c_void, dtype: i32, len: i64| -> hmr_tensor_desc {
            let mut d = hmr_tensor_desc {
                data,
                dtype,
                ndim: 1,
                offset: 0,
                sizes: [0; 25],
                strides: [0; 25],
            };
            d.sizes[0] = len;
            d.strides[0] = 1;
            d
        };
        let out_d = make_1d(out_dev, HMR_I32, out_len);
        let src_d = make_1d(src_dev, HMR_I32, n);
        let idx_d = make_1d(idx_dev, HMR_I64, n);
        let mut ws_bytes = 0i64;
        // SAFETY: `ws_bytes` is a valid out-pointer.
        super::expect(super::call(unsafe {
            hmr_scatter_add_workspace(n, &mut ws_bytes)
        }));
        let ws = alloc_with_canary(ws_bytes as usize);
        // SAFETY: `ws` holds at least `ws_bytes` allocated bytes on device 0.
        super::expect(super::call(unsafe {
            hmr_memset(ctx.raw(), ws, 0, ws_bytes as u64)
        }));
        // SAFETY: all descriptors and `ws` match their allocated sizes.
        super::expect(super::call(unsafe {
            hmr_scatter_add(ctx.raw(), &out_d, &src_d, &idx_d, 0, ws, ws_bytes)
        }));
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            (out_len * 4) as usize,
        );
        sync();
        let expected = (n / out_len) as i32;
        assert!(
            out_host.iter().all(|&v| v == expected),
            "radix_count x-pad output mismatch: first={:?}",
            &out_host[..8]
        );
        check_canary(ws, ws_bytes as usize, "radix_count x-pad");
        dev_free(idx_dev);
        dev_free(src_dev);
        dev_free(out_dev);
    }

    // 6. s09v2 non-split (HMR_GEMM_S09V2_PH_BXS_NN, 128x128, 128 threads) with z-axis padding:
    //    batch = 128, M = 256, N = 256, K = 64 -> grid = (2, 2, 128) * 128 = 65536 -> padded on
    //    z to (2, 2, 141). Broadcast A/B + mapped canary batches catch missing `past_grid`.
    // 7. s09v2 split-K (HMR_GEMM_S09V2_PWS4_BXS_NN, 128x256, 256 threads) with z-axis padding
    //    at slices = 1 (K = 16, batch = 256 -> grid = (1, 1, 256) * 256 = 65536 -> padded on z
    //    to 281). The slices = 4 workspace canary check follows immediately below.
    for (path, label, batch, padded, m, k, n) in [
        (
            HMR_GEMM_S09V2_PH_BXS_NN,
            "s09v2_ph_bxs_nn z-pad",
            128i64,
            141i64,
            256i64,
            64i64,
            256i64,
        ),
        (
            HMR_GEMM_S09V2_PWS4_BXS_NN,
            "s09v2_pws4_bxs_nn z-pad",
            256i64,
            281i64,
            128i64,
            16i64,
            256i64,
        ),
    ] {
        let a_bytes = (m * k * 4) as usize;
        let b_bytes = (k * n * 4) as usize;
        let logical_elems = (batch * m * n) as usize;
        let padded_elems = (padded * m * n) as usize;
        let out_bytes = padded_elems * 4;
        let want = (k as f32).to_bits();
        let canary = 0xDEAD_BEEFu32;
        let a_host = vec![1.0f32; (m * k) as usize];
        let b_host = vec![1.0f32; (k * n) as usize];
        let mut out_host = vec![0u32; padded_elems];
        out_host[logical_elems..].fill(canary);
        let a_dev = dev_alloc(a_bytes);
        let b_dev = dev_alloc(b_bytes);
        let out_dev = dev_alloc(out_bytes);
        h2d(a_dev, a_host.as_ptr() as *const std::ffi::c_void, a_bytes);
        h2d(b_dev, b_host.as_ptr() as *const std::ffi::c_void, b_bytes);
        h2d(
            out_dev,
            out_host.as_ptr() as *const std::ffi::c_void,
            out_bytes,
        );
        let mut desc = sized_desc(HMR_GEMM_NN, [batch, m, k, n]);
        desc.dtype = HMR_F32;
        desc.a = a_dev;
        desc.b = b_dev;
        desc.out = out_dev;
        desc.a_strides[0] = 0;
        desc.b_strides[0] = 0;
        // SAFETY: `desc` buffers are valid device allocations matching its sizes and strides.
        super::expect(super::call(unsafe {
            hmr_gemm(ctx.raw(), &desc, path, std::ptr::null_mut(), 0)
        }));
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            out_bytes,
        );
        sync();
        let wrong = out_host[..logical_elems]
            .iter()
            .filter(|&&v| v != want)
            .count();
        let modified = out_host[logical_elems..]
            .iter()
            .filter(|&&v| v != canary)
            .count();
        assert_eq!(wrong, 0, "{label} logical output mismatch");
        assert_eq!(modified, 0, "{label} overwrote canary batches");
        dev_free(a_dev);
        dev_free(b_dev);
        dev_free(out_dev);
    }
    // Split-K = 4 workspace canary check for s09v2_pws4_bxs_nn (M = 256, N = 8192, K = 64 ->
    // logical grid (32, 2, 4) * 256 = 65536 -> z-padded to (32, 2, 5); reduce_slices_v4
    // logical grid 1024 * 256 = 262144 hits k = 4 and pads to 1049 blocks).
    {
        let (m, k, n) = (256i64, 64i64, 8192i64);
        let a_bytes = (m * k * 4) as usize;
        let b_bytes = (k * n * 4) as usize;
        let out_elems = (m * n) as usize;
        let out_bytes = out_elems * 4;
        let a_host = vec![1.0f32; (m * k) as usize];
        let b_host = vec![1.0f32; (k * n) as usize];
        let mut out_host = vec![0f32; out_elems];
        let a_dev = dev_alloc(a_bytes);
        let b_dev = dev_alloc(b_bytes);
        let out_dev = alloc_with_canary(out_bytes);
        h2d(a_dev, a_host.as_ptr() as *const std::ffi::c_void, a_bytes);
        h2d(b_dev, b_host.as_ptr() as *const std::ffi::c_void, b_bytes);
        let mut desc = sized_desc(HMR_GEMM_NN, [1, m, k, n]);
        desc.dtype = HMR_F32;
        desc.a = a_dev;
        desc.b = b_dev;
        desc.out = out_dev;
        let mut ws_bytes = 0i64;
        // SAFETY: valid descriptor and out-pointer.
        super::expect(super::call(unsafe {
            hmr_gemm_workspace(&desc, HMR_GEMM_S09V2_PWS4_BXS_NN, &mut ws_bytes)
        }));
        assert_eq!(ws_bytes, 4 * m * n * 4);
        let ws = alloc_with_canary(ws_bytes as usize);
        // SAFETY: valid allocations matching descriptor and workspace size.
        super::expect(super::call(unsafe {
            hmr_gemm(ctx.raw(), &desc, HMR_GEMM_S09V2_PWS4_BXS_NN, ws, ws_bytes)
        }));
        d2h(
            out_host.as_mut_ptr() as *mut std::ffi::c_void,
            out_dev,
            out_bytes,
        );
        sync();
        assert!(
            out_host.iter().all(|&v| v == 64.0),
            "s09v2_pws4_bxs_nn split-K window output mismatch"
        );
        check_canary(ws, ws_bytes as usize, "s09v2_pws4_bxs_nn split-K ws");
        check_canary(out_dev, out_bytes, "s09v2_pws4_bxs_nn split-K out");
        dev_free(a_dev);
        dev_free(b_dev);
    }
}

/// R173 alignment regression: all 9 S9v2 paths accept naturally 4-byte-aligned F32 outputs
/// (`out + 1`, i.e., `addr % 16 == 4`), odd batch strides (`out_strides[0] = M * N + 1`), odd row
/// widths (`N = 129`), and 4-byte-aligned split-K workspaces (`ws + 4` bytes, `addr % 16 == 4`)
/// without claiming 16-byte alignment or corrupting surrounding canary floats.
#[test]
fn s9v2_4byte_aligned_output_and_workspace_match_the_cpu() {
    use ffi::*;
    let _lock = memory_lock();
    let ctx = super::context(0);
    let dev_alloc = |bytes: usize| -> *mut std::ffi::c_void {
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer for device 0 allocation.
        super::expect(super::call(unsafe { hmr_malloc(0, bytes as u64, &mut p) }));
        p
    };
    let dev_free = |p: *mut std::ffi::c_void| {
        // SAFETY: `p` was allocated by `hmr_malloc` on device 0.
        super::expect(super::call(unsafe { hmr_free(0, p) }));
    };
    let h2d = |dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize| {
        super::expect(super::exec(0, || {
            // SAFETY: `dst` and `src` hold at least `bytes` valid device/host bytes; serialized by exec.
            super::call(unsafe { hmr_copy_from_host(ctx.raw(), dst, src, bytes as u64) })
        }));
    };
    let d2h = |dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize| {
        // SAFETY: `dst` and `src` hold at least `bytes` valid host/device bytes.
        super::expect(super::call(unsafe {
            hmr_copy_to_host(ctx.raw(), dst, src, bytes as u64)
        }));
    };
    let sync = || {
        // SAFETY: `ctx.raw()` is a live ROCm context for device 0.
        super::expect(super::call(unsafe { hmr_context_synchronize(ctx.raw()) }));
    };

    let paths = [
        (HMR_GEMM_S09V2_PW_BXS_NN, HMR_GEMM_NN, false),
        (HMR_GEMM_S09V2_PH_BXS_NN, HMR_GEMM_NN, false),
        (HMR_GEMM_S09V2_PWS4_BXS_NN, HMR_GEMM_NN, true),
        (HMR_GEMM_S09V2_PW_BXS_NT, HMR_GEMM_NT, false),
        (HMR_GEMM_S09V2_PH_BXS_NT, HMR_GEMM_NT, false),
        (HMR_GEMM_S09V2_PWS4_BXS_NT, HMR_GEMM_NT, true),
        (HMR_GEMM_S09V2_P_B_TN, HMR_GEMM_TN, false),
        (HMR_GEMM_S09V2_PH_B_TN, HMR_GEMM_TN, false),
        (HMR_GEMM_S09V2_PWS4_B_TN, HMR_GEMM_TN, true),
    ];
    let canary = 0xDEAD_BEEFu32;

    // Cover both full-tile multiple-of-4 (`M=256, N=256`, hits interior `st4_u4` and
    // `reduce_slices_v4`) and odd edge (`M=129, N=129`) with `batch=3`, `out + 1`, odd
    // `out_strides[0] = M * N + 1`, and 4B-only aligned workspace (`ws + 1` float).
    for (m, k, n) in [(256i64, 64i64, 256i64), (129i64, 64i64, 129i64)] {
        let batch = 3i64;
        let out_bstride = m * n + 1;
        let total_out_floats = (1 + batch * out_bstride + 1) as usize;
        let a_elems = (m * k) as usize;
        let b_elems = (k * n) as usize;
        let a_host = vec![1.0f32; a_elems];
        let b_host = vec![1.0f32; b_elems];
        let a_dev = dev_alloc(a_elems * 4);
        let b_dev = dev_alloc(b_elems * 4);
        let out_base = dev_alloc(total_out_floats * 4);
        h2d(
            a_dev,
            a_host.as_ptr() as *const std::ffi::c_void,
            a_elems * 4,
        );
        h2d(
            b_dev,
            b_host.as_ptr() as *const std::ffi::c_void,
            b_elems * 4,
        );

        for (path, layout, is_split) in paths {
            let mut out_host = vec![canary; total_out_floats];
            h2d(
                out_base,
                out_host.as_ptr() as *const std::ffi::c_void,
                total_out_floats * 4,
            );
            let mut desc = sized_desc(layout, [batch, m, k, n]);
            desc.dtype = HMR_F32;
            desc.a = a_dev;
            desc.b = b_dev;
            // Shift output pointer by 1 float (4 bytes) so `addr % 16 == 4`.
            // SAFETY: `out_base` has `1 + batch * out_bstride + 1` floats allocated.
            desc.out = unsafe { (out_base as *mut u8).add(4) as *mut std::ffi::c_void };
            desc.a_strides[0] = 0;
            desc.b_strides[0] = 0;
            desc.out_strides[0] = out_bstride;

            let mut ws_bytes = 0i64;
            // SAFETY: `desc` is a valid F32 descriptor and `ws_bytes` is a valid out-pointer.
            super::expect(super::call(unsafe {
                hmr_gemm_workspace(&desc, path, &mut ws_bytes)
            }));
            let (ws_base, ws_ptr, ws_total) = if is_split && ws_bytes > 0 {
                let total = ws_bytes as usize + 8;
                let base = dev_alloc(total);
                let init = vec![canary; total / 4];
                h2d(base, init.as_ptr() as *const std::ffi::c_void, total);
                // Shift workspace by 4 bytes so `addr % 16 == 4` (naturally 4B-aligned F32).
                // SAFETY: `base` has `ws_bytes + 8` bytes allocated.
                (
                    base,
                    unsafe { (base as *mut u8).add(4) as *mut std::ffi::c_void },
                    total,
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), 0)
            };

            // SAFETY: all allocations cover the shifted descriptors and workspaces.
            super::expect(super::call(unsafe {
                hmr_gemm(ctx.raw(), &desc, path, ws_ptr, ws_bytes)
            }));
            d2h(
                out_host.as_mut_ptr() as *mut std::ffi::c_void,
                out_base,
                total_out_floats * 4,
            );
            let mut ws_tail = [0u32; 2];
            if !ws_base.is_null() {
                d2h(
                    &mut ws_tail[0] as *mut u32 as *mut std::ffi::c_void,
                    ws_base,
                    4,
                );
                // SAFETY: `ws_total >= 8`, last 4 bytes are in bounds.
                let end_ptr =
                    unsafe { (ws_base as *const u8).add(ws_total - 4) as *const std::ffi::c_void };
                d2h(
                    &mut ws_tail[1] as *mut u32 as *mut std::ffi::c_void,
                    end_ptr,
                    4,
                );
            }
            sync();

            let want = (k as f32).to_bits();
            assert_eq!(out_host[0], canary, "path {path} [{m},{k},{n}] head canary");
            assert_eq!(
                out_host[total_out_floats - 1],
                canary,
                "path {path} [{m},{k},{n}] tail canary"
            );
            for b in 0..batch as usize {
                let start = 1 + b * out_bstride as usize;
                let end = start + (m * n) as usize;
                assert!(
                    out_host[start..end].iter().all(|&v| v == want),
                    "path {path} [{m},{k},{n}] batch {b} value mismatch"
                );
                assert_eq!(
                    out_host[end], canary,
                    "path {path} [{m},{k},{n}] batch {b} gap canary"
                );
            }
            if !ws_base.is_null() {
                assert_eq!(
                    ws_tail,
                    [canary, canary],
                    "path {path} [{m},{k},{n}] ws canaries"
                );
                dev_free(ws_base);
            }
        }
        dev_free(a_dev);
        dev_free(b_dev);
        dev_free(out_base);
    }
}

/// A description of an F32 convolution of `direction` with the input `[n, c, h, w]`, `k` output
/// channels, a square kernel of `r` and a stride of 1 without padding (only the sizes matter to
/// the selection; nothing is read).
fn conv_desc(direction: i32, [n, c, h, w]: [i64; 4], k: i64, r: i64) -> ffi::hmr_conv_desc {
    // SAFETY: all-zero bytes are a valid description.
    let mut d: ffi::hmr_conv_desc = unsafe { std::mem::zeroed() };
    d.dtype = crate::DType::F32 as i32;
    d.direction = direction;
    (d.n, d.c, d.h, d.w, d.k, d.kh, d.kw) = (n, c, h, w, k, r, r);
    (d.oh, d.ow) = (h - r + 1, w - r + 1);
    d.groups = 1;
    d.stride = [1, 1];
    d.dilation = [1, 1];
    d
}

/// The half-precision selection follows rocm-exp's K9 rules (conv/k9b_rules.py) on every ResNet-18
/// / -50 convolution at N = 1, 4, 8, 16 and 32 in both dtypes, including the split of the weight's
/// gradient (through its workspace); the table is generated from the rules (M4 step 8).
#[test]
fn half_conv_selection_follows_the_k9_rules() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let table = include_str!("conv_rules_k9b.txt");
    let mut rows = 0;
    for line in table.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| f[i].parse::<i64>().unwrap();
        let direction = match f[0] {
            "fwd" => F,
            "bwd" => D,
            _ => W,
        };
        let (n, c, k, h, w, r, s, p) = (
            num(1),
            num(2),
            num(3),
            num(4),
            num(5),
            num(6),
            num(7),
            num(8),
        );
        for dtype in [crate::DType::F16, crate::DType::BF16] {
            let mut d = conv_desc(direction, [n, c, h, w], k, r);
            d.dtype = dtype as i32;
            d.stride = [s, s];
            d.padding = [p; 4];
            (d.oh, d.ow) = ((h + 2 * p - r) / s + 1, (w + 2 * p - r) / s + 1);
            let path = super::conv::select(&d);
            assert_eq!(super::conv::path_name(path), f[9], "{line} {dtype}");
            let bytes = num(10);
            if bytes >= 0 {
                assert_eq!(
                    super::conv::workspace_bytes(&d, path),
                    bytes,
                    "{line} {dtype}"
                );
            }
        }
        rows += 1;
    }
    assert_eq!(rows, 435);
}

/// The rules split the weight's gradient at run time on the shapes of `tests/rocm_conv_half.rs`
/// (`WEIGHT_SPLIT_CONVS`, which checks the results against the CPU): the path and, through the
/// workspace (S F32 partial sums, plus c6n's stride-2 copy without "/r"), the split S
/// (rocm-exp conv/k9b_rules.py).
#[test]
fn half_conv_weight_splits_are_the_rules() {
    use ffi::HMR_CONV_BACKWARD_WEIGHT as W;
    for (x, k, r, s, p, name, split) in [
        ([1, 256, 28, 28], 256, 1, 1, 0, "c6n:n:64x64p", 2),
        ([1, 64, 28, 28], 128, 1, 1, 0, "c6n:n:128x64p", 4),
        ([1, 64, 56, 56], 64, 1, 1, 0, "c6n:n:64x64p", 16),
        ([8, 64, 56, 56], 128, 1, 2, 0, "c6n:n:64x64p", 8),
        ([32, 32, 56, 56], 32, 1, 2, 0, "c6n:n:64x64pu4/r", 32),
        ([1, 32, 32, 32], 32, 3, 1, 1, "c6t:t:64x48p", 8),
        ([8, 64, 14, 14], 64, 3, 1, 1, "c6t:t:128x192p", 2),
        ([8, 32, 56, 56], 32, 3, 1, 1, "c6t:t:64x192p/g2", 8),
        ([1, 3, 64, 64], 64, 7, 2, 3, "c6t:t:32x160p", 32),
        ([8, 3, 64, 64], 64, 7, 2, 3, "c6t:t:64x160p/g2", 16),
    ] {
        for dtype in [crate::DType::F16, crate::DType::BF16] {
            let mut d = half_conv_desc(W, x, k, r, s, p);
            d.dtype = dtype as i32;
            let path = super::conv::select(&d);
            assert_eq!(super::conv::path_name(path), name, "{x:?} {k} {r} {dtype}");
            let copy = if name.starts_with("c6n") && s == 2 && !name.ends_with("/r") {
                (2 * d.n * d.c * d.oh * d.ow + 255) / 256 * 256
            } else {
                0
            };
            assert_eq!(
                super::conv::workspace_bytes(&d, path),
                copy + 4 * split * k * x[1] * r * r,
                "{x:?} {k} {r} {dtype}"
            );
        }
    }
}

/// The weight rule's boundaries away from ResNet's shapes (rocm-exp conv/wrw_rules.py, the
/// generated table has none there): c6g from N * P >= 16 * 49 (N = 49 at a 4 x 4 output, the
/// first N >= 32 where N * P meets it exactly), from C >= 512, and at P <= 49 only.
#[test]
fn half_conv_weight_rule_boundaries() {
    use ffi::HMR_CONV_BACKWARD_WEIGHT as W;
    for (x, s, name) in [
        ([48, 512, 4, 4], 1, "c6t:t:128x192p"),
        ([49, 512, 4, 4], 1, "c6g:g:128x256"),
        ([32, 512, 7, 7], 1, "c6g:g:128x256"),
        ([32, 504, 7, 7], 1, "c6t:t:64x192p/g2"),
        ([32, 512, 8, 8], 1, "c6t:t:128x192p"),
        ([32, 512, 7, 7], 2, "c6t:t:64x192p"),
    ] {
        let d = half_conv_desc(W, x, 512, 3, s, 1);
        assert_eq!(
            super::conv::path_name(super::conv::select(&d)),
            name,
            "{x:?} stride {s}"
        );
    }
}

/// The shapes of `tests/rocm_conv_half.rs` (`half_second_derivatives_match_the_cpu`) take WMMA
/// paths in all three directions, so the second derivatives there run on them.
#[test]
fn half_conv_second_order_shapes_take_the_wmma_paths() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    for (x, r, s, p, names) in [
        (
            [2, 64, 8, 8],
            3,
            1,
            1,
            ["c2:rp:64x64v4hp", "c5:b:64x64pk2", "c6t:t:64x96p"],
        ),
        (
            [2, 64, 8, 8],
            1,
            1,
            0,
            ["c1a:32x64v4w2", "c5n:t:32x64v1a2p2k2", "c6n:n:64x64pu4"],
        ),
        (
            [2, 64, 16, 16],
            3,
            2,
            1,
            ["c3:n:64x64pk2", "c5:b:64x64pk2", "c6t:t:64x96p"],
        ),
    ] {
        for (direction, name) in [F, D, W].into_iter().zip(names) {
            let d = half_conv_desc(direction, x, 64, r, s, p);
            assert_eq!(
                super::conv::path_name(super::conv::select(&d)),
                name,
                "{x:?} {r} {s}"
            );
        }
    }
}

/// The number of the convolution path `name`.
fn conv_path(name: &str) -> i32 {
    (0..ffi::HMR_CONV_PATHS)
        .find(|&p| super::conv::path_name(p) == name)
        .unwrap_or_else(|| panic!("no path {name}"))
}

/// Why forced path `name` refuses `d`, or None if it takes it.
fn conv_refusal(name: &str, d: &ffi::hmr_conv_desc) -> Option<String> {
    super::conv::force_path(Some(conv_path(name)));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::conv::select(d)));
    super::conv::force_path(None);
    r.err()
        .map(|e| e.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// A half-precision description with padding `p` and stride `s` (the sizes only).
#[allow(clippy::too_many_arguments)]
fn half_conv_desc(
    direction: i32,
    x: [i64; 4],
    k: i64,
    r: i64,
    s: i64,
    p: i64,
) -> ffi::hmr_conv_desc {
    let mut d = conv_desc(direction, x, k, r);
    d.dtype = crate::DType::F16 as i32;
    d.stride = [s, s];
    d.padding = [p; 4];
    (d.oh, d.ow) = ((x[2] + 2 * p - r) / s + 1, (x[3] + 2 * p - r) / s + 1);
    d
}

/// The conditions the half-precision paths add to rocm-exp's (review/M4.md step 8, section 2):
/// 16-byte aligned addresses, c6g's C <= 512 (its reorder's LDS row), the range of the division
/// by multiplication of c6n / c6t, and 2^29 elements per tensor; and some of rocm-exp's own
/// (RSC's C % 32, K_out % 32 of the input's gradient). A refused rule choice falls back to the
/// generic path.
#[test]
fn half_conv_paths_refuse_what_they_cant_take() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let c7x = ffi::HMR_CONV_C7X;
    // Alignment: the rules' c2 path at 16 bytes, the generic path at 2.
    let mut d = half_conv_desc(F, [32, 64, 56, 56], 64, 3, 1, 1);
    d.x = 16 as *mut _;
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c2:r:64x64v4h"
    );
    d.x = 18 as *mut _;
    assert_eq!(super::conv::select(&d), c7x);
    assert!(
        conv_refusal("c2:r:64x64v4h", &d)
            .unwrap()
            .contains("not 16-byte aligned")
    );
    d.x = std::ptr::null_mut();
    d.weight = 8 as *mut _;
    assert_eq!(super::conv::select(&d), c7x);
    // c6g: C = 512 takes it, C = 520 (9 C > 4608) refuses c6g and falls back to c6t (round 151).
    let d = half_conv_desc(W, [32, 512, 7, 7], 512, 3, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c6g:g:128x256"
    );
    let d = half_conv_desc(W, [32, 520, 7, 7], 512, 3, 1, 1);
    assert!(
        conv_refusal("c6g:g:128x256", &d)
            .unwrap()
            .contains("C <= 512")
    );
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c6t:t:128x192p"
    );
    // Secondary WMMA fallbacks when the primary K9 rule refuses an extrapolated shape:
    // F 3 x 3 odd width -> c3, D 3 x 3 odd width -> c5, W 1 x 1 P % 8 != 0 -> c6n U = 1 (keeping S).
    let d = half_conv_desc(F, [32, 64, 56, 55], 64, 3, 1, 1);
    assert!(conv_refusal("c2:r:64x64v4h", &d).is_some());
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c3:n:128x64pi"
    );
    let d = half_conv_desc(D, [32, 64, 56, 55], 64, 3, 1, 1);
    assert!(conv_refusal("c5r:rb:64x64v4h", &d).is_some());
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c5:b:128x64pi"
    );
    let d = half_conv_desc(W, [32, 256, 25, 25], 256, 1, 1, 0);
    assert!(conv_refusal("c6n:n:128x128p", &d).is_some());
    let path = super::conv::select(&d);
    assert_eq!(super::conv::path_name(path), "c6n:n:128x128pu1");
    assert_eq!(super::conv::workspace_bytes(&d, path), 4 * 8 * 256 * 256);
    // HIP grid.y / grid.z hardware limit (65535, R182): refused by paths whose grid exceeds it.
    let d = half_conv_desc(F, [65536, 32, 1, 1], 32, 1, 1, 0);
    assert!(
        conv_refusal("c1a:128x64v4p1", &d)
            .unwrap()
            .contains("HIP launch limits")
    );
    assert_eq!(super::conv::select(&d), c7x);
    let d = half_conv_desc(F, [8192, 32, 1, 1], 32, 1, 1, 0);
    assert!(
        conv_refusal("c1a:128x64v4s8p1k2", &d)
            .unwrap()
            .contains("HIP launch limits")
    );
    let d = half_conv_desc(W, [1, 1, 1, 1], 4_200_000, 1, 1, 0);
    assert!(
        conv_refusal("c6n:n:64x64pu1", &d)
            .unwrap()
            .contains("HIP launch limits")
    );
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "c6n:n:128x128pu1"
    );
    let d = half_conv_desc(W, [1, 1, 1, 1], 17_000_000, 1, 1, 0);
    assert!(
        conv_refusal("c6n:n:128x128pu1", &d)
            .unwrap()
            .contains("HIP launch limits")
    );
    assert_eq!(super::conv::select(&d), c7x);
    let d = half_conv_desc(F, [1, 1, 1, 1], 17_000_000, 1, 1, 0);
    assert!(
        conv_refusal("c1a:256x64v4", &d)
            .unwrap()
            .contains("HIP launch limits")
    );
    assert_eq!(super::conv::select(&d), c7x);
    // Empty batch (R183): refused by half-precision paths so C ABI falls back to c7x cleanly.
    for (dir, s, p) in [(F, 1, 0), (D, 1, 0), (W, 2, 0), (W, 1, 1)] {
        let r = if p == 1 { 3 } else { 1 };
        let d = half_conv_desc(dir, [0, 64, 56, 56], 64, r, s, p);
        assert_eq!(super::conv::select(&d), c7x, "empty batch dir={dir}");
        let probe = match dir {
            F => "c1a:128x64v4",
            D => "c5n:t:128x64v1a4p",
            _ if r == 1 => "c6n:n:64x64p",
            _ => "c6g:g:128x256",
        };
        assert!(
            conv_refusal(probe, &d).unwrap().contains("empty batch"),
            "empty batch probe {probe}"
        );
    }
    // The division by OH * OW = 65537 (m = ceil(2^40 / P), e = m P - 2^40 = 65281): exact for
    // (N P - 1) e < 2^40, which holds for N = 256 and not for 257.
    let d = half_conv_desc(W, [256, 8, 1, 65537], 8, 1, 1, 0);
    assert_eq!(conv_refusal("c6n:n:64x64pu1", &d), None);
    let d = half_conv_desc(W, [257, 8, 1, 65537], 8, 1, 1, 0);
    assert!(
        conv_refusal("c6n:n:64x64pu1", &d)
            .unwrap()
            .contains("division")
    );
    // The load width of c6n divides OH * OW: 8 doesn't divide 65537.
    assert!(
        conv_refusal("c6n:n:64x64p", &d)
            .unwrap()
            .contains("load width")
    );
    // 2^29 elements (kHalfOob / 2 = 2^29 - 8): an input of 2^29 elements is refused, one of
    // 2^29 - 8192 taken.
    let d = half_conv_desc(F, [1, 8, 8192, 8192], 8, 1, 1, 0);
    assert!(conv_refusal("c1a:128x64v4", &d).unwrap().contains("2^29"));
    let d = half_conv_desc(F, [1, 8, 8192, 8191], 8, 1, 1, 0);
    assert_eq!(conv_refusal("c1a:128x64v4", &d), None);
    // RSC needs C % 32 == 0: C = 80 (N = 32, 3 x 3: the rules' c2 r:) falls back.
    let d = half_conv_desc(F, [32, 80, 56, 56], 64, 3, 1, 1);
    assert!(
        conv_refusal("c2:r:64x64v4h", &d)
            .unwrap()
            .contains("C % 32")
    );
    assert_eq!(super::conv::select(&d), c7x);
    // The input's gradient needs K_out % 32 == 0.
    let d = half_conv_desc(D, [32, 64, 56, 56], 48, 3, 1, 1);
    assert!(
        conv_refusal("c5r:rb:64x64v4h", &d)
            .unwrap()
            .contains("multiple of 32")
    );
    assert_eq!(super::conv::select(&d), c7x);
    // Another direction, dilation, groups, F32.
    let mut d = half_conv_desc(F, [32, 64, 56, 56], 64, 3, 1, 1);
    assert!(
        conv_refusal("c5:b:128x64pi", &d)
            .unwrap()
            .contains("another direction")
    );
    d.dilation = [2, 2];
    (d.oh, d.ow) = (54, 54);
    assert!(
        conv_refusal("c2:r:64x64v4h", &d)
            .unwrap()
            .contains("dilation")
    );
    let mut d = half_conv_desc(F, [32, 64, 56, 56], 64, 3, 1, 1);
    d.dtype = crate::DType::F32 as i32;
    assert!(
        conv_refusal("c2:r:64x64v4h", &d)
            .unwrap()
            .contains("F16 and BF16")
    );
    // An F32 description takes the F32 rules' path (step 10: Winograd here).
    assert_eq!(
        super::conv::path_name(super::conv::select(&d)),
        "k2w:f:k64t32w"
    );
    // C ABI null-pointer guards (R183): return HMR_INVALID instead of dereferencing null.
    let valid = half_conv_desc(F, [1, 32, 4, 4], 32, 1, 1, 0);
    let mut out_path = 0;
    let mut out_bytes = 0;
    // SAFETY: testing null-pointer rejection on the C ABI entry points.
    unsafe {
        assert_eq!(
            ffi::hmr_conv_select(std::ptr::null(), &mut out_path),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv_select(&valid, std::ptr::null_mut()),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv_path_name(0, std::ptr::null_mut()),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv_workspace(std::ptr::null(), 0, &mut out_bytes),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv_workspace(&valid, 0, std::ptr::null_mut()),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv(std::ptr::null_mut(), &valid, 0, std::ptr::null_mut(), 0),
            ffi::HMR_INVALID
        );
        assert_eq!(
            ffi::hmr_conv(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0
            ),
            ffi::HMR_INVALID
        );
    }
}

/// `c6g`'s reorder kernel ignores extra x blocks past `K_out`: with `dW` placed inside a larger
/// device buffer filled with a sentinel pattern after it, extra blocks leave every sentinel word
/// untouched (closes the surviving c6g reorder mutant from M4 step 8, round 151).
#[test]
fn half_conv_c6g_reorder_ignores_extra_blocks() {
    let _guard = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let (n, c, k, h, w) = (1i64, 8i64, 8i64, 7i64, 7i64);
    let (xs, ws, ys) = (n * c * h * w, k * c * 9, n * k * h * w);
    let margin = 4096i64;
    let x = crate::zeros_with(
        [n as usize, c as usize, h as usize, w as usize],
        (crate::DType::F16, gpu),
    );
    let dy = crate::zeros_with(
        [n as usize, k as usize, h as usize, w as usize],
        (crate::DType::F16, gpu),
    );
    let sentinel_val = half::f16::from_bits(0x5A5A);
    let dw_host = vec![sentinel_val; (ws + margin) as usize];
    let dw = crate::Tensor::from_vec(dw_host, [(ws + margin) as usize]).to(gpu);

    let c6g = conv_path("c6g:g:128x256");
    let mut d = half_conv_desc(ffi::HMR_CONV_BACKWARD_WEIGHT, [n, c, h, w], k, 3, 1, 1);
    d.x = super::copy::buffer("c6g_test", &x.data()).ptr().cast();
    d.y = super::copy::buffer("c6g_test", &dy.data()).ptr().cast();
    d.weight = super::copy::buffer("c6g_test", &dw.data()).ptr().cast();
    assert_eq!(xs, x.num_elements() as i64);
    assert_eq!(ys, dy.num_elements() as i64);
    let bytes = super::conv::workspace_bytes(&d, c6g);
    let work = super::workspace(bytes, gpu);
    let ws_ptr = work.as_ref().map_or(std::ptr::null_mut(), |t| {
        super::copy::buffer("c6g_test", &t.data()).ptr().cast()
    });
    let dw_data = dw.data();
    let ctx = super::copy::buffer("c6g_test", &dw_data).context();
    gpu.synchronize();

    // SAFETY: valid device buffers sized for `d` plus `margin` sentinel elements after `dW`.
    unsafe { ffi::hmr_test_conv_extra_blocks(37) };
    let res = super::context::exec(0, || {
        // SAFETY: as above.
        super::call(unsafe { ffi::hmr_conv(ctx.raw(), &d, c6g, ws_ptr, bytes) })
    });
    // SAFETY: restore thread-local test hook.
    unsafe { ffi::hmr_test_conv_extra_blocks(0) };
    super::expect(res);

    let back: Vec<half::f16> = dw.to(crate::Device::Cpu).to_vec();
    assert!(
        back[ws as usize..].iter().all(|v| v.to_bits() == 0x5A5A),
        "c6g reorder wrote past dW into the trailing sentinel region"
    );
}

/// Step 9 selection follows rocm-exp's K9b rules (`conv/k9b_rules.py`) on all 369 K9b
/// confirmation rows (F32 direct, depthwise `c7d`, grouped `k8g`/`k8v`) plus 551 held-out
/// N = 4 / 8 / 16 rows, matching both path name and workspace byte count.
#[test]
fn step9_conv_selection_follows_the_k9_rules() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let table = include_str!("conv_rules_step9.txt");
    let mut rows = 0;
    for line in table.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let dtype = match f[0] {
            "f16" => crate::DType::F16,
            "bf16" => crate::DType::BF16,
            _ => crate::DType::F32,
        };
        let direction = match f[1] {
            "fwd" => F,
            "bwd" => D,
            _ => W,
        };
        let num = |i: usize| f[i].parse::<i64>().unwrap();
        let (n, c, k, h, w, r, s, p, g) = (
            num(2),
            num(3),
            num(4),
            num(5),
            num(6),
            num(7),
            num(8),
            num(9),
            num(10),
        );
        let mut d = conv_desc(direction, [n, c, h, w], k, r);
        d.dtype = dtype as i32;
        d.groups = g;
        d.stride = [s, s];
        d.padding = [p; 4];
        (d.oh, d.ow) = ((h + 2 * p - r) / s + 1, (w + 2 * p - r) / s + 1);
        let path = super::conv::select(&d);
        assert_eq!(super::conv::path_name(path), f[11], "{line}");
        assert_eq!(super::conv::workspace_bytes(&d, path), num(12), "{line}");
        rows += 1;
    }
    assert_eq!(rows, 920);
}

/// Helper for Step 9 descriptions (F32, F16, or BF16 with explicit groups).
#[allow(clippy::too_many_arguments)]
fn step9_conv_desc(
    dtype: crate::DType,
    direction: i32,
    x: [i64; 4],
    k: i64,
    r: i64,
    s: i64,
    p: i64,
    groups: i64,
) -> ffi::hmr_conv_desc {
    let mut d = conv_desc(direction, x, k, r);
    d.dtype = dtype as i32;
    d.groups = groups;
    d.stride = [s, s];
    d.padding = [p; 4];
    (d.oh, d.ow) = ((x[2] + 2 * p - r) / s + 1, (x[3] + 2 * p - r) / s + 1);
    d
}

/// Step 9 refusal boundaries (review/M4.md step 9 audit): C % max(16, cg) != 0, 64 KiB LDS and
/// huge-W int32-overflow guards, weight/tensor element limits, HIP grid.y/z limits, c7d C > 65535,
/// empty batches, k8g 16-byte output alignment, k8g b:w8m stride-2 requirement, uninstantiated
/// depthwise OW / t1024 gaps, and Step 9 direct fallbacks for Step 10 Winograd shapes.
#[test]
fn step9_conv_paths_refuse_what_they_cant_take() {
    use crate::DType::{F16, F32};
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let c7x = ffi::HMR_CONV_C7X;

    // 1. k8g / k8v C % max(16, cg) != 0 (cg = 4 with C = 12, groups = 3): refused -> c7x.
    for (dt, path) in [(F16, "k8g:f:w4"), (F32, "k8v:f:w4v2")] {
        let d = step9_conv_desc(dt, F, [2, 12, 14, 14], 12, 3, 1, 1, 3);
        assert!(conv_refusal(path, &d).unwrap().contains("divisible"));
        assert_eq!(super::conv::select(&d), c7x);
    }

    // 2. k8g / k8v LDS > 64 KiB and huge-W int32-overflow guard: cleanly refused -> c7x.
    for (dt, path) in [(F16, "k8g:f:w8"), (F32, "k8v:f:w8v2")] {
        let d = step9_conv_desc(dt, F, [1, 32, 1, 2000], 32, 3, 1, 1, 2);
        assert!(conv_refusal(path, &d).unwrap().contains("64 KiB"));
        assert_eq!(super::conv::select(&d), c7x);
        // Huge W that would wrap int32 if LDS were computed in 32-bit math.
        let d_huge = step9_conv_desc(dt, F, [1, 32, 1, 1 << 20], 32, 3, 1, 1, 2);
        assert!(conv_refusal(path, &d_huge).is_some());
        assert_eq!(super::conv::select(&d_huge), c7x);
    }
    // 2b. R185: k8g fwd / bwd reserve 256 B static LDS (__syncthreads_or) within the 64 KiB
    // budget. At N=H=1, C=K=16, groups=4 (cg=4, cb=16, th=1, s=1):
    //   fwd W=403 -> dyn 65,232 + static 256 = 65,488 <= 65,536 (accepted);
    //   fwd W=404 -> dyn 65,376 + static 256 = 65,632 >  65,536 (refused, falls back to c7x);
    //   fwd W=405 -> dyn 65,520 + static 256 = 65,776 >  65,536 (refused, falls back to c7x);
    //   bwd W=402 -> dyn 65,152 + static 256 = 65,408 <= 65,536 (accepted);
    //   bwd W=403 -> dyn 65,296 + static 256 = 65,552 >  65,536 (refused, falls back to c7x).
    for dt in [F16, crate::DType::BF16] {
        let df_ok = step9_conv_desc(dt, F, [1, 16, 1, 403], 16, 3, 1, 1, 4);
        assert_eq!(conv_refusal("k8g:f:w8", &df_ok), None);
        assert_eq!(
            super::conv::path_name(super::conv::select(&df_ok)),
            "k8g:f:w8"
        );
        for w_over in [404i64, 405] {
            let df_over = step9_conv_desc(dt, F, [1, 16, 1, w_over], 16, 3, 1, 1, 4);
            assert!(
                conv_refusal("k8g:f:w8", &df_over)
                    .unwrap()
                    .contains("64 KiB"),
                "k8g fwd W={w_over} must refuse total LDS > 64 KiB"
            );
            assert_eq!(super::conv::select(&df_over), c7x);
        }
        let db_ok = step9_conv_desc(dt, D, [1, 16, 1, 402], 16, 3, 1, 1, 4);
        assert_eq!(conv_refusal("k8g:b:w8", &db_ok), None);
        assert_eq!(
            super::conv::path_name(super::conv::select(&db_ok)),
            "k8g:b:w8"
        );
        let db_over = step9_conv_desc(dt, D, [1, 16, 1, 403], 16, 3, 1, 1, 4);
        assert!(
            conv_refusal("k8g:b:w8", &db_over)
                .unwrap()
                .contains("64 KiB"),
            "k8g bwd W=403 must refuse total LDS > 64 KiB"
        );
        assert_eq!(super::conv::select(&db_over), c7x);
        // Auto-halving check (H=2, W=303): at th=2 dyn is 65,472 (fwd) / 65,536 (bwd) <= 65,536,
        // but total with +256 static LDS exceeds 64 KiB; gconv_rule must halve th=2 -> 1 so
        // k8g_plan accepts and select() picks k8g instead of falling back to c7x.
        let df_halve = step9_conv_desc(dt, F, [1, 16, 2, 303], 16, 3, 1, 1, 4);
        assert_eq!(
            super::conv::path_name(super::conv::select(&df_halve)),
            "k8g:f:w8"
        );
        let db_halve = step9_conv_desc(dt, D, [1, 16, 2, 303], 16, 3, 1, 1, 4);
        assert_eq!(
            super::conv::path_name(super::conv::select(&db_halve)),
            "k8g:b:w8"
        );
    }

    // 3. k8g 16-byte output alignment (fwd y, bwd dx); k8v allows 4-byte aligned pointers.
    let mut d = step9_conv_desc(F16, F, [1, 128, 14, 14], 128, 3, 1, 1, 32);
    d.y = 18 as *mut _;
    assert!(conv_refusal("k8g:f:w4", &d).unwrap().contains("16-byte"));
    assert_eq!(super::conv::select(&d), c7x);
    let mut d = step9_conv_desc(F16, D, [1, 128, 14, 14], 128, 3, 2, 1, 32);
    d.x = 18 as *mut _;
    assert!(conv_refusal("k8g:b:w8m", &d).unwrap().contains("16-byte"));
    assert_eq!(super::conv::select(&d), c7x);
    // k8g:b:w8m requires stride 2.
    let d_s1 = step9_conv_desc(F16, D, [1, 128, 14, 14], 128, 3, 1, 1, 32);
    assert!(
        conv_refusal("k8g:b:w8m", &d_s1)
            .unwrap()
            .contains("stride 2")
    );
    // k8v accepts 4-byte aligned pointers (e.g. offset by 1 float = 4 bytes).
    let mut d_k8v = step9_conv_desc(F32, F, [1, 128, 14, 14], 128, 3, 1, 1, 32);
    d_k8v.x = 4 as *mut _;
    d_k8v.weight = 4 as *mut _;
    d_k8v.y = 4 as *mut _;
    assert_eq!(conv_refusal("k8v:f:w8v2", &d_k8v), None);
    assert_eq!(conv_refusal("k8v:f:w4v2l", &d_k8v), None);
    d_k8v.weight = 2 as *mut _;
    assert!(
        conv_refusal("k8v:f:w4v2l", &d_k8v)
            .unwrap()
            .contains("unaligned")
    );

    // 4. k8g / k8v tensor element limits (2^29 for half, 2^28 for F32).
    let d_k8v_big = step9_conv_desc(F32, F, [16, 128, 512, 256], 128, 3, 1, 1, 32);
    assert!(
        conv_refusal("k8v:f:w8v2", &d_k8v_big)
            .unwrap()
            .contains("2^28")
    );
    assert_eq!(super::conv::select(&d_k8v_big), c7x);

    // 5. c7d C > 65535 (grid.y hardware limit on wrw), uninstantiated OW = 10 & t1024 on OW = 7.
    let d_dw_bigc = step9_conv_desc(F32, W, [1, 65536, 7, 7], 65536, 3, 1, 1, 65536);
    assert!(
        conv_refusal("c7d:w:v7r1", &d_dw_bigc)
            .unwrap()
            .contains("HIP launch limits")
    );
    assert_eq!(super::conv::select(&d_dw_bigc), c7x);
    // OW = 10 (<= 14, not in {7, 14}): must select v2 (not uninstantiated v10).
    let d_dw_10 = step9_conv_desc(F32, F, [1, 32, 10, 10], 32, 3, 1, 1, 32);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_dw_10)),
        "c7d:f:v2r1"
    );
    // C < 64, N < 32, s = 1, OW = 7: must NOT pick uninstantiated v7r1t1024.
    let d_dw_7w = step9_conv_desc(F32, W, [1, 32, 7, 7], 32, 3, 1, 1, 32);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_dw_7w)),
        "c7d:w:v7r1"
    );
    // Odd W at stride 2: selects element-load "o" path.
    let d_dw_odd = step9_conv_desc(F16, F, [1, 32, 15, 15], 32, 3, 2, 1, 32);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_dw_odd)),
        "c7d:f:v4r1o"
    );

    // 6. S9v2 F32 buffer limit (weight >= 2 GiB) and HIP grid limits.
    let d_s9_wbig = step9_conv_desc(F32, F, [8, 32768, 1, 1], 16384, 1, 1, 0, 1);
    assert!(
        conv_refusal("c8s9:f:128x128", &d_s9_wbig)
            .unwrap()
            .contains("buffer limit")
    );
    let d_c8n_grid = step9_conv_desc(F32, F, [65536, 32, 1, 1], 32, 1, 1, 0, 1);
    assert!(
        conv_refusal("c8n:f:64x64t4x4k16", &d_c8n_grid)
            .unwrap()
            .contains("HIP launch limits")
    );
    // 6b. R184: near-INT_MAX reduction dimensions where (dim + 15) would overflow int32 if not
    // rounded with 64-bit ceil_div: accepted when dim <= INT_MAX and refused past INT_MAX.
    let d_r184_c8n = step9_conv_desc(F32, W, [1, 1, 1, 2_147_483_640], 1, 1, 1, 0, 1);
    assert_eq!(conv_refusal("c8n:w:64x64t4x4k16", &d_r184_c8n), None);
    let d_r184_c8n_over = step9_conv_desc(F32, W, [1, 1, 1, i32::MAX as i64 + 1], 1, 1, 1, 0, 1);
    assert!(conv_refusal("c8n:w:64x64t4x4k16", &d_r184_c8n_over).is_some());
    let d_r184_c8w = step9_conv_desc(F32, W, [1, 1, 1, 2_147_483_640], 1, 3, 1, 1, 1);
    assert_eq!(conv_refusal("c8w:w:128x64t8x4k16", &d_r184_c8w), None);
    let d_r184_c8i = step9_conv_desc(F32, F, [1, 238_609_294, 1, 1], 1, 3, 2, 1, 1);
    assert_eq!(conv_refusal("c8i:f:64x64t4x4k16", &d_r184_c8i), None);
    let d_r184_c8i_over = step9_conv_desc(F32, F, [1, 238_609_295, 1, 1], 1, 3, 2, 1, 1);
    assert!(conv_refusal("c8i:f:64x64t4x4k16", &d_r184_c8i_over).is_some());
    // 6c. R188: c8i / c8w compute padded input coordinates in int32 on the device (including the
    // tail columns c8i maps past P and the +3 look-ahead of 4-wide loads), so the largest one must
    // fit: accepted at the last fitting size, refused one step past it, and select falls back.
    let coords = |path: &str, d: &ffi::hmr_conv_desc| {
        conv_refusal(path, d).is_some_and(|why| why.contains("input coordinates overflow int32"))
    };
    let h_max = i32::MAX as i64;
    // c8i 128x64 (BN = 64), 7x7 s2 pad 3, W = 1: max row = 2 * (tn * 64 - 1) + 3.
    let d_c8i_fit = step9_conv_desc(F32, F, [1, 1, h_max - 128, 1], 1, 7, 2, 3, 1);
    assert_eq!(conv_refusal("c8i:f:128x64t8x8k16.W", &d_c8i_fit), None);
    let d_c8i_over = step9_conv_desc(F32, F, [1, 1, h_max - 126, 1], 1, 7, 2, 3, 1);
    assert!(coords("c8i:f:128x64t8x8k16.W", &d_c8i_over));
    let d_c8i_rev = step9_conv_desc(F32, F, [1, 1, h_max, 1], 1, 7, 2, 3, 1);
    assert!(coords("c8i:f:128x64t8x8k16.W", &d_c8i_rev));
    assert!(!super::conv::path_name(super::conv::select(&d_c8i_rev)).starts_with("c8i"));
    // c8w 7x7 s2 pad 3, W = 1: max row = 2 * (OH - 1) + 3.
    let d_c8w_fit = step9_conv_desc(F32, W, [1, 1, h_max - 2, 1], 1, 7, 2, 3, 1);
    assert_eq!(conv_refusal("c8w:w:64x64t4x4k16", &d_c8w_fit), None);
    let d_c8w_rev = step9_conv_desc(F32, W, [1, 1, h_max, 1], 1, 7, 2, 3, 1);
    assert!(coords("c8w:w:64x64t4x4k16", &d_c8w_rev));
    assert!(!super::conv::path_name(super::conv::select(&d_c8w_rev)).starts_with("c8w"));
    // c8w 3x3 s1 pad 1, H = 1: max column = (OW - 1) + 1 + 3.
    let d_c8w_col_fit = step9_conv_desc(F32, W, [1, 1, 1, h_max - 3], 1, 3, 1, 1, 1);
    assert_eq!(conv_refusal("c8w:w:128x64t8x4k16", &d_c8w_col_fit), None);
    let d_c8w_col_over = step9_conv_desc(F32, W, [1, 1, 1, h_max - 2], 1, 3, 1, 1, 1);
    assert!(coords("c8w:w:128x64t8x4k16", &d_c8w_col_over));

    // 7. Empty batch across all Step 9 families falls back to c7x.
    for (dt, dir, r, s, p, g, probe) in [
        (F32, F, 1, 1, 0, 1, "c8s9:f:128x128"),
        (F32, D, 1, 1, 0, 1, "c8n:b:64x64t4x4k16"),
        (F32, W, 3, 2, 1, 1, "c8w:w:128x128t8x8k16"),
        (F16, F, 3, 1, 1, 32, "c7d:f:v7r1"),
        (F16, F, 3, 1, 1, 8, "k8g:f:w4"),
        (F32, F, 3, 1, 1, 8, "k8v:f:w4v2"),
    ] {
        let d0 = step9_conv_desc(dt, dir, [0, 32, 7, 7], 32, r, s, p, g);
        assert!(conv_refusal(probe, &d0).is_some(), "empty batch {probe}");
        assert_eq!(super::conv::select(&d0), c7x, "empty batch {probe}");
    }

    // 8. Decision 9-2 & Step 10 fallbacks: the shapes where the rules choose a Winograd path
    // take it; a refused Winograd path tries fused 0-workspace Winograd fallbacks first (e.g.
    // k2g when k2w refuses 4-byte aligned output) and falls back to the step 9 direct path
    // (c7x for the stride-1 forward) when no Winograd path applies.
    let mut d_wino_f = step9_conv_desc(F32, F, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_f)),
        "k2w:f:k64t32w"
    );
    d_wino_f.y = 4 as *mut _;
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_f)),
        "k2g:f:k32t16c8g2"
    );
    d_wino_f.y = 2 as *mut _;
    assert_eq!(super::conv::select(&d_wino_f), c7x);
    let mut d_wino_b = step9_conv_desc(F32, D, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_b)),
        "k2w:b:k64t32w"
    );
    d_wino_b.x = 4 as *mut _;
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_b)),
        "k2g:b:k32t16c8g2"
    );
    d_wino_b.x = 2 as *mut _;
    assert_eq!(super::conv::select(&d_wino_b), c7x);
    let d_wino_b_huge = step9_conv_desc(F32, D, [1, 1, 1, 600_000_000], 1, 3, 1, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_b_huge)),
        "c8n:c:32x64t4x4k16"
    );
    let mut d_wino_fs2 = step9_conv_desc(F32, F, [1, 64, 56, 56], 128, 3, 2, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_fs2)),
        "k5w:f:k32t16c8r4x2"
    );
    d_wino_fs2.weight = 2 as *mut _;
    assert_eq!(super::conv::select(&d_wino_fs2), c7x);
    let d_wino_w = step9_conv_desc(F32, W, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_w)),
        "k3fw:z:k32c32t8"
    );
    let d_wino_w8 = step9_conv_desc(F32, W, [8, 128, 28, 28], 128, 3, 1, 1, 1);
    assert_eq!(
        super::conv::path_name(super::conv::select(&d_wino_w8)),
        "c8w:w:128x64t8x4k16"
    );
}

/// Extra-block canary on Step 9 kernels (`c7d`, `c8s9` kFast fwd, `c8s9_wrw`, `k8g`, `k8v`):
/// trailing sentinel words after the output stay untouched AND output values match the `extra=0`
/// baseline with 37 extra blocks along x.
#[test]
fn step9_conv_wrw_extra_blocks_leave_sentinel_untouched() {
    let _guard = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let margin = 4096usize;
    let cases = [
        (
            "c7d:w:v7r1",
            crate::DType::F32,
            ffi::HMR_CONV_BACKWARD_WEIGHT,
            [2, 16, 7, 7],
            16,
            3,
            1,
            1,
            16,
        ),
        (
            "c8s9:f:128x128",
            crate::DType::F32,
            ffi::HMR_CONV_FORWARD,
            [8, 32, 4, 4],
            32,
            1,
            1,
            0,
            1,
        ),
        (
            "c8s9_wrw:w:128x128",
            crate::DType::F32,
            ffi::HMR_CONV_BACKWARD_WEIGHT,
            [8, 32, 7, 7],
            32,
            1,
            1,
            0,
            1,
        ),
        (
            "k8g:w:w4",
            crate::DType::F16,
            ffi::HMR_CONV_BACKWARD_WEIGHT,
            [2, 32, 7, 7],
            32,
            3,
            1,
            1,
            8,
        ),
        (
            "k8v:w:w4v1",
            crate::DType::F32,
            ffi::HMR_CONV_BACKWARD_WEIGHT,
            [2, 32, 7, 7],
            32,
            3,
            1,
            1,
            8,
        ),
    ];
    for (name, dtype, dir, xsh, k, r, s, p, g) in cases {
        let [n, c, h, w] = xsh;
        let oh = (h + 2 * p - r) / s + 1;
        let ow = (w + 2 * p - r) / s + 1;
        let w_elems = (k * (c / g) * r * r) as usize;
        let y_elems = (n * k * oh * ow) as usize;
        let out_elems = if dir == ffi::HMR_CONV_FORWARD {
            y_elems
        } else {
            w_elems
        };
        let x = crate::ones_with(
            [n as usize, c as usize, h as usize, w as usize],
            (dtype, gpu),
        );
        let in_other = if dir == ffi::HMR_CONV_FORWARD {
            crate::ones_with(
                [k as usize, (c / g) as usize, r as usize, r as usize],
                (dtype, gpu),
            )
        } else {
            crate::ones_with(
                [n as usize, k as usize, oh as usize, ow as usize],
                (dtype, gpu),
            )
        };
        // Direct raw FFI call below bypasses the lazy queue; flush `x` and `in_other` first.
        gpu.synchronize();
        let path = conv_path(name);
        let run = |extra: u32| -> crate::Tensor {
            let out = if dtype == crate::DType::F16 {
                let sv = half::f16::from_bits(0x5A5A);
                crate::Tensor::from_vec(vec![sv; out_elems + margin], [out_elems + margin]).to(gpu)
            } else {
                let sv = f32::from_bits(0x3F123456);
                crate::Tensor::from_vec(vec![sv; out_elems + margin], [out_elems + margin]).to(gpu)
            };
            let mut d = step9_conv_desc(dtype, dir, xsh, k, r, s, p, g);
            d.x = super::copy::buffer("s9_eb", &x.data()).ptr().cast();
            if dir == ffi::HMR_CONV_FORWARD {
                d.weight = super::copy::buffer("s9_eb", &in_other.data()).ptr().cast();
                d.y = super::copy::buffer("s9_eb", &out.data()).ptr().cast();
            } else {
                d.y = super::copy::buffer("s9_eb", &in_other.data()).ptr().cast();
                d.weight = super::copy::buffer("s9_eb", &out.data()).ptr().cast();
            }
            let bytes = super::conv::workspace_bytes(&d, path);
            let work = super::workspace(bytes, gpu);
            let ws_ptr = work.as_ref().map_or(std::ptr::null_mut(), |t| {
                super::copy::buffer("s9_eb", &t.data()).ptr().cast()
            });
            let out_data = out.data();
            let ctx = super::copy::buffer("s9_eb", &out_data).context();
            // SAFETY: valid device buffers with `margin` trailing sentinel elements.
            unsafe { ffi::hmr_test_conv_extra_blocks(extra) };
            let res = super::context::exec(0, || {
                // SAFETY: as above.
                super::call(unsafe { ffi::hmr_conv(ctx.raw(), &d, path, ws_ptr, bytes) })
            });
            // SAFETY: restore thread-local hook.
            unsafe { ffi::hmr_test_conv_extra_blocks(0) };
            super::expect(res);
            out.to(crate::Device::Cpu)
        };
        let base = run(0);
        let padded = run(37);
        if dtype == crate::DType::F16 {
            let b: Vec<half::f16> = base.to_vec();
            let p: Vec<half::f16> = padded.to_vec();
            assert!(
                p[out_elems..].iter().all(|v| v.to_bits() == 0x5A5A),
                "{name}: wrote past output into sentinel region"
            );
            assert_eq!(
                &p[..out_elems],
                &b[..out_elems],
                "{name}: extra blocks corrupted output values"
            );
        } else {
            let b: Vec<f32> = base.to_vec();
            let p: Vec<f32> = padded.to_vec();
            assert!(
                p[out_elems..].iter().all(|v| v.to_bits() == 0x3F123456),
                "{name}: wrote past output into sentinel region"
            );
            assert_eq!(
                &p[..out_elems],
                &b[..out_elems],
                "{name}: extra blocks corrupted output values"
            );
        }
    }
}

/// The rules split the weight's gradient when it has fewer than 2^14 elements and at least 257
/// terms per element, into chunks of at least 256 terms, as many as bring the threads up to
/// 2^19: the boundaries of the conditions, and the workspace of the chunks' sums (4 bytes for
/// F32, 8 for F64 and integers).
#[test]
fn conv_selection_splits_long_weight_gradients() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let (c7x, split) = (ffi::HMR_CONV_C7X, ffi::HMR_CONV_C7X_SPLIT);
    assert_eq!(super::conv::path_name(c7x), "c7x");
    assert_eq!(super::conv::path_name(split), "c7x_split");
    // [direction, input, k, kernel, dilation] -> path, workspace bytes.
    // The 1 x 1 generic-split boundary cases use dilation 2 (same output size and term count,
    // outside Step 9's dilation-1 fast paths) so they still exercise c7x / c7x_split.
    let cases = [
        (F, [4, 3, 32, 32], 8, 7, 1, c7x, 0),
        (D, [4, 3, 32, 32], 8, 7, 1, c7x, 0),
        // 1176 elements, 4 * 26 * 26 = 2704 terms: 11 chunks of 246.
        (W, [4, 3, 32, 32], 8, 7, 1, split, 11 * 1176 * 4),
        // 256 terms: one chunk; 257: two of 129.
        (W, [1, 1, 16, 16], 1, 1, 2, c7x, 0),
        (W, [1, 1, 1, 257], 1, 1, 2, split, 2 * 4),
        // 2^14 elements (1 x 1 kernels of one channel): not split; one fewer: 4 chunks of 256.
        (W, [1, 1, 32, 32], 16384, 1, 2, c7x, 0),
        (W, [1, 1, 32, 32], 16383, 1, 2, split, 4 * 16383 * 4),
        // An empty batch has no terms: the generic path writes zeros.
        (W, [0, 3, 8, 8], 4, 3, 1, c7x, 0),
        // 8 * 6 * 6 = 288 terms: two chunks of 144.
        (W, [8, 3, 8, 8], 4, 3, 1, split, 2 * 108 * 4),
        (D, [0, 3, 8, 8], 4, 3, 1, c7x, 0),
    ];
    for (i, &(direction, x, k, r, dil, path, bytes)) in cases.iter().enumerate() {
        let mut d = conv_desc(direction, x, k, r);
        d.dilation = [dil, dil];
        assert_eq!(super::conv::select(&d), path, "case {i}");
        assert_eq!(super::conv::workspace_bytes(&d, path), bytes, "case {i}");
    }
    let mut d = conv_desc(W, [8, 3, 8, 8], 4, 3);
    for (dtype, size) in [
        (crate::DType::F64, 8),
        (crate::DType::I8, 8),
        (crate::DType::F16, 4),
    ] {
        d.dtype = dtype as i32;
        assert_eq!(
            super::conv::workspace_bytes(&d, split),
            2 * 108 * size,
            "{dtype}"
        );
    }
}

/// Forced paths: the generic path takes everything, the split path only weight gradients with
/// two terms or more (in at least two chunks); the library refuses invalid descriptions with
/// their reason.
#[test]
fn conv_paths_can_be_forced_and_descriptions_are_checked() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let message = |f: &dyn Fn()| panic_message(f);
    let select = |d: &ffi::hmr_conv_desc| {
        let _ = super::conv::select(d);
    };
    super::conv::force_path(Some(ffi::HMR_CONV_C7X));
    assert_eq!(super::conv::select(&conv_desc(W, [4, 3, 32, 32], 8, 7)), 0);
    super::conv::force_path(Some(ffi::HMR_CONV_C7X_SPLIT));
    let d = conv_desc(W, [1, 1, 1, 2], 1, 1);
    assert_eq!(super::conv::select(&d), 1);
    assert_eq!(super::conv::workspace_bytes(&d, 1), 2 * 4);
    for (d, why) in [
        (
            conv_desc(F, [1, 1, 4, 4], 1, 1),
            "it computes weight gradients only",
        ),
        (
            conv_desc(D, [1, 1, 4, 4], 1, 1),
            "it computes weight gradients only",
        ),
        (
            conv_desc(W, [1, 1, 1, 1], 1, 1),
            "fewer than two terms per element",
        ),
    ] {
        assert_eq!(
            message(&|| select(&d)),
            format!("convolution path 1 can't take this description: {why}")
        );
    }
    super::conv::force_path(Some(ffi::HMR_CONV_PATHS));
    assert_eq!(
        message(&|| select(&conv_desc(F, [1, 1, 4, 4], 1, 1))),
        format!(
            "convolution path {p} can't take this description: unknown path {p}",
            p = ffi::HMR_CONV_PATHS
        )
    );
    super::conv::force_path(None);
    assert!(message(&|| drop(super::conv::path_name(ffi::HMR_CONV_PATHS))).contains("unknown"));
    let base = conv_desc(F, [1, 4, 6, 6], 2, 3);
    type Change = fn(&mut ffi::hmr_conv_desc);
    let invalid: [(&str, Change); 12] = [
        ("conv2d is not supported for Bool tensors", |d| {
            d.dtype = crate::DType::Bool as i32
        }),
        ("unknown convolution direction 3", |d| d.direction = 3),
        ("only the forward convolution adds a bias", |d| {
            d.direction = D;
            d.has_bias = 1;
        }),
        ("invalid convolution sizes", |d| d.groups = 3),
        ("invalid convolution sizes", |d| d.kh = 0),
        ("invalid convolution geometry", |d| d.stride[1] = 0),
        ("invalid convolution geometry", |d| d.padding[3] = -1),
        (
            "the output size doesn't match the convolution's geometry",
            |d| d.ow = 5,
        ),
        // R178: output_size() returns -1 when padded <= span; oh = ow = -1 must still be rejected.
        (
            "the output size doesn't match the convolution's geometry",
            |d| {
                (d.h, d.w, d.kh, d.kw, d.oh, d.ow) = (1, 1, 3, 3, -1, -1);
                d.padding = [0; 4];
            },
        ),
        ("too many convolution elements", |d| {
            (d.n, d.h, d.w) = (1 << 40, 1 << 20, 1 << 20);
            (d.oh, d.ow) = (d.h - 2, d.w - 2);
        }),
        // R178: n == 0 must still reject overflowing per-image input or output element counts.
        ("too many convolution elements", |d| {
            d.direction = W;
            (d.n, d.c, d.h, d.w, d.k, d.kh, d.kw) = (0, 1 << 20, 1 << 25, 1 << 25, 1, 1, 1);
            (d.oh, d.ow, d.groups) = (1 << 25, 1 << 25, 1);
        }),
        ("too many convolution elements", |d| {
            d.direction = W;
            (d.n, d.c, d.h, d.w, d.k, d.kh, d.kw) = (0, 1, 1 << 25, 1 << 25, 1 << 20, 1, 1);
            (d.oh, d.ow, d.groups) = (1 << 25, 1 << 25, 1);
        }),
    ];
    for (text, change) in invalid {
        let mut d = base;
        change(&mut d);
        assert_eq!(message(&|| select(&d)), text);
    }
}

/// The convolutions of a failed launch panic with the D34 deferred failure message and poison
/// the device (verified in child processes), and the calls that queue work are counted per
/// direction.
#[test]
fn failed_convolutions_panic() {
    use crate::nn::functional::conv2d;
    if let Ok(case) = std::env::var("HOMURA_ROCM_TEST_CASE") {
        let gpu = crate::Device::Rocm(0);
        let x = crate::ones_with([1, 2, 5, 5], gpu);
        let w = crate::ones_with([3, 2, 3, 3], gpu);
        // Flush `ones_with` before injecting the conv failure so conv itself hits `fail_data`.
        gpu.synchronize();
        let before = super::conv::calls();
        let (oom, text) = if case == "oom" {
            (true, "out of memory")
        } else {
            (false, "invalid resource handle")
        };
        fail_data(1, oom);
        let msg = panic_message(|| drop(conv2d(&x, &w, None, Default::default())));
        assert!(
            msg.contains("an earlier asynchronous operation failed") && msg.contains(text),
            "{msg}"
        );
        assert_eq!(super::conv::calls(), before);
        assert!(
            panic_message(|| drop(x.to_vec::<f32>()))
                .contains("an earlier asynchronous operation failed")
        );
        return;
    }
    let _lock = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let x = crate::ones_with([1, 2, 5, 5], gpu);
    let w = crate::ones_with([3, 2, 3, 3], gpu);
    let before = super::conv::calls();
    let y = conv2d(&x, &w, None, Default::default());
    assert_eq!(y.to_vec::<f32>(), [18.0; 27]);
    let after = super::conv::calls();
    assert_eq!(
        [
            after[0] - before[0],
            after[1] - before[1],
            after[2] - before[2]
        ],
        [1, 0, 0]
    );
    for case in ["oom", "hip"] {
        run_isolated_test("backend::rocm::tests::failed_convolutions_panic", case, &[]);
    }
}

/// A batch norm description of the contiguous 3-D F32 input `x` (reductions over all but
/// dimension 1), with per-channel buffers in `buffers` (at least 6 × C floats).
fn batch_norm_desc(x: &crate::Tensor, buffers: &crate::Tensor) -> ffi::hmr_batch_norm_desc {
    let data = x.data();
    let r = super::reduce::describe("test", &data, &[true, false, true]).expect("channels");
    // SAFETY: all-zero bytes are a valid description.
    let mut d: ffi::hmr_batch_norm_desc = unsafe { std::mem::zeroed() };
    d.dtype = ffi::HMR_F32;
    d.param_dtype = ffi::HMR_F32;
    let c = x.shape()[1];
    d.channels = c as i64;
    d.count = (data.layout.num_elements() / c) as i64;
    d.eps = 1e-5;
    d.kept = r.kept;
    d.red = r.red;
    let base = super::copy::buffer("test", &buffers.data()).ptr();
    let at = |i: usize| base.wrapping_add(4 * i * c).cast::<std::ffi::c_void>();
    (d.saved_mean, d.saved_invstd, d.coef_a, d.coef_b) = (at(0), at(1), at(2), at(3));
    d.mean = at(4);
    d.invstd = at(5);
    d.grad = r.kept.data;
    d
}

/// The batch norm entries check their descriptions: the counts, the workspace, the dtype pair,
/// the shapes of the elementwise operands and the running statistics' sizes.
#[test]
fn batch_norm_descriptions_are_checked() {
    let _lock = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let ctx = super::context::context(0);
    let status = |s: ffi::hmr_status| -> String {
        match super::call(s) {
            Ok(()) => "ok".into(),
            Err(f) => f.message,
        }
    };
    let workspace = |d: &ffi::hmr_batch_norm_desc, backward: i32| {
        let mut bytes = -1i64;
        // SAFETY: valid descriptions; the call only reads their sizes and strides.
        let s = unsafe { ffi::hmr_batch_norm_workspace(&d.kept, &d.red, backward, &mut bytes) };
        assert_eq!(status(s), "ok");
        bytes
    };
    let stats = |d: &ffi::hmr_batch_norm_desc| {
        super::exec(0, || {
            // SAFETY: the descriptions' buffers hold C floats each on the device (no workspace).
            status(unsafe { ffi::hmr_batch_norm_stats(ctx.raw(), d, std::ptr::null_mut(), 0) })
        })
    };
    let x = crate::ones_with([4, 3, 5], gpu);
    let buffers = crate::zeros_with([6 * 3], gpu);
    gpu.synchronize();
    let d = batch_norm_desc(&x, &buffers);
    assert_eq!(workspace(&d, 0), 0);
    assert_eq!(stats(&d), "ok");
    let mut wrong = d;
    wrong.count = 7;
    assert_eq!(
        stats(&wrong),
        "a batch norm's statistics need two elements a channel"
    );
    let mut wrong = d;
    wrong.param_dtype = ffi::HMR_F16;
    assert_eq!(stats(&wrong), "batch_norm_stats: unsupported dtype");
    // A plan with chunks needs its workspace.
    let big = crate::ones_with([64, 2, 4096], gpu);
    let big_buffers = crate::zeros_with([6 * 2], gpu);
    gpu.synchronize();
    let d = batch_norm_desc(&big, &big_buffers);
    assert!(workspace(&d, 0) > 0 && workspace(&d, 1) > 0);
    assert_eq!(stats(&d), "a batch norm's workspace is too small");
    let back = super::exec(0, || {
        // SAFETY: as above.
        status(unsafe {
            ffi::hmr_batch_norm_backward_reduce(ctx.raw(), &d, std::ptr::null_mut(), 0)
        })
    });
    assert_eq!(back, "a batch norm's workspace is too small");
    // The elementwise entries need [N, C, ...] operands with C channels.
    let flat = crate::ones_with([12], gpu);
    gpu.synchronize();
    let [o] = super::copy::descs("test", [&flat.data()]).unwrap().unwrap();
    let a = super::copy::buffer("test", &buffers.data()).ptr().cast();
    let apply = super::exec(0, || {
        // SAFETY: as above.
        status(unsafe { ffi::hmr_batch_norm_apply(ctx.raw(), &o, &o, a, a, 3) })
    });
    assert_eq!(apply, "a batch norm's output isn't [N, C, ...]");
    let d = batch_norm_desc(&x, &buffers);
    let input = super::exec(0, || {
        // SAFETY: as above.
        status(unsafe { ffi::hmr_batch_norm_backward_input(ctx.raw(), &o, &o, &o, &d) })
    });
    assert_eq!(input, "a batch norm's gradient isn't [N, C, ...]");
    // The running statistics need C elements.
    let two = crate::ones_with([2], gpu);
    gpu.synchronize();
    let [r] = super::copy::descs("test", [&two.data()]).unwrap().unwrap();
    let mut e = d;
    (e.running_mean, e.running_var) = (r, r);
    let eval = super::exec(0, || {
        // SAFETY: as above.
        status(unsafe { ffi::hmr_batch_norm_eval_stats(ctx.raw(), &e, 0) })
    });
    assert_eq!(eval, "running mean of the wrong size");
    // HMR_BN_UPDATE in hmr_batch_norm_stats must also validate running_mean / running_var
    // (size, ndim, dtype, and non-null data).
    let mut upd = d;
    upd.flags |= ffi::HMR_BN_UPDATE;
    (upd.running_mean, upd.running_var) = (r, r);
    assert_eq!(stats(&upd), "running mean of the wrong size");
    upd.running_mean.ndim = -1;
    assert!(
        stats(&upd).contains("invalid number of dimensions"),
        "{}",
        stats(&upd)
    );
    let three_f16 = crate::ones_with([3], (crate::DType::F16, gpu));
    gpu.synchronize();
    let [r16] = super::copy::descs("test", [&three_f16.data()])
        .unwrap()
        .unwrap();
    (upd.running_mean, upd.running_var) = (r16, r16);
    assert_eq!(stats(&upd), "batch_norm_stats: unsupported dtype");
    // Required buffer pointers must be non-null.
    let mut null_out = d;
    null_out.saved_mean = std::ptr::null_mut();
    assert_eq!(stats(&null_out), "a batch norm's buffer pointer is null");
    // Huge kept size must not overflow make_plan (lanes = nout * group) into a division by zero.
    let mut huge_kept = d.kept;
    huge_kept.ndim = 1;
    huge_kept.sizes[0] = 1i64 << 61;
    huge_kept.strides[0] = 1;
    let mut huge_red = d.red;
    huge_red.ndim = 1;
    huge_red.sizes[0] = 64;
    huge_red.strides[0] = 1;
    let mut bytes = -1i64;
    // SAFETY: valid descriptions; the call only reads their sizes and strides.
    let huge_s =
        status(unsafe { ffi::hmr_batch_norm_workspace(&huge_kept, &huge_red, 0, &mut bytes) });
    assert_eq!(huge_s, "ok");
    assert_eq!(bytes, 0);
}

/// A batch norm whose launch fails panics with the device's message, writes neither running
/// statistic, and isn't counted.
#[test]
fn failed_batch_norms_panic() {
    use crate::nn::functional::{BatchNormOptions, batch_norm};
    let _lock = memory_lock();
    let gpu = crate::Device::Rocm(0);
    let x = crate::arange_with(24, gpu)
        .to(crate::DType::F32)
        .reshape([4, 3, 2]);
    let (rm, rv) = (crate::zeros_with([3], gpu), crate::ones_with([3], gpu));
    let training = BatchNormOptions {
        training: true,
        ..Default::default()
    };
    let calls = || {
        let mut c = [0i64; 5];
        // SAFETY: writes five counts.
        unsafe { ffi::hmr_test_batch_norm_calls(c.as_mut_ptr()) };
        c
    };
    let before = calls();
    if let Ok(case) = std::env::var("HOMURA_ROCM_TEST_CASE") {
        gpu.synchronize();
        let before = calls();
        let (oom, text) = if case == "oom" {
            (true, "out of memory")
        } else {
            (false, "invalid resource handle")
        };
        fail_data(1, oom);
        let message =
            panic_message(|| drop(batch_norm(&x, Some(&rm), Some(&rv), None, None, training)));
        assert!(
            message.contains("an earlier asynchronous operation failed") && message.contains(text),
            "{message}"
        );
        assert_eq!(calls(), before);
        assert!(
            panic_message(|| drop(rm.to_vec::<f32>()))
                .contains("an earlier asynchronous operation failed")
        );
        return;
    }
    batch_norm(&x, Some(&rm), Some(&rv), None, None, training);
    assert!(rm.to_vec::<f32>().iter().all(|&v| v != 0.0));
    assert_eq!(calls()[0] - before[0], 1);
    for case in ["oom", "hip"] {
        run_isolated_test("backend::rocm::tests::failed_batch_norms_panic", case, &[]);
    }
}

/// The F32 Winograd selection follows rocm-exp's K9 rules (conv/k9b_rules.py) on the 37 K9b
/// problems and their shapes at N = 1, 4, 8, 16 and 32, including the workspace by rocm-exp's
/// formulas (M4 step 10; the table is generated by target/m4-step10/gen_rules.py).
#[test]
fn step10_conv_selection_follows_the_k9_rules() {
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let table = include_str!("conv_rules_step10.txt");
    let mut rows = 0;
    for line in table.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let direction = match f[1] {
            "fwd" => F,
            "bwd" => D,
            _ => W,
        };
        let num = |i: usize| f[i].parse::<i64>().unwrap();
        let d = step9_conv_desc(
            crate::DType::F32,
            direction,
            [num(2), num(3), num(5), num(6)],
            num(4),
            num(7),
            num(8),
            num(9),
            num(10),
        );
        let path = super::conv::select(&d);
        assert_eq!(super::conv::path_name(path), f[11], "{line}");
        assert_eq!(super::conv::workspace_bytes(&d, path), num(12), "{line}");
        rows += 1;
    }
    assert_eq!(rows, 95);
}

/// The conditions the Winograd paths add to rocm-exp's (review/M4.md step 10 plan section 2),
/// and the fallbacks of a refused rule choice: k2w's 8-byte aligned output, 4-byte aligned
/// tensors (the bias too), c8s9_wino's planes of the transformed operands within the 32-bit
/// buffer range (an odd plane of one pixel per tile), grid.z of the splits, and the step 9
/// direct paths (c7x for the stride-1 forward) behind them.
#[test]
fn step10_wino_paths_refuse_what_they_cant_take() {
    use crate::DType::F32;
    use ffi::{HMR_CONV_BACKWARD_DATA as D, HMR_CONV_BACKWARD_WEIGHT as W, HMR_CONV_FORWARD as F};
    let name = |d: &ffi::hmr_conv_desc| super::conv::path_name(super::conv::select(d));
    // k2w: the output 8-byte aligned (forward y, backward-data x); 4-byte falls back to k2g
    // (0-workspace fused Winograd, 4-byte aligned), 2-byte falls back to direct / c7x.
    let mut d = step9_conv_desc(F32, F, [1, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(name(&d), "k2w:f:k32t32");
    d.y = 4 as *mut _;
    assert!(conv_refusal("k2w:f:k32t32", &d).unwrap().contains("8-byte"));
    assert_eq!(name(&d), "k2g:f:k32t16c8g2");
    d.y = 2 as *mut _;
    assert_eq!(name(&d), "c7x");
    d.y = 8 as *mut _;
    assert_eq!(name(&d), "k2w:f:k32t32");
    let mut d = step9_conv_desc(F32, D, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(name(&d), "k2w:b:k64t32w");
    d.x = 12 as *mut _;
    assert!(
        conv_refusal("k2w:b:k64t32w", &d)
            .unwrap()
            .contains("8-byte")
    );
    assert_eq!(name(&d), "k2g:b:k32t16c8g2");
    d.x = 2 as *mut _;
    assert_eq!(name(&d), "c7x");
    // Every Winograd path: 4-byte alignment, the bias included.
    let mut d = step9_conv_desc(F32, F, [1, 128, 28, 28], 128, 3, 1, 1, 1);
    assert_eq!(name(&d), "k2g:f:k32t16c8g2");
    d.has_bias = 1;
    d.bias = 2 as *const _;
    assert!(
        conv_refusal("k2g:f:k32t16c8g2", &d)
            .unwrap()
            .contains("4-byte")
    );
    assert_eq!(name(&d), "c7x");
    // c8s9_wino: a transformed plane past the 32-bit buffer range. At H = W = 1 every pixel is a
    // tile: V of x: is 25 K T floats per plane-set, T = N; with N C = 2^25 the plane C T is 2^25
    // floats = 128 MiB (fine), but K T with K = 64 and N = 2^24 gives a 4 GiB dY plane. When
    // c8s9_wino is refused, selection falls back to fused Winograd (k5w / k2w / k2g) before direct.
    let d = step9_conv_desc(F32, D, [1 << 24, 1, 1, 1], 64, 3, 2, 1, 1);
    let why = conv_refusal("c8s9_wino:x:128x128", &d).unwrap();
    assert!(why.contains("32-bit buffer"), "{why}");
    assert_eq!(name(&d), "k5w:b:k32t16c8r4x2");
    let mut d_s9_big = step9_conv_desc(F32, F, [1 << 25, 1, 1, 1], 32, 3, 1, 1, 1);
    assert!(
        conv_refusal("c8s9_wino:g:128x256", &d_s9_big)
            .unwrap()
            .contains("32-bit buffer")
    );
    assert_eq!(name(&d_s9_big), "k2w:f:k64t32w");
    d_s9_big.y = 4 as *mut _;
    assert_eq!(name(&d_s9_big), "k2g:f:k32t16c8g2");
    // R189: H / W = INT_MAX would overflow 32-bit host ceil_div and device 2 * ty - 1 + 3 patch
    // coordinates; k3fw T > INT_MAX - 8 would overflow t0 += 8 into an infinite loop.
    let h_max = i32::MAX as i64;
    let d_hmax_f = step9_conv_desc(F32, F, [1, 1, h_max, 1], 1, 3, 1, 1, 1);
    assert!(
        conv_refusal("k2w:f:k32t32", &d_hmax_f)
            .unwrap()
            .contains("input coordinates overflow int32")
    );
    let d_hmax_w = step9_conv_desc(F32, W, [1, 1, h_max, 1], 1, 3, 1, 1, 1);
    assert!(
        conv_refusal("k3fw:z:k32c32t8", &d_hmax_w)
            .unwrap()
            .contains("input coordinates overflow int32")
    );
    assert!(
        conv_refusal("c8n:z:64x64t4x4k16", &d_hmax_w)
            .unwrap()
            .contains("input coordinates overflow int32")
    );
    let d_hfit_w = step9_conv_desc(F32, W, [1, 1, h_max - 1, 1], 1, 3, 1, 1, 1);
    assert_eq!(conv_refusal("k3fw:z:k32c32t8", &d_hfit_w), None);
    let d_hmax_x = step9_conv_desc(F32, D, [1, 1, h_max, 1], 1, 3, 2, 1, 1);
    assert!(
        conv_refusal("c8n:x:32x64t4x4k16", &d_hmax_x)
            .unwrap()
            .contains("input coordinates overflow int32")
    );
    let d_k3fw_tfit = step9_conv_desc(F32, W, [h_max - 8, 1, 1, 1], 1, 3, 1, 1, 1);
    assert_eq!(conv_refusal("k3fw:z:k32c32t8", &d_k3fw_tfit), None);
    let d_k3fw_tover = step9_conv_desc(F32, W, [h_max - 7, 1, 1, 1], 1, 3, 1, 1, 1);
    assert!(
        conv_refusal("k3fw:z:k32c32t8", &d_k3fw_tover)
            .unwrap()
            .contains("tile count overflows int32")
    );
    let d = step9_conv_desc(F32, D, [32, 256, 28, 28], 512, 3, 2, 1, 1);
    assert_eq!(name(&d), "c8s9_wino:x:128x128");
    assert!(conv_refusal("c8s9_wino:x:128x128", &d).is_none());
    // Stride 2 forward refused by k5w / c8s9_wino falls back to c8i; s1 wrw to c8w.
    let mut d = step9_conv_desc(F32, F, [32, 256, 28, 28], 512, 3, 2, 1, 1);
    assert_eq!(name(&d), "c8s9_wino:s:128x128");
    d.padding = [1, 2, 1, 1];
    (d.oh, d.ow) = (15, 14);
    assert!(
        conv_refusal("c8s9_wino:s:128x128", &d)
            .unwrap()
            .contains("padding")
    );
    let d = step9_conv_desc(F32, W, [32, 256, 14, 14], 256, 3, 1, 1, 1);
    assert_eq!(name(&d), "c8s9_wino:z:128x128");
    // k3fw: the rules' split, and grid.z within 65535.
    let d = step9_conv_desc(F32, W, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    assert_eq!(name(&d), "k3fw:z:k32c32t8");
    assert_eq!(
        super::conv::workspace_bytes(&d, super::conv::select(&d)),
        16 * 16 * 64 * 64 * 4
    );
    // Empty dimensions: the Winograd paths refuse them (the dispatcher short-circuits first).
    let mut d = step9_conv_desc(F32, F, [1, 64, 56, 56], 64, 3, 1, 1, 1);
    d.n = 0;
    assert!(conv_refusal("k2w:f:k32t32", &d).unwrap().contains("empty"));
    assert!(
        conv_refusal("c8s9_wino:g:128x128", &d)
            .unwrap()
            .contains("empty")
    );
    let mut d = step9_conv_desc(F32, W, [32, 64, 56, 56], 64, 3, 1, 1, 1);
    d.n = 0;
    assert!(
        conv_refusal("k3fw:z:k32c32t8", &d)
            .unwrap()
            .contains("empty")
    );
}

/// `Module::try_to` to, from and on the GPU converts all or nothing under every refused
/// allocation, on the GPU and on the host (staging, contiguous copies), and leaks nothing
/// (M4 step 11, M4.10 item 2).
#[test]
fn module_try_to_is_all_or_nothing_on_the_gpu() {
    use crate::nn::module_tests::check_try_to_is_all_or_nothing;
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let allocated = || {
        // Flush any uncommitted open groups left by a rolled-back lazy copy before checking for
        // leaks (M5 §5.1: buffers held by open groups are returned on group closure).
        gpu.synchronize();
        Some(memory_stats(0).allocated)
    };
    let up =
        check_try_to_is_all_or_nothing(Device::Cpu, gpu.into(), &[gpu, Device::Cpu], &allocated);
    let cast_up = check_try_to_is_all_or_nothing(
        Device::Cpu,
        (DType::F16, gpu).into(),
        &[gpu, Device::Cpu],
        &allocated,
    );
    let down =
        check_try_to_is_all_or_nothing(gpu, Device::Cpu.into(), &[Device::Cpu, gpu], &allocated);
    let on = check_try_to_is_all_or_nothing(gpu, DType::F64.into(), &[gpu], &allocated);
    // Every tensor and `.grad` gets new data on the target (6 tensors and 2 `.grad`s moving, 7
    // converting on the GPU); the strided parameter's host or GPU contiguous copy comes on top.
    assert!(up[0] >= 8 && up[1] >= 1, "{up:?}");
    assert!(cast_up[0] >= 8 && cast_up[1] >= 7, "{cast_up:?}");
    assert!(down[0] >= 8 && down[1] >= 1, "{down:?}");
    assert!(on[0] >= 7, "{on:?}");
}

/// A real refusal by the driver, without filling the GPU (its display) or the host: a parameter
/// whose data is a 0-stride expansion of one element converts into more than the device has.
/// `try_to` returns the refusal and leaves the module and the memory as they were (M4 step 11,
/// decision 11-3).
#[test]
fn module_try_to_returns_a_real_refusal_of_the_driver() {
    use crate::nn::{Module, Parameter};
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let total = properties(0).total_memory as usize;
    let small = Parameter::new(crate::tensor(vec![1.0f32, 2.0]));
    // A leaf (not a view) whose layout expands one element of its own storage.
    let elements = 2 * total / 4;
    let source = crate::full([1], 0.5);
    let huge = Parameter::new(crate::Tensor::from_data(source.expand([elements]).data()));
    drop(source);
    assert_eq!(huge.shape(), [elements]);
    let model = vec![small.clone(), huge.clone()];
    gpu.synchronize();
    let before = memory_stats(0);
    match model.try_to(gpu) {
        Err(crate::Error::OutOfMemory(e)) => {
            assert_eq!(e.device(), gpu);
            assert_eq!(e.requested(), elements * 4);
        }
        Err(e) => panic!("not out of memory: {e}"),
        Ok(()) => panic!("{elements} F32 elements fit a device of {total} bytes"),
    }
    assert_eq!((small.device(), huge.device()), (Device::Cpu, Device::Cpu));
    assert_eq!(small.to_vec::<f32>(), [1.0, 2.0]);
    assert_eq!(huge.dtype(), DType::F32);
    gpu.synchronize();
    assert_eq!(memory_stats(0).allocated, before.allocated);
    // The device still works: the small parameter alone moves.
    vec![small.clone()].try_to(gpu).unwrap();
    assert_eq!(small.to_vec::<f32>(), [1.0, 2.0]);
}

/// Linear weight gradients on the GPU arrive in the weight's layout and are taken over by the
/// leaf's accumulator without a copy, on the `addmm` path (2-D input with a bias) and the folded
/// `matmul` path (3-D input without one), in F32 and F16 (R236). Small integers keep every sum
/// exact, so the gradients equal `gᵀ @ x` computed on the CPU. M5 step 2's lazy queue must keep
/// these counts: pending work that holds the gradient's storage would silently turn the
/// takeover back into a copy.
#[test]
fn linear_weight_gradients_are_taken_over_on_the_gpu() {
    use crate::autograd::TAKEN_OVER;
    use crate::nn::functional as F;
    use crate::{DType, Device, Tensor};
    // Its allocations would move the statistics of the memory tests.
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    for dtype in [DType::F32, DType::F16] {
        for (shape, bias) in [(&[10usize, 4][..], true), (&[2, 5, 4][..], false)] {
            let what = format!("{dtype} {shape:?} bias {bias}");
            let n: usize = shape.iter().product();
            let xs: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
            let x = Tensor::from_slice(&xs, shape).to(dtype);
            let ws: Vec<f32> = (0..12).map(|i| (i % 5) as f32 - 2.0).collect();
            let w = Tensor::from_slice(&ws, [3, 4]).to(dtype).to(gpu);
            w.requires_grad_(true);
            let b = bias.then(|| {
                let b = Tensor::from_slice(&[0.5f32, -1.0, 2.0], [3])
                    .to(dtype)
                    .to(gpu);
                b.requires_grad_(true);
                b
            });
            let before = TAKEN_OVER.get();
            let y = F::linear(&x.to(gpu), &w, b.as_ref());
            y.mul(&y).sum().backward();
            assert_eq!(TAKEN_OVER.get() - before, 1 + usize::from(bias), "{what}");
            let gw = w.grad().expect("a .grad");
            assert!(gw.is_contiguous() && gw.view_info().is_none(), "{what}");
            let g = y
                .detach()
                .to(Device::Cpu)
                .to(DType::F32)
                .mul(2.0)
                .flatten(0, -2);
            let expected = g
                .transpose(0, 1)
                .matmul(&x.to(DType::F32).flatten(0, -2))
                .to(dtype);
            assert_eq!(
                gw.to(Device::Cpu).to(DType::F32).to_vec::<f32>(),
                expected.to(DType::F32).to_vec::<f32>(),
                "{what}"
            );
        }
    }
    if std::env::var("HOMURA_JIT").as_deref() != Ok("0") {
        // Verify R236 also holds under `HOMURA_JIT=0`.
        run_isolated_test(
            "backend::rocm::tests::linear_weight_gradients_are_taken_over_on_the_gpu",
            "jit_off",
            &[("HOMURA_JIT", "0")],
        );
    }
}

// ===========================================================================
// M5 Step 2: hipRTC runtime, two-level cache, lazy IR queue, buffer lifetimes,
// concurrency re-check (R224), bounded memory (R225), thread-exit teardown
// (R229), whole-device failure cancellation (R231), staging ring (R217).
// ===========================================================================

/// Real GPU hipRTC compile + launch (`pad_grid` slow-window size), memory vs disk cache hits,
/// corrupt disk cache auto-rebuild, template `name_expr`, compile error log, and `compile_batch`.
#[test]
fn jit_hiprtc_compile_launch_and_two_level_cache() {
    use super::jit::{CacheSource, KernelCache, KernelSpec, compile_batch, hiprtc_version};
    use crate::{DType, Device, Tensor};
    use std::ffi::c_void;
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let arch = super::properties(0).arch;
    let ver = hiprtc_version().expect("hiprtc version");
    assert!(ver.hiprtc_major >= 1 && ver.hip_runtime > 0);

    let dir = std::env::temp_dir().join(format!("homura-step2-jit-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let src = r#"
extern "C" __global__ void add_const_f32(float* out, const float* inp, float c, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = inp[i] + c;
}
"#;
    let spec = KernelSpec {
        arch: arch.clone(),
        source: src.to_string(),
        kernel_name: "add_const_f32".to_string(),
        name_expr: None,
        options: vec![],
    };
    let key = spec.key(ver);
    let cache = KernelCache::new();
    let (k1, s1) = cache
        .get_or_compile(0, &spec, key, Some(&dir))
        .expect("cold compile");
    assert_eq!(s1, CacheSource::Compiled);
    let (k2, s2) = cache
        .get_or_compile(0, &spec, key, Some(&dir))
        .expect("memory hit");
    assert_eq!(s2, CacheSource::Memory);
    assert!(std::sync::Arc::ptr_eq(&k1, &k2));
    assert!(cache.get_ready(0, key).is_some());

    // Launch with 65536 total threads (inside ROCm 10.2 slow window) to exercise `pad_grid`.
    let n = 65536usize;
    let x = crate::arange_with(n as i64, (DType::F32, gpu));
    let y = Tensor::uninit_on(crate::Shape::new(&[n]), DType::F32, gpu);
    gpu.synchronize();
    let mut out_ptr: *mut c_void = y.data().storage.rocm_buffer().ptr().cast();
    let mut inp_ptr: *const c_void = x.data().storage.rocm_buffer().ptr().cast();
    let mut c_val: f32 = 3.5;
    let mut n_i64: i64 = n as i64;
    let mut args: [*mut c_void; 4] = [
        (&mut out_ptr as *mut *mut c_void).cast(),
        (&mut inp_ptr as *mut *const c_void).cast(),
        (&mut c_val as *mut f32).cast(),
        (&mut n_i64 as *mut i64).cast(),
    ];
    let ctx = super::context(0);
    super::exec(0, || {
        // SAFETY: arguments match `add_const_f32(float*, const float*, float, long long)`.
        unsafe { k1.launch(&ctx, [(n / 256) as u32, 1, 1], [256, 1, 1], 0, &mut args) }
    })
    .expect("jit launch");
    let got = y.to_vec::<f32>();
    assert_eq!(got[0], 3.5);
    assert_eq!(got[n - 1], (n - 1) as f32 + 3.5);

    // Fresh in-memory cache pointing to the same disk directory hits the disk cache.
    let cache2 = KernelCache::new();
    let (_k_disk, s_disk) = cache2
        .get_or_compile(0, &spec, key, Some(&dir))
        .expect("disk hit");
    assert_eq!(s_disk, CacheSource::Disk);

    // Corrupt the disk cache file: a fresh cache rejects it, deletes it, and recompiles.
    let cache_file = dir.join(format!("{}.hsaco.cache", key.hex()));
    let mut bytes = std::fs::read(&cache_file).unwrap();
    *bytes.last_mut().unwrap() ^= 0xaa;
    std::fs::write(&cache_file, &bytes).unwrap();
    let cache3 = KernelCache::new();
    let (_k_re, s_re) = cache3
        .get_or_compile(0, &spec, key, Some(&dir))
        .expect("recompile after corruption");
    assert_eq!(s_re, CacheSource::Compiled);

    // Template `name_expr` (`hiprtcAddNameExpression` / `hiprtcGetLoweredName`) + `compile_batch`.
    let tmpl_src = r#"
template <int K>
__global__ void scale_k(float* out, const float* inp, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = inp[i] * (float)K;
}
"#;
    let spec_a = KernelSpec {
        arch: arch.clone(),
        source: tmpl_src.to_string(),
        kernel_name: String::new(),
        name_expr: Some("scale_k<3>".to_string()),
        options: vec![],
    };
    let spec_b = KernelSpec {
        arch: arch.clone(),
        source: tmpl_src.to_string(),
        kernel_name: String::new(),
        name_expr: Some("scale_k<5>".to_string()),
        options: vec![],
    };
    let jobs = vec![
        (spec_a.clone(), spec_a.key(ver)),
        (spec_b.clone(), spec_b.key(ver)),
    ];
    let batch = compile_batch(&cache3, 0, &jobs, Some(&dir)).expect("parallel batch compile");
    assert_eq!(batch.len(), 2);
    let x_small = crate::tensor([1.0f32, 2.0, 3.0, 4.0]).to(gpu);
    let y_small = Tensor::uninit_on(crate::Shape::new(&[4]), DType::F32, gpu);
    gpu.synchronize();
    let mut op: *mut c_void = y_small.data().storage.rocm_buffer().ptr().cast();
    let mut ip: *const c_void = x_small.data().storage.rocm_buffer().ptr().cast();
    let mut ns: i64 = 4;
    let mut targs: [*mut c_void; 3] = [
        (&mut op as *mut *mut c_void).cast(),
        (&mut ip as *mut *const c_void).cast(),
        (&mut ns as *mut i64).cast(),
    ];
    super::exec(0, || {
        // SAFETY: arguments match `scale_k<3>(float*, const float*, long long)`.
        unsafe {
            batch[0]
                .1
                .launch(&ctx, [1, 1, 1], [64, 1, 1], 0, &mut targs)
        }
    })
    .expect("template launch");
    assert_eq!(y_small.to_vec::<f32>(), [3.0, 6.0, 9.0, 12.0]);

    // Invalid source returns a descriptive compile error.
    let bad = KernelSpec {
        arch,
        source: "extern \"C\" __global__ void broken( { }".to_string(),
        kernel_name: "broken".to_string(),
        name_expr: None,
        options: vec![],
    };
    let err = cache3
        .get_or_compile(0, &bad, bad.key(ver), None)
        .unwrap_err();
    assert!(
        err.message.contains("hiprtcCompileProgram"),
        "unexpected error: {}",
        err.message
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// R215 buffer ownership stress: intermediate tensors dropped before group closure stay alive
/// until stream submission, return to the caching allocator immediately afterward, and reuse of
/// those blocks by newly recorded nodes produces exact CPU bits (also under debug poison).
#[test]
fn lazy_buffer_lifetime_and_early_drop_stress() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    gpu.synchronize();
    let base_alloc = memory_stats(0).allocated;
    let (_, _, stats_before) = super::queue::snapshot_queue(0);

    let x_cpu = crate::arange(256).to(DType::F32);
    let x = x_cpu.to(gpu);
    // Record a chain whose intermediates are dropped immediately before any flush, then feed the
    // final output into a cross-group opaque consumer (`flip`) and drop the intermediate too.
    let mut outs = Vec::new();
    for step in 0..32 {
        let a = x.add(step as f32);
        let b = a.mul(2.0);
        drop(a); // Dead intermediate inside the open group.
        let c = b.sub(1.0);
        drop(b); // Dead intermediate inside the open group.
        let flipped = c.flip([0]); // Opaque consumer closes the group, reading `c`.
        drop(c); // User dropped `c` right after `flip`.
        // Immediately allocate & record another tensor that can reuse the freed blocks.
        let reused = flipped.add(0.5);
        drop(flipped);
        outs.push(reused);
    }
    let last = outs.pop().unwrap();
    drop(outs);
    let got = last.to_vec::<f32>();
    let expected: Vec<f32> = (0..256)
        .rev()
        .map(|i| ((i as f32 + 31.0) * 2.0 - 1.0) + 0.5)
        .collect();
    assert_eq!(got, expected);
    drop(last);
    drop(x);
    gpu.synchronize();
    assert_eq!(memory_stats(0).allocated, base_alloc);
    if super::jit::jit_enabled() {
        let (_, _, stats_after) = super::queue::snapshot_queue(0);
        assert!(
            stats_after.dead_outputs_closed > stats_before.dead_outputs_closed,
            "dropped intermediates should be accounted as dead outputs on group closure"
        );
        assert!(
            stats_after.live_outputs_closed > stats_before.live_outputs_closed,
            "live/consumed outputs should be accounted on group closure"
        );
    }
}

/// R224: off-lock compilation must not block independent threads, must serialize dependent
/// readbacks / in-place writes / `synchronize()`, and must re-check concurrent conflicts
/// published during the off-lock compile gap before recording the triggering request.
#[test]
fn off_lock_compile_concurrency_and_recheck_on_reentry() {
    use super::ir::{BufferAccess, InlineVec, OutputSlot, TestJitNode};
    use super::queue::record_test_jit;
    use crate::{DType, Device};
    use std::sync::{Arc, Barrier};
    if !runs_with_jit("backend::rocm::tests::off_lock_compile_concurrency_and_recheck_on_reentry") {
        return;
    }
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);

    // 1. While Thread A compiles G1 (writing `a`) off-lock, Thread B runs an independent op on
    //    `indep` without blocking, and Thread C (reading `a` via `to_vec`) waits until G1 commits.
    let a = crate::zeros_with([16], (DType::F32, gpu));
    let indep = crate::ones_with([16], (DType::F32, gpu));
    gpu.synchronize();

    let entered_compile = Arc::new(Barrier::new(2));
    let release_compile = Arc::new(Barrier::new(2));
    let ec = Arc::clone(&entered_compile);
    let rc = Arc::clone(&release_compile);

    let mut writes = InlineVec::new();
    writes.push(BufferAccess::from_tensor("test_jit", &a.data()));
    let mut outputs = InlineVec::new();
    outputs.push(OutputSlot::from_tensor("test_jit", &a.data()));
    let a_data = a.data();
    record_test_jit(
        0,
        TestJitNode {
            compile: Arc::new(move || {
                ec.wait();
                rc.wait();
                Ok(None)
            }),
            submit: Box::new(move |ctx, _| {
                // Write 0x3f800000 (1.0f32) pattern via fill on submit.
                let ones = super::copy::scalar_bits(crate::Scalar::Float(7.0), DType::F32);
                let [d] = super::copy::descs("test_jit", [&a_data])?.unwrap();
                ctx.fill(&d, ones)
            }),
            compiled: None,
        },
        InlineVec::new(),
        writes,
        outputs,
        &[],
    )
    .unwrap();

    let a_for_c = a.clone();
    let thread_a = std::thread::spawn(move || a.to_vec::<f32>());
    // Wait until `thread_a` has transitioned G1 to `Compiling` and released `RocmExec`.
    entered_compile.wait();

    // Independent thread B must finish without blocking on `thread_a`'s off-lock compile.
    let indep_res = indep.add(2.0).to_vec::<f32>();
    assert_eq!(indep_res, vec![3.0; 16]);

    // Dependent thread C waits on `a` (via in-place `add_` then readback), and device-wide
    // `synchronize()` on thread D must also wait for the in-flight off-lock compile (R224/R242).
    let sync_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sync_flag = Arc::clone(&sync_done);
    let thread_d = std::thread::spawn(move || {
        gpu.synchronize();
        sync_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    let thread_c = std::thread::spawn(move || {
        a_for_c.add_(1.0);
        a_for_c.to_vec::<f32>()
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(
        !sync_done.load(std::sync::atomic::Ordering::SeqCst),
        "Device::synchronize() must wait for an in-flight off-lock compile"
    );
    release_compile.wait();

    thread_d.join().unwrap();
    assert!(sync_done.load(std::sync::atomic::Ordering::SeqCst));
    let a_vals = thread_a.join().unwrap();
    let c_vals = thread_c.join().unwrap();
    // `a` had 7.0 written by G1; `thread_a`'s `to_vec` ran before `thread_c`'s `add_(1.0)` or
    // vice versa, so both must see valid post-G1 values (7.0 and 8.0, never stale 0.0).
    assert!(
        a_vals == vec![7.0; 16] || a_vals == vec![8.0; 16],
        "{a_vals:?}"
    );
    assert_eq!(c_vals, vec![8.0; 16]);

    // 2. R224 lock re-entry re-check: Thread A records `out = a + b` while `a` has a `TestJit`
    //    producer G1. During G1's off-lock compile, Thread B records an open group G2 writing
    //    `b = 10.0` (in-place `b.fill_(10.0)`). When Thread A finishes compiling G1 and loops back
    //    to Step 1, it must detect G2's write to `b` and flush G2 before evaluating `a + b`.
    let a2 = crate::zeros_with([8], (DType::F32, gpu));
    let b2 = crate::zeros_with([8], (DType::F32, gpu));
    gpu.synchronize();

    let entered2 = Arc::new(Barrier::new(2));
    let release2 = Arc::new(Barrier::new(2));
    let e2 = Arc::clone(&entered2);
    let r2 = Arc::clone(&release2);

    let mut w2 = InlineVec::new();
    w2.push(BufferAccess::from_tensor("test_jit2", &a2.data()));
    let mut o2 = InlineVec::new();
    o2.push(OutputSlot::from_tensor("test_jit2", &a2.data()));
    let a2_data = a2.data();
    record_test_jit(
        0,
        TestJitNode {
            compile: Arc::new(move || {
                e2.wait();
                r2.wait();
                Ok(None)
            }),
            submit: Box::new(move |ctx, _| {
                let bits = super::copy::scalar_bits(crate::Scalar::Float(3.0), DType::F32);
                let [d] = super::copy::descs("test_jit2", [&a2_data])?.unwrap();
                ctx.fill(&d, bits)
            }),
            compiled: None,
        },
        InlineVec::new(),
        w2,
        o2,
        &[],
    )
    .unwrap();

    let b2_for_a = b2.clone();
    let t_a = std::thread::spawn(move || a2.add(&b2_for_a));
    entered2.wait();
    // Publish a conflicting write to `b2` while `t_a` is compiling off `RocmExec`.
    b2.fill_(10.0);
    release2.wait();

    let sum = t_a.join().unwrap();
    assert_eq!(sum.to_vec::<f32>(), vec![13.0; 8]);

    // 3. `Device::synchronize()` initiating off-lock compilation itself (`StepAction::Compile`,
    //    R242): records an open `TestJit` node and flushes it via `gpu.synchronize()`.
    let a3 = crate::zeros_with([8], (DType::F32, gpu));
    gpu.synchronize();
    let mut w3 = InlineVec::new();
    w3.push(BufferAccess::from_tensor("test_jit3", &a3.data()));
    let mut o3 = InlineVec::new();
    o3.push(OutputSlot::from_tensor("test_jit3", &a3.data()));
    let a3_data = a3.data();
    record_test_jit(
        0,
        TestJitNode {
            compile: Arc::new(|| Ok(None)),
            submit: Box::new(move |ctx, _| {
                let bits = super::copy::scalar_bits(crate::Scalar::Float(5.0), DType::F32);
                let [d] = super::copy::descs("test_jit3", [&a3_data])?.unwrap();
                ctx.fill(&d, bits)
            }),
            compiled: None,
        },
        InlineVec::new(),
        w3,
        o3,
        &[],
    )
    .unwrap();
    gpu.synchronize();
    assert_eq!(a3.to_vec::<f32>(), vec![5.0; 8]);
}

/// R231 whole-device failure cancellation (isolated subprocess): a failing compilation batch
/// keeps the first original error, unblocks waiters, cancels an unrelated open group and frees
/// its buffer/workspace back to the caching allocator, and prevents a second concurrent compiling
/// batch from submitting revoked nodes on lock re-entry.
#[test]
fn whole_device_failure_cancellation_releases_buffers_and_revokes_batches() {
    use super::ir::{BufferAccess, InlineVec, OutputSlot, TestJitNode};
    use super::queue::record_test_jit;
    use crate::{DType, Device};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    if std::env::var("HOMURA_ROCM_TEST_CASE").as_deref() != Ok("cancel_all") {
        run_isolated_test(
            "backend::rocm::tests::whole_device_failure_cancellation_releases_buffers_and_revokes_batches",
            "cancel_all",
            // Its `TestJit` batches need off-lock compilation (see `runs_with_jit`).
            &[("HOMURA_JIT", "1")],
        );
        return;
    }

    let gpu = Device::Rocm(0);
    let a = crate::zeros_with([8], (DType::F32, gpu));
    let b = crate::zeros_with([8], (DType::F32, gpu));
    gpu.synchronize();
    let base_alloc = memory_stats(0).allocated;

    // 1. Independent open group holding a 1 MiB buffer whose user handle is dropped immediately,
    //    so only the uncommitted queue keeps that 1 MiB allocated.
    let big_src = crate::ones_with([256 * 1024], (DType::F32, gpu));
    gpu.synchronize();
    let after_src = memory_stats(0).allocated;
    {
        let dead_big = big_src.add(1.0); // stays open in queue
        drop(dead_big);
    }
    assert!(
        memory_stats(0).allocated > after_src,
        "uncommitted open group should still hold the 1 MiB buffer"
    );

    // 2. Group B: a concurrent compiling batch whose compile returns AFTER Group A fails.
    let b_entered = Arc::new(Barrier::new(2));
    let b_release = Arc::new(Barrier::new(2));
    let b_submitted = Arc::new(AtomicBool::new(false));
    let be = Arc::clone(&b_entered);
    let br = Arc::clone(&b_release);
    let bs = Arc::clone(&b_submitted);
    let mut wb = InlineVec::new();
    wb.push(BufferAccess::from_tensor("b", &b.data()));
    let mut ob = InlineVec::new();
    ob.push(OutputSlot::from_tensor("b", &b.data()));
    record_test_jit(
        0,
        TestJitNode {
            compile: Arc::new(move || {
                be.wait();
                br.wait();
                Ok(None)
            }),
            submit: Box::new(move |_, _| {
                bs.store(true, Ordering::SeqCst);
                Ok(())
            }),
            compiled: None,
        },
        InlineVec::new(),
        wb,
        ob,
        &[],
    )
    .unwrap();

    // 3. Group A: a compiling batch that fails with a unique first-error message while a waiter
    //    thread is blocked on it.
    let a_entered = Arc::new(Barrier::new(2));
    let a_release = Arc::new(Barrier::new(2));
    let ae = Arc::clone(&a_entered);
    let ar = Arc::clone(&a_release);
    let mut wa = InlineVec::new();
    wa.push(BufferAccess::from_tensor("a", &a.data()));
    let mut oa = InlineVec::new();
    oa.push(OutputSlot::from_tensor("a", &a.data()));
    record_test_jit(
        0,
        TestJitNode {
            compile: Arc::new(move || {
                ae.wait();
                ar.wait();
                Err(super::Failure {
                    status: ffi::HMR_HIP_ERROR,
                    message: "injected_first_compile_failure".to_string(),
                    deferred: true,
                })
            }),
            submit: Box::new(|_, _| Ok(())),
            compiled: None,
        },
        InlineVec::new(),
        wa,
        oa,
        &[],
    )
    .unwrap();

    let b_t = b.clone();
    let t_b = std::thread::spawn(move || panic_message(move || drop(b_t.to_vec::<f32>())));
    b_entered.wait();

    let a_t1 = a.clone();
    let a_t2 = a.clone();
    let t_a1 = std::thread::spawn(move || panic_message(move || drop(a_t1.to_vec::<f32>())));
    a_entered.wait();
    // Spawn a waiter blocked on Group A's compiling ticket.
    let t_waiter = std::thread::spawn(move || panic_message(move || drop(a_t2.to_vec::<f32>())));
    std::thread::sleep(std::time::Duration::from_millis(20));

    // Release Group A -> fails and cancels the entire device queue.
    a_release.wait();
    let msg_a = t_a1.join().unwrap();
    let msg_w = t_waiter.join().unwrap();
    assert!(
        msg_a.contains("an earlier asynchronous operation failed")
            && msg_a.contains("injected_first_compile_failure"),
        "{msg_a}"
    );
    assert_eq!(msg_w, msg_a);

    // Independent open group's 1 MiB buffer was cancelled and immediately returned to allocator.
    assert_eq!(memory_stats(0).allocated, after_src);
    let (_, total_groups, _) = super::queue::snapshot_queue(0);
    assert_eq!(total_groups, 0);

    // Release Group B -> on lock re-entry it sees permanent failure/revocation and NEVER submits.
    b_release.wait();
    let msg_b = t_b.join().unwrap();
    assert_eq!(msg_b, msg_a);
    assert!(
        !b_submitted.load(Ordering::SeqCst),
        "revoked compiling batch must never submit"
    );

    // Every subsequent operation reports the same first original error.
    let msg_next = panic_message(|| drop(crate::zeros_with([4], (DType::F32, gpu))));
    assert_eq!(msg_next, msg_a);
    drop(big_src);
    assert_eq!(memory_stats(0).allocated, base_alloc);
}

/// R225: an unsynchronized loop that drops intermediate outputs keeps open group count and
/// allocated memory strictly bounded via per-thread capacity closures.
#[test]
fn unsynchronized_loop_keeps_open_groups_and_memory_bounded() {
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::ones_with([64 * 1024], (DType::F32, gpu)); // 256 KiB
    gpu.synchronize();
    let base = memory_stats(0).allocated;
    let (_, _, stats_before) = super::queue::snapshot_queue(0);

    let mut max_open = 0usize;
    let mut max_delta = 0u64;
    for i in 0..200 {
        let tmp = x.add(i as f32);
        drop(tmp);
        let (open, _, _) = super::queue::snapshot_queue(0);
        max_open = max_open.max(open);
        max_delta = max_delta.max(memory_stats(0).allocated.saturating_sub(base));
    }
    assert!(
        max_open <= super::queue::MAX_OPEN_GROUPS_PER_THREAD,
        "open groups exceeded cap: {max_open}"
    );
    // Bounded to at most (cap + 1) × 256 KiB instead of 200 × 256 KiB (50 MiB).
    assert!(
        max_delta <= ((super::queue::MAX_OPEN_GROUPS_PER_THREAD + 2) as u64) * 256 * 1024,
        "allocated delta grew unbounded: {max_delta} bytes"
    );
    if super::jit::jit_enabled() {
        let (_, _, stats_after) = super::queue::snapshot_queue(0);
        assert!(
            stats_after.capacity_closures > stats_before.capacity_closures,
            "per-thread capacity closure did not trigger"
        );
    }
    gpu.synchronize();
    assert_eq!(memory_stats(0).allocated, base);
}

/// R229: short-lived threads flush and release their open groups on exit without aborting,
/// including handing outputs to live threads, exiting after device failure, and failing during
/// teardown itself.
#[test]
fn short_lived_threads_teardown_safely() {
    use super::ir::{BufferAccess, InlineVec, OutputSlot, TestJitNode};
    use super::queue::record_test_jit;
    use crate::{DType, Device, Tensor};

    if let Ok(case) = std::env::var("HOMURA_ROCM_TEST_CASE") {
        let gpu = Device::Rocm(0);
        let x = crate::ones_with([8], (DType::F32, gpu));
        gpu.synchronize();
        match case.as_str() {
            "exit_on_failed_device" => {
                // Fail device first.
                fail_data(1, false);
                let _ = panic_message(|| drop(x.flip([0])));
                // Short thread touches the already-failed device and exits cleanly without abort.
                let t = std::thread::spawn(move || {
                    let _ = panic_message(|| drop(x.add(1.0)));
                });
                t.join().unwrap();
            }
            "exit_teardown_failure" => {
                // Short thread leaves a failing TestJitNode in its open group; `ThreadExitGuard`
                // must NOT panic/abort on thread exit, and the parent must see the D34 error.
                let x_c = x.clone();
                let t = std::thread::spawn(move || {
                    let out = Tensor::uninit_on(crate::Shape::new(&[8]), DType::F32, gpu);
                    let mut w = InlineVec::new();
                    w.push(BufferAccess::from_tensor("teardown_fail", &out.data()));
                    let mut o = InlineVec::new();
                    o.push(OutputSlot::from_tensor("teardown_fail", &out.data()));
                    record_test_jit(
                        0,
                        TestJitNode {
                            compile: std::sync::Arc::new(|| {
                                Err(super::Failure {
                                    status: ffi::HMR_HIP_ERROR,
                                    message: "injected_teardown_compile_error".to_string(),
                                    deferred: true,
                                })
                            }),
                            submit: Box::new(|_, _| Ok(())),
                            compiled: None,
                        },
                        InlineVec::new(),
                        w,
                        o,
                        &[],
                    )
                    .unwrap();
                    let _ = x_c;
                });
                t.join().expect("short thread must not abort in Drop");
                let msg = panic_message(|| drop(x.to_vec::<f32>()));
                assert!(
                    msg.contains("an earlier asynchronous operation failed")
                        && msg.contains("injected_teardown_compile_error"),
                    "{msg}"
                );
            }
            other => panic!("unknown case {other}"),
        }
        return;
    }

    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::arange_with(16, (DType::F32, gpu));
    gpu.synchronize();
    let base = memory_stats(0).allocated;

    // 1. Short threads that drop their outputs: open groups flush & return memory on thread exit.
    for i in 0..24 {
        let xc = x.clone();
        std::thread::spawn(move || {
            let y = xc.add(i as f32).mul(2.0);
            drop(y);
        })
        .join()
        .unwrap();
    }
    let (_, total, _) = super::queue::snapshot_queue(0);
    assert_eq!(total, 0);
    assert_eq!(memory_stats(0).allocated, base);

    // 2. Short threads that hand outputs to the live parent thread before exiting.
    let mut received = Vec::new();
    for i in 0..16 {
        let xc = x.clone();
        let out = std::thread::spawn(move || xc.add(i as f32).mul(3.0))
            .join()
            .unwrap();
        received.push((i, out));
    }
    for (i, t) in received {
        let expected: Vec<f32> = (0..16).map(|v| (v as f32 + i as f32) * 3.0).collect();
        assert_eq!(t.to_vec::<f32>(), expected);
    }

    // 3 & 4. Failure scenarios during thread exit (isolated subprocesses).
    run_isolated_test(
        "backend::rocm::tests::short_lived_threads_teardown_safely",
        "exit_on_failed_device",
        &[],
    );
    // The teardown compile failure needs off-lock compilation (see `runs_with_jit`).
    run_isolated_test(
        "backend::rocm::tests::short_lived_threads_teardown_safely",
        "exit_teardown_failure",
        &[("HOMURA_JIT", "1")],
    );
}

/// R217: 64 consecutive small host-to-device uploads reusing and overwriting the same host
/// buffer exercise wrap-around of the 16-slot staging ring through the immediate coordinator path.
#[test]
fn staging_ring_wrap_preserves_64_small_uploads() {
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let mut host = [0f32; 64];
    let mut tensors = Vec::with_capacity(64);
    for k in 0..64 {
        host.fill(k as f32 + 0.25);
        tensors.push(Tensor::from_slice(&host, [64]).to((DType::F32, gpu)));
    }
    for (k, t) in tensors.iter().enumerate() {
        assert_eq!(t.to_vec::<f32>(), vec![k as f32 + 0.25; 64]);
    }
}

#[test]
fn value_ranges_bound_negative_and_other_values_apart() {
    use super::memory::ValueRange;
    fn range<T: native::Bytes>(v: &[T]) -> ValueRange {
        ValueRange::of_bytes(&T::bytes(v), T::DTYPE)
    }
    mod native {
        use crate::DType;
        pub trait Bytes: Sized {
            const DTYPE: DType;
            fn bytes(v: &[Self]) -> Vec<u8>;
        }
        macro_rules! bytes {
            ($($t:ty: $d:ident),*) => {$(
                impl Bytes for $t {
                    const DTYPE: DType = DType::$d;
                    fn bytes(v: &[Self]) -> Vec<u8> {
                        v.iter().flat_map(|x| x.to_ne_bytes()).collect()
                    }
                }
            )*};
        }
        bytes!(u8: U8, i8: I8, i16: I16, i32: I32, i64: I64, f32: F32);
    }
    let r = range(&[3i64, 0, 9]);
    assert!(r.within(0, 10, None) && !r.within(0, 9, None) && !r.within(1, 10, None));
    // Negative values: allowed by the bounds, or all equal to the exempt one.
    let r = range(&[3i64, -100, 9, -100]);
    assert!(r.within(0, 10, Some(-100)) && r.within(-100, 10, None));
    assert!(!r.within(0, 10, None) && !r.within(0, 10, Some(-1)) && !r.within(-99, 10, None));
    let r = range(&[3i64, -100, 9, -7]);
    assert!(!r.within(0, 10, Some(-100)) && !r.within(0, 10, Some(-7)));
    assert!(r.within(-100, 10, None));
    // One value on a side is that side's range; several aren't, whatever is exempt.
    assert!(range(&[255i64, 255]).within(0, 10, Some(255)));
    assert!(!range(&[255i64, 3]).within(0, 10, Some(255)));
    assert!(range(&[-5i64, 255, 255]).within(-5, 10, Some(255)));
    assert!(range(&[-100i64]).within(0, 10, Some(-100)));
    // The ends of each dtype.
    assert!(
        range(&[u8::MAX, 0]).within(0, 256, None) && !range(&[u8::MAX, 0]).within(0, 255, None)
    );
    let r = range(&[i8::MIN, i8::MAX]);
    assert!(r.within(-128, 128, None) && !r.within(-127, 128, None) && !r.within(-128, 127, None));
    let r = range(&[i16::MIN, i16::MAX]);
    assert!(r.within(-32768, 32768, None) && !r.within(-32767, 32768, None));
    let r = range(&[i32::MIN, i32::MAX]);
    assert!(r.within(-(1 << 31), 1 << 31, None) && !r.within(-(1 << 31), (1 << 31) - 1, None));
    let r = range(&[i32::MIN as i64, i32::MAX as i64]);
    assert!(r.within(-(1 << 31), 1 << 31, None) && !r.within(-(1 << 31) + 1, 1 << 31, None));
    // An I64 beyond an I32, wherever it is, leaves the range unknown.
    for beyond in [1 << 31, -(1 << 31) - 1, 1 << 32, i64::MIN, i64::MAX] {
        for at in [0, 1500, 2999] {
            let mut v = vec![7i64; 3000];
            v[at] = beyond;
            assert_eq!(range(&v), ValueRange::UNKNOWN, "{beyond} at {at}");
        }
    }
    assert!(range::<i64>(&[]).within(0, 0, None));
    // The ranges of all elements, whichever of the scan's chunks have which signs.
    fn scattered<T: native::Bytes + Copy>(v: impl Fn(i64) -> T) {
        for signs in 0..27 {
            // Three chunks and a part of one, each with negative, other or both kinds of values.
            let n = 3 * 8192 / size_of::<T>() + 5;
            let of = |i: usize| {
                let kind = signs / [1, 3, 9][(i * 3 / n).min(2)] % 3;
                let negative = kind == 0 || (kind == 2 && i % 7 == 3);
                let x = (i * 37 % 101) as i64;
                if negative { -x - 2 } else { x + 3 }
            };
            let values: Vec<i64> = (0..n).map(of).collect();
            let r = range(&values.iter().map(|&x| v(x)).collect::<Vec<T>>());
            let extremes = |negative: bool| {
                let side = values.iter().filter(|&&x| (x < 0) == negative);
                (side.clone().min().copied(), side.max().copied())
            };
            for (negative, (min, max)) in [(true, extremes(true)), (false, extremes(false))] {
                let (Some(min), Some(max)) = (min, max) else {
                    continue;
                };
                // Only this side decides: the other one is allowed whole.
                let (low, high) = if negative {
                    (min, 1000)
                } else {
                    (-1000, max + 1)
                };
                assert!(r.within(low, high, None), "{signs}: {r:?}");
                let tight = if negative {
                    (min + 1, 1000)
                } else {
                    (-1000, max)
                };
                assert!(!r.within(tight.0, tight.1, None), "{signs}: {r:?}");
                // The inner ends: the largest negative and the smallest other value.
                let inner = if negative { max } else { min };
                let expected = format!(
                    "{}: ({min}, {max})",
                    if negative { "negative" } else { "other" }
                );
                assert!(
                    format!("{r:?}").contains(&expected),
                    "{signs}, {inner}: {r:?}"
                );
            }
        }
    }
    scattered(|x| x as i8);
    scattered(|x| x as i16);
    scattered(|x| x as i32);
    scattered(|x| x);
    // Uploads up to a size are looked at.
    let most = ValueRange::MAX_SCANNED / 8;
    assert!(range(&vec![5i64; most]).within(0, 6, None));
    assert_eq!(range(&vec![5i64; most + 1]), ValueRange::UNKNOWN);
    // Floats and unknown values prove nothing.
    assert_eq!(range(&[1.0f32]), ValueRange::UNKNOWN);
    assert!(!ValueRange::UNKNOWN.within(0, i64::MAX, None));
    assert!(!ValueRange::UNKNOWN.within(i64::MIN, 0, None));
    // Conversions: kept if the dtype holds every value.
    let r = range(&[-100i64, 200]);
    assert_eq!(r.converted(ffi::HMR_I64), r);
    assert_eq!(r.converted(ffi::HMR_I32), r);
    assert_eq!(r.converted(ffi::HMR_I16), r);
    for d in [ffi::HMR_I8, ffi::HMR_U8, ffi::HMR_BOOL, ffi::HMR_F32] {
        assert_eq!(r.converted(d), ValueRange::UNKNOWN, "to {d}");
    }
    let r = range(&[0i64, 255]);
    assert_eq!(r.converted(ffi::HMR_U8), r);
    assert_eq!(
        range(&[0i64, 256]).converted(ffi::HMR_U8),
        ValueRange::UNKNOWN
    );
    assert_eq!(
        range(&[-129i32]).converted(ffi::HMR_I8),
        ValueRange::UNKNOWN
    );
}

/// How often `f` waits for the status of a check, and its result.
fn read_backs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    use super::index::CHECKS_READ_BACK;
    let before = CHECKS_READ_BACK.get();
    let r = f();
    (CHECKS_READ_BACK.get() - before, r)
}

/// An index that the host uploaded is checked against its recorded range; every other write of its
/// buffer makes the next check read the values on the device again.
#[test]
fn checks_of_uploaded_indices_dont_wait_for_the_device() {
    use crate::nn::functional::{self as F, Reduction};
    use crate::{DType, Device, Tensor};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let cpu = |v: &[i64]| Tensor::from_slice(v, [v.len()]);
    let table = crate::arange_with(12, (DType::F32, gpu)).reshape([4, 3]);
    // The reads of `t` as the classes of an input of three.
    let loss = |t: &Tensor| {
        let n = t.num_elements();
        let x = crate::zeros_with([n, 3], (DType::F32, gpu));
        read_backs(|| F::nll_loss(&x, t, None, -100, Reduction::Mean)).0
    };
    // Uploaded, converted and copied.
    let t = cpu(&[2, 0, -100, 1]).to(gpu);
    assert_eq!(loss(&t), 0);
    assert_eq!(loss(&crate::tensor_with([2i64, 0, 1], gpu)), 0);
    assert_eq!(loss(&t.deep_clone()), 0);
    assert_eq!(loss(&t.to(DType::I32).to(DType::I64)), 0);
    assert_eq!(loss(&t.narrow(0, 1, 2)), 0);
    assert_eq!(loss(&t.narrow(0, 1, 2).deep_clone()), 0);
    assert_eq!(
        loss(&t.reshape([2, 2]).transpose(0, 1).contiguous().reshape([-1])),
        0
    );
    assert_eq!(loss(&cpu(&[2, 0]).to(DType::U8).to(gpu)), 0);
    assert_eq!(loss(&cpu(&[2, 0]).to(DType::U8).to(gpu).to(DType::I64)), 0);
    // The other checks: those of an embedding, a selection, a gather and advanced indices.
    let i = cpu(&[3, 0, 1]).to(gpu);
    assert_eq!(read_backs(|| F::embedding(&i, &table, None)).0, 0);
    assert_eq!(read_backs(|| table.index_select(0, &i)).0, 0);
    assert_eq!(read_backs(|| table.index((&i,))).0, 0);
    assert_eq!(read_backs(|| table.index((&cpu(&[-4, 3]).to(gpu),))).0, 0);
    assert_eq!(
        read_backs(|| table.index_add(0, &i, &table.narrow(0, 0, 3))).0,
        0
    );
    let (n, _) = read_backs(|| table.gather(0, &cpu(&[3, 1, 2]).to(gpu).reshape([1, 3])));
    assert_eq!(n, 0);
    // Values the host doesn't know, or that may be out of range.
    assert_eq!(loss(&t.add(0i64)), 1);
    assert_eq!(loss(&cpu(&[2, -1]).to(gpu).abs()), 1);
    let wide = cpu(&[0, 7, 1]).to(gpu);
    assert_eq!(loss(&wide.narrow(0, 0, 1)), 1);
    let narrowed = cpu(&[1 << 32, (1 << 32) + 1]).to(gpu).to(DType::I32);
    assert_eq!(loss(&narrowed.to(DType::I64)), 1);
    // Out of range: found on the device, with the CPU's message.
    let message = panic_message(|| {
        loss(&cpu(&[0, -7, 5]).to(gpu));
    });
    assert_eq!(message, "Target -7 is out of bounds.");
    let message = panic_message(|| drop(F::embedding(&cpu(&[0, 4]).to(gpu), &table, None)));
    assert_eq!(message, "index out of range in self");

    // Writes after the upload. Each leaves values in range, and the record must be gone.
    type Write<'a> = (&'a str, &'a dyn Fn(&Tensor));
    let writes: [Write; 10] = [
        ("add_", &|t| {
            t.add_(0i64);
        }),
        ("fill_", &|t| {
            t.fill_(1i64);
        }),
        ("fill_ of a view", &|t| {
            t.narrow(0, 1, 1).fill_(1i64);
        }),
        ("copy_ of unknown values", &|t| {
            t.copy_(&t.add(0i64));
        }),
        ("copy_ into a view", &|t| {
            t.narrow(0, 0, 2).copy_(&cpu(&[1, 1]).to(gpu));
        }),
        ("a converting copy_ into a view", &|t| {
            t.narrow(0, 0, 2)
                .copy_(&cpu(&[1, 1]).to(gpu).to(DType::I32));
        }),
        ("masked_fill_", &|t| {
            t.masked_fill_(&t.equal(1i64), 2i64);
        }),
        ("index_add_", &|t| {
            t.index_add_(0, &cpu(&[1]).to(gpu), &cpu(&[0]).to(gpu));
        }),
        ("a view of a view", &|t| {
            t.reshape([2, 2]).select(0, 1).fill_(0i64);
        }),
        ("another thread's write", &|t| {
            std::thread::scope(|s| {
                s.spawn(|| {
                    t.fill_(1i64);
                });
            })
        }),
    ];
    for (what, write) in writes {
        let t = cpu(&[2, 0, 0, 1]).to(gpu);
        assert_eq!(loss(&t), 0, "before {what}");
        write(&t);
        assert_eq!(loss(&t), 1, "after {what}");
        // The record follows the values: an earlier copy keeps its own, a new upload brings one.
        t.copy_(&cpu(&[0, 1, 2, 0]).to(gpu));
        assert_eq!(loss(&t), 0, "after {what} and a copy of an upload");
    }
    // A write that puts a value out of range is seen, whichever way the values came.
    let t = cpu(&[2, 0, 1]).to(gpu);
    let copy = t.deep_clone();
    t.narrow(0, 1, 1).fill_(9i64);
    assert_eq!(
        panic_message(|| {
            loss(&t);
        }),
        "Target 9 is out of bounds."
    );
    assert_eq!(loss(&copy), 0);
    t.copy_(&cpu(&[0, 1, 3]).to(gpu));
    assert_eq!(
        panic_message(|| {
            loss(&t);
        }),
        "Target 3 is out of bounds."
    );
}

/// A training step whose targets were uploaded never waits for the device.
#[test]
fn a_classifier_step_doesnt_wait_for_the_device() {
    use crate::nn::functional as F;
    use crate::{DType, Device};
    let _lock = memory_lock();
    let gpu = Device::Rocm(0);
    let x = crate::ones_with([8, 5], (DType::F32, gpu));
    let w = crate::ones_with([5, 4], (DType::F32, gpu));
    w.requires_grad_(true);
    let t = crate::tensor([0i64, 3, 2, 1, 1, -100, 0, 2]).to(gpu);
    let (n, _) = read_backs(|| {
        F::cross_entropy(&x.matmul(&w), &t, Default::default()).backward();
    });
    assert_eq!(n, 0);
    // Uniform predictions: the gradient of a class is (its share of 1/4) minus its frequency.
    let g = w.grad().unwrap().narrow(0, 0, 1).to_vec::<f32>();
    for (g, count) in g.iter().zip([2.0f32, 2.0, 2.0, 1.0]) {
        assert!((g - (0.25 - count / 7.0)).abs() < 1e-6, "{g}");
    }
}
