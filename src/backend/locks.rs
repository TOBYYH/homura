//! The lock order of the backends, checked in debug builds.
//!
//! Locks are taken in this order, never against it:
//!
//! 1. the random number generator's state (`ops::random`);
//! 2. the execution locks of CPU storages (`cpu::exec`), several at a time in the order of
//!    their addresses;
//! 3. one ROCm device's execution lock (`rocm::exec` / queue lock), never two at a time: copies
//!    between ROCm devices go through host memory, holding one device's lock and then the
//!    other's;
//! 4. the in-memory JIT kernel cache lock (`rocm::jit`);
//! 5. allocator locks: nothing but the memory counters is locked while holding one;
//! 6. the memory counters of a device (`storage::MemoryCounters`), leaves held only for their
//!    arithmetic.
//!
//! Every acquisition (not the reentrant ones) calls [`acquire`] first, which panics in debug
//! builds if the calling thread holds a lock that comes later in the order, before the
//! acquisition could deadlock. Release builds don't track anything.

#[cfg(debug_assertions)]
use std::cell::RefCell;

/// A lock in the order above.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Rank {
    Generator,
    /// The execution lock of the CPU storage at this address.
    CpuStorage(usize),
    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    RocmExec(u32),
    #[cfg_attr(not(any(feature = "rocm", test)), allow(dead_code))]
    JitCache,
    #[cfg_attr(not(any(feature = "rocm", test)), allow(dead_code))]
    Allocator,
    MemoryCounters,
}

impl Rank {
    #[cfg(debug_assertions)]
    fn level(self) -> u8 {
        match self {
            Rank::Generator => 0,
            Rank::CpuStorage(_) => 1,
            Rank::RocmExec(_) => 2,
            Rank::JitCache => 3,
            Rank::Allocator => 4,
            Rank::MemoryCounters => 5,
        }
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static HELD: RefCell<Vec<Rank>> = const { RefCell::new(Vec::new()) };
}

/// Initializes this thread's lock-tracking TLS slot so that thread-exit guards registered
/// afterward are destroyed before `HELD` in normal LIFO teardown.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) fn touch_tls() {
    #[cfg(debug_assertions)]
    let _ = HELD.try_with(|_| {});
}

/// Marks a lock of `rank` as held by this thread until the result is dropped.
///
/// # Panics
///
/// Panics in debug builds if this thread holds a lock that must not be held while taking it.
#[must_use = "the lock counts as held until this is dropped"]
pub(crate) fn acquire(rank: Rank) -> Held {
    #[cfg(not(debug_assertions))]
    let _ = rank;
    #[cfg(debug_assertions)]
    let _ = HELD.try_with(|cell| {
        let mut held = cell.borrow_mut();
        let after = |h: &Rank| match (*h, rank) {
            // CPU storages are taken in the order of their addresses.
            (Rank::CpuStorage(a), Rank::CpuStorage(b)) => a >= b,
            _ => h.level() >= rank.level(),
        };
        if let Some(h) = held.iter().find(|h| after(h)) {
            panic!(
                "internal error: lock order violation: taking {rank:?} while holding {h:?} \
                 (held: {held:?})"
            );
        }
        held.push(rank);
    });
    Held {
        #[cfg(debug_assertions)]
        rank,
    }
}

/// See [`acquire`].
#[derive(Debug)]
pub(crate) struct Held {
    #[cfg(debug_assertions)]
    rank: Rank,
}

impl Drop for Held {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        let _ = HELD.try_with(|cell| {
            let mut held = cell.borrow_mut();
            if let Some(i) = held.iter().rposition(|h| *h == self.rank) {
                held.remove(i);
            }
        });
    }
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    fn violation(first: Rank, second: Rank) -> bool {
        std::panic::catch_unwind(|| {
            let _a = acquire(first);
            let _b = acquire(second);
        })
        .is_err()
    }

    #[test]
    fn locks_follow_the_order() {
        use Rank::*;
        assert!(!violation(Generator, CpuStorage(8)));
        assert!(!violation(CpuStorage(8), CpuStorage(16)));
        assert!(violation(CpuStorage(16), CpuStorage(8)));
        assert!(violation(CpuStorage(8), CpuStorage(8)));
        assert!(!violation(CpuStorage(8), RocmExec(0)));
        assert!(!violation(Generator, RocmExec(1)));
        assert!(!violation(RocmExec(0), JitCache));
        assert!(!violation(RocmExec(0), Allocator));
        assert!(!violation(JitCache, Allocator));
        assert!(violation(JitCache, RocmExec(0)));
        assert!(violation(JitCache, JitCache));
        assert!(violation(Allocator, JitCache));
        assert!(violation(CpuStorage(8), Generator));
        assert!(violation(RocmExec(0), CpuStorage(8)));
        assert!(violation(RocmExec(0), Generator));
        assert!(violation(RocmExec(0), RocmExec(1)));
        assert!(violation(Allocator, Allocator));
        assert!(violation(Allocator, CpuStorage(8)));
        assert!(!violation(Allocator, MemoryCounters));
        assert!(!violation(CpuStorage(8), MemoryCounters));
        assert!(violation(MemoryCounters, Allocator));
        assert!(violation(MemoryCounters, MemoryCounters));
        // A failed acquisition leaves nothing behind.
        HELD.with_borrow(|held| assert!(held.is_empty()));
    }
}
