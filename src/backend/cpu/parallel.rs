//! The worker threads of the CPU backend.
//!
//! A kernel splits its outputs into ranges with [`for_ranges`]; the calling thread and the
//! workers compute the ranges, and the call returns when all of them are done. Every output
//! element is computed by one thread with the same operations as without the split, so results
//! don't depend on the number of threads.
//!
//! The calling thread only works on its own kernel's ranges while it waits, never on another
//! kernel's, so its thread-local state (the execution locks it holds) stays its own. Workers
//! only run the closures of the ranges: they take no locks and call no other kernels.

use std::any::Any;
use std::collections::VecDeque;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// The number of threads, or 0 until it is first read or set.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// The least work (elements, or multiply-adds for matrix products) worth a range of its own.
/// Smaller kernels run on the calling thread alone.
pub(crate) const GRAIN: usize = 1 << 15;

/// The number of threads that CPU kernels use (see [`crate::num_threads`]).
pub(crate) fn num_threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => {
            let n = default_threads();
            match THREADS.compare_exchange(0, n, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => n,
                Err(set) => set,
            }
        }
        n => n,
    }
}

/// Parses a `HOMURA_NUM_THREADS` value: a positive integer (ignoring surrounding whitespace).
fn parse_num_threads(s: &str) -> Option<usize> {
    s.trim().parse::<usize>().ok().filter(|&n| n > 0)
}

/// `HOMURA_NUM_THREADS` if it is a positive number, else the available parallelism.
fn default_threads() -> usize {
    std::env::var("HOMURA_NUM_THREADS")
        .ok()
        .and_then(|s| parse_num_threads(&s))
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Sets the number of threads (see [`crate::set_num_threads`]).
pub(crate) fn set_num_threads(n: usize) {
    debug_assert!(n > 0);
    THREADS.store(n, Ordering::Relaxed);
}

/// Range `c` of `0..len` split into `chunks` nearly equal, contiguous ranges (`1 <= chunks <= len`,
/// `c < chunks`), computed without multiplying `c` by `len` so it cannot overflow `usize`.
fn range_of(len: usize, chunks: usize, c: usize) -> Range<usize> {
    let q = len / chunks;
    let r = len % chunks;
    let start = c * q + c.min(r);
    let end = start + q + usize::from(c < r);
    start..end
}

/// Calls `f` on ranges that together cover `0..len` exactly once, in parallel when `cost > 0`
/// and the work (`len * cost`, with `cost` the work of one item) is large enough. `cost == 0`
/// always runs on the calling thread without splitting. Returns when every range is done. A
/// panic in `f` is raised again on the calling thread once all ranges have finished.
///
/// `f` must not depend on how `0..len` is split: each item must be computed the same way
/// whichever range holds it.
pub(crate) fn for_ranges(len: usize, cost: usize, f: impl Fn(Range<usize>) + Sync) {
    let threads = num_threads();
    let work = len.saturating_mul(cost);
    let chunks = if threads <= 1 || cost == 0 {
        1
    } else {
        (work / GRAIN).min(len).min(threads.saturating_mul(4))
    };
    if chunks <= 1 {
        if len > 0 {
            f(0..len);
        }
        return;
    }
    let (pool, active_workers) = pool((threads - 1).min(chunks - 1));
    if active_workers == 0 {
        f(0..len);
        return;
    }
    let f: &(dyn Fn(Range<usize>) + Sync) = &f;
    // SAFETY: only the lifetime is erased. `run` doesn't return before every range that was
    // handed out is done, and no range is handed out after that, so `f` is never called after
    // it goes out of scope.
    let f: *const (dyn Fn(Range<usize>) + Sync + 'static) = unsafe { std::mem::transmute(f) };
    let job = Arc::new(Job {
        f,
        len,
        chunks,
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        panic: Mutex::new(None),
        finished: (Mutex::new(false), Condvar::new()),
    });
    {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(job.clone());
    }
    pool.work.notify_all();
    job.run();
    let (lock, cv) = &job.finished;
    let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*finished {
        finished = cv.wait(finished).unwrap_or_else(|e| e.into_inner());
    }
    drop(finished);
    let payload = job.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(payload) = payload {
        panic::resume_unwind(payload);
    }
}

/// One call of [`for_ranges`] that is split.
struct Job {
    /// The caller's closure; see [`for_ranges`] for why it outlives every call.
    f: *const (dyn Fn(Range<usize>) + Sync),
    len: usize,
    chunks: usize,
    /// The next range to hand out.
    next: AtomicUsize,
    /// The number of ranges done.
    done: AtomicUsize,
    /// The first panic of a range.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Set when every range is done.
    finished: (Mutex<bool>, Condvar),
}

// SAFETY: `f` points to a `Sync` closure that lives until every range is done (see
// `for_ranges`); the other fields are thread-safe.
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

impl Job {
    /// Whether every range has been handed out.
    fn exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.chunks
    }

    /// Computes ranges until none is left to hand out.
    fn run(&self) {
        loop {
            let c = self.next.fetch_add(1, Ordering::Relaxed);
            if c >= self.chunks {
                return;
            }
            let range = range_of(self.len, self.chunks, c);
            // SAFETY: the range was handed out before every range is done, so `f` is alive
            // (see `for_ranges`).
            let f = unsafe { &*self.f };
            if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| f(range))) {
                let mut first = self.panic.lock().unwrap_or_else(|e| e.into_inner());
                first.get_or_insert(payload);
            }
            if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.chunks {
                let (lock, cv) = &self.finished;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
    }
}

/// The workers and the jobs waiting for them.
struct Pool {
    queue: Mutex<VecDeque<Arc<Job>>>,
    work: Condvar,
    /// The number of workers started (read lock-free once enough exist, updated under `spawn`).
    started: AtomicUsize,
    spawn: Mutex<()>,
}

static POOL: Pool = Pool {
    queue: Mutex::new(VecDeque::new()),
    work: Condvar::new(),
    started: AtomicUsize::new(0),
    spawn: Mutex::new(()),
};

/// The pool and how many workers are started (at least `workers` if they can be started). A worker
/// that can't be started is not an error: the calling thread computes every range that no worker
/// takes.
fn pool(workers: usize) -> (&'static Pool, usize) {
    let current = POOL.started.load(Ordering::Acquire);
    if current >= workers {
        return (&POOL, current);
    }
    let _guard = POOL.spawn.lock().unwrap_or_else(|e| e.into_inner());
    let mut started = POOL.started.load(Ordering::Relaxed);
    while started < workers {
        let id = started;
        let spawned = std::thread::Builder::new()
            .name(format!("homura-cpu-{id}"))
            .spawn(move || worker(id));
        if spawned.is_err() {
            break;
        }
        started += 1;
        POOL.started.store(started, Ordering::Release);
    }
    (&POOL, started)
}

/// Worker `id`: computes ranges of the queued jobs while it is one of the first
/// `num_threads() - 1` workers.
fn worker(id: usize) {
    loop {
        let job = {
            let mut q = POOL.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                while q.front().is_some_and(|j| j.exhausted()) {
                    q.pop_front();
                }
                if id + 1 < num_threads()
                    && let Some(j) = q.front()
                {
                    break j.clone();
                }
                q = POOL.work.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        job.run();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn ranges_cover_every_item_once() {
        for len in [0, 1, 2, 7, GRAIN - 1, GRAIN + 1, 10 * GRAIN + 3] {
            let seen: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
            for_ranges(len, 1, |r| {
                for i in r {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(seen.iter().all(|s| s.load(Ordering::Relaxed) == 1), "{len}");
        }
    }

    #[test]
    fn large_work_is_split() {
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        let ranges = AtomicUsize::new(0);
        for_ranges(64, GRAIN, |_| {
            ranges.fetch_add(1, Ordering::Relaxed);
            threads.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        if num_threads() > 1 {
            assert!(ranges.into_inner() > 1);
            assert!(threads.into_inner().unwrap().len() > 1);
        }
    }

    #[test]
    fn panics_reach_the_caller_after_every_range() {
        let done = AtomicUsize::new(0);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            for_ranges(64, GRAIN, |r| {
                if r.start == 0 {
                    panic!("range at 0");
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
                done.fetch_add(r.len(), Ordering::Relaxed);
            })
        }));
        let message = *r.expect_err("no panic").downcast::<&str>().unwrap();
        assert_eq!(message, "range at 0");
        // Every other range ran to its end before the panic reached the caller.
        let first = if num_threads() > 1 {
            range_of(64, 64usize.min(num_threads().saturating_mul(4)), 0).len()
        } else {
            64
        };
        assert_eq!(done.into_inner(), 64 - first.min(64));
    }

    #[test]
    fn range_of_partitions_extreme_lengths_without_overflow() {
        for (len, chunks) in [(usize::MAX, 96), (usize::MAX - 7, 97), (100, 7), (1, 1)] {
            let mut cursor = 0;
            for c in 0..chunks {
                let r = range_of(len, chunks, c);
                assert_eq!(r.start, cursor);
                assert!(r.start < r.end);
                cursor = r.end;
            }
            assert_eq!(cursor, len);
        }
    }

    #[test]
    fn zero_cost_does_not_split() {
        let len = 3 * GRAIN;
        let caller = std::thread::current().id();
        let calls = AtomicUsize::new(0);
        for_ranges(len, 0, |r| {
            assert_eq!(r, 0..len);
            assert_eq!(std::thread::current().id(), caller);
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn parse_num_threads_accepts_positive_integers_only() {
        assert_eq!(parse_num_threads("1"), Some(1));
        assert_eq!(parse_num_threads(" 24\n"), Some(24));
        assert_eq!(parse_num_threads(&usize::MAX.to_string()), Some(usize::MAX));
        assert_eq!(parse_num_threads("0"), None);
        assert_eq!(parse_num_threads("-3"), None);
        assert_eq!(parse_num_threads(""), None);
        assert_eq!(parse_num_threads("abc"), None);
    }
}
