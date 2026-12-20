//! Per-device lazy execution queue, top-level non-reentrant coordinator, off-lock compilation
//! protocol (R224), whole-device failure cancellation (R231), per-thread open-group cap (R225),
//! and no-panic thread-exit teardown (R229).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

use super::context::{Context, context_ref, holds_exec, lock_queue, touch_tls, try_context_ref};
use super::ir::{
    BufferAccess, FusibleOp, Group, GroupId, GroupState, InlineVec, IrNode, NodeId, NodePayload,
    OutputSlot, submit_fusible,
};
use super::jit::{fusion_log_enabled, jit_enabled};
use super::{Failure, ffi};
use crate::backend::locks;
use crate::storage::Storage;

#[cfg(test)]
use super::ir::TestJitNode;
#[cfg(test)]
use super::jit::JitKernel;

/// Maximum nodes in a single open group (rule 3, R216).
pub(crate) const MAX_GROUP_NODES: usize = 32;

/// Maximum simultaneously open groups owned by a single recording thread (rule 3, R225/R230).
pub(crate) const MAX_OPEN_GROUPS_PER_THREAD: usize = 8;

/// Prefix mandated by D34 for all deferred compilation/submission failures.
pub(crate) const DEFERRED_FAILURE_PREFIX: &str = "an earlier asynchronous operation failed: ";

/// Wait handle for a batch of groups currently compiling off `RocmExec` (R224).
///
/// The boolean state guards against notify-before-wait interleavings so no waiter can ever miss
/// a wakeup.
#[derive(Debug)]
pub(crate) struct WaitTicket {
    done: Mutex<bool>,
    cv: Condvar,
}

impl WaitTicket {
    fn new() -> Arc<Self> {
        Arc::new(WaitTicket {
            done: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.cv.notify_all();
    }
}

/// Queue diagnostics (used for `HOMURA_FUSION_LOG=1` and step 2 tests).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct QueueStats {
    pub(crate) groups_closed: u64,
    pub(crate) live_outputs_closed: u64,
    pub(crate) dead_outputs_closed: u64,
    pub(crate) capacity_closures: u64,
}

/// Stack-backed mark set for groups in `DeviceQueue` (zero heap allocation for ≤ 64 groups).
enum MarkSet {
    Stack { len: usize, flags: [bool; 64] },
    Heap(Vec<bool>),
}

impl MarkSet {
    fn new(len: usize) -> Self {
        if len <= 64 {
            MarkSet::Stack {
                len,
                flags: [false; 64],
            }
        } else {
            MarkSet::Heap(vec![false; len])
        }
    }

    fn as_slice(&self) -> &[bool] {
        match self {
            MarkSet::Stack { len, flags } => &flags[..*len],
            MarkSet::Heap(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [bool] {
        match self {
            MarkSet::Stack { len, flags } => &mut flags[..*len],
            MarkSet::Heap(v) => v,
        }
    }

    fn any(&self) -> bool {
        self.as_slice().iter().any(|&b| b)
    }
}

/// Zero-allocation view over either a stack slice or an `InlineVec` of `BufferAccess`.
#[derive(Clone, Copy)]
enum AccessView<'a> {
    Slice(&'a [BufferAccess]),
    Inline4(&'a InlineVec<BufferAccess, 4>),
    Inline2(&'a InlineVec<BufferAccess, 2>),
}

impl<'a> AccessView<'a> {
    fn any(&self, f: impl FnMut(&BufferAccess) -> bool) -> bool {
        match *self {
            AccessView::Slice(s) => s.iter().any(f),
            AccessView::Inline4(v) => v.iter().any(f),
            AccessView::Inline2(v) => v.iter().any(f),
        }
    }

    fn group_conflicts(&self, writes: AccessView<'_>, g: &Group) -> bool {
        // RAW: incoming reads what `g` wrote.
        if self.any(|r| {
            let rr = r.range();
            g.writes.iter().any(|w| w.overlaps(rr))
        }) {
            return true;
        }
        // WAR / WAW: incoming writes what `g` read or wrote.
        writes.any(|w| {
            let wr = w.range();
            g.reads.iter().any(|r| r.overlaps(wr)) || g.writes.iter().any(|gw| gw.overlaps(wr))
        })
    }

    fn group_has_write_hazard(writes: AccessView<'_>, g: &Group) -> bool {
        writes.any(|w| {
            let wr = w.range();
            g.reads.iter().any(|r| r.overlaps(wr)) || g.writes.iter().any(|gw| gw.overlaps(wr))
        })
    }

    fn group_produces_for(&self, g: &Group) -> bool {
        self.any(|r| {
            let rr = r.range();
            g.writes.iter().any(|w| w.overlaps(rr))
        })
    }
}

/// Per-device pending IR queue, protected by `Context`'s `RocmExec` mutex.
#[derive(Debug)]
pub(crate) struct DeviceQueue {
    groups: Vec<Group>,
    /// Recycled `Group` shells (with retained `Vec` capacities) to avoid heap churn on steady-state
    /// recording/flushing loops.
    free_groups: Vec<Group>,
    next_node_id: u64,
    next_group_id: u64,
    /// Monotonic batch id for off-lock compile batches (`TestJit` and step 3).
    #[allow(dead_code)]
    next_batch_id: u64,
    /// Active off-lock compilation batches: presence means the batch has not been revoked or
    /// finished yet.
    active_batches: HashMap<u64, Arc<WaitTicket>>,
    stats: QueueStats,
}

impl DeviceQueue {
    pub(crate) fn new() -> Self {
        DeviceQueue {
            groups: Vec::new(),
            free_groups: Vec::with_capacity(16),
            next_node_id: 1,
            next_group_id: 1,
            next_batch_id: 1,
            active_batches: HashMap::new(),
            stats: QueueStats::default(),
        }
    }

    fn make_group(&mut self, id: GroupId, owner: ThreadId, first: IrNode) -> Group {
        if let Some(mut g) = self.free_groups.pop() {
            g.reset_with(id, owner, first);
            g
        } else {
            Group::new(id, owner, first)
        }
    }

    fn recycle_group(&mut self, mut g: Group) {
        g.nodes.clear();
        g.reads.clear();
        g.writes.clear();
        if self.free_groups.len() < 16 {
            self.free_groups.push(g);
        }
    }

    fn alloc_node_id(&mut self) -> NodeId {
        let id = NodeId(self.next_node_id);
        self.next_node_id += 1;
        id
    }

    fn alloc_group_id(&mut self) -> GroupId {
        let id = GroupId(self.next_group_id);
        self.next_group_id += 1;
        id
    }

    #[cfg(test)]
    fn alloc_batch_id(&mut self) -> u64 {
        let id = self.next_batch_id;
        self.next_batch_id += 1;
        id
    }

    /// Transitions this device into the permanent failed state (R231):
    /// 1. Keeps the first original error message (prefixed per D34).
    /// 2. Cancels and removes all uncommitted groups across every thread (open, sealed, and
    ///    in-flight compiling batches) and drops all their `Arc<DeviceBuffer>` and workspace
    ///    handles immediately.
    /// 3. Wakes every thread waiting on a compiling batch.
    pub(crate) fn fail_device(&mut self, ctx: &Context, err: Failure) -> Failure {
        let formatted = if err.message.starts_with(DEFERRED_FAILURE_PREFIX) {
            err.message
        } else {
            format!("{DEFERRED_FAILURE_PREFIX}{}", err.message)
        };
        let kept = ctx.record_permanent_failure(formatted).to_string();
        // Drop every uncommitted group immediately so all buffers and workspaces return to the
        // caching allocator (already-submitted work is no longer in `self.groups`).
        self.groups.clear();
        // Revoke every in-flight compilation batch and wake all waiters.
        let tickets: Vec<Arc<WaitTicket>> = self.active_batches.drain().map(|(_, t)| t).collect();
        for ticket in tickets {
            ticket.finish();
        }
        Failure {
            status: err.status,
            message: kept,
            deferred: true,
        }
    }

    /// Debug check of the invariant that pending groups are pairwise conflict-free: recording a
    /// node first flushes every group it conflicts with (except the group it joins), so only the
    /// group a node just joined or started can break it, and that is the group checked here.
    /// While it holds, `expand_dependency_cone` adds nothing to the directly conflicting groups;
    /// it stays as the general rule for later steps that may keep conflicting groups pending.
    #[cfg(debug_assertions)]
    fn debug_assert_isolated(&self, touched: Option<GroupId>) {
        let idx = match touched {
            Some(id) => self.groups.iter().position(|g| g.id == id),
            None => self.groups.len().checked_sub(1),
        };
        let Some(idx) = idx else { return };
        let g = &self.groups[idx];
        for (i, other) in self.groups.iter().enumerate() {
            debug_assert!(
                i == idx || !other.conflicts_with(&g.reads, &g.writes),
                "internal error: pending groups {:?} and {:?} conflict",
                g.id,
                other.id
            );
        }
    }

    /// Expands `marked` to the full transitive dependency cone in `self.groups`.
    fn expand_dependency_cone(&self, marked: &mut [bool]) {
        if self.groups.len() <= 1 {
            return;
        }
        loop {
            let mut changed = false;
            for j in 0..self.groups.len() {
                if !marked[j] {
                    continue;
                }
                let gj = &self.groups[j];
                for i in 0..self.groups.len() {
                    if marked[i] || i == j {
                        continue;
                    }
                    if self.groups[i].conflicts_with(&gj.reads, &gj.writes) {
                        marked[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Returns a `WaitTicket` if any marked group is currently compiling off-lock.
    fn first_compiling_ticket(&self, marked: &[bool]) -> Option<Arc<WaitTicket>> {
        for (idx, &m) in marked.iter().enumerate() {
            if !m {
                continue;
            }
            if let GroupState::Compiling(bid) = self.groups[idx].state
                && let Some(ticket) = self.active_batches.get(&bid)
            {
                return Some(Arc::clone(ticket));
            }
        }
        None
    }

    /// Drains marked groups (in deterministic `GroupId` order) that do not need compilation and
    /// submits them to `ctx`'s stream.
    fn submit_marked_precompiled(
        &mut self,
        ctx: &Context,
        marked: &[bool],
        external_reads: AccessView<'_>,
    ) -> Result<(), Failure> {
        // Fast path: 0 or 1 marked group (the overwhelming common case) — zero heap allocation.
        let mut count = 0usize;
        let mut single_idx = 0usize;
        for (idx, &m) in marked.iter().enumerate() {
            if m {
                single_idx = idx;
                count += 1;
            }
        }
        if count == 0 {
            return Ok(());
        }
        if count == 1 {
            let group = self.groups.remove(single_idx);
            if let Err(err) = self.submit_group(ctx, group, external_reads) {
                return Err(self.fail_device(ctx, err));
            }
            return Ok(());
        }
        let mut to_submit = Vec::with_capacity(count);
        let mut kept = Vec::with_capacity(self.groups.len() - count);
        for (idx, group) in self.groups.drain(..).enumerate() {
            if marked[idx] {
                to_submit.push(group);
            } else {
                kept.push(group);
            }
        }
        self.groups = kept;
        to_submit.sort_by_key(|g| g.id);
        for group in to_submit {
            if let Err(err) = self.submit_group(ctx, group, external_reads) {
                return Err(self.fail_device(ctx, err));
            }
        }
        Ok(())
    }

    fn submit_group(
        &mut self,
        ctx: &Context,
        mut group: Group,
        external_reads: AccessView<'_>,
    ) -> Result<(), Failure> {
        let mut live = 0usize;
        let mut dead = 0usize;
        for node in &group.nodes {
            for out in node.outputs.iter() {
                // Step 2 keeps pending groups pairwise conflict-free (`debug_assert_isolated`), so
                // no other queued group can read `out`; if step 3+ allows dependent pending groups
                // to coexist in `self.groups`, their `reads` must also be checked here.
                let consumed_outside = external_reads.any(|r| out.overlaps_access(r));
                if out.is_externally_live() || consumed_outside {
                    live += 1;
                } else {
                    dead += 1;
                }
            }
        }
        self.stats.groups_closed += 1;
        self.stats.live_outputs_closed += live as u64;
        self.stats.dead_outputs_closed += dead as u64;
        if fusion_log_enabled() {
            eprintln!(
                "homura: queue close device=rocm:{} group={} nodes={} live_out={} dead_out={}",
                ctx.index(),
                group.id.0,
                group.nodes.len(),
                live,
                dead
            );
        }
        let mut result = Ok(());
        for node in group.nodes.drain(..) {
            let step = match node.payload {
                NodePayload::Fusible(ref op) => submit_fusible(ctx, op),
                #[cfg(test)]
                NodePayload::TestJit(mut tj) => {
                    let kernel = tj.compiled.take().flatten();
                    (tj.submit)(ctx, kernel.as_deref())
                }
            };
            // Dropping `node` here releases its `Arc<DeviceBuffer>` handles after the kernel has
            // been queued on the HIP stream (R215).
            if let Err(err) = step {
                result = Err(err);
                break;
            }
        }
        self.recycle_group(group);
        result
    }

    /// Starts an off-lock compilation batch for the marked groups that need compilation (step 2
    /// tests). Returns `(batch_id, ticket, jobs)`.
    #[cfg(test)]
    fn begin_compile_batch(
        &mut self,
        marked: &[bool],
    ) -> Option<(u64, Arc<WaitTicket>, Vec<CompileJob>)> {
        let mut jobs = Vec::new();
        for (idx, &m) in marked.iter().enumerate() {
            if !m || !self.groups[idx].needs_compile() {
                continue;
            }
            for (n_idx, node) in self.groups[idx].nodes.iter().enumerate() {
                if let NodePayload::TestJit(tj) = &node.payload
                    && tj.compiled.is_none()
                {
                    jobs.push(CompileJob {
                        group_id: self.groups[idx].id,
                        node_index: n_idx,
                        compile: Arc::clone(&tj.compile),
                    });
                }
            }
        }
        if jobs.is_empty() {
            return None;
        }
        let batch_id = self.alloc_batch_id();
        let ticket = WaitTicket::new();
        for (idx, &m) in marked.iter().enumerate() {
            if m {
                debug_assert_eq!(self.groups[idx].state, GroupState::Open);
                self.groups[idx].state = GroupState::Compiling(batch_id);
            }
        }
        self.active_batches.insert(batch_id, Arc::clone(&ticket));
        Some((batch_id, ticket, jobs))
    }

    /// Finishes an off-lock compilation batch after re-acquiring `RocmExec` (R224/R231).
    #[cfg(test)]
    fn finish_compile_batch(
        &mut self,
        ctx: &Context,
        batch_id: u64,
        ticket: &Arc<WaitTicket>,
        outcome: Result<Vec<CompiledNode>, Failure>,
        external_reads: AccessView<'_>,
    ) -> Result<(), Failure> {
        // Check permanent failure or batch revocation first: never submit revoked nodes (R224/R231).
        if let Some(msg) = ctx.failed_message() {
            return Err(Failure {
                status: ffi::HMR_HIP_ERROR,
                message: msg.to_string(),
                deferred: true,
            });
        }
        if !self.active_batches.contains_key(&batch_id) {
            return Err(Failure {
                status: ffi::HMR_HIP_ERROR,
                message: format!("{DEFERRED_FAILURE_PREFIX}compilation batch revoked"),
                deferred: true,
            });
        }

        let compiled = match outcome {
            Ok(c) => c,
            Err(err) => return Err(self.fail_device(ctx, err)),
        };

        for (gid, n_idx, kernel) in compiled {
            if let Some(g) = self.groups.iter_mut().find(|g| g.id == gid)
                && let Some(node) = g.nodes.get_mut(n_idx)
                && let NodePayload::TestJit(tj) = &mut node.payload
            {
                tj.compiled = Some(kernel);
            }
        }

        let mut to_submit = Vec::new();
        let mut kept = Vec::with_capacity(self.groups.len());
        for group in self.groups.drain(..) {
            if group.state == GroupState::Compiling(batch_id) {
                to_submit.push(group);
            } else {
                kept.push(group);
            }
        }
        self.groups = kept;
        to_submit.sort_by_key(|g| g.id);

        for group in to_submit {
            if let Err(err) = self.submit_group(ctx, group, external_reads) {
                return Err(self.fail_device(ctx, err));
            }
        }

        self.active_batches.remove(&batch_id);
        ticket.finish();
        Ok(())
    }

    pub(crate) fn has_groups_for(&self, tid: ThreadId) -> bool {
        self.groups.iter().any(|g| g.owner == tid)
    }

    #[cfg(test)]
    pub(crate) fn open_group_count(&self) -> usize {
        self.groups
            .iter()
            .filter(|g| g.state == GroupState::Open)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn total_group_count(&self) -> usize {
        self.groups.len()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> QueueStats {
        self.stats
    }
}

#[cfg(test)]
type CompiledNode = (GroupId, usize, Option<Arc<JitKernel>>);

#[cfg(test)]
struct CompileJob {
    group_id: GroupId,
    node_index: usize,
    compile: super::ir::TestJitCompileFn,
}

#[cfg(test)]
fn run_compile_jobs(jobs: Vec<CompileJob>) -> Result<Vec<CompiledNode>, Failure> {
    if jobs.len() == 1 {
        let job = jobs.into_iter().next().unwrap();
        return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.compile)())) {
            Ok(Ok(k)) => Ok(vec![(job.group_id, job.node_index, k)]),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(Failure {
                status: ffi::HMR_INTERNAL_ERROR,
                message: "JIT compiler thread panicked".to_string(),
                deferred: true,
            }),
        };
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|job| {
                scope.spawn(move || (job.compile)().map(|k| (job.group_id, job.node_index, k)))
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        let mut first_err: Option<Failure> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(item)) => out.push(item),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Failure {
                            status: ffi::HMR_INTERNAL_ERROR,
                            message: "JIT compiler thread panicked".to_string(),
                            deferred: true,
                        });
                    }
                }
            }
        }
        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(out)
        }
    })
}

enum StepAction {
    Wait(Arc<WaitTicket>),
    #[cfg(test)]
    Compile(u64, Arc<WaitTicket>, Vec<CompileJob>),
    Done,
}

// ---------------------------------------------------------------------------
// Thread-exit teardown guard & live worker thread (R229, R232)
// ---------------------------------------------------------------------------
//
// `libamdhip64.so` initializes its own per-thread C++ `thread_local` state lazily on HIP calls;
// during `__call_tls_dtors` (LIFO), HIP's per-thread state can be destroyed *before* Rust's
// `EXIT_GUARD::drop` runs, making any HIP/hipRTC call from inside a thread's own TLS destructor
// corrupt HIP's allocator/TLS. Therefore `ThreadExitGuard::drop` never invokes HIP or hipRTC on
// the exiting thread: it hands `(devices, tid, ticket)` to a single live daemon teardown worker
// thread whose HIP TLS stays intact, and waits on the pure-Rust `WaitTicket`.

struct TeardownRequest {
    tid: ThreadId,
    devices: Vec<u32>,
    done: Arc<WaitTicket>,
}

struct TeardownWorker {
    queue: Mutex<std::collections::VecDeque<TeardownRequest>>,
    cv: Condvar,
}

fn teardown_worker() -> Option<&'static Arc<TeardownWorker>> {
    static WORKER: std::sync::OnceLock<Option<Arc<TeardownWorker>>> = std::sync::OnceLock::new();
    WORKER
        .get_or_init(|| {
            let worker = Arc::new(TeardownWorker {
                queue: Mutex::new(std::collections::VecDeque::new()),
                cv: Condvar::new(),
            });
            let bg = Arc::clone(&worker);
            std::thread::Builder::new()
                .name("homura-rocm-teardown".to_string())
                .spawn(move || {
                    loop {
                        let req = {
                            let mut q = bg.queue.lock().unwrap_or_else(|e| e.into_inner());
                            while q.is_empty() {
                                q = bg.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.pop_front().unwrap()
                        };
                        struct DoneGuard<'a>(&'a WaitTicket);
                        impl Drop for DoneGuard<'_> {
                            fn drop(&mut self) {
                                self.0.finish();
                            }
                        }
                        let _done = DoneGuard(&req.done);
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            for dev in req.devices {
                                flush_thread_no_panic(dev, req.tid);
                            }
                        }));
                    }
                })
                .ok()
                .map(|_| worker)
        })
        .as_ref()
}

struct ThreadExitGuard {
    tid: ThreadId,
    devices: Vec<u32>,
}

impl Drop for ThreadExitGuard {
    /// Hands any open groups left by this thread to the live teardown worker thread and waits
    /// until they have been sealed, flushed, and released.
    ///
    /// Never panics and never invokes HIP / hipRTC from inside `__call_tls_dtors` (R229).
    fn drop(&mut self) {
        let devices = std::mem::take(&mut self.devices);
        if devices.is_empty() {
            return;
        }
        // Fast pure-Rust check: only wake the worker if at least one touched device is alive and
        // actually still has uncommitted groups owned by `self.tid`.
        let mut pending_devices = Vec::new();
        for dev in devices {
            let Ok(ctx) = try_context_ref(dev) else {
                continue;
            };
            if ctx.failed_message().is_some() {
                continue;
            }
            let has_work = {
                let guard = lock_queue(ctx);
                guard.queue().has_groups_for(self.tid)
            };
            if has_work {
                pending_devices.push(dev);
            }
        }
        if pending_devices.is_empty() {
            return;
        }
        let Some(worker) = teardown_worker() else {
            return;
        };
        let done = WaitTicket::new();
        {
            let mut q = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(TeardownRequest {
                tid: self.tid,
                devices: pending_devices,
                done: Arc::clone(&done),
            });
            worker.cv.notify_one();
        }
        done.wait();
    }
}

thread_local! {
    /// Cached `ThreadId` of this thread (avoids repeated `thread::current().id()` on the hot path).
    static THIS_TID: ThreadId = std::thread::current().id();
    /// Bitmask of devices (0..64) already registered in `EXIT_GUARD` on this thread.
    static REGISTERED_MASK: Cell<u64> = const { Cell::new(0) };
    static EXIT_GUARD: RefCell<Option<ThreadExitGuard>> = const { RefCell::new(None) };
    /// Scoped atomic version-bump target for `Pointwise::write` in-place ROCm paths
    /// (`finish_pointwise`), consumed inside Step 4's `RocmExec` critical section.
    static PENDING_BUMP: Cell<Option<(*const Storage, usize)>> = const { Cell::new(None) };
}

#[inline]
fn current_tid() -> ThreadId {
    THIS_TID
        .try_with(|&id| id)
        .unwrap_or_else(|_| std::thread::current().id())
}

/// Runs `f` so that if it records a ROCm IR node, `storage`'s version is incremented `count`
/// times atomically inside the same `RocmExec` critical section as the recording; if `f`
/// succeeds as a 0-element no-op without recording a node, increments `storage` before returning;
/// if `f` returns `Err` or panics, leaves the version unchanged (R224).
#[track_caller]
pub(crate) fn record_with_bump<E>(
    storage: &Storage,
    count: usize,
    f: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    struct Reset;
    impl Drop for Reset {
        #[inline]
        fn drop(&mut self) {
            let _ = PENDING_BUMP.try_with(|cell| cell.set(None));
        }
    }
    let ptr: *const Storage = storage;
    let _ = PENDING_BUMP.try_with(|cell| {
        debug_assert!(
            cell.get().is_none(),
            "internal error: nested record_with_bump"
        );
        cell.set(Some((ptr, count)));
    });
    let _reset = Reset;
    let res = f();
    if res.is_ok() {
        let remaining = PENDING_BUMP.try_with(|cell| cell.take()).ok().flatten();
        if let Some((_, c)) = remaining {
            for _ in 0..c {
                storage.bump_version();
            }
        }
    }
    res
}

#[inline]
fn take_and_apply_pending_bump() {
    let pending = PENDING_BUMP.try_with(|cell| cell.take()).ok().flatten();
    if let Some((ptr, count)) = pending {
        // SAFETY: `record_with_bump` holds `&Storage` on the calling thread's stack across `f()`
        // and clears `PENDING_BUMP` on drop.
        let storage = unsafe { &*ptr };
        for _ in 0..count {
            storage.bump_version();
        }
    }
}

/// Registers `device` with the calling thread's exit guard after touching `locks::HELD` and
/// `context::HOLDS` so LIFO TLS teardown destroys `EXIT_GUARD` first (R229).
#[inline]
fn register_thread_device(device: u32) {
    let bit = if device < 64 { 1u64 << device } else { 0 };
    if bit != 0
        && REGISTERED_MASK
            .try_with(|cell| (cell.get() & bit) != 0)
            .unwrap_or(false)
    {
        return;
    }
    register_thread_device_slow(device, bit);
}

#[cold]
fn register_thread_device_slow(device: u32, bit: u64) {
    locks::touch_tls();
    touch_tls();
    let tid = current_tid();
    let _ = EXIT_GUARD.try_with(|cell| {
        let mut guard = cell.borrow_mut();
        let g = guard.get_or_insert_with(|| ThreadExitGuard {
            tid,
            devices: Vec::new(),
        });
        if !g.devices.contains(&device) {
            g.devices.push(device);
        }
    });
    if bit != 0 {
        let _ = REGISTERED_MASK.try_with(|cell| cell.set(cell.get() | bit));
    }
}

fn device_failed_err(ctx: &Context) -> Option<Failure> {
    ctx.failed_message().map(|msg| Failure {
        status: ffi::HMR_HIP_ERROR,
        message: msg.to_string(),
        deferred: true,
    })
}

fn apply_bumps(bumps: &[(&Storage, usize)]) {
    for &(storage, count) in bumps {
        for _ in 0..count {
            storage.bump_version();
        }
    }
}

/// Top-level coordinator: records a fusible primitive node on `device`, atomically applying
/// `bumps` inside the same `RocmExec` critical section once dependencies and capacity closures
/// have been resolved (R224).
#[track_caller]
pub(crate) fn record_fusible(
    device: u32,
    op: FusibleOp,
    reads: InlineVec<BufferAccess, 4>,
    writes: InlineVec<BufferAccess, 2>,
    outputs: InlineVec<OutputSlot, 2>,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    record_node(
        device,
        NodePayload::Fusible(op),
        reads,
        writes,
        outputs,
        bumps,
    )
}

/// Test-only helper that records a `TestJitNode` through the exact same top-level coordinator
/// path (R224/R229/R231).
#[cfg(test)]
#[track_caller]
pub(crate) fn record_test_jit(
    device: u32,
    node: TestJitNode,
    reads: InlineVec<BufferAccess, 4>,
    writes: InlineVec<BufferAccess, 2>,
    outputs: InlineVec<OutputSlot, 2>,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    record_node(
        device,
        NodePayload::TestJit(node),
        reads,
        writes,
        outputs,
        bumps,
    )
}

#[track_caller]
fn record_node(
    device: u32,
    payload: NodePayload,
    reads: InlineVec<BufferAccess, 4>,
    writes: InlineVec<BufferAccess, 2>,
    outputs: InlineVec<OutputSlot, 2>,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    debug_assert!(
        !holds_exec(device),
        "internal error: coordinator::record_node called while already holding RocmExec({device})"
    );
    register_thread_device(device);
    let ctx = context_ref(device);
    let tid = current_tid();
    let jit_on = jit_enabled();

    let mut payload = Some(payload);
    let mut reads = Some(reads);
    let mut writes = Some(writes);
    let mut outputs = Some(outputs);

    loop {
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if let Some(err) = device_failed_err(ctx) {
                return Err(err);
            }

            let r_view = AccessView::Inline4(reads.as_ref().unwrap());
            let w_view = AccessView::Inline2(writes.as_ref().unwrap());

            // Pick a merge target only when JIT is enabled and this node is a pure consumer of
            // one open group owned by `tid` with no write hazard.
            let merge_target = if jit_on {
                q.groups
                    .iter()
                    .rev()
                    .find(|g| {
                        g.owner == tid
                            && g.state == GroupState::Open
                            && g.nodes.len() < MAX_GROUP_NODES
                            && !AccessView::group_has_write_hazard(w_view, g)
                            && r_view.group_produces_for(g)
                    })
                    .map(|g| g.id)
            } else {
                None
            };

            let mut marked = MarkSet::new(q.groups.len());
            {
                let ms = marked.as_mut_slice();
                for (idx, g) in q.groups.iter().enumerate() {
                    if Some(g.id) == merge_target {
                        continue;
                    }
                    if r_view.group_conflicts(w_view, g) {
                        ms[idx] = true;
                    }
                }
            }

            // Rule 3 (R225/R230): per-thread open-group cap when starting a new open group.
            if jit_on && merge_target.is_none() {
                let open_count = q
                    .groups
                    .iter()
                    .enumerate()
                    .filter(|(idx, g)| {
                        !marked.as_slice()[*idx] && g.owner == tid && g.state == GroupState::Open
                    })
                    .count();
                if open_count >= MAX_OPEN_GROUPS_PER_THREAD {
                    let mut excess = open_count - MAX_OPEN_GROUPS_PER_THREAD + 1;
                    while excess > 0 {
                        let oldest = q
                            .groups
                            .iter()
                            .enumerate()
                            .filter(|(idx, g)| {
                                !marked.as_slice()[*idx]
                                    && g.owner == tid
                                    && g.state == GroupState::Open
                            })
                            .min_by_key(|(_, g)| g.id)
                            .map(|(idx, _)| idx);
                        if let Some(idx) = oldest {
                            marked.as_mut_slice()[idx] = true;
                            q.stats.capacity_closures += 1;
                            excess -= 1;
                        } else {
                            break;
                        }
                    }
                }
            }

            q.expand_dependency_cone(marked.as_mut_slice());

            if let Some(ticket) = q.first_compiling_ticket(marked.as_slice()) {
                Ok(StepAction::Wait(ticket))
            } else {
                #[cfg(test)]
                if let Some((batch_id, ticket, jobs)) = q.begin_compile_batch(marked.as_slice()) {
                    Ok(StepAction::Compile(batch_id, ticket, jobs))
                } else {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let p = payload.take().unwrap();
                    if !jit_on && let NodePayload::Fusible(ref op) = p {
                        if let Err(err) = submit_fusible(ctx, op) {
                            return Err(q.fail_device(ctx, err));
                        }
                        apply_bumps(bumps);
                        take_and_apply_pending_bump();
                    } else {
                        let id = q.alloc_node_id();
                        let node = IrNode {
                            id,
                            payload: p,
                            reads: reads.take().unwrap(),
                            writes: writes.take().unwrap(),
                            outputs: outputs.take().unwrap(),
                        };
                        apply_bumps(bumps);
                        take_and_apply_pending_bump();
                        if !jit_on {
                            let gid = q.alloc_group_id();
                            let g = q.make_group(gid, tid, node);
                            if let Err(err) = q.submit_group(ctx, g, AccessView::Slice(&[])) {
                                return Err(q.fail_device(ctx, err));
                            }
                        } else if let Some(target_id) = merge_target
                            && let Some(g) = q.groups.iter_mut().find(|g| g.id == target_id)
                        {
                            g.push(node);
                        } else {
                            let gid = q.alloc_group_id();
                            let g = q.make_group(gid, tid, node);
                            q.groups.push(g);
                        }
                    }
                    #[cfg(debug_assertions)]
                    q.debug_assert_isolated(merge_target);
                    Ok(StepAction::Done)
                }
                #[cfg(not(test))]
                {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let p = payload.take().unwrap();
                    if !jit_on && let NodePayload::Fusible(ref op) = p {
                        if let Err(err) = submit_fusible(ctx, op) {
                            return Err(q.fail_device(ctx, err));
                        }
                        apply_bumps(bumps);
                        take_and_apply_pending_bump();
                    } else {
                        let id = q.alloc_node_id();
                        let node = IrNode {
                            id,
                            payload: p,
                            reads: reads.take().unwrap(),
                            writes: writes.take().unwrap(),
                            outputs: outputs.take().unwrap(),
                        };
                        apply_bumps(bumps);
                        take_and_apply_pending_bump();
                        if let Some(target_id) = merge_target
                            && let Some(g) = q.groups.iter_mut().find(|g| g.id == target_id)
                        {
                            g.push(node);
                        } else {
                            let gid = q.alloc_group_id();
                            let g = q.make_group(gid, tid, node);
                            q.groups.push(g);
                        }
                    }
                    #[cfg(debug_assertions)]
                    q.debug_assert_isolated(merge_target);
                    Ok(StepAction::Done)
                }
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            #[cfg(test)]
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(jobs);
                let r_view = AccessView::Inline4(reads.as_ref().unwrap());
                let mut guard = lock_queue(ctx);
                guard
                    .queue_mut()
                    .finish_compile_batch(ctx, batch_id, &ticket, outcome, r_view)?;
                // Loop back to Step 1 so the still-unrecorded node is re-validated against any
                // concurrent writes/reads published while `RocmExec` was released (R224).
                continue;
            }
            StepAction::Done => return Ok(()),
        }
    }
}

/// Top-level coordinator for an **opaque** node (GEMM, conv, BN, optimizer, pool, random,
/// unchecked index, flat D2D copy): flushes its read/write dependency cone, then submits the
/// precompiled kernel in program order and atomically applies `bumps`. A submission failure
/// enters the permanent device-failed state (D34 / R228 / R231).
#[track_caller]
pub(crate) fn run_opaque<R>(
    device: u32,
    reads: &[BufferAccess],
    writes: &[BufferAccess],
    bumps: &[(&Storage, usize)],
    submit: impl FnOnce(&Context) -> Result<R, Failure>,
) -> Result<R, Failure> {
    debug_assert!(
        !holds_exec(device),
        "internal error: coordinator::run_opaque called while already holding RocmExec({device})"
    );
    let ctx = context_ref(device);
    let r_view = AccessView::Slice(reads);
    let w_view = AccessView::Slice(writes);
    let mut submit = Some(submit);

    loop {
        let mut out: Option<R> = None;
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if let Some(err) = device_failed_err(ctx) {
                return Err(err);
            }

            let mut marked = MarkSet::new(q.groups.len());
            {
                let ms = marked.as_mut_slice();
                for (idx, g) in q.groups.iter().enumerate() {
                    if r_view.group_conflicts(w_view, g) {
                        ms[idx] = true;
                    }
                }
            }
            q.expand_dependency_cone(marked.as_mut_slice());

            if let Some(ticket) = q.first_compiling_ticket(marked.as_slice()) {
                Ok(StepAction::Wait(ticket))
            } else {
                #[cfg(test)]
                if let Some((batch_id, ticket, jobs)) = q.begin_compile_batch(marked.as_slice()) {
                    Ok(StepAction::Compile(batch_id, ticket, jobs))
                } else {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let f = submit.take().unwrap();
                    match f(ctx) {
                        Ok(val) => {
                            apply_bumps(bumps);
                            take_and_apply_pending_bump();
                            out = Some(val);
                            Ok(StepAction::Done)
                        }
                        Err(err) => Err(q.fail_device(ctx, err)),
                    }
                }
                #[cfg(not(test))]
                {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let f = submit.take().unwrap();
                    match f(ctx) {
                        Ok(val) => {
                            apply_bumps(bumps);
                            take_and_apply_pending_bump();
                            out = Some(val);
                            Ok(StepAction::Done)
                        }
                        Err(err) => Err(q.fail_device(ctx, err)),
                    }
                }
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            #[cfg(test)]
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(jobs);
                let mut guard = lock_queue(ctx);
                guard
                    .queue_mut()
                    .finish_compile_batch(ctx, batch_id, &ticket, outcome, r_view)?;
                continue;
            }
            StepAction::Done => return Ok(out.unwrap()),
        }
    }
}

/// Top-level coordinator for an **immediate** node (H2D/D2H transfers, staging ring uploads,
/// D26 bounds checks, data-dependent shapes, `allocate` memset):
/// - First flushes its read/write dependency cone (failures in upstream deferred groups trigger
///   `fail_device` with `deferred = true` per D34).
/// - Then runs `op(&ctx)` inside `RocmExec`: failures of `op` itself return directly with
///   `deferred = false` without poisoning the device, preserving D22 (`try_*` recovery) and
///   D18 (`#[track_caller]`).
#[track_caller]
pub(crate) fn run_immediate<R>(
    device: u32,
    reads: &[BufferAccess],
    writes: &[BufferAccess],
    op: impl FnOnce(&Context) -> Result<R, Failure>,
) -> Result<R, Failure> {
    debug_assert!(
        !holds_exec(device),
        "internal error: coordinator::run_immediate called while already holding RocmExec({device})"
    );
    let ctx = context_ref(device);
    let r_view = AccessView::Slice(reads);
    let w_view = AccessView::Slice(writes);
    let mut op = Some(op);

    loop {
        let mut out: Option<R> = None;
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if let Some(err) = device_failed_err(ctx) {
                return Err(err);
            }

            let mut marked = MarkSet::new(q.groups.len());
            {
                let ms = marked.as_mut_slice();
                for (idx, g) in q.groups.iter().enumerate() {
                    if r_view.group_conflicts(w_view, g) {
                        ms[idx] = true;
                    }
                }
            }
            q.expand_dependency_cone(marked.as_mut_slice());

            if let Some(ticket) = q.first_compiling_ticket(marked.as_slice()) {
                Ok(StepAction::Wait(ticket))
            } else {
                #[cfg(test)]
                if let Some((batch_id, ticket, jobs)) = q.begin_compile_batch(marked.as_slice()) {
                    Ok(StepAction::Compile(batch_id, ticket, jobs))
                } else {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let f = op.take().unwrap();
                    out = Some(f(ctx)?);
                    Ok(StepAction::Done)
                }
                #[cfg(not(test))]
                {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                    let f = op.take().unwrap();
                    out = Some(f(ctx)?);
                    Ok(StepAction::Done)
                }
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            #[cfg(test)]
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(jobs);
                let mut guard = lock_queue(ctx);
                guard
                    .queue_mut()
                    .finish_compile_batch(ctx, batch_id, &ticket, outcome, r_view)?;
                continue;
            }
            StepAction::Done => return Ok(out.unwrap()),
        }
    }
}

/// Flushes every pending group on `device` across all threads, then waits for the HIP stream to
/// finish (`Device::synchronize()`).
#[track_caller]
pub(crate) fn synchronize_device(device: u32) -> Result<(), Failure> {
    debug_assert!(
        !holds_exec(device),
        "internal error: synchronize_device called while already holding RocmExec({device})"
    );
    let ctx = context_ref(device);
    loop {
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if let Some(err) = device_failed_err(ctx) {
                return Err(err);
            }
            let mut marked = MarkSet::new(q.groups.len());
            marked.as_mut_slice().fill(true);

            if let Some(ticket) = q.first_compiling_ticket(marked.as_slice()) {
                Ok(StepAction::Wait(ticket))
            } else {
                #[cfg(test)]
                if let Some((batch_id, ticket, jobs)) = q.begin_compile_batch(marked.as_slice()) {
                    Ok(StepAction::Compile(batch_id, ticket, jobs))
                } else {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                        .map(|()| StepAction::Done)
                }
                #[cfg(not(test))]
                {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                        .map(|()| StepAction::Done)
                }
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            #[cfg(test)]
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(jobs);
                let mut guard = lock_queue(ctx);
                guard.queue_mut().finish_compile_batch(
                    ctx,
                    batch_id,
                    &ticket,
                    outcome,
                    AccessView::Slice(&[]),
                )?;
                continue;
            }
            StepAction::Done => break,
        }
    }

    if let Err(err) = ctx.try_synchronize() {
        let mut guard = lock_queue(ctx);
        return Err(guard.queue_mut().fail_device(ctx, err));
    }
    Ok(())
}

/// No-panic teardown invoked from `ThreadExitGuard::drop` when a recording thread exits (R229).
/// Flushes only the groups owned by `tid` (and any transitive dependencies), never panicking.
fn flush_thread_no_panic(device: u32, tid: ThreadId) {
    let Ok(ctx) = try_context_ref(device) else {
        return;
    };
    if ctx.failed_message().is_some() {
        return;
    }
    loop {
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if ctx.failed_message().is_some() {
                return;
            }
            let mut marked = MarkSet::new(q.groups.len());
            {
                let ms = marked.as_mut_slice();
                for (idx, g) in q.groups.iter().enumerate() {
                    if g.owner == tid {
                        ms[idx] = true;
                    }
                }
            }
            if !marked.any() {
                return;
            }
            q.expand_dependency_cone(marked.as_mut_slice());

            if let Some(ticket) = q.first_compiling_ticket(marked.as_slice()) {
                Ok(StepAction::Wait(ticket))
            } else {
                #[cfg(test)]
                if let Some((batch_id, ticket, jobs)) = q.begin_compile_batch(marked.as_slice()) {
                    Ok(StepAction::Compile(batch_id, ticket, jobs))
                } else {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                        .map(|()| StepAction::Done)
                }
                #[cfg(not(test))]
                {
                    q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                        .map(|()| StepAction::Done)
                }
            }
        };

        match action {
            Ok(StepAction::Wait(ticket)) => {
                ticket.wait();
                continue;
            }
            #[cfg(test)]
            Ok(StepAction::Compile(batch_id, ticket, jobs)) => {
                let outcome = run_compile_jobs(jobs);
                let mut guard = lock_queue(ctx);
                if guard
                    .queue_mut()
                    .finish_compile_batch(ctx, batch_id, &ticket, outcome, AccessView::Slice(&[]))
                    .is_err()
                {
                    return;
                }
                continue;
            }
            Ok(StepAction::Done) | Err(_) => return,
        }
    }
}

/// Test inspection helper: snapshots `(open_groups, total_groups, stats)` for `device`.
#[cfg(test)]
pub(super) fn snapshot_queue(device: u32) -> (usize, usize, QueueStats) {
    let ctx = context_ref(device);
    let guard = lock_queue(ctx);
    let q = guard.queue();
    (q.open_group_count(), q.total_group_count(), q.stats())
}

#[cfg(test)]
mod tests {
    //! Direct checks of queue rules that the integration tests cannot reach while pending groups
    //! stay pairwise conflict-free and only `fail_device` revokes a compile batch.
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::super::ir::{AccessRange, NodeId};
    use super::super::tests::memory_lock;
    use super::*;
    use crate::{DType, Device, Tensor};

    fn range(t: &Tensor) -> AccessRange {
        BufferAccess::from_tensor("queue_test", &t.data()).range()
    }

    fn bare_group(id: u64, reads: &[AccessRange], writes: &[AccessRange]) -> Group {
        Group {
            id: GroupId(id),
            owner: std::thread::current().id(),
            state: GroupState::Open,
            nodes: Vec::new(),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
        }
    }

    /// An output read by the flushing request counts as consumed outside its group exactly when
    /// their byte ranges in the same buffer overlap (the rule step 3 relies on to skip dead
    /// write-backs).
    #[test]
    fn output_slot_overlap_follows_byte_ranges() {
        let _lock = memory_lock();
        let gpu = Device::Rocm(0);
        let x = crate::zeros_with([16], (DType::F32, gpu));
        let y = crate::zeros_with([16], (DType::F32, gpu));
        let head = OutputSlot::from_tensor("queue_test", &x.narrow(0, 0, 8).data());
        let access = |t: &Tensor| BufferAccess::from_tensor("queue_test", &t.data());
        assert!(head.overlaps_access(&access(&x)));
        assert!(head.overlaps_access(&access(&x.narrow(0, 7, 2))));
        assert!(!head.overlaps_access(&access(&x.narrow(0, 8, 8))));
        assert!(!head.overlaps_access(&access(&y)));
    }

    /// The dependency cone is transitive: closing G3 closes G2 (which wrote what G3 reads) and
    /// G1 (which wrote what G2 reads), even though G1 does not conflict with G3, and leaves the
    /// unrelated G4 open. The groups are listed so that one pass over them finds only G2.
    #[test]
    fn dependency_cone_closes_transitively() {
        let _lock = memory_lock();
        let gpu = Device::Rocm(0);
        let [x, y, z, w] = std::array::from_fn(|_| crate::zeros_with([4], (DType::F32, gpu)));
        let (x, y, z, w) = (range(&x), range(&y), range(&z), range(&w));
        let mut q = DeviceQueue::new();
        q.groups = vec![
            bare_group(1, &[], &[x]),
            bare_group(2, &[x], &[y]),
            bare_group(3, &[y], &[z]),
            bare_group(4, &[w], &[w]),
        ];
        let mut marked = [false, false, true, false];
        q.expand_dependency_cone(&mut marked);
        assert_eq!(marked, [true, true, true, false]);
    }

    /// `finish_compile_batch` never submits the groups of a batch that was revoked while it
    /// compiled off-lock (R224 / R231), and does submit them while the batch is still active.
    #[test]
    fn finish_compile_batch_never_submits_a_revoked_batch() {
        let ctx = context_ref(0);
        assert!(ctx.failed_message().is_none());
        let submitted = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&submitted);
        let node = IrNode {
            id: NodeId(1),
            payload: NodePayload::TestJit(TestJitNode {
                compile: Arc::new(|| Ok(None)),
                submit: Box::new(move |_, _| {
                    flag.store(true, Ordering::SeqCst);
                    Ok(())
                }),
                compiled: None,
            }),
            reads: InlineVec::new(),
            writes: InlineVec::new(),
            outputs: InlineVec::new(),
        };
        let mut q = DeviceQueue::new();
        let mut g = Group::new(GroupId(1), std::thread::current().id(), node);
        g.state = GroupState::Compiling(7);
        q.groups.push(g);
        let ticket = WaitTicket::new();

        // Batch 7 is not in `active_batches`: it was revoked while compiling.
        let err = q
            .finish_compile_batch(ctx, 7, &ticket, Ok(Vec::new()), AccessView::Slice(&[]))
            .unwrap_err();
        assert!(err.message.contains("revoked"), "{}", err.message);
        assert!(!submitted.load(Ordering::SeqCst));
        assert_eq!(q.groups.len(), 1);

        // Control: the same batch while still active is submitted and finished.
        q.active_batches.insert(7, Arc::clone(&ticket));
        q.finish_compile_batch(ctx, 7, &ticket, Ok(Vec::new()), AccessView::Slice(&[]))
            .unwrap();
        assert!(submitted.load(Ordering::SeqCst));
        assert!(q.groups.is_empty() && q.active_batches.is_empty());
    }

    /// R239: when a flush batch mixes groups that need compilation and precompiled groups (e.g.
    /// from capacity closure), `begin_compile_batch` assigns all marked groups to the same batch
    /// so waiters see the ticket for every group, `finish_compile_batch` submits them in `GroupId`
    /// order, and no orphaned groups stay in the queue.
    #[test]
    fn mixed_compile_batch_seals_and_submits_all_marked_groups_in_order() {
        let _lock = memory_lock();
        let gpu = Device::Rocm(0);
        let ctx = context_ref(0);
        let t1 = crate::zeros_with([4], (DType::F32, gpu));
        let t2 = crate::zeros_with([4], (DType::F32, gpu));
        gpu.synchronize();

        let order = Arc::new(Mutex::new(Vec::<u64>::new()));
        let ord1 = Arc::clone(&order);
        let ord2 = Arc::clone(&order);

        // G1 does not need compilation (`compiled: Some(None)`), simulating a precompiled/Fusible
        // group swept into the same flush batch (e.g., via rule 3 capacity closure).
        let n1 = IrNode {
            id: NodeId(1),
            payload: NodePayload::TestJit(TestJitNode {
                compile: Arc::new(|| panic!("already compiled")),
                submit: Box::new(move |_, _| {
                    ord1.lock().unwrap().push(1);
                    Ok(())
                }),
                compiled: Some(None),
            }),
            reads: InlineVec::new(),
            writes: InlineVec::new(),
            outputs: InlineVec::new(),
        };
        // G2 needs off-lock compilation (`compiled: None`).
        let n2 = IrNode {
            id: NodeId(2),
            payload: NodePayload::TestJit(TestJitNode {
                compile: Arc::new(|| Ok(None)),
                submit: Box::new(move |_, _| {
                    ord2.lock().unwrap().push(2);
                    Ok(())
                }),
                compiled: None,
            }),
            reads: InlineVec::new(),
            writes: InlineVec::new(),
            outputs: InlineVec::new(),
        };
        let r1 = range(&t1);
        let r2 = range(&t2);
        let mut g1 = Group::new(GroupId(1), std::thread::current().id(), n1);
        g1.writes.push(r1);
        let mut g2 = Group::new(GroupId(2), std::thread::current().id(), n2);
        g2.writes.push(r2);

        let mut q = DeviceQueue::new();
        // Push out of GroupId order to verify `finish_compile_batch` restores GroupId order.
        q.groups.push(g2);
        q.groups.push(g1);
        assert!(!q.groups[1].needs_compile());
        assert!(q.groups[0].needs_compile());

        let marked = [true, true];
        let (batch_id, ticket, jobs) = q.begin_compile_batch(&marked).expect("batch started");
        assert_eq!(jobs.len(), 1);
        assert_eq!(q.open_group_count(), 0);
        // Waiters touching only G1 (index 1) must still see the batch's WaitTicket.
        assert!(q.first_compiling_ticket(&[false, true]).is_some());

        let compiled = run_compile_jobs(jobs);
        q.finish_compile_batch(ctx, batch_id, &ticket, compiled, AccessView::Slice(&[]))
            .unwrap();
        assert_eq!(*order.lock().unwrap(), vec![1, 2]);
        assert_eq!(q.total_group_count(), 0);
        assert!(q.active_batches.is_empty());
    }
}
