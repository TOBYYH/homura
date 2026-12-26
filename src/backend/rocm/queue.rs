//! Per-device lazy execution queue, top-level non-reentrant coordinator, off-lock compilation
//! protocol (R224), whole-device failure cancellation (R231), per-thread open-group cap (R225),
//! and no-panic thread-exit teardown (R229).

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

use super::context::{Context, context_ref, holds_exec, lock_queue, touch_tls, try_context_ref};
use super::fusion::{
    ConcatInfo, MAX_FUSED_INPUTS, MAX_PW_INPUTS, MAX_REDUCTIONS, POINTWISE_KERNEL_NAME, Plan,
    PwInfo, PwLayout, REDUCE_COMBINE_KERNEL_NAME, REDUCE_KERNEL_NAME, RedShape, elem_bytes,
    is_costly, is_pointwise, is_reduction, is_triangle, plan_group,
};
use super::ir::{
    BufferAccess, FusibleOp, Group, GroupId, GroupKind, GroupState, InlineVec, IrNode, NodeId,
    NodePayload, OutputSlot, submit_fusible,
};
use super::jit::{
    JitKernel, KernelCache, KernelSpec, default_cache_dir, fusion_log_enabled, hiprtc_version,
    jit_enabled,
};
use super::memory::ValueRange;
use super::{Failure, ffi};
use crate::backend::locks;
use crate::storage::Storage;

#[cfg(test)]
use super::ir::TestJitNode;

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
    /// Groups submitted as one fused kernel (M5 step 3).
    pub(crate) fused_launches: u64,
    /// Of those, reduction groups (M5 step 4).
    pub(crate) reduce_launches: u64,
    /// Nodes of pointwise groups that were neither stored nor read by a stored node.
    pub(crate) dead_nodes: u64,
    /// Pointwise groups submitted node by node (outside the fused kernel's limits).
    pub(crate) fallback_groups: u64,
    /// Open groups merged into another one by a node that consumed both.
    pub(crate) groups_merged: u64,
    /// Producer groups of concat parts absorbed into the concat's group (§21.5).
    pub(crate) concat_parts_absorbed: u64,
    /// Fused kernels the queue had to compile or load (signature misses).
    pub(crate) signature_misses: u64,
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

    fn group_produces_for(&self, g: &Group) -> bool {
        self.any(|r| {
            let rr = r.range();
            g.writes.iter().any(|w| w.overlaps(rr))
        })
    }
}

/// The hash of a plan signature (tens of bytes made by this process, so no protection against
/// crafted keys is needed): every fused submission looks its kernel up twice, which with the
/// default hasher takes a visible part of a short chain's host time (R246).
#[derive(Default)]
struct SignatureHasher(u64);

impl Hasher for SignatureHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn finish(&self) -> u64 {
        // The table takes its tag from the high bits and its bucket from the low ones.
        self.0 ^ (self.0 >> 32)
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
    /// Monotonic batch id for off-lock compile batches (fused kernels and `TestJit`).
    next_batch_id: u64,
    /// Active off-lock compilation batches: presence means the batch has not been revoked or
    /// finished yet.
    active_batches: HashMap<u64, Arc<WaitTicket>>,
    /// Loaded fused kernels by plan signature (§21.4): found under `RocmExec` without generating
    /// a source or hashing it.
    fused_kernels: HashMap<Box<[u8]>, Arc<JitKernel>, BuildHasherDefault<SignatureHasher>>,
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
            fused_kernels: HashMap::default(),
            stats: QueueStats::default(),
        }
    }

    #[inline(always)]
    fn make_group(
        &mut self,
        id: GroupId,
        owner: ThreadId,
        kind: GroupKind,
        first: IrNode,
    ) -> Group {
        if let Some(mut g) = self.free_groups.pop() {
            g.reset_with(id, owner, kind, first);
            g
        } else {
            Group::new(id, owner, kind, first)
        }
    }

    fn recycle_group(&mut self, mut g: Group) {
        g.nodes.clear();
        g.ext.clear();
        g.plan = None;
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
        if self.groups.len() <= 1 || !marked.contains(&true) {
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
                // Pending groups stay pairwise conflict-free (`debug_assert_isolated`; step 3
                // merges groups instead of keeping dependent ones pending, §21.1 item 3), so no
                // other queued group can read `out`: only the closing request can.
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
        let fused = group.kind.is_fused() && group.nodes.len() >= 2;
        let plan = if fused {
            Some(
                group
                    .plan
                    .take()
                    .unwrap_or_else(|| plan_group(&group, |n| stored_outside(n, external_reads))),
            )
        } else {
            None
        };
        if fusion_log_enabled() {
            let how = match &plan {
                None => "precompiled".to_string(),
                Some(Plan::Empty) => "all dead".to_string(),
                Some(Plan::Single(i)) => format!("single node {i}"),
                Some(Plan::PerNode) => "node by node".to_string(),
                Some(Plan::Fused(p)) => format!("fused {}", p.describe()),
                Some(Plan::Reduce(p)) => format!("reduce {}", p.describe()),
            };
            eprintln!(
                "homura: queue close device=rocm:{} group={} nodes={} live_out={} dead_out={} {}",
                ctx.index(),
                group.id.0,
                group.nodes.len(),
                live,
                dead,
                how
            );
        }
        let result = match plan {
            None | Some(Plan::PerNode) => {
                if plan.is_some() {
                    self.stats.fallback_groups += 1;
                }
                let mut result = Ok(());
                for node in group.nodes.iter_mut() {
                    let step = submit_node(ctx, node);
                    if let Err(err) = step {
                        result = Err(err);
                        break;
                    }
                }
                result
            }
            Some(Plan::Empty) => {
                self.stats.dead_nodes += group.nodes.len() as u64;
                Ok(())
            }
            Some(Plan::Single(i)) => {
                self.stats.dead_nodes += group.nodes.len() as u64 - 1;
                submit_node(ctx, &mut group.nodes[i])
            }
            Some(Plan::Reduce(p)) => match (
                self.fused_kernels.get(&p.signature),
                p.combine_signature
                    .as_ref()
                    .map(|c| self.fused_kernels.get(c)),
            ) {
                (Some(kernel), None) | (Some(kernel), Some(Some(_))) => {
                    self.stats.fused_launches += 1;
                    self.stats.reduce_launches += 1;
                    self.stats.dead_nodes += (group.nodes.len() - p.node_count()) as u64;
                    let combine = p
                        .combine_signature
                        .as_ref()
                        .and_then(|c| self.fused_kernels.get(c));
                    p.launch(ctx, kernel, combine.map(|k| &**k))
                }
                _ => {
                    debug_assert!(false, "internal error: fused kernel missing at submission");
                    let mut result = Ok(());
                    for node in group.nodes.iter_mut() {
                        if let Err(err) = submit_node(ctx, node) {
                            result = Err(err);
                            break;
                        }
                    }
                    result
                }
            },
            Some(Plan::Fused(p)) => match self.fused_kernels.get(&p.signature) {
                Some(kernel) => {
                    self.stats.fused_launches += 1;
                    self.stats.dead_nodes += (group.nodes.len() - p.node_count()) as u64;
                    p.launch(ctx, kernel)
                }
                None => {
                    // Every flush plans and compiles its groups first (`begin_compile_batch`).
                    debug_assert!(false, "internal error: fused kernel missing at submission");
                    let mut result = Ok(());
                    for node in group.nodes.iter_mut() {
                        if let Err(err) = submit_node(ctx, node) {
                            result = Err(err);
                            break;
                        }
                    }
                    result
                }
            },
        };
        // Dropping the nodes releases their `Arc<DeviceBuffer>` handles after the kernels have
        // been queued on the HIP stream (R215).
        group.nodes.clear();
        self.recycle_group(group);
        result
    }

    /// Plans the marked pointwise groups (§21.4) and starts an off-lock compilation batch when a
    /// fused kernel is missing (or, in tests, a `TestJit` node needs compiling). Returns
    /// `(batch_id, ticket, jobs)`; `None` when every marked group can be submitted now, with the
    /// plans kept in the groups for `submit_group`.
    fn begin_compile_batch(
        &mut self,
        marked: &[bool],
        external_reads: AccessView<'_>,
    ) -> Option<(u64, Arc<WaitTicket>, Vec<CompileJob>)> {
        let mut jobs: Vec<CompileJob> = Vec::new();
        let kernels = &self.fused_kernels;
        for (idx, &m) in marked.iter().enumerate() {
            if !m {
                continue;
            }
            let group = &mut self.groups[idx];
            #[cfg(test)]
            if group.needs_compile() {
                for (n_idx, node) in group.nodes.iter().enumerate() {
                    if let NodePayload::TestJit(tj) = &node.payload
                        && tj.compiled.is_none()
                    {
                        jobs.push(CompileJob::Test {
                            group_id: group.id,
                            node_index: n_idx,
                            compile: Arc::clone(&tj.compile),
                        });
                    }
                }
            }
            if group.kind.is_fused() && group.nodes.len() >= 2 && group.plan.is_none() {
                let plan = plan_group(group, |n| stored_outside(n, external_reads));
                // Every kernel of the plan (a split reduction has two) that isn't loaded yet.
                let wanted = match &plan {
                    Plan::Fused(p) => [Some((&p.signature, POINTWISE_KERNEL_NAME)), None],
                    Plan::Reduce(p) => [
                        Some((&p.signature, REDUCE_KERNEL_NAME)),
                        p.combine_signature
                            .as_ref()
                            .map(|c| (c, REDUCE_COMBINE_KERNEL_NAME)),
                    ],
                    _ => [None, None],
                };
                for (signature, name) in wanted.into_iter().flatten() {
                    if kernels.contains_key(signature)
                        || jobs.iter().any(|j| j.signature() == Some(&**signature))
                    {
                        continue;
                    }
                    let source = match &plan {
                        Plan::Fused(p) => p.source(),
                        Plan::Reduce(p) => p.source(),
                        _ => unreachable!("a plan without kernels"),
                    };
                    jobs.push(CompileJob::Fused {
                        signature: signature.clone(),
                        source,
                        name,
                    });
                }
                group.plan = Some(plan);
            }
        }
        if jobs.is_empty() {
            return None;
        }
        self.stats.signature_misses +=
            jobs.iter().filter(|j| j.signature().is_some()).count() as u64;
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
    fn finish_compile_batch(
        &mut self,
        ctx: &Context,
        batch_id: u64,
        ticket: &Arc<WaitTicket>,
        outcome: Result<Vec<Compiled>, Failure>,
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

        for item in compiled {
            match item {
                Compiled::Fused(signature, kernel) => {
                    self.fused_kernels.insert(signature, kernel);
                }
                #[cfg(test)]
                Compiled::Test(gid, n_idx, kernel) => {
                    if let Some(g) = self.groups.iter_mut().find(|g| g.id == gid)
                        && let Some(node) = g.nodes.get_mut(n_idx)
                        && let NodePayload::TestJit(tj) = &mut node.payload
                    {
                        tj.compiled = Some(kernel);
                    }
                }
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

    /// Sets the kind of the open groups `targets` (pointwise groups a reduction absorbs, §24.3).
    fn set_kind(&mut self, targets: &[GroupId], kind: GroupKind) {
        for g in self.groups.iter_mut().filter(|g| targets.contains(&g.id)) {
            g.kind = kind;
        }
    }

    /// Merges the open groups `targets` (which include `first`, the oldest) into `first` and
    /// appends `node` (§21.3): the node consumes each of them and may join each one.
    fn merge_into(&mut self, first: GroupId, targets: &[GroupId], node: IrNode) {
        if targets.len() > 1 {
            let mut others = Vec::with_capacity(targets.len() - 1);
            let mut i = 0;
            while i < self.groups.len() {
                let id = self.groups[i].id;
                if id != first && targets.contains(&id) {
                    others.push(self.groups.remove(i));
                } else {
                    i += 1;
                }
            }
            self.stats.groups_merged += others.len() as u64;
            let base = self
                .groups
                .iter_mut()
                .find(|g| g.id == first)
                .expect("merge target");
            for other in others {
                base.absorb(other);
            }
        }
        let base = self
            .groups
            .iter_mut()
            .find(|g| g.id == first)
            .expect("merge target");
        base.push(node);
    }

    /// Records concat node `node` with the groups producing its parts (`(group, part)`,
    /// [`concat_sources`]): their nodes move to the concat's domain, computing in their part's
    /// elements only, and join the concat in group `first` (§21.5).
    fn absorb_parts(
        &mut self,
        first: GroupId,
        sources: &InlineVec<(GroupId, u8), 4>,
        node: IrNode,
    ) {
        let c = node
            .pw
            .as_ref()
            .and_then(|p| p.concat.clone())
            .expect("concat node");
        let kind = GroupKind::Pointwise(c.domain);
        let mut parts = Vec::with_capacity(c.parts as usize);
        let mut i = 0;
        while i < self.groups.len() {
            let id = self.groups[i].id;
            match sources.iter().find(|&&(g, _)| g == id) {
                Some(&(_, j)) if id != first => {
                    parts.push((self.groups.remove(i), j));
                }
                Some(&(_, j)) => {
                    place_group(&mut self.groups[i], &c, j, kind);
                    i += 1;
                }
                None => i += 1,
            }
        }
        self.stats.groups_merged += parts.len() as u64;
        self.stats.concat_parts_absorbed += sources.iter().count() as u64;
        let base = self
            .groups
            .iter_mut()
            .find(|g| g.id == first)
            .expect("merge target");
        for (mut g, j) in parts {
            place_group(&mut g, &c, j, kind);
            base.absorb(g);
        }
        base.push(node);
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

/// Whether `node`'s output is needed after its group: held by user code or autograd, or read by
/// the request that closes the group (R215).
fn stored_outside(node: &IrNode, external_reads: AccessView<'_>) -> bool {
    node.outputs
        .iter()
        .any(|o| o.is_externally_live() || external_reads.any(|r| o.overlaps_access(r)))
}

/// Submits one node through its precompiled kernel (or, in tests, its `TestJit` closure).
/// Borrowed, not moved: a node is over a kilobyte, and the group drops its nodes (and their
/// buffer handles, R215) after all of them have been queued.
fn submit_node(ctx: &Context, node: &mut IrNode) -> Result<(), Failure> {
    match &mut node.payload {
        NodePayload::Fusible(op) => submit_fusible(ctx, op),
        #[cfg(test)]
        NodePayload::TestJit(tj) => {
            let kernel = tj.compiled.take().flatten();
            let submit = std::mem::replace(&mut tj.submit, Box::new(|_, _| Ok(())));
            submit(ctx, kernel.as_deref())
        }
    }
}

/// Work for the off-lock compiler.
enum CompileJob {
    /// A fused kernel: its plan signature and generated source (§21.4).
    Fused {
        signature: Box<[u8]>,
        source: String,
        /// The kernel's symbol.
        name: &'static str,
    },
    #[cfg(test)]
    Test {
        group_id: GroupId,
        node_index: usize,
        compile: super::ir::TestJitCompileFn,
    },
}

impl CompileJob {
    fn signature(&self) -> Option<&[u8]> {
        match self {
            CompileJob::Fused { signature, .. } => Some(signature),
            #[cfg(test)]
            CompileJob::Test { .. } => None,
        }
    }
}

enum Compiled {
    Fused(Box<[u8]>, Arc<JitKernel>),
    #[cfg(test)]
    Test(GroupId, usize, Option<Arc<JitKernel>>),
}

/// Compiles (or loads from the disk cache) one fused kernel for `device`, off `RocmExec`.
fn compile_fused(device: u32, source: String, name: &str) -> Result<Arc<JitKernel>, Failure> {
    let arch = super::try_properties(device)?.arch;
    let spec = KernelSpec {
        arch,
        source,
        kernel_name: name.to_string(),
        name_expr: None,
        options: Vec::new(),
    };
    let key = spec.key(hiprtc_version()?);
    KernelCache::global()
        .get_or_compile(device, &spec, key, default_cache_dir())
        .map(|(kernel, _)| kernel)
}

fn run_compile_job(device: u32, job: CompileJob) -> Result<Compiled, Failure> {
    match job {
        CompileJob::Fused {
            signature,
            source,
            name,
        } => compile_fused(device, source, name).map(|k| Compiled::Fused(signature, k)),
        #[cfg(test)]
        CompileJob::Test {
            group_id,
            node_index,
            compile,
        } => compile().map(|k| Compiled::Test(group_id, node_index, k)),
    }
}

fn compiler_panicked() -> Failure {
    Failure {
        status: ffi::HMR_INTERNAL_ERROR,
        message: "JIT compiler thread panicked".to_string(),
        deferred: true,
    }
}

/// Runs a batch of compile jobs, in parallel when there are several (§5.3).
fn run_compile_jobs(device: u32, jobs: Vec<CompileJob>) -> Result<Vec<Compiled>, Failure> {
    if jobs.len() == 1 {
        let job = jobs.into_iter().next().unwrap();
        return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_compile_job(device, job)
        })) {
            Ok(Ok(c)) => Ok(vec![c]),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(compiler_panicked()),
        };
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|job| scope.spawn(move || run_compile_job(device, job)))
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
                        first_err = Some(compiler_panicked());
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

/// Forgets what the host knew of the values in the buffers of `writes`, before the work that
/// writes them (which may record what it writes, see `ValueRange`).
fn forget_values(writes: &[BufferAccess]) {
    for w in writes {
        w.buf.set_values(ValueRange::UNKNOWN);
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
    pw: Option<PwInfo>,
    bumps: &[(&Storage, usize)],
) -> Result<(), Failure> {
    record_node(
        device,
        NodePayload::Fusible(op),
        reads,
        writes,
        outputs,
        pw,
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
        None,
        bumps,
    )
}

/// Node `n`'s layouts as seen in the open group `g` (§21.3, §24.3), `None` when its kind and
/// domain don't let it join: a pointwise node joins a pointwise group of its domain, and a
/// reduction group at element level (over the full domain) or at row level (over the kept
/// dimensions, its layouts lifted; not with a softmax); a reduction absorbs a pointwise group
/// over its full domain as its prologue, or joins a reduction group of the same shape (not a
/// softmax).
fn join_view<'a>(g: &Group, n: &'a IrNode) -> Option<Cow<'a, PwInfo>> {
    let pw = n.pw.as_ref()?;
    match (g.kind, pw.red.as_deref()) {
        (GroupKind::Single, _) => None,
        (GroupKind::Pointwise(d), None) => (pw.domain == d).then_some(Cow::Borrowed(pw)),
        (GroupKind::Pointwise(d), Some(r)) => (r.shape.full == d).then_some(Cow::Borrowed(pw)),
        (GroupKind::Reduction(s), Some(r)) => {
            (r.shape == s && shares(&s)).then_some(Cow::Borrowed(pw))
        }
        (GroupKind::Reduction(_), None) if is_triangle(n) => None,
        (GroupKind::Reduction(s), None) if pw.domain == s.full => Some(Cow::Borrowed(pw)),
        (GroupKind::Reduction(s), None) if pw.domain == s.kept() && !s.softmax => {
            Some(Cow::Owned(pw.lifted(&s)))
        }
        (GroupKind::Reduction(_), None) => None,
    }
}

/// Whether a reduction group of shape `s` may hold several reductions (§24.3 rule 4): their
/// folds share the passes over the elements, also in a split plan, where none depends on
/// another (`reduction_rules`).
fn shares(s: &RedShape) -> bool {
    !s.softmax
}

/// The reductions in group `g`.
fn reductions(g: &Group) -> usize {
    let reduces = |n: &&IrNode| n.pw.as_ref().is_some_and(|p| p.red.is_some());
    g.nodes.iter().filter(reduces).count()
}

/// Whether node `n` writes what group `g` or `n` itself reads or what `g` writes.
fn writes_over(g: &Group, n: &IrNode) -> bool {
    n.writes.iter().any(|w| {
        let wr = w.range();
        g.reads
            .iter()
            .chain(g.writes.iter())
            .any(|x| x.overlaps(wr))
            || n.reads.iter().any(|r| r.range().overlaps(wr))
    })
}

/// Whether pointwise group `g` may become (part of) a reduction group (§24.3): no concat or
/// triangle, and no node writing what the group already read or wrote, since a reduction group
/// evaluates its element-level nodes in more than one pass (the last one stores).
fn reducible(g: &Group) -> bool {
    !g.has_concat()
        && g.nodes.iter().enumerate().all(|(i, n)| {
            n.place.is_none()
                && !is_triangle(n)
                && !n.writes.iter().any(|w| {
                    let wr = w.range();
                    n.reads.iter().any(|r| r.range().overlaps(wr))
                        || g.nodes[..i].iter().any(|e| {
                            e.reads
                                .iter()
                                .chain(e.writes.iter())
                                .any(|x| x.range().overlaps(wr))
                        })
                })
        })
}

/// Whether a reduction may join group `g` or absorb it as its prologue as far as speed goes
/// (§27, R253): not when `g` computes something costly per element, which the reduction's folds
/// and the pass that stores would evaluate again. Row-level nodes are evaluated once.
fn can_reduce_over(g: &Group) -> bool {
    let per_element = |n: &&IrNode| n.pw.as_ref().is_some_and(|p| !p.row);
    !g.nodes.iter().filter(per_element).any(is_costly)
}

/// The rules a node joining reduction group `g` with layouts `view` must also meet (§24.3): no
/// in-place write, and in a group whose reductions split, no element-level node or reduction
/// reading a row-level value (that would need every chunk folded first).
fn reduction_rules(g: &Group, n: &IrNode, view: &PwInfo) -> bool {
    let GroupKind::Reduction(s) = g.kind else {
        return true;
    };
    if writes_over(g, n) {
        return false;
    }
    if s.split && !view.row {
        let reads_row = g.nodes.iter().any(|gn| {
            gn.pw.as_ref().is_some_and(|p| {
                (p.row || p.red.is_some())
                    && (0..MAX_PW_INPUTS).any(|k| view.input(k) == Some(&p.out))
            })
        });
        if reads_row {
            return false;
        }
    }
    true
}

/// Whether an elementwise node with layouts `view` should join reduction group `g` as far as
/// speed goes (`review/M5.md` §39). Not if it
/// - brings a new external input to a softmax, laid out like the node's result (or broadcast):
///   the softmax makes two passes over its lines, and the node is better off in one kernel with
///   what follows it and can't join the softmax, such as the sum of `log_probs * target`, which
///   reads both in memory order. An input in another order is read by lines more cheaply;
/// - widens an element in a group whose reductions split: a reduction of the wider values (the
///   log-softmax or norm that backward goes through next) can't join it, and so would read them
///   back from memory, where they take twice the space, instead of converting them itself.
fn worth_joining(groups: &[Group], g: &Group, view: &PwInfo) -> bool {
    let GroupKind::Reduction(s) = g.kind else {
        return true;
    };
    if s.softmax {
        let in_order = |x: &PwLayout| {
            x.strides
                .iter()
                .zip(&view.out.strides)
                .all(|(&a, &b)| a == b || a == 0)
        };
        return new_inputs(view, groups, &[], g.id) == 0
            || !(0..MAX_PW_INPUTS).all(|k| view.input(k).is_none_or(in_order));
    }
    let widens = view.input(1).is_none()
        && view
            .input(0)
            .is_some_and(|x| elem_bytes(x.dtype) < elem_bytes(view.out.dtype));
    !(s.split && !view.row && widens)
}

/// Whether node `n`, with layouts `pw` in the open group `g` ([`join_view`]), may join it
/// (§21.3, rules 3–5): every read of something `g` wrote has the exact layout of each such
/// write (the value comes from a register of the same thread); every write overlapping an
/// access of `g` has that access's exact layout (in place, element by element).
fn can_join(g: &Group, n: &IrNode, pw: &PwInfo) -> bool {
    // A concat joins only by absorbing the groups of its parts (`concat_sources`).
    if pw.concat.is_some() {
        return false;
    }
    // A node absorbed into a concat's group computes only in its part's elements, so nothing
    // else may take its value from a register or overwrite what it reads (§21.5).
    for gn in g.nodes.iter().filter(|gn| gn.place.is_some()) {
        let hit_read = n
            .reads
            .iter()
            .any(|r| gn.writes.iter().any(|w| w.range().overlaps(r.range())));
        let hit_write = n.writes.iter().any(|w| {
            gn.reads
                .iter()
                .chain(gn.writes.iter())
                .any(|x| x.range().overlaps(w.range()))
        });
        if hit_read || hit_write {
            return false;
        }
    }
    for (k, r) in n.reads.iter().enumerate() {
        let rr = r.range();
        if !g.writes.iter().any(|w| w.overlaps(rr)) {
            continue;
        }
        let Some(layout) = pw.input(k) else {
            return false;
        };
        for gn in &g.nodes {
            let Some(gp) = gn.pw.as_ref() else {
                return false;
            };
            if gn.writes.iter().any(|w| w.range().overlaps(rr)) && gp.out != *layout {
                return false;
            }
        }
    }
    for w in n.writes.iter() {
        let wr = w.range();
        if !g.reads.iter().any(|r| r.overlaps(wr)) && !g.writes.iter().any(|x| x.overlaps(wr)) {
            continue;
        }
        for gn in &g.nodes {
            let Some(gp) = gn.pw.as_ref() else {
                return false;
            };
            for (k, r) in gn.reads.iter().enumerate() {
                if r.range().overlaps(wr) && gp.input(k) != Some(&pw.out) {
                    return false;
                }
            }
            if gn.writes.iter().any(|x| x.range().overlaps(wr)) && gp.out != pw.out {
                return false;
            }
        }
    }
    true
}

/// The distinct inputs of a node with layouts `pw` that would be new external inputs of the
/// group made of the groups `chosen` and `extra` and the node (§21.3 rule 6, R244): written by
/// none of their nodes over the whole domain and read by none of them from outside. The node
/// is not a concat, so it reads every input in every element (no part).
fn new_inputs(pw: &PwInfo, groups: &[Group], chosen: &[GroupId], extra: GroupId) -> usize {
    let members = || {
        groups
            .iter()
            .filter(move |g| g.id == extra || chosen.contains(&g.id))
    };
    (0..super::fusion::MAX_PW_INPUTS)
        .filter(|&k| {
            let Some(l) = pw.input(k) else {
                return false;
            };
            (0..k).all(|e| pw.input(e) != Some(l))
                && !members().any(|g| {
                    g.ext.contains(&(*l, None))
                        || g.nodes.iter().any(|gn| {
                            gn.place.is_none() && gn.pw.as_ref().is_some_and(|p| p.out == *l)
                        })
                })
        })
        .count()
}

/// Whether a node with layouts `pw` updates a single element in place (`count += 1`).
fn updates_one_element(pw: &PwInfo) -> bool {
    pw.domain.ndim == 0
        && pw.concat.is_none()
        && pw.red.is_none()
        && (0..super::fusion::MAX_PW_INPUTS).any(|k| pw.input(k) == Some(&pw.out))
}

/// Whether group `g` takes node `n` although they have nothing in common: both update single
/// elements in place, as the counters of a model's batch norms (`review/M5.md` §33.2 F). One
/// dispatch then updates up to [`MAX_FUSED_INPUTS`] of them. Nothing else joins an unrelated
/// group: each combination of nodes compiles a kernel, and those of counters are few.
fn joins_counters(g: &Group, n: &IrNode) -> bool {
    let counter = |n: &IrNode| n.pw.as_ref().is_some_and(updates_one_element);
    counter(n) && g.nodes.iter().all(counter)
}

/// Up to this many open groups merge into one at a node that consumes all of them.
const MAX_MERGE_TARGETS: usize = MAX_OPEN_GROUPS_PER_THREAD;

/// Moves the nodes of `g` (the producer of part `j` of concat `c`) into the concat's domain.
fn place_group(g: &mut Group, c: &ConcatInfo, j: u8, kind: GroupKind) {
    for n in &mut g.nodes {
        let pw = n.pw.as_ref().expect("pointwise node without layouts");
        n.pw = Some(pw.placed(c, j as usize));
        n.place = Some(j);
    }
    for (l, at) in &mut g.ext {
        debug_assert!(at.is_none());
        *l = c.place_layout(j as usize, l);
        *at = Some(j);
    }
    g.kind = kind;
}

/// The open pointwise groups of thread `tid` a concat node `n` absorbs (§21.5): for part `j`,
/// the group whose domain is the part's and whose last writer of the part has exactly the
/// part's layout, which has no concat or absorbed nodes itself, serves no other part, and
/// touches neither the other parts nor the output. Returns `(group, part)` pairs.
fn concat_sources(groups: &[Group], tid: ThreadId, n: &IrNode) -> InlineVec<(GroupId, u8), 4> {
    let mut out = InlineVec::new();
    let Some(pw) = n.pw.as_ref() else {
        return out;
    };
    let Some(c) = pw.concat.as_deref() else {
        return out;
    };
    let mut nodes_total = 1usize;
    // An upper bound of the merged group's external inputs: every part, plus each absorbed
    // group's own (placed, they stay distinct), so it never exceeds the limit (R244).
    let mut ext_total = c.parts as usize;
    for j in 0..c.parts as usize {
        let (Some(read), Some(layout)) = (n.reads.iter().nth(j), pw.input(j)) else {
            continue;
        };
        let r = read.range();
        let found = groups.iter().rev().find(|g| {
            g.owner == tid
                && g.state == GroupState::Open
                && g.kind == GroupKind::Pointwise(c.part_domains[j])
                && g.writes.iter().any(|w| w.overlaps(r))
                && !out.iter().any(|&(id, _)| id == g.id)
                && g.nodes.iter().all(|gn| {
                    gn.place.is_none()
                        && !is_triangle(gn)
                        && gn.pw.as_ref().is_some_and(|p| {
                            p.concat.is_none()
                                && (!gn.writes.iter().any(|w| w.range().overlaps(r))
                                    || c.place_layout(j, &p.out) == *layout)
                        })
                })
                && n.reads
                    .iter()
                    .enumerate()
                    .all(|(i, other)| i == j || !g.writes.iter().any(|w| w.overlaps(other.range())))
                && n.writes.iter().all(|w| {
                    !g.reads
                        .iter()
                        .chain(g.writes.iter())
                        .any(|x| x.overlaps(w.range()))
                })
                && nodes_total + g.nodes.len() <= MAX_GROUP_NODES
                && ext_total + g.ext.len() <= MAX_FUSED_INPUTS
        });
        if let Some(g) = found {
            nodes_total += g.nodes.len();
            ext_total += g.ext.len();
            out.push((g.id, j as u8));
        }
    }
    out
}

#[track_caller]
fn record_node(
    device: u32,
    payload: NodePayload,
    reads: InlineVec<BufferAccess, 4>,
    writes: InlineVec<BufferAccess, 2>,
    outputs: InlineVec<OutputSlot, 2>,
    pw: Option<PwInfo>,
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

    let mut node = Some(IrNode {
        id: NodeId(0),
        payload,
        reads,
        writes,
        outputs,
        pw,
        place: None,
    });
    // A P1 node with layouts joins or starts a pointwise group, a fusible reduction a reduction
    // group; every other node is single.
    let pointwise = jit_on
        && node
            .as_ref()
            .is_some_and(|n| n.pw.is_some() && is_pointwise(n));
    let reduction = jit_on && node.as_ref().is_some_and(is_reduction);

    loop {
        let action: Result<StepAction, Failure> = {
            let mut guard = lock_queue(ctx);
            let q = guard.queue_mut();
            if let Some(err) = device_failed_err(ctx) {
                return Err(err);
            }

            let n = node.as_ref().unwrap();
            let r_view = AccessView::Inline4(&n.reads);
            let w_view = AccessView::Inline2(&n.writes);

            // Merge targets (§21.3): this thread's open pointwise groups the node consumes and
            // may join, newest first, as many as fit in one group together.
            let mut targets = [GroupId(0); MAX_MERGE_TARGETS];
            let mut n_targets = 0usize;
            let is_concat = n.pw.as_ref().is_some_and(|p| p.concat.is_some());
            let sources = if pointwise && is_concat {
                concat_sources(&q.groups, tid, n)
            } else {
                InlineVec::new()
            };
            for &(id, _) in sources.iter() {
                targets[n_targets] = id;
                n_targets += 1;
            }
            // The shape of the reduction group the node joins or starts, and its layouts there
            // when they differ from its own (a row-level node's, lifted; §24.3).
            let mut red_shape =
                n.pw.as_ref()
                    .and_then(|p| p.red.as_ref())
                    .map(|r| r.shape)
                    .filter(|_| reduction);
            let mut lifted: Option<PwInfo> = None;
            if (pointwise && !is_concat) || reduction {
                let mut nodes_total = 1usize;
                // External inputs of the merged group, bounded from above: the targets' own plus
                // the node's new ones, so a group never has more than `MAX_FUSED_INPUTS` and its
                // plan never falls back to node-by-node submission because of which outputs are
                // still alive (R244). Counting the new ones exactly is needed only near the limit.
                let mut ext_total = 0usize;
                let n_inputs = n.pw.as_ref().map_or(0, |p| p.input_count());
                let fits = |g: &Group, view: &PwInfo, chosen: &[GroupId], nodes, ext| {
                    nodes + g.nodes.len() <= MAX_GROUP_NODES
                        && (ext + g.ext.len() + n_inputs <= MAX_FUSED_INPUTS
                            || ext + g.ext.len() + new_inputs(view, &q.groups, chosen, g.id)
                                <= MAX_FUSED_INPUTS)
                };
                let open = |g: &Group| {
                    g.owner == tid && g.state == GroupState::Open && r_view.group_produces_for(g)
                };
                // The reduction groups the node joins, newest first: the first that fits gives the
                // merged group its shape, and the others must have the same one and room for
                // their reductions (layer_norm's mean and variance of one input, which meet in
                // the scaling of the centered elements).
                let mut reductions_total = usize::from(reduction);
                for g in q.groups.iter().rev() {
                    let GroupKind::Reduction(s) = g.kind else {
                        continue;
                    };
                    let count = reductions(g);
                    let first = n_targets == 0;
                    if n_targets == MAX_MERGE_TARGETS
                        || !open(g)
                        || reductions_total + count > MAX_REDUCTIONS
                        || !(first || (red_shape == Some(s) && shares(&s)))
                    {
                        continue;
                    }
                    let Some(view) = join_view(g, n) else {
                        continue;
                    };
                    if can_join(g, n, &view)
                        && reduction_rules(g, n, &view)
                        && (!reduction || can_reduce_over(g))
                        && (reduction || worth_joining(&q.groups, g, &view))
                        && fits(g, &view, &targets[..n_targets], nodes_total, ext_total)
                    {
                        targets[n_targets] = g.id;
                        n_targets += 1;
                        reductions_total += count;
                        nodes_total += g.nodes.len();
                        ext_total += g.ext.len();
                        red_shape = Some(s);
                        if let Cow::Owned(v) = view {
                            lifted = Some(v);
                        }
                    }
                }
                // Pointwise groups merge in at the node's domain; into a reduction group only
                // at its full domain (as element-level nodes) and only if reducible.
                let row_level = lifted.as_ref().is_some_and(|v| v.row);
                // A group has one concat at most (its parts decide where nodes compute).
                let mut has_concat = false;
                for g in q.groups.iter().rev() {
                    if n_targets == MAX_MERGE_TARGETS || row_level {
                        break;
                    }
                    if !matches!(g.kind, GroupKind::Pointwise(_)) || !open(g) {
                        continue;
                    }
                    let Some(view) = join_view(g, n) else {
                        continue;
                    };
                    let into_reduction = red_shape.is_some();
                    if can_join(g, n, &view)
                        && !(has_concat && g.has_concat())
                        && (!into_reduction || (reducible(g) && !writes_over(g, n)))
                        && (!reduction || can_reduce_over(g))
                        && fits(g, &view, &targets[..n_targets], nodes_total, ext_total)
                    {
                        targets[n_targets] = g.id;
                        n_targets += 1;
                        nodes_total += g.nodes.len();
                        ext_total += g.ext.len();
                        has_concat |= g.has_concat();
                    }
                }
            }
            if n_targets == 0
                && pointwise
                && let Some(pw) = n.pw.as_ref().filter(|pw| updates_one_element(pw))
            {
                let found = q.groups.iter().rev().find(|g| {
                    g.owner == tid
                        && g.state == GroupState::Open
                        && g.kind == GroupKind::Pointwise(pw.domain)
                        && joins_counters(g, n)
                        && can_join(g, n, pw)
                        && g.nodes.len() < MAX_GROUP_NODES
                        && g.ext.len() + new_inputs(pw, &q.groups, &[], g.id) <= MAX_FUSED_INPUTS
                });
                if let Some(g) = found {
                    targets[0] = g.id;
                    n_targets = 1;
                }
            }
            let targets = &targets[..n_targets];

            let mut marked = MarkSet::new(q.groups.len());
            {
                let ms = marked.as_mut_slice();
                for (idx, g) in q.groups.iter().enumerate() {
                    if targets.contains(&g.id) {
                        continue;
                    }
                    if r_view.group_conflicts(w_view, g) {
                        ms[idx] = true;
                    }
                }
            }

            // Rule 3 (R225/R230): per-thread open-group cap when starting a new open group.
            if jit_on && targets.is_empty() {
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
            } else if let Some((batch_id, ticket, jobs)) =
                q.begin_compile_batch(marked.as_slice(), r_view)
            {
                Ok(StepAction::Compile(batch_id, ticket, jobs))
            } else {
                q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                // The node is large: change it in place and move it once, into its group.
                let n = node.as_mut().unwrap();
                n.update_values();
                if !jit_on && let NodePayload::Fusible(ref op) = n.payload {
                    if let Err(err) = submit_fusible(ctx, op) {
                        return Err(q.fail_device(ctx, err));
                    }
                    apply_bumps(bumps);
                    take_and_apply_pending_bump();
                    #[cfg(debug_assertions)]
                    q.debug_assert_isolated(None);
                } else {
                    n.id = q.alloc_node_id();
                    apply_bumps(bumps);
                    take_and_apply_pending_bump();
                    #[cfg_attr(not(debug_assertions), allow(unused_variables))]
                    let touched = if !jit_on {
                        let gid = q.alloc_group_id();
                        let g = q.make_group(gid, tid, GroupKind::Single, node.take().unwrap());
                        if let Err(err) = q.submit_group(ctx, g, AccessView::Slice(&[])) {
                            return Err(q.fail_device(ctx, err));
                        }
                        None
                    } else if is_concat && let Some(&first) = targets.iter().min() {
                        q.absorb_parts(first, &sources, node.take().unwrap());
                        Some(first)
                    } else if let Some(&first) = targets.iter().min() {
                        if let Some(view) = lifted.take() {
                            n.pw = Some(view);
                        }
                        if let Some(shape) = red_shape {
                            q.set_kind(targets, GroupKind::Reduction(shape));
                        }
                        q.merge_into(first, targets, node.take().unwrap());
                        Some(first)
                    } else {
                        let kind = match (&n.pw, pointwise, red_shape) {
                            (_, _, Some(shape)) => GroupKind::Reduction(shape),
                            (Some(pw), true, None) => GroupKind::Pointwise(pw.domain),
                            _ => GroupKind::Single,
                        };
                        let gid = q.alloc_group_id();
                        let g = q.make_group(gid, tid, kind, node.take().unwrap());
                        q.groups.push(g);
                        None
                    };
                    #[cfg(debug_assertions)]
                    q.debug_assert_isolated(touched);
                }
                Ok(StepAction::Done)
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(device, jobs);
                let r_view = AccessView::Inline4(&node.as_ref().unwrap().reads);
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
            } else if let Some((batch_id, ticket, jobs)) =
                q.begin_compile_batch(marked.as_slice(), r_view)
            {
                Ok(StepAction::Compile(batch_id, ticket, jobs))
            } else {
                q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                forget_values(writes);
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
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(device, jobs);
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
            } else if let Some((batch_id, ticket, jobs)) =
                q.begin_compile_batch(marked.as_slice(), r_view)
            {
                Ok(StepAction::Compile(batch_id, ticket, jobs))
            } else {
                q.submit_marked_precompiled(ctx, marked.as_slice(), r_view)?;
                forget_values(writes);
                let f = op.take().unwrap();
                out = Some(f(ctx)?);
                Ok(StepAction::Done)
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(device, jobs);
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
            } else if let Some((batch_id, ticket, jobs)) =
                q.begin_compile_batch(marked.as_slice(), AccessView::Slice(&[]))
            {
                Ok(StepAction::Compile(batch_id, ticket, jobs))
            } else {
                q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                    .map(|()| StepAction::Done)
            }
        };

        match action? {
            StepAction::Wait(ticket) => {
                ticket.wait();
                continue;
            }
            StepAction::Compile(batch_id, ticket, jobs) => {
                let outcome = run_compile_jobs(device, jobs);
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
            } else if let Some((batch_id, ticket, jobs)) =
                q.begin_compile_batch(marked.as_slice(), AccessView::Slice(&[]))
            {
                Ok(StepAction::Compile(batch_id, ticket, jobs))
            } else {
                q.submit_marked_precompiled(ctx, marked.as_slice(), AccessView::Slice(&[]))
                    .map(|()| StepAction::Done)
            }
        };

        match action {
            Ok(StepAction::Wait(ticket)) => {
                ticket.wait();
                continue;
            }
            Ok(StepAction::Compile(batch_id, ticket, jobs)) => {
                let outcome = run_compile_jobs(device, jobs);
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
            kind: GroupKind::Single,
            nodes: Vec::new(),
            ext: Vec::new(),
            plan: None,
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
            pw: None,
            place: None,
        };
        let mut q = DeviceQueue::new();
        let mut g = Group::new(
            GroupId(1),
            std::thread::current().id(),
            GroupKind::Single,
            node,
        );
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
            pw: None,
            place: None,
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
            pw: None,
            place: None,
        };
        let r1 = range(&t1);
        let r2 = range(&t2);
        let mut g1 = Group::new(
            GroupId(1),
            std::thread::current().id(),
            GroupKind::Single,
            n1,
        );
        g1.writes.push(r1);
        let mut g2 = Group::new(
            GroupId(2),
            std::thread::current().id(),
            GroupKind::Single,
            n2,
        );
        g2.writes.push(r2);

        let mut q = DeviceQueue::new();
        // Push out of GroupId order to verify `finish_compile_batch` restores GroupId order.
        q.groups.push(g2);
        q.groups.push(g1);
        assert!(!q.groups[1].needs_compile());
        assert!(q.groups[0].needs_compile());

        let marked = [true, true];
        let (batch_id, ticket, jobs) = q
            .begin_compile_batch(&marked, AccessView::Slice(&[]))
            .expect("batch started");
        assert_eq!(jobs.len(), 1);
        assert_eq!(q.open_group_count(), 0);
        // Waiters touching only G1 (index 1) must still see the batch's WaitTicket.
        assert!(q.first_compiling_ticket(&[false, true]).is_some());

        let compiled = run_compile_jobs(0, jobs);
        q.finish_compile_batch(ctx, batch_id, &ticket, compiled, AccessView::Slice(&[]))
            .unwrap();
        assert_eq!(*order.lock().unwrap(), vec![1, 2]);
        assert_eq!(q.total_group_count(), 0);
        assert!(q.active_batches.is_empty());
    }
}
