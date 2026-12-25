//! Lazy IR data structures for the ROCm execution queue (M5 step 2).
//!
//! Designed to avoid heap allocations on the common recording path (≤ 4 read operands, ≤ 2 write
//! operands, ≤ 4 merged dimensions per operand) so the lazy layer stays within its ≤ 0.5 µs/op
//! host overhead budget.

use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, Weak};
use std::thread::ThreadId;

use super::context::Context;
use super::copy::{MAX_DIMS, buffer_arc};
use super::ffi;
use super::fusion::{Domain, Plan, PwInfo, PwLayout, RedShape};
use super::memory::{BufferId, DeviceBuffer, ValueRange};
use crate::backend::Fused;
use crate::ops::{BinaryOp, ReduceOp, UnaryOp};
use crate::storage::Storage;
use crate::tensor::TensorData;

#[cfg(test)]
use super::Failure;
#[cfg(test)]
use super::jit::JitKernel;

/// Monotonic node identifier within a device queue.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) struct NodeId(pub(crate) u64);

/// Monotonic group identifier within a device queue.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) struct GroupId(pub(crate) u64);

/// Stack-inline vector backed by `[Option<T>; N]` (zero `unsafe`, zero heap allocation while
/// `len <= N`; niche-optimized for types containing `Arc` or `NonNull`).
pub(crate) struct InlineVec<T, const N: usize> {
    len: usize,
    inline: [Option<T>; N],
    overflow: Vec<T>,
}

impl<T: fmt::Debug, const N: usize> fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T, const N: usize> Default for InlineVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> InlineVec<T, N> {
    pub(crate) fn new() -> Self {
        InlineVec {
            len: 0,
            inline: std::array::from_fn(|_| None),
            overflow: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, value: T) {
        if self.len < N {
            self.inline[self.len] = Some(value);
            self.len += 1;
        } else {
            self.overflow.push(value);
            self.len += 1;
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        let inline_n = self.len.min(N);
        self.inline[..inline_n]
            .iter()
            .filter_map(Option::as_ref)
            .chain(self.overflow.iter())
    }
}

/// Lightweight `Copy` byte-range key for fast group-level hazard checks without cloning `Arc`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AccessRange {
    pub(crate) id: BufferId,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl AccessRange {
    #[inline]
    pub(crate) fn overlaps(self, other: AccessRange) -> bool {
        self.id == other.id && self.start < other.end && other.start < self.end
    }
}

/// A read or write byte range within a specific `DeviceBuffer` allocation.
///
/// Holding `Arc<DeviceBuffer>` keeps the caching-allocator block alive until the node's group is
/// submitted to the HIP stream (R215), without incrementing `Arc<Storage>`'s strong count (R236).
#[derive(Clone, Debug)]
pub(crate) struct BufferAccess {
    pub(crate) id: BufferId,
    pub(crate) start: usize,
    pub(crate) end: usize,
    /// Owns the `DeviceBuffer` block until the enclosing group submits (R215).
    #[allow(dead_code)]
    pub(crate) buf: Arc<DeviceBuffer>,
}

fn byte_range(data: &TensorData) -> (usize, usize) {
    let numel = data.layout.num_elements();
    if numel == 0 {
        return (0, 0);
    }
    let elem = data.dtype.size_in_bytes();
    let start = data.layout.offset * elem;
    let end = if data.layout.is_contiguous() {
        start + numel * elem
    } else {
        let mut max_elem = data.layout.offset;
        for (&size, &stride) in data.layout.shape.iter().zip(data.layout.strides.iter()) {
            max_elem += (size - 1) * stride;
        }
        (max_elem + 1) * elem
    };
    (start, end)
}

impl BufferAccess {
    /// Builds an access covering the exact byte range of a contiguous tensor or the conservative
    /// `[min_byte, max_byte)` hull of a strided view.
    #[track_caller]
    pub(crate) fn from_tensor(kernel: &str, data: &TensorData) -> Self {
        let buf = buffer_arc(kernel, data);
        let id = buf.id();
        let (start, end) = byte_range(data);
        BufferAccess {
            id,
            start,
            end,
            buf,
        }
    }

    /// Lightweight range view (no `Arc` clone) for group-level conflict checks.
    #[inline]
    pub(crate) fn range(&self) -> AccessRange {
        AccessRange {
            id: self.id,
            start: self.start,
            end: self.end,
        }
    }
}

/// Metadata for one output buffer produced by a node, used at group closure to decide whether the
/// result must be written back to device memory (R215). The owning `Arc<DeviceBuffer>` lives in
/// the node's `writes` list.
#[derive(Clone, Debug)]
pub(crate) struct OutputSlot {
    pub(crate) id: BufferId,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) storage: Weak<Storage>,
}

impl OutputSlot {
    #[track_caller]
    pub(crate) fn from_tensor(kernel: &str, data: &TensorData) -> Self {
        let buf = super::copy::buffer(kernel, data);
        let id = buf.id();
        let (start, end) = byte_range(data);
        OutputSlot {
            id,
            start,
            end,
            storage: Arc::downgrade(&data.storage),
        }
    }

    /// Whether user code or autograd still holds an `Arc<Storage>` for this output.
    pub(crate) fn is_externally_live(&self) -> bool {
        self.storage.strong_count() > 0
    }

    pub(crate) fn overlaps_access(&self, acc: &BufferAccess) -> bool {
        self.id == acc.id && self.start < acc.end && acc.start < self.end
    }
}

/// Compact tensor descriptor stored inline in fusible IR nodes (zero heap allocation for ≤ 4
/// merged dimensions) and materialized into `ffi::hmr_tensor_desc` on the stack right before
/// invoking a precompiled kernel.
#[derive(Clone, Debug)]
pub(crate) struct CompactDesc {
    data: *mut c_void,
    offset: i64,
    dtype: i32,
    ndim: u8,
    sizes: [i64; 4],
    strides: [i64; 4],
    extra: Option<Box<[(i64, i64)]>>,
}

// SAFETY: `data` is a raw GPU device pointer kept alive by the enclosing node's `BufferAccess`
// `Arc<DeviceBuffer>` handles; no Rust reference to device memory is ever formed.
unsafe impl Send for CompactDesc {}
// SAFETY: see above.
unsafe impl Sync for CompactDesc {}

impl CompactDesc {
    pub(crate) fn from_ffi(d: &ffi::hmr_tensor_desc) -> Self {
        let ndim = d.ndim as usize;
        debug_assert!(ndim <= MAX_DIMS);
        let mut sizes = [0i64; 4];
        let mut strides = [0i64; 4];
        let inline_n = ndim.min(4);
        sizes[..inline_n].copy_from_slice(&d.sizes[..inline_n]);
        strides[..inline_n].copy_from_slice(&d.strides[..inline_n]);
        let extra = if ndim > 4 {
            let v: Vec<(i64, i64)> = (4..ndim).map(|i| (d.sizes[i], d.strides[i])).collect();
            Some(v.into_boxed_slice())
        } else {
            None
        };
        CompactDesc {
            data: d.data,
            offset: d.offset,
            dtype: d.dtype,
            ndim: ndim as u8,
            sizes,
            strides,
            extra,
        }
    }

    pub(crate) fn to_ffi(&self) -> ffi::hmr_tensor_desc {
        // SAFETY: all-zero bytes are a valid `hmr_tensor_desc`.
        let mut out: ffi::hmr_tensor_desc = unsafe { std::mem::zeroed() };
        out.data = self.data;
        out.offset = self.offset;
        out.dtype = self.dtype;
        out.ndim = self.ndim as i32;
        let ndim = self.ndim as usize;
        let inline_n = ndim.min(4);
        out.sizes[..inline_n].copy_from_slice(&self.sizes[..inline_n]);
        out.strides[..inline_n].copy_from_slice(&self.strides[..inline_n]);
        if let Some(extra) = &self.extra {
            for (i, &(sz, st)) in extra.iter().enumerate() {
                out.sizes[4 + i] = sz;
                out.strides[4 + i] = st;
            }
        }
        out
    }

    /// The device address of the tensor's first element.
    fn element_ptr(&self) -> *const c_void {
        let bytes = self.offset as usize * super::fusion::elem_bytes(self.dtype) as usize;
        self.data.cast::<u8>().wrapping_add(bytes).cast()
    }

    #[allow(dead_code)]
    pub(crate) fn dtype_code(&self) -> i32 {
        self.dtype
    }
}

/// One part of a `concat` node submitted alone: the copy into the output's slice, or a device
/// memcpy (`(to, from, bytes)`) when both are flat and of one dtype, as `copy` decides it.
#[derive(Debug)]
pub(crate) struct ConcatPart {
    pub(crate) dst: CompactDesc,
    pub(crate) src: CompactDesc,
    pub(crate) memcpy: Option<(usize, usize, usize)>,
}

/// Fusible primitive operations (step 2 submits precompiled kernels; steps 3–5 fuse them).
#[derive(Debug)]
#[allow(dead_code)] // Semantic `op` tags are consumed by step 3's fused kernel codegen.
pub(crate) enum FusibleOp {
    Unary {
        op: UnaryOp,
        op_code: i32,
        out: CompactDesc,
        src: CompactDesc,
    },
    Binary {
        op: BinaryOp,
        op_code: i32,
        out: CompactDesc,
        a: CompactDesc,
        b: CompactDesc,
    },
    BinaryConstant {
        op: BinaryOp,
        op_code: i32,
        out: CompactDesc,
        a: CompactDesc,
        bits: u64,
        constant_first: bool,
    },
    BinaryScalar {
        op: BinaryOp,
        op_code: i32,
        out: CompactDesc,
        a: CompactDesc,
        scalar: f64,
        scalar_first: bool,
    },
    Fused {
        op: Fused,
        op_code: i32,
        out: CompactDesc,
        a: CompactDesc,
        b: CompactDesc,
        c: Option<CompactDesc>,
        coefficient: f64,
        small: i32,
    },
    Where {
        out: CompactDesc,
        cond: CompactDesc,
        x: CompactDesc,
        y: CompactDesc,
    },
    WhereConstant {
        out: CompactDesc,
        cond: CompactDesc,
        x_desc: Option<CompactDesc>,
        x_bits: u64,
        y_desc: Option<CompactDesc>,
        y_bits: u64,
    },
    Triangle {
        out: CompactDesc,
        src: CompactDesc,
        diagonal: i64,
        upper: bool,
        /// The sizes of the last two dimensions (the fused kernel's row and column).
        matrix: [i64; 2],
    },
    Fill {
        dst: CompactDesc,
        bits: u64,
    },
    CopyCast {
        dst: CompactDesc,
        src: CompactDesc,
        /// Whether `dst` is its whole buffer, which then holds the values of `src` only.
        whole: bool,
    },
    /// `concat` of up to four parts (§21.5); alone, one copy per part as before. Boxed: the
    /// parts are five times the size of any other variant, and every node is moved several
    /// times on the recording path.
    Concat {
        parts: Box<InlineVec<ConcatPart, 4>>,
    },
    /// `out = x * alpha + beta` computed in opmath and rounded to `x`'s dtype, with one `alpha`
    /// and `beta` (contiguous, in opmath) per index of dimension 1: a batch norm's output. One
    /// node, so that no intermediate result has a buffer; a fused kernel computes it with the
    /// conversions, the product and the sum it stands for (`fusion::expand`).
    ChannelAffine {
        out: CompactDesc,
        x: CompactDesc,
        alpha: CompactDesc,
        beta: CompactDesc,
        channels: i64,
    },
    Reduce {
        op: ReduceOp,
        op_code: i32,
        out: CompactDesc,
        src_kept: CompactDesc,
        src_red: CompactDesc,
        ws: Option<Arc<DeviceBuffer>>,
        ws_bytes: i64,
    },
    Var {
        out: CompactDesc,
        src_kept: CompactDesc,
        src_red: CompactDesc,
        correction: f64,
        take_sqrt: bool,
        ws: Option<Arc<DeviceBuffer>>,
        ws_bytes: i64,
    },
    ArgReduce {
        values: Option<CompactDesc>,
        indices: CompactDesc,
        src_kept: CompactDesc,
        src_red: CompactDesc,
        is_max: bool,
        ws: Option<Arc<DeviceBuffer>>,
        ws_bytes: i64,
    },
    Softmax {
        out_rows: CompactDesc,
        src_rows: CompactDesc,
        n: i64,
        out_stride: i64,
        src_stride: i64,
        log: bool,
        ws: Option<Arc<DeviceBuffer>>,
        ws_bytes: i64,
    },
}

#[cfg(test)]
pub(crate) type TestJitCompileFn =
    Arc<dyn Fn() -> Result<Option<Arc<JitKernel>>, Failure> + Send + Sync>;

#[cfg(test)]
pub(crate) type TestJitSubmitFn =
    Box<dyn FnOnce(&Context, Option<&JitKernel>) -> Result<(), Failure> + Send>;

/// Controllable test-only JIT node for exercising off-lock compilation, re-check on lock
/// re-entry, cancellation on device failure, and thread-exit teardown in step 2 (R224/R229/R231).
#[cfg(test)]
pub(crate) struct TestJitNode {
    pub(crate) compile: TestJitCompileFn,
    pub(crate) submit: TestJitSubmitFn,
    pub(crate) compiled: Option<Option<Arc<JitKernel>>>,
}

#[cfg(test)]
impl fmt::Debug for TestJitNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TestJitNode")
            .field("compiled", &self.compiled.is_some())
            .finish()
    }
}

/// Payload of a queued IR node.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Keep `Fusible` unboxed on the hot path; `TestJit` is test-only.
pub(crate) enum NodePayload {
    Fusible(FusibleOp),
    #[cfg(test)]
    TestJit(TestJitNode),
}

/// One recorded node in a device queue's open/sealed group.
#[derive(Debug)]
pub(crate) struct IrNode {
    pub(crate) id: NodeId,
    pub(crate) payload: NodePayload,
    pub(crate) reads: InlineVec<BufferAccess, 4>,
    pub(crate) writes: InlineVec<BufferAccess, 2>,
    pub(crate) outputs: InlineVec<OutputSlot, 2>,
    /// Logical layouts of a P1 elementwise node or a fusible reduction, `None` for every other
    /// node and with fusion off (M5 step 3, §21.3; step 4, §24.3): `reads[k]` is the access of
    /// input `k`, `writes[0]` of the output.
    pub(crate) pw: Option<PwInfo>,
    /// The part of its group's concat this node computes (absorbed with its group, §21.5).
    pub(crate) place: Option<u8>,
}

impl IrNode {
    /// Updates what the host knows of the values in the buffers the node writes (`ValueRange`),
    /// when it is recorded: a copy passes on the range of its source, other nodes leave values
    /// unknown.
    pub(crate) fn update_values(&self) {
        let known = match &self.payload {
            NodePayload::Fusible(FusibleOp::CopyCast {
                dst, whole: true, ..
            }) => {
                let src = self.reads.iter().next().expect("a copy's source");
                src.buf.values().converted(dst.dtype)
            }
            _ => ValueRange::UNKNOWN,
        };
        for w in self.writes.iter() {
            w.buf.set_values(known);
        }
    }

    #[allow(dead_code)] // Exercised by `TestJit` in tests and wired to fusion codegen in step 3.
    pub(crate) fn needs_compile(&self) -> bool {
        match &self.payload {
            NodePayload::Fusible(_) => false,
            #[cfg(test)]
            NodePayload::TestJit(t) => t.compiled.is_none(),
        }
    }
}

/// Lifecycle state of a group in the device queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // `Compiling` is used by `TestJit` and step 3's off-lock compiler.
pub(crate) enum GroupState {
    /// Still accepting compatible nodes from `owner`.
    Open,
    /// Sealed and compiling off `RocmExec` as part of batch `u64` (all marked groups in the batch
    /// share this state so they wait, cancel, and commit atomically in `GroupId` order; R239).
    Compiling(u64),
}

/// What a group can hold (M5 step 3, §21.3).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupKind {
    /// One node that no other node joins (reductions, opaque-like fusible nodes, fusion off).
    Single,
    /// P1 elementwise nodes over one domain, submitted as one fused kernel.
    Pointwise(Domain),
    /// Reductions (or one softmax) over one shape with elementwise nodes over its full domain
    /// (element level) or its kept dimensions (row level, layouts lifted), submitted as one
    /// fused kernel (two for a split plan; §24.3).
    Reduction(RedShape),
}

impl GroupKind {
    /// Whether the group's nodes carry layouts and are planned as one fused kernel.
    pub(crate) fn is_fused(self) -> bool {
        !matches!(self, GroupKind::Single)
    }
}

/// A group of nodes recorded by one thread (`owner`). Groups of different threads never merge
/// (R216).
#[derive(Debug)]
pub(crate) struct Group {
    pub(crate) id: GroupId,
    pub(crate) owner: ThreadId,
    pub(crate) state: GroupState,
    pub(crate) kind: GroupKind,
    pub(crate) nodes: Vec<IrNode>,
    /// The group's external inputs (pointwise groups; §21.3 rule 6): distinct `(layout, concat
    /// part reading it)` pairs that no earlier node of the same part wrote, keyed as the plan
    /// keys its input slots, so a plan never has more of them than its group (R244).
    pub(crate) ext: Vec<(PwLayout, Option<u8>)>,
    /// The submission plan, made when the group is sealed for submission (§21.4).
    pub(crate) plan: Option<Plan>,
    /// Union of read byte ranges of nodes in this group (no `Arc` clones; `IrNode` owns buffers).
    pub(crate) reads: Vec<AccessRange>,
    /// Union of write byte ranges of nodes in this group (no `Arc` clones; `IrNode` owns buffers).
    pub(crate) writes: Vec<AccessRange>,
}

impl Group {
    #[inline(always)]
    pub(crate) fn new(id: GroupId, owner: ThreadId, kind: GroupKind, first: IrNode) -> Self {
        let mut g = Group {
            id,
            owner,
            state: GroupState::Open,
            kind,
            nodes: Vec::with_capacity(4),
            ext: Vec::new(),
            plan: None,
            reads: Vec::with_capacity(4),
            writes: Vec::with_capacity(2),
        };
        g.push(first);
        g
    }

    /// Re-initializes a recycled `Group`, keeping its `Vec` heap capacities intact.
    #[inline(always)]
    pub(crate) fn reset_with(
        &mut self,
        id: GroupId,
        owner: ThreadId,
        kind: GroupKind,
        first: IrNode,
    ) {
        self.id = id;
        self.owner = owner;
        self.state = GroupState::Open;
        self.kind = kind;
        self.nodes.clear();
        self.ext.clear();
        self.plan = None;
        self.reads.clear();
        self.writes.clear();
        self.push(first);
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, node: IrNode) {
        for r in node.reads.iter() {
            self.reads.push(r.range());
        }
        for w in node.writes.iter() {
            self.writes.push(w.range());
        }
        if let (true, Some(pw)) = (self.kind.is_fused(), &node.pw) {
            let concat = pw.concat.is_some();
            for k in 0..super::fusion::MAX_PW_INPUTS {
                let Some(l) = pw.input(k) else { continue };
                // A concat reads input `k` in part `k`'s elements (as `fusion::plan_group`).
                let key = (*l, if concat { Some(k as u8) } else { node.place });
                let written = self
                    .nodes
                    .iter()
                    .any(|n| n.place == key.1 && n.pw.as_ref().is_some_and(|p| p.out == *l));
                if !written && !self.ext.contains(&key) {
                    self.ext.push(key);
                }
            }
        }
        self.nodes.push(node);
    }

    /// Whether a node of the group is a concat (a group has one at most, §21.5).
    pub(crate) fn has_concat(&self) -> bool {
        self.nodes
            .iter()
            .any(|n| n.pw.as_ref().is_some_and(|p| p.concat.is_some()))
    }

    /// Appends the nodes of `other` (another open pointwise group of the same thread and domain,
    /// conflict-free with `self`), keeping program order (§21.3, merging groups).
    pub(crate) fn absorb(&mut self, mut other: Group) {
        debug_assert_eq!(self.kind, other.kind);
        debug_assert!(!(self.has_concat() && other.has_concat()));
        debug_assert_eq!(self.owner, other.owner);
        self.reads.append(&mut other.reads);
        self.writes.append(&mut other.writes);
        for l in other.ext.drain(..) {
            if !self.ext.contains(&l) {
                self.ext.push(l);
            }
        }
        self.nodes.append(&mut other.nodes);
        self.nodes.sort_by_key(|n| n.id);
    }

    /// Whether `self` has a read-after-write, write-after-read, or write-after-write hazard with
    /// an operation that reads `reads` and writes `writes`.
    pub(crate) fn conflicts_with(&self, reads: &[AccessRange], writes: &[AccessRange]) -> bool {
        // RAW: incoming reads what `self` wrote.
        for &r in reads {
            if self.writes.iter().any(|w| w.overlaps(r)) {
                return true;
            }
        }
        // WAR / WAW: incoming writes what `self` read or wrote.
        for &w in writes {
            if self.reads.iter().any(|r| r.overlaps(w))
                || self.writes.iter().any(|gw| gw.overlaps(w))
            {
                return true;
            }
        }
        false
    }

    /// Whether any node in `self` requires off-lock JIT compilation.
    #[allow(dead_code)] // Exercised by `TestJit` in tests and wired to fusion codegen in step 3.
    pub(crate) fn needs_compile(&self) -> bool {
        self.nodes.iter().any(IrNode::needs_compile)
    }
}

/// Submits a single `FusibleOp` via its precompiled C kernel inside `RocmExec`.
pub(super) fn submit_fusible(ctx: &Context, op: &FusibleOp) -> Result<(), super::Failure> {
    let raw = ctx.raw();
    let status = match op {
        FusibleOp::Unary {
            op_code, out, src, ..
        } => {
            let o = out.to_ffi();
            let s = src.to_ffi();
            // SAFETY: descriptors reference live `Arc<DeviceBuffer>`s held by the enclosing node.
            unsafe { ffi::hmr_unary(raw, *op_code, &o, &s) }
        }
        FusibleOp::Binary {
            op_code, out, a, b, ..
        } => {
            let o = out.to_ffi();
            let ad = a.to_ffi();
            let bd = b.to_ffi();
            // SAFETY: see above.
            unsafe { ffi::hmr_binary(raw, *op_code, &o, &ad, &bd) }
        }
        FusibleOp::BinaryConstant {
            op_code,
            out,
            a,
            bits,
            constant_first,
            ..
        } => {
            let o = out.to_ffi();
            let ad = a.to_ffi();
            // SAFETY: see above.
            unsafe {
                ffi::hmr_binary_constant(raw, *op_code, &o, &ad, *bits, i32::from(*constant_first))
            }
        }
        FusibleOp::BinaryScalar {
            op_code,
            out,
            a,
            scalar,
            scalar_first,
            ..
        } => {
            let o = out.to_ffi();
            let ad = a.to_ffi();
            // SAFETY: see above.
            unsafe {
                ffi::hmr_binary_scalar(raw, *op_code, &o, &ad, *scalar, i32::from(*scalar_first))
            }
        }
        FusibleOp::Fused {
            op_code,
            out,
            a,
            b,
            c,
            coefficient,
            small,
            ..
        } => {
            let o = out.to_ffi();
            let ad = a.to_ffi();
            let bd = b.to_ffi();
            let cd = c.as_ref().map(CompactDesc::to_ffi);
            let c_ptr = cd.as_ref().map_or(std::ptr::null(), |d| d as *const _);
            // SAFETY: see above.
            unsafe { ffi::hmr_fused(raw, *op_code, &o, &ad, &bd, c_ptr, *coefficient, *small) }
        }
        FusibleOp::Where { out, cond, x, y } => {
            let o = out.to_ffi();
            let cd = cond.to_ffi();
            let xd = x.to_ffi();
            let yd = y.to_ffi();
            // SAFETY: see above.
            unsafe { ffi::hmr_where(raw, &o, &cd, &xd, &yd) }
        }
        FusibleOp::WhereConstant {
            out,
            cond,
            x_desc,
            x_bits,
            y_desc,
            y_bits,
        } => {
            let o = out.to_ffi();
            let cd = cond.to_ffi();
            let xd = x_desc.as_ref().map(CompactDesc::to_ffi);
            let yd = y_desc.as_ref().map(CompactDesc::to_ffi);
            let xp = xd.as_ref().map_or(std::ptr::null(), |d| d as *const _);
            let yp = yd.as_ref().map_or(std::ptr::null(), |d| d as *const _);
            // SAFETY: see above.
            unsafe { ffi::hmr_where_constant(raw, &o, &cd, xp, *x_bits, yp, *y_bits) }
        }
        FusibleOp::Triangle {
            out,
            src,
            diagonal,
            upper,
            ..
        } => {
            let o = out.to_ffi();
            let s = src.to_ffi();
            // SAFETY: see above.
            unsafe { ffi::hmr_triangle(raw, &o, &s, *diagonal, i32::from(*upper)) }
        }
        FusibleOp::Fill { dst, bits } => {
            let d = dst.to_ffi();
            // SAFETY: see above.
            unsafe { ffi::hmr_fill(raw, &d, *bits) }
        }
        FusibleOp::CopyCast { dst, src, .. } => {
            let d = dst.to_ffi();
            let s = src.to_ffi();
            // SAFETY: see above.
            unsafe { ffi::hmr_copy(raw, &d, &s) }
        }
        FusibleOp::Concat { parts } => {
            for part in parts.iter() {
                if let Some((to, from, n)) = part.memcpy {
                    ctx.copy_device(to as *mut u8, from as *const u8, n)?;
                    continue;
                }
                let d = part.dst.to_ffi();
                let s = part.src.to_ffi();
                // SAFETY: see above.
                super::call(unsafe { ffi::hmr_copy(raw, &d, &s) })?;
            }
            ffi::HMR_OK
        }
        FusibleOp::ChannelAffine {
            out,
            x,
            alpha,
            beta,
            channels,
        } => {
            let o = out.to_ffi();
            let xd = x.to_ffi();
            let (a, b) = (alpha.element_ptr(), beta.element_ptr());
            // SAFETY: see above; `alpha` and `beta` hold `channels` contiguous opmath elements.
            unsafe { ffi::hmr_batch_norm_apply(raw, &o, &xd, a, b, *channels) }
        }
        FusibleOp::Reduce {
            op_code,
            out,
            src_kept,
            src_red,
            ws,
            ws_bytes,
            ..
        } => {
            let o = out.to_ffi();
            let sk = src_kept.to_ffi();
            let sr = src_red.to_ffi();
            let wp = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr().cast());
            // SAFETY: see above.
            unsafe { ffi::hmr_reduce(raw, *op_code, &o, &sk, &sr, wp, *ws_bytes) }
        }
        FusibleOp::Var {
            out,
            src_kept,
            src_red,
            correction,
            take_sqrt,
            ws,
            ws_bytes,
        } => {
            let o = out.to_ffi();
            let sk = src_kept.to_ffi();
            let sr = src_red.to_ffi();
            let wp = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr().cast());
            // SAFETY: see above.
            unsafe {
                ffi::hmr_var(
                    raw,
                    &o,
                    &sk,
                    &sr,
                    *correction,
                    i32::from(*take_sqrt),
                    wp,
                    *ws_bytes,
                )
            }
        }
        FusibleOp::ArgReduce {
            values,
            indices,
            src_kept,
            src_red,
            is_max,
            ws,
            ws_bytes,
        } => {
            let vd = values.as_ref().map(CompactDesc::to_ffi);
            let vp = vd.as_ref().map_or(std::ptr::null(), |d| d as *const _);
            let id = indices.to_ffi();
            let sk = src_kept.to_ffi();
            let sr = src_red.to_ffi();
            let wp = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr().cast());
            // SAFETY: see above.
            unsafe {
                ffi::hmr_arg_reduce(raw, vp, &id, &sk, &sr, i32::from(*is_max), wp, *ws_bytes)
            }
        }
        FusibleOp::Softmax {
            out_rows,
            src_rows,
            n,
            out_stride,
            src_stride,
            log,
            ws,
            ws_bytes,
        } => {
            let o = out_rows.to_ffi();
            let s = src_rows.to_ffi();
            let wp = ws.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr().cast());
            // SAFETY: see above.
            unsafe {
                ffi::hmr_softmax(
                    raw,
                    &o,
                    &s,
                    *n,
                    *out_stride,
                    *src_stride,
                    i32::from(*log),
                    wp,
                    *ws_bytes,
                )
            }
        }
    };
    super::call(status)
}
