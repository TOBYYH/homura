//! P3 reduction fusion (M5 step 4, `review/M5.md` §24.4): the plan of a closed reduction group
//! (SSA operands over two levels, stores, dead nodes, the kept and reduced dimensions merged
//! jointly over every tensor), its signature, the hipRTC source of its kernel and the arguments
//! of a launch.
//!
//! One kernel folds every output of the group: `kThreads / G` outputs per block, `G` lanes per
//! output, the outputs of a tile in order, as `reduce_kernel` of `csrc/reduce.hpp` does. Each
//! reduction folds in the order of the plan the precompiled kernel would use for its own source
//! (`fold_lane` with the same `G` and row, then `group_combine`; §24.2), with the element-level
//! nodes it reads evaluated in the fold (recomputed in each pass). Row-level nodes run in every
//! lane after the reductions they follow; element-level stores take a last pass over the
//! output's elements, row-level stores lane 0. A softmax group runs `softmax_row` with its
//! prologue in the element callback and its epilogue and stores in the output callback.
//!
//! Each pass over elements reads them apart from computing with them (`emit_reader`), so that a
//! lane issues the reads of several elements before it waits for the first (`each_element`).
//!
//! A split plan (one reduction, chunks of its range folded by separate blocks) has two kernels
//! in one source, as the precompiled `reduce_kernel` and `combine_kernel`: the first folds each
//! chunk (computing and storing the element-level nodes in the fold, the only pass over the
//! elements) into the reduction's workspace, several chunks per block when the outputs are few
//! (`block_part`); the second combines the chunks of each output in order and computes and
//! stores the row-level nodes.

use std::ffi::c_void;
use std::fmt::Write as _;

use super::{
    Arg, EMBEDDED_HEADERS, MAX_BLOCKS, MAX_FUSED_INPUTS, MAX_FUSED_STORES, MAX_PW_DIMS,
    MAX_PW_INPUTS, Op, Plan, PwLayout, RTC_GLUE, RTC_PRELUDE, RedOp, SIGNATURE_VERSION, THREADS,
    arg_expr, cast_form, classify, emit_immediates, imm_words, is_float, is_reduction, node_expr,
    plan_pointwise, reg_type, storage_type,
};
use crate::backend::rocm::context::Context;
use crate::backend::rocm::ir::{FusibleOp, Group, GroupKind, IrNode, NodePayload};
use crate::backend::rocm::jit::JitKernel;
use crate::backend::rocm::{Failure, ffi};

/// The kernel symbol of every reduction plan (a split plan's chunk folds).
pub(crate) const KERNEL_NAME: &str = "homura_fused_reduce";
/// The symbol of a split plan's second kernel, which combines the chunks of each output.
pub(crate) const COMBINE_KERNEL_NAME: &str = "homura_fused_reduce_combine";

/// `csrc/reduce_ops.hpp`, embedded after the elementwise headers.
const REDUCE_OPS: &str = include_str!("../../../../csrc/reduce_ops.hpp");

/// 64-bit words of the largest argument struct: counts, the chunks and their workspace, sizes,
/// every tensor with a pointer and strides over all its dimensions, two immediates per node.
const MAX_ARG_WORDS: usize = 6
    + MAX_PW_DIMS
    + (MAX_FUSED_INPUTS + MAX_FUSED_STORES) * (1 + MAX_PW_DIMS)
    + 2 * MAX_FUSED_STORES;
const _: () = assert!(MAX_ARG_WORDS * 8 <= 4096);

/// Marks a reduction plan's signature (a pointwise plan's second byte is 0 or 1).
const SIGNATURE_KIND: u8 = 0xFF;

/// The registers that the elements a lane reads ahead may take, and those that the elements a
/// softmax's lane keeps may take (`RedPlan::registers` for each). With more, kernels of many
/// tensors need over the 256 registers a thread has and spill to memory, which costs far more
/// than reading ahead gains. `wide-*` of `dump_reduction_sources` are plans to check them with.
const READ_AHEAD_REGISTERS: usize = 96;
const SOFTMAX_CACHE_REGISTERS: usize = 160;

/// How many elements a lane reads ahead when each takes `registers`.
fn read_ahead(registers: usize) -> usize {
    let fits = |n: &usize| n * registers <= READ_AHEAD_REGISTERS;
    [8, 4, 2].into_iter().find(fits).unwrap_or(1)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Level {
    /// One value per element of the full domain.
    Element,
    /// One value per output (row) of the group.
    Row,
}

#[derive(Clone, Copy, Debug)]
enum NodeOp {
    Pointwise(Op),
    /// A reduction of a float source of dtype `dt` into the same dtype.
    Reduce {
        op: RedOp,
        dt: i32,
    },
}

#[derive(Clone, Debug)]
struct RNode {
    op: NodeOp,
    args: [Arg; MAX_PW_INPUTS],
    nargs: u8,
    level: Level,
}

/// A tensor of the plan, its strides over the merged kept and reduced dimensions.
#[derive(Clone, Debug)]
struct RTensor {
    dtype: i32,
    ptr: u64,
    /// Every reduced stride is 0: one value per output (row level).
    row: bool,
    kept: [i64; MAX_PW_DIMS],
    red: [i64; MAX_PW_DIMS],
}

/// The nodes and element-level external inputs that some element-level values need.
struct Used {
    nodes: Vec<bool>,
    ext: Vec<bool>,
}

/// The fused kernel of a closed reduction group.
#[derive(Clone, Debug)]
pub(crate) struct RedPlan {
    softmax: bool,
    log: bool,
    /// Lanes per output.
    group: u16,
    /// A softmax's elements per lane kept in registers.
    cache: u8,
    nodes: Vec<RNode>,
    ext: Vec<RTensor>,
    /// `(plan node, tensor)`.
    stores: Vec<(u8, RTensor)>,
    kept_nd: usize,
    kept: [i64; MAX_PW_DIMS],
    red_nd: usize,
    red: [i64; MAX_PW_DIMS],
    nout: i64,
    nred: i64,
    /// Elements per fold row.
    row: i64,
    /// Chunks of the reduced range (1: no split) and elements per chunk.
    splits: i64,
    chunk: i64,
    /// Device address of the split reduction's workspace (one accumulator per output and chunk).
    partials: u64,
    /// Group node index of each plan node (diagnostics).
    sources: Vec<usize>,
    pub(crate) signature: Box<[u8]>,
    /// The signature of a split plan's second kernel.
    pub(crate) combine_signature: Option<Box<[u8]>>,
}

fn red_code(op: RedOp) -> (u8, u8) {
    match op {
        RedOp::Sum => (0, 0),
        RedOp::Mean => (1, 0),
        RedOp::Prod => (2, 0),
        RedOp::Max => (3, 0),
        RedOp::Min => (4, 0),
        RedOp::Var { take_sqrt, .. } => (5, u8::from(take_sqrt)),
        RedOp::Softmax { log } => (6, u8::from(log)),
    }
}

/// The dtype a reduction of `dt` folds in (its computation type as a dtype).
fn opmath(dt: i32) -> i32 {
    if dt == ffi::HMR_F64 {
        ffi::HMR_F64
    } else {
        ffi::HMR_F32
    }
}

/// Which part of a reduction a kernel computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pass {
    /// The whole fold (a plan without a split).
    Whole,
    /// A split plan's second kernel: the chunks combined.
    Combine,
}

/// The `csrc/reduce_ops.hpp` op folding `op` in the dtype `odt`, and its result from the
/// accumulator `ACC` (a variance: of its first fold, the sum).
fn fold_type(op: RedOp, odt: i32) -> (String, &'static str) {
    match op {
        RedOp::Sum | RedOp::Var { .. } => (format!("FloatFold<{odt}, false>"), "ACC"),
        RedOp::Mean => (format!("FloatFold<{odt}, false>"), "mean_of_sum(ACC, nred)"),
        RedOp::Prod => (format!("FloatFold<{odt}, true>"), "ACC"),
        RedOp::Max => (format!("Extreme<{odt}, true>"), "ACC.v"),
        RedOp::Min => (format!("Extreme<{odt}, false>"), "ACC.v"),
        RedOp::Softmax { .. } => unreachable!("softmax folds in softmax_row"),
    }
}

/// The fusion view of a node of a reduction group, `None` for one the kernel can't compute.
fn classify_node(node: &IrNode) -> Option<NodeOp> {
    if !is_reduction(node) {
        return classify(node).map(NodeOp::Pointwise);
    }
    let pw = node.pw.as_ref()?;
    let r = pw.red.as_deref()?;
    let dt = pw.input(0)?.dtype;
    (is_float(dt) && pw.out.dtype == dt).then_some(NodeOp::Reduce { op: r.op, dt })
}

/// Merges neighbouring dimensions of `dims` (indices into the full domain) that are contiguous
/// with each other in every layout of `all`: merged sizes, and each layout's merged strides.
fn merge(
    sizes: &[i64],
    dims: &[usize],
    all: &[PwLayout],
) -> (usize, [i64; MAX_PW_DIMS], Vec<[i64; MAX_PW_DIMS]>) {
    let mut out = [0i64; MAX_PW_DIMS];
    let mut strides = vec![[0i64; MAX_PW_DIMS]; all.len()];
    let mut n = 0usize;
    for &d in dims {
        let size = sizes[d];
        if n > 0
            && all
                .iter()
                .enumerate()
                .all(|(t, l)| l.strides[d].checked_mul(size) == Some(strides[t][n - 1]))
        {
            out[n - 1] *= size;
            for (t, l) in all.iter().enumerate() {
                strides[t][n - 1] = l.strides[d];
            }
            continue;
        }
        out[n] = size;
        for (t, l) in all.iter().enumerate() {
            strides[t][n] = l.strides[d];
        }
        n += 1;
    }
    (n, out, strides)
}

/// Plans the submission of a reduction group of two or more nodes (see `plan_group`).
#[track_caller]
pub(crate) fn plan_reduction(group: &Group, stored_outside: impl Fn(&IrNode) -> bool) -> Plan {
    let GroupKind::Reduction(shape) = group.kind else {
        return Plan::PerNode;
    };
    let nodes = &group.nodes;
    let count = nodes.len();
    let mut ops = Vec::with_capacity(count);
    for node in nodes {
        match classify_node(node) {
            Some(op) => ops.push(op),
            None => return Plan::PerNode,
        }
    }
    let pw = |i: usize| {
        nodes[i]
            .pw
            .as_ref()
            .expect("reduction group node without layouts")
    };
    let level = |i: usize| match ops[i] {
        NodeOp::Reduce {
            op: RedOp::Softmax { .. },
            ..
        } => Level::Element,
        NodeOp::Reduce { .. } => Level::Row,
        NodeOp::Pointwise(_) if pw(i).row => Level::Row,
        NodeOp::Pointwise(_) => Level::Element,
    };
    let nd = shape.full.ndim as usize;
    let reduced = |d: usize| shape.mask & (1 << d) != 0;
    let row_layout = |l: &PwLayout| (0..nd).all(|d| !reduced(d) || l.strides[d] == 0);

    // Operands: the latest earlier node that wrote the operand's exact layout, else external
    // (the join rules admit no other overlap between a read and an earlier write, and no
    // writes in place).
    #[derive(Clone, Copy)]
    enum Src {
        Node(usize),
        Ext(PwLayout),
    }
    let mut srcs: Vec<[Option<Src>; MAX_PW_INPUTS]> = Vec::with_capacity(count);
    for (i, op) in ops.iter().enumerate() {
        let mut row = [None; MAX_PW_INPUTS];
        for (k, slot) in row.iter_mut().enumerate() {
            let Some(l) = pw(i).input(k) else { continue };
            let producer = (0..i).rev().find(|&j| pw(j).out == *l);
            let src = match producer {
                Some(j) => Src::Node(j),
                None => Src::Ext(*l),
            };
            // A row-level elementwise node reads row-level values only (a reduction, whose own
            // value is row-level, reads elements).
            let row_value = match src {
                Src::Node(j) => level(j) == Level::Row,
                Src::Ext(l) => row_layout(&l),
            };
            if matches!(op, NodeOp::Pointwise(_)) && level(i) == Level::Row && !row_value {
                debug_assert!(false, "internal error: row-level node reads elements");
                return Plan::PerNode;
            }
            *slot = Some(src);
        }
        srcs.push(row);
    }

    let stored: Vec<bool> = (0..count).map(|i| stored_outside(&nodes[i])).collect();
    let mut needed = stored.clone();
    for i in (0..count).rev() {
        if !needed[i] {
            continue;
        }
        for s in srcs[i].iter().flatten() {
            if let Src::Node(j) = *s {
                needed[j] = true;
            }
        }
    }
    let live: Vec<usize> = (0..count).filter(|&i| needed[i]).collect();
    match live.len() {
        0 => return Plan::Empty,
        1 => return Plan::Single(live[0]),
        _ => {}
    }
    // Without a live reduction, elementwise work over the full domain is left (a row-level node
    // follows a reduction): one elementwise kernel, never node by node, so that the values
    // don't depend on whether an unrelated reduction is still alive (R248).
    if !live
        .iter()
        .any(|&i| matches!(ops[i], NodeOp::Reduce { .. }))
    {
        debug_assert!(live.iter().all(|&i| level(i) == Level::Element));
        return plan_pointwise(group, stored_outside);
    }
    // A split plan's chunks and workspace: its only reduction's (§24.3 rule 5).
    let (mut splits, mut chunk, mut partials) = (1, 0, 0u64);
    if shape.split {
        let mut reductions = live
            .iter()
            .filter(|&&i| matches!(ops[i], NodeOp::Reduce { .. }));
        let (Some(&r), None) = (reductions.next(), reductions.next()) else {
            debug_assert!(false, "internal error: split group with several reductions");
            return Plan::PerNode;
        };
        let info = pw(r).red.as_deref().expect("reduction layouts");
        let ws = match &nodes[r].payload {
            NodePayload::Fusible(FusibleOp::Reduce { ws: Some(ws), .. }) => ws.ptr() as u64,
            _ => {
                debug_assert!(false, "internal error: split reduction without workspace");
                return Plan::PerNode;
            }
        };
        (splits, chunk, partials) = (info.splits, info.chunk, ws);
        // Every element-level node is computed in the fold, which can't read a row value.
        let row_read = live.iter().any(|&i| {
            level(i) == Level::Element
                && srcs[i]
                    .iter()
                    .flatten()
                    .any(|s| matches!(*s, Src::Node(j) if level(j) == Level::Row))
        });
        if row_read {
            debug_assert!(
                false,
                "internal error: split group reads a row value per element"
            );
            return Plan::PerNode;
        }
    }

    let mut index = vec![u8::MAX; count];
    let mut plan_nodes = Vec::with_capacity(live.len());
    let mut ext_layouts: Vec<PwLayout> = Vec::new();
    for (p, &i) in live.iter().enumerate() {
        index[i] = p as u8;
        let mut args = [Arg::Ext(0); MAX_PW_INPUTS];
        let mut nargs = 0u8;
        for s in srcs[i].iter().flatten() {
            args[nargs as usize] = match *s {
                Src::Node(j) => Arg::Node(index[j]),
                Src::Ext(l) => {
                    let k = match ext_layouts.iter().position(|e| *e == l) {
                        Some(k) => k,
                        None => {
                            ext_layouts.push(l);
                            ext_layouts.len() - 1
                        }
                    };
                    Arg::Ext(k as u8)
                }
            };
            nargs += 1;
        }
        plan_nodes.push(RNode {
            op: ops[i],
            args,
            nargs,
            level: level(i),
        });
    }
    let store_list: Vec<(u8, PwLayout)> = live
        .iter()
        .filter(|&&i| stored[i])
        .map(|&i| (index[i], pw(i).out))
        .collect();
    if ext_layouts.len() > MAX_FUSED_INPUTS || store_list.len() > MAX_FUSED_STORES {
        return Plan::PerNode;
    }

    // The kept and the reduced dimensions, each merged where every tensor allows.
    let all: Vec<PwLayout> = ext_layouts
        .iter()
        .copied()
        .chain(store_list.iter().map(|(_, l)| *l))
        .collect();
    let sizes = &shape.full.sizes[..nd];
    let kept_dims: Vec<usize> = (0..nd).filter(|&d| !reduced(d)).collect();
    let red_dims: Vec<usize> = (0..nd).filter(|&d| reduced(d)).collect();
    let (kept_nd, kept, kept_strides) = merge(sizes, &kept_dims, &all);
    let (red_nd, red, red_strides) = merge(sizes, &red_dims, &all);
    let tensors: Vec<RTensor> = all
        .iter()
        .enumerate()
        .map(|(t, l)| RTensor {
            dtype: l.dtype,
            ptr: l.element_ptr(),
            row: red_strides[t][..red_nd].iter().all(|&s| s == 0),
            kept: kept_strides[t],
            red: red_strides[t],
        })
        .collect();
    let (ext, store_tensors) = tensors.split_at(ext_layouts.len());
    // Row-level values are stored once per output (their strides along the reduced dimensions
    // are 0), element-level ones element by element, also into a tensor that the group reads
    // broadcast along the reduced dimensions (`try_copy_for`: the same value every time).
    let stores: Vec<(u8, RTensor)> = store_list
        .iter()
        .zip(store_tensors)
        .map(|((p, _), t)| {
            let row = plan_nodes[*p as usize].level == Level::Row;
            debug_assert!(t.row || !row, "internal error: row-level store of elements");
            (*p, RTensor { row, ..t.clone() })
        })
        .collect();
    let softmax = live.iter().any(|&i| {
        matches!(
            ops[i],
            NodeOp::Reduce {
                op: RedOp::Softmax { .. },
                ..
            }
        )
    });
    let (log, cache) = live
        .iter()
        .find_map(|&i| {
            let r = pw(i).red.as_deref()?;
            match r.op {
                RedOp::Softmax { log } => Some((log, r.cache)),
                _ => None,
            }
        })
        .unwrap_or((false, 0));
    let mut plan = RedPlan {
        softmax,
        log,
        group: shape.group,
        cache,
        nodes: plan_nodes,
        ext: ext.to_vec(),
        stores,
        kept_nd,
        kept,
        red_nd,
        red,
        nout: kept[..kept_nd].iter().product(),
        nred: red[..red_nd].iter().product(),
        row: shape.row,
        splits,
        chunk,
        partials,
        sources: live,
        signature: Box::new([]),
        combine_signature: None,
    };
    plan.signature = plan.encode_signature();
    if splits > 1 {
        let mut c = plan.signature.to_vec();
        c.push(0xC0);
        plan.combine_signature = Some(c.into_boxed_slice());
    }
    Plan::Reduce(Box::new(plan))
}

impl RedPlan {
    /// Group nodes the kernel computes.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn encode_signature(&self) -> Box<[u8]> {
        let mut s = Vec::with_capacity(
            12 + 2 * self.ext.len() + 3 * self.stores.len() + 10 * self.nodes.len(),
        );
        s.extend_from_slice(&[
            SIGNATURE_VERSION,
            SIGNATURE_KIND,
            u8::from(self.softmax),
            u8::from(self.log),
            self.group.trailing_zeros() as u8,
            self.cache,
            self.kept_nd as u8,
            self.red_nd as u8,
            self.ext.len() as u8,
            self.stores.len() as u8,
            self.nodes.len() as u8,
            match (self.splits, self.chunks_per_block()) {
                (1, _) => 0,
                (_, 1) => 1,
                _ => 2,
            },
        ]);
        for t in &self.ext {
            s.extend_from_slice(&[t.dtype as u8, u8::from(t.row)]);
        }
        for (p, t) in &self.stores {
            s.extend_from_slice(&[*p, t.dtype as u8, u8::from(t.row)]);
        }
        for n in &self.nodes {
            match n.op {
                NodeOp::Pointwise(op) => s.extend_from_slice(&[
                    op.kind as u8,
                    op.code as u8,
                    op.dt_in as u8,
                    op.dt_out as u8,
                    op.flag,
                ]),
                NodeOp::Reduce { op, dt } => {
                    let (code, flag) = red_code(op);
                    s.extend_from_slice(&[0x80, code, dt as u8, dt as u8, flag]);
                }
            }
            s.push(u8::from(n.level == Level::Row));
            s.push(n.nargs);
            for a in &n.args[..n.nargs as usize] {
                s.push(match *a {
                    Arg::Node(p) => p,
                    Arg::Ext(k) => 0x80 | k,
                });
            }
        }
        s.into_boxed_slice()
    }

    /// One line for `HOMURA_FUSION_LOG=1`.
    pub(crate) fn describe(&self) -> String {
        let mut s = String::new();
        for (p, n) in self.nodes.iter().enumerate() {
            let sep = if p == 0 { "" } else { "," };
            let lv = if n.level == Level::Row { "r" } else { "" };
            let _ = match n.op {
                NodeOp::Pointwise(op) => write!(s, "{sep}{lv}{:?}#{}", op.kind, op.code),
                NodeOp::Reduce { op, .. } => write!(s, "{sep}{lv}{op:?}"),
            };
        }
        let _ = write!(
            s,
            " ext={} stores={} kept={} red={} G={} splits={} group_nodes={:?}",
            self.ext.len(),
            self.stores.len(),
            self.kept_nd,
            self.red_nd,
            self.group,
            self.splits,
            self.sources
        );
        s
    }

    /// Immediate words of plan node `n`.
    fn imm(&self, n: &RNode) -> Vec<u64> {
        match n.op {
            NodeOp::Pointwise(op) => op.imm[..imm_words(op.kind)].to_vec(),
            NodeOp::Reduce {
                op: RedOp::Var { correction, .. },
                ..
            } => {
                // `hmr_var`'s divisor: the count less the correction, at least 0.
                let divisor = (self.nred as f64 - correction).max(0.0);
                vec![divisor.to_bits()]
            }
            NodeOp::Reduce { .. } => Vec::new(),
        }
    }

    /// The words of the kernel's argument struct, in the order `source` reads them.
    fn arguments(&self) -> Vec<u64> {
        let mut w = Vec::with_capacity(64);
        w.push(self.nout as u64);
        w.push(self.nred as u64);
        w.push(self.row as u64);
        w.push(self.splits as u64);
        w.push(self.chunk as u64);
        w.push(self.partials);
        for &s in self.kept[..self.kept_nd]
            .iter()
            .chain(&self.red[..self.red_nd])
        {
            w.push(s as u64);
        }
        for t in self.ext.iter().chain(self.stores.iter().map(|(_, t)| t)) {
            w.push(t.ptr);
            for &s in &t.kept[..self.kept_nd] {
                w.push(s as u64);
            }
            if !t.row {
                for &s in &t.red[..self.red_nd] {
                    w.push(s as u64);
                }
            }
        }
        for n in &self.nodes {
            w.extend(self.imm(n));
        }
        debug_assert!(w.len() <= MAX_ARG_WORDS);
        w
    }

    /// The chunks one block of a split plan's first kernel folds (`chunks_per_block` of
    /// `csrc/reduce_ops.hpp`, which the kernel uses).
    fn chunks_per_block(&self) -> i64 {
        let per_block = i64::from(THREADS) / i64::from(self.group);
        if 2 * self.nout <= per_block {
            per_block / self.nout
        } else {
            1
        }
    }

    /// Launches the kernel (and a split plan's combine kernel after it) on `ctx`'s stream
    /// (inside `RocmExec`).
    pub(crate) fn launch(
        &self,
        ctx: &Context,
        kernel: &JitKernel,
        combine: Option<&JitKernel>,
    ) -> Result<(), Failure> {
        let mut words = self.arguments();
        let per_block = i64::from(THREADS) / i64::from(self.group);
        let tiles = (self.nout + per_block - 1) / per_block;
        let blocks = tiles.clamp(1, MAX_BLOCKS) as u32;
        let mut args = [words.as_mut_ptr().cast::<c_void>()];
        let chunks = match self.splits {
            1 => 1,
            n => (n + self.chunks_per_block() - 1) / self.chunks_per_block(),
        };
        let grid = [blocks, chunks as u32, 1];
        // SAFETY: `words` is the argument struct `source` declares (one array of 64-bit words);
        // every pointer in it addresses a buffer the group's nodes keep alive until the kernel
        // is queued (the workspace too, sized by `hmr_reduce_plan` for these chunks), and every
        // element the kernel touches lies inside its tensor's layout.
        unsafe { kernel.launch(ctx, grid, [THREADS, 1, 1], 0, &mut args)? };
        if self.splits > 1 {
            let combine = combine.expect("combine kernel of a split plan");
            let threads = i64::from(THREADS);
            let blocks = ((self.nout + threads - 1) / threads).clamp(1, MAX_BLOCKS) as u32;
            // SAFETY: as above; the second kernel reads the same arguments.
            unsafe { combine.launch(ctx, [blocks, 1, 1], [THREADS, 1, 1], 0, &mut args)? };
        }
        Ok(())
    }

    /// The self-contained hipRTC source of this plan's kernel; a function of the signature only.
    pub(crate) fn source(&self) -> String {
        let mut s = String::with_capacity(64 * 1024);
        s.push_str(RTC_PRELUDE);
        let headers = EMBEDDED_HEADERS
            .iter()
            .copied()
            .chain([("reduce_ops.hpp", REDUCE_OPS)]);
        for (name, text) in headers {
            let _ = writeln!(s, "// ---- {name}");
            for line in text.lines() {
                if !line.starts_with("#pragma once") {
                    s.push_str(line);
                    s.push('\n');
                }
            }
        }
        s.push_str(RTC_GLUE);
        self.emit_kernel(&mut s);
        s
    }

    /// The name of tensor `t` (external inputs first, then stores): `p{k}` or `q{k}`.
    fn tensor_name(&self, t: usize) -> String {
        if t < self.ext.len() {
            format!("p{t}")
        } else {
            format!("q{}", t - self.ext.len())
        }
    }

    fn tensor(&self, t: usize) -> &RTensor {
        if t < self.ext.len() {
            &self.ext[t]
        } else {
            &self.stores[t - self.ext.len()].1
        }
    }

    fn emit_kernel(&self, s: &mut String) {
        let nw = self.arguments().len();
        let _ = writeln!(s, "struct Args {{ unsigned long w[{nw}]; }};");
        self.emit_header(s, KERNEL_NAME);
        if self.splits > 1 {
            // The chunk of this block or, for few outputs, its chunks, as the two forms of
            // `reduce_kernel`: the launch may pad the grid along y (`pad_grid`), and a padded
            // block has no chunk and no place in the workspace.
            s.push_str(if self.chunks_per_block() > 1 {
                "  if (blockIdx.y * (long)chunks_per_block<P>(nout) >= splits) return;\n  const BlockPart part = block_part<P>(blockIdx.y, threadIdx.x / G, nout);\n  const long c = part.c;\n  const int slot = part.slot;\n  const bool used = part.used && c < splits;\n"
            } else {
                "  const long c = blockIdx.y;\n  if (c >= splits) return;\n  const int slot = threadIdx.x / G;\n  const bool used = true;\n"
            });
            s.push_str(
                "  const int lane = threadIdx.x % G;\n  const long j0 = c * chunk;\n  const long j1 = j0 + chunk < nred ? j0 + chunk : nred;\n  for (long tile = blockIdx.x; tile * P < nout; tile += gridDim.x) {\n    const long o = tile * P + slot;\n    const bool valid = used && o < nout;\n",
            );
            self.emit_output(s);
            self.emit_chunk_fold(s);
            s.push_str("  }\n}\n");
            // Each output's chunks in order, as `combine_kernel`.
            self.emit_header(s, COMBINE_KERNEL_NAME);
            s.push_str(
                "  for (long o = (long)blockIdx.x * 256 + threadIdx.x; o < nout; o += (long)gridDim.x * 256) {\n    const bool valid = true;\n",
            );
            self.emit_output(s);
            self.emit_rows(s, Pass::Combine);
            s.push_str("  }\n}\n");
            return;
        }
        s.push_str(
            "  const int lane = threadIdx.x % G;\n  const int slot = threadIdx.x / G;\n  for (long tile = blockIdx.x; tile * P < nout; tile += gridDim.x) {\n    const long o = tile * P + slot;\n    const bool valid = o < nout;\n",
        );
        self.emit_output(s);
        if self.softmax {
            self.emit_softmax(s);
        } else {
            self.emit_rows(s, Pass::Whole);
            let element_stores: Vec<usize> = self
                .stores
                .iter()
                .filter(|(_, t)| !t.row)
                .map(|(p, _)| *p as usize)
                .collect();
            if !element_stores.is_empty() {
                let used = self.emit_reader(s, "store", &element_stores, &[]);
                s.push_str("    auto store = [&](const In_store &in, long jj) {\n");
                self.emit_inputs(s, "      ", &used);
                self.emit_chain(s, "      ", &used);
                self.emit_stores(s, "      ", false);
                let ahead = read_ahead(self.registers(&used, true));
                let _ = writeln!(
                    s,
                    "    }};\n    if (valid) each_element<G, {ahead}>(lane, nred, read_store, store);"
                );
            }
            if self.stores.iter().any(|(_, t)| t.row) {
                s.push_str("    if (lane == 0 && valid) {\n");
                self.emit_stores(s, "      ", true);
                s.push_str("    }\n");
            }
        }
        s.push_str("  }\n}\n");
    }

    /// The signature of kernel `name` and its arguments, unpacked.
    fn emit_header(&self, s: &mut String, name: &str) {
        let (knd, rnd) = (self.kept_nd, self.red_nd);
        let nw = self.arguments().len();
        let _ = writeln!(
            s,
            "extern \"C\" __global__ __launch_bounds__(256) void {name}(Args a) {{\n  using namespace hmr;\n  constexpr int G = {};\n  constexpr int P = 256 / G;",
            self.group
        );
        let mut w = 0usize;
        for name in ["nout", "nred", "row", "splits", "chunk"] {
            let _ = writeln!(s, "  const long {name} = (long)a.w[{w}];");
            w += 1;
        }
        let _ = writeln!(s, "  void *const partials = (void *)a.w[{w}];");
        w += 1;
        s.push_str("  [[maybe_unused]] auto row_start = [=](long q) { return q * row; };\n");
        for d in 0..knd {
            let _ = writeln!(s, "  const long ks{d} = (long)a.w[{w}];");
            w += 1;
        }
        for d in 0..rnd {
            let _ = writeln!(s, "  const long rs{d} = (long)a.w[{w}];");
            w += 1;
        }
        for t in 0..self.ext.len() + self.stores.len() {
            let (name, tensor) = (self.tensor_name(t), self.tensor(t));
            let ty = storage_type(tensor.dtype);
            let cv = if t < self.ext.len() { "const " } else { "" };
            let _ = writeln!(s, "  {cv}{ty} *{name} = ({cv}{ty} *)a.w[{w}];");
            w += 1;
            for d in 0..knd {
                let _ = writeln!(s, "  const long {name}k{d} = (long)a.w[{w}];");
                w += 1;
            }
            if !tensor.row {
                for d in 0..rnd {
                    let _ = writeln!(s, "  const long {name}r{d} = (long)a.w[{w}];");
                    w += 1;
                }
            }
        }
        for (j, n) in self.nodes.iter().enumerate() {
            match n.op {
                NodeOp::Pointwise(op) => emit_immediates(s, j, &op, w),
                NodeOp::Reduce {
                    op: RedOp::Var { .. },
                    dt,
                } => {
                    let _ = writeln!(
                        s,
                        "  const {c} kdiv{j} = static_cast<{c}>(__longlong_as_double((long long)a.w[{w}]));",
                        c = reg_type(dt)
                    );
                }
                NodeOp::Reduce { .. } => {}
            }
            w += self.imm(n).len();
        }
        debug_assert_eq!(w, nw);
    }

    /// The kept coordinates of output `o` (of output 0 when `valid` is false, which reads in
    /// bounds), each tensor's offset there and the row-level inputs.
    fn emit_output(&self, s: &mut String) {
        let knd = self.kept_nd;
        if knd > 0 {
            s.push_str("    long ko = valid ? o : 0;\n");
            for d in (1..knd).rev() {
                let _ = writeln!(s, "    const long kc{d} = ko % ks{d};\n    ko /= ks{d};");
            }
            s.push_str("    const long kc0 = ko;\n");
        }
        for t in 0..self.ext.len() + self.stores.len() {
            let name = self.tensor_name(t);
            let terms: Vec<String> = (0..knd).map(|d| format!("kc{d} * {name}k{d}")).collect();
            let base = if terms.is_empty() {
                "0".to_string()
            } else {
                terms.join(" + ")
            };
            let _ = writeln!(s, "    const long b{name} = {base};");
        }
        for (k, t) in self.ext.iter().enumerate() {
            if t.row {
                let _ = writeln!(
                    s,
                    "    const {} x{k} = g_reg<{}>(p{k}[bp{k}]);",
                    reg_type(t.dtype),
                    t.dtype
                );
            }
        }
    }

    /// The expression of elementwise node `j`, whose op is `op`.
    fn node_expr(&self, j: usize, op: &Op) -> String {
        let args = self.nodes[j].args;
        let node_op = |p: usize| match self.nodes[p].op {
            NodeOp::Pointwise(op) => Some(op),
            NodeOp::Reduce { .. } => None,
        };
        let operands = || self.nodes.iter().map(|m| &m.args[..m.nargs as usize]);
        let cast = cast_form(op, args[0], j, node_op, operands);
        node_expr(j, op, cast, |i| arg_expr(args[i]))
    }

    /// The reductions and the row-level nodes in program order (a split plan's combine kernel:
    /// its reduction from the chunks, then the row-level stores).
    fn emit_rows(&self, s: &mut String, pass: Pass) {
        for (j, n) in self.nodes.iter().enumerate() {
            match (n.level, n.op) {
                (Level::Element, _) => {}
                (Level::Row, NodeOp::Pointwise(op)) => {
                    let expr = self.node_expr(j, &op);
                    let _ = writeln!(s, "    const {} v{j} = {expr};", reg_type(op.dt_out));
                }
                (Level::Row, NodeOp::Reduce { op, dt }) => self.emit_reduction(s, j, op, dt, pass),
            }
        }
        if pass == Pass::Combine {
            self.emit_stores(s, "    ", true);
        }
    }

    /// A split plan's chunk kernel: the fold of chunk `c` of its reduction, computing and
    /// storing the element-level nodes as it goes, into the workspace.
    fn emit_chunk_fold(&self, s: &mut String) {
        let Some((j, op, dt)) = self.nodes.iter().enumerate().find_map(|(j, n)| match n.op {
            NodeOp::Reduce { op, dt } => Some((j, op, dt)),
            NodeOp::Pointwise(_) => None,
        }) else {
            return;
        };
        let arg = self.nodes[j].args[0];
        let (ty, _) = fold_type(op, opmath(dt));
        let element_stores: Vec<usize> = self
            .stores
            .iter()
            .filter(|(_, t)| !t.row)
            .map(|(p, _)| *p as usize)
            .collect();
        let _ = writeln!(s, "    {ty} op{j}{{}};");
        let used = self.emit_reader(s, "fold", &element_stores, &[arg]);
        s.push_str("    auto at = [&](const In_fold &in, long jj) {\n");
        self.emit_inputs(s, "      ", &used);
        self.emit_chain(s, "      ", &used);
        self.emit_stores(s, "      ", false);
        let _ = writeln!(
            s,
            "      return op{j}.load({}, o, jj);\n    }};",
            arg_expr(arg)
        );
        let ahead = read_ahead(self.registers(&used, true));
        let _ = writeln!(
            s,
            "    auto acc = valid ? fold_lane<G, {ahead}>(op{j}, row, j0, j1, lane, row_start, read_fold_at, at) : op{j}.init();\n    acc = group_combine<G>(op{j}, acc);\n    if (lane == 0 && valid) static_cast<decltype(acc) *>(partials)[c * nout + o] = acc;"
        );
    }

    /// Reduction `j` of `op` over a source of dtype `dt`, then its value `v{j}` in every lane:
    /// its folds (in `fold_lane`'s order and `group_combine`'s tree, as the precompiled kernel),
    /// or a split plan's chunks combined in order.
    fn emit_reduction(&self, s: &mut String, j: usize, op: RedOp, dt: i32, pass: Pass) {
        let n = &self.nodes[j];
        let odt = opmath(dt);
        let c = reg_type(dt);
        let name = format!("op{j}");
        let (ty, finish) = fold_type(op, odt);
        let _ = writeln!(s, "    {ty} {name}{{}};");
        if pass == Pass::Combine {
            let _ = writeln!(
                s,
                "    auto acc_{name} = combine_chunks({name}, static_cast<const {ty}::Acc *>(partials), nout, splits, o);"
            );
        } else {
            self.emit_fold(s, &name, n.args[0]);
        }
        let value = match op {
            RedOp::Var { take_sqrt, .. } => {
                // `deviations_kernel`: the sum, its mean, then the squared deviations from it.
                let dev = format!("dev{j}");
                let _ = writeln!(
                    s,
                    "    SquaredDeviations<{odt}> {dev}{{nullptr, mean_of_sum(acc_{name}, nred)}};"
                );
                self.emit_fold(s, &dev, n.args[0]);
                format!("var_value(acc_{dev}, nred, kdiv{j}, {take_sqrt})")
            }
            _ => finish.replace("ACC", &format!("acc_{name}")),
        };
        let _ = writeln!(s, "    const {c} v{j} = {value};");
    }

    /// The fold of op `name` over the whole reduced range of the operand `arg`, combined over
    /// the group into `acc_{name}`.
    fn emit_fold(&self, s: &mut String, name: &str, arg: Arg) {
        let used = self.emit_reader(s, name, &[], &[arg]);
        let _ = writeln!(
            s,
            "    auto at_{name} = [&](const In_{name} &in, long jj) {{"
        );
        self.emit_inputs(s, "      ", &used);
        self.emit_chain(s, "      ", &used);
        let _ = writeln!(
            s,
            "      return {name}.load({}, o, jj);\n    }};",
            arg_expr(arg)
        );
        let ahead = read_ahead(self.registers(&used, false));
        let _ = writeln!(
            s,
            "    auto acc_{name} = valid ? fold_lane<G, {ahead}>({name}, row, 0, nred, lane, row_start, read_{name}_at, at_{name}) : {name}.init();\n    acc_{name} = group_combine<G>({name}, acc_{name});"
        );
    }

    /// The softmax row: the prologue of its source in the element callback, the epilogue and
    /// every store in the output callback.
    fn emit_softmax(&self, s: &mut String) {
        let (j, dt) = self
            .nodes
            .iter()
            .enumerate()
            .find_map(|(j, n)| match n.op {
                NodeOp::Reduce { dt, .. } => Some((j, dt)),
                NodeOp::Pointwise(_) => None,
            })
            .expect("softmax node");
        let c = reg_type(dt);
        let arg = self.nodes[j].args[0];
        let used = self.used(&[], &[arg]);
        let stored: Vec<usize> = self.stores.iter().map(|(p, _)| *p as usize).collect();
        let used_out = self.used(&stored, &[]);
        let registers = self
            .registers(&used, false)
            .max(self.registers(&used_out, true));
        // Without the cache the row passes read and compute the elements again: the same bits.
        let cache = match usize::from(self.cache) {
            c if c * registers <= SOFTMAX_CACHE_REGISTERS => c,
            _ => 0,
        };
        let ahead = read_ahead(registers);
        let _ = writeln!(
            s,
            "    softmax_row<G, {cache}, {}, {c}, {ahead}>(valid ? row : 0, lane,\n      [&](long jj) -> {c} {{",
            self.log
        );
        self.emit_loads(s, "        ", &used);
        self.emit_chain(s, "        ", &used);
        let _ = writeln!(
            s,
            "        return {};\n      }},\n      [&](long jj, {c} y) {{\n        const {c} v{j} = y;",
            arg_expr(arg)
        );
        self.emit_loads(s, "        ", &used_out);
        self.emit_chain(s, "        ", &used_out);
        self.emit_stores(s, "        ", false);
        s.push_str("      });\n");
    }

    /// The nodes and external inputs that the element-level values of the nodes `targets` and the
    /// operands `operands` need (row-level values and a softmax's `v{j}` are already in
    /// registers).
    fn used(&self, targets: &[usize], operands: &[Arg]) -> Used {
        let mut nodes = vec![false; self.nodes.len()];
        let mut ext = vec![false; self.ext.len()];
        for &t in targets {
            nodes[t] = true;
        }
        let mut mark = |a: Arg, nodes: &mut Vec<bool>| match a {
            Arg::Node(p) => nodes[p as usize] = true,
            Arg::Ext(k) => ext[k as usize] = true,
        };
        for &a in operands {
            mark(a, &mut nodes);
        }
        for p in (0..self.nodes.len()).rev() {
            let n = &self.nodes[p];
            if !nodes[p] || n.level == Level::Row || matches!(n.op, NodeOp::Reduce { .. }) {
                continue;
            }
            for &a in &n.args[..n.nargs as usize] {
                mark(a, &mut nodes);
            }
        }
        for (used, t) in ext.iter_mut().zip(&self.ext) {
            *used &= !t.row;
        }
        Used { nodes, ext }
    }

    /// `In_{name}`, the element-level inputs of one element that `targets` and `operands` need,
    /// and `read_{name}`, which reads them: apart from the values computed from them, so that a
    /// lane reads several elements ahead (`each_element`). `read_{name}_at` is the same for
    /// `fold_lane`, whose rows start at `row_start`. Returns what the values need.
    fn emit_reader(&self, s: &mut String, name: &str, targets: &[usize], operands: &[Arg]) -> Used {
        let used = self.used(targets, operands);
        let inputs = || (0..self.ext.len()).filter(|&k| used.ext[k]);
        let _ = write!(s, "    struct In_{name} {{");
        for k in inputs() {
            let _ = write!(s, " {} x{k};", reg_type(self.ext[k].dtype));
        }
        let _ = writeln!(s, " }};\n    auto read_{name} = [&](long jj) {{");
        self.emit_loads(s, "      ", &used);
        let values: Vec<String> = inputs().map(|k| format!("x{k}")).collect();
        let _ = writeln!(
            s,
            "      return In_{name}{{{}}};\n    }};\n    auto read_{name}_at = [&](long first, long i) {{ return read_{name}(first + i); }};",
            values.join(", ")
        );
        used
    }

    /// The registers per element of a loop over the elements that needs `used` (and writes the
    /// element-level stores): its inputs and the 64-bit address of every tensor it touches.
    fn registers(&self, used: &Used, stores: bool) -> usize {
        let mut n = 0;
        for (t, _) in self.ext.iter().zip(&used.ext).filter(|(_, u)| **u) {
            n += 2 + if reg_type(t.dtype) == "float" { 1 } else { 2 };
        }
        if stores {
            n += 2 * self.stores.iter().filter(|(_, t)| !t.row).count();
        }
        n
    }

    /// The reduced coordinates of element `jj` and its element-level inputs `x{k}`.
    fn emit_loads(&self, s: &mut String, ind: &str, used: &Used) {
        self.emit_red_coords(s, ind);
        for (k, t) in self.ext.iter().enumerate() {
            if used.ext[k] {
                let _ = writeln!(
                    s,
                    "{ind}const {} x{k} = g_reg<{}>(p{k}[bp{k} + {}]);",
                    reg_type(t.dtype),
                    t.dtype,
                    self.red_offset(&format!("p{k}"))
                );
            }
        }
    }

    /// The reduced coordinates of element `jj` and its inputs `x{k}` out of what its reader
    /// returned.
    fn emit_inputs(&self, s: &mut String, ind: &str, used: &Used) {
        self.emit_red_coords(s, ind);
        for (k, t) in self.ext.iter().enumerate() {
            if used.ext[k] {
                let _ = writeln!(s, "{ind}const {} x{k} = in.x{k};", reg_type(t.dtype));
            }
        }
    }

    /// The element-level nodes of element `jj` in program order.
    fn emit_chain(&self, s: &mut String, ind: &str, used: &Used) {
        for (p, n) in self.nodes.iter().enumerate() {
            if !used.nodes[p] || n.level == Level::Row {
                continue;
            }
            if let NodeOp::Pointwise(op) = n.op {
                let expr = self.node_expr(p, &op);
                let _ = writeln!(s, "{ind}const {} v{p} = {expr};", reg_type(op.dt_out));
            }
        }
    }

    /// The reduced coordinates `rc{d}` of element `jj` (unused ones cost nothing: the device
    /// compiler drops them).
    fn emit_red_coords(&self, s: &mut String, ind: &str) {
        let rnd = self.red_nd;
        if rnd == 1 {
            let _ = writeln!(s, "{ind}const long rc0 = jj;");
            return;
        }
        let _ = writeln!(s, "{ind}long rr = jj;");
        for d in (1..rnd).rev() {
            let _ = writeln!(s, "{ind}const long rc{d} = rr % rs{d};\n{ind}rr /= rs{d};");
        }
        let _ = writeln!(s, "{ind}const long rc0 = rr;");
    }

    /// The offset of element `jj` of tensor `name` from its output's base.
    fn red_offset(&self, name: &str) -> String {
        let terms: Vec<String> = (0..self.red_nd)
            .map(|d| format!("rc{d} * {name}r{d}"))
            .collect();
        format!("({})", terms.join(" + "))
    }

    /// The stores of the row-level values (`row`) or of the element-level ones.
    fn emit_stores(&self, s: &mut String, ind: &str, row: bool) {
        for (k, (p, t)) in self.stores.iter().enumerate() {
            if t.row != row {
                continue;
            }
            let at = if row {
                format!("bq{k}")
            } else {
                format!("bq{k} + {}", self.red_offset(&format!("q{k}")))
            };
            let _ = writeln!(s, "{ind}q{k}[{at}] = g_raw<{}>(v{p});", t.dtype);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Kind;
    use super::*;

    fn pw(kind: Kind, code: i32, dt_in: i32, dt_out: i32, imm: u64) -> NodeOp {
        NodeOp::Pointwise(Op {
            kind,
            code,
            dt_in,
            dt_out,
            flag: 0,
            imm: [imm, 0],
        })
    }

    fn node(op: NodeOp, args: &[Arg], level: Level) -> RNode {
        let mut a = [Arg::Ext(0); MAX_PW_INPUTS];
        a[..args.len()].copy_from_slice(args);
        RNode {
            op,
            args: a,
            nargs: args.len() as u8,
            level,
        }
    }

    fn tensor(dtype: i32, row: bool) -> RTensor {
        RTensor {
            dtype,
            ptr: 0x1000,
            row,
            kept: [64, 1, 0, 0, 0, 0],
            red: [if row { 0 } else { 1 }, 0, 0, 0, 0, 0],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        softmax: bool,
        group: u16,
        cache: u8,
        nodes: Vec<RNode>,
        ext: Vec<RTensor>,
        stores: Vec<(u8, RTensor)>,
        kept_nd: usize,
        red_nd: usize,
    ) -> RedPlan {
        let mut p = RedPlan {
            softmax,
            log: false,
            group,
            cache,
            nodes,
            ext,
            stores,
            kept_nd,
            kept: [8, 4, 0, 0, 0, 0],
            red_nd,
            red: [64, 2, 0, 0, 0, 0],
            nout: 32,
            nred: 64,
            row: 64,
            splits: 1,
            chunk: 64,
            partials: 0,
            sources: vec![],
            signature: Box::new([]),
            combine_signature: None,
        };
        p.signature = p.encode_signature();
        p
    }

    /// Sources of hand-made plans for an offline hipRTC compile check: written to the directory
    /// in `HOMURA_TEST_DUMP_REDUCE` (nothing to check otherwise).
    #[test]
    fn dump_reduction_sources() {
        let Some(dir) = std::env::var_os("HOMURA_TEST_DUMP_REDUCE") else {
            return;
        };
        use Level::{Element as E, Row as R};
        let (f16, f32, f64) = (ffi::HMR_F16, ffi::HMR_F32, ffi::HMR_F64);
        let red = |op, dt| NodeOp::Reduce { op, dt };
        let (n, x) = (Arg::Node, Arg::Ext);
        let rms = plan(
            false,
            256,
            0,
            vec![
                node(pw(Kind::Cast, 0, f16, f32, 0), &[x(0)], E),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_MUL, f32, f32, 0),
                    &[n(0), n(0)],
                    E,
                ),
                node(red(RedOp::Mean, f32), &[n(1)], R),
                node(
                    pw(
                        Kind::Constant,
                        ffi::HMR_BINARY_ADD,
                        f32,
                        f32,
                        1e-6f32.to_bits() as u64,
                    ),
                    &[n(2)],
                    R,
                ),
                node(
                    pw(Kind::Unary, ffi::HMR_UNARY_RSQRT, f32, f32, 0),
                    &[n(3)],
                    R,
                ),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_MUL, f32, f32, 0),
                    &[n(0), n(4)],
                    E,
                ),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_MUL, f32, f32, 0),
                    &[n(5), x(1)],
                    E,
                ),
                node(pw(Kind::Cast, 0, f32, f16, 0), &[n(6)], E),
            ],
            vec![tensor(f16, false), tensor(f32, false)],
            vec![(7, tensor(f16, false)), (4, tensor(f32, true))],
            2,
            1,
        );
        let ln = plan(
            false,
            32,
            0,
            vec![
                node(red(RedOp::Mean, f32), &[x(0)], R),
                node(
                    red(
                        RedOp::Var {
                            correction: 0.0,
                            take_sqrt: false,
                        },
                        f32,
                    ),
                    &[x(0)],
                    R,
                ),
                node(
                    pw(
                        Kind::Constant,
                        ffi::HMR_BINARY_ADD,
                        f32,
                        f32,
                        1e-5f32.to_bits() as u64,
                    ),
                    &[n(1)],
                    R,
                ),
                node(
                    pw(Kind::Unary, ffi::HMR_UNARY_SQRT, f32, f32, 0),
                    &[n(2)],
                    R,
                ),
                node(
                    pw(Kind::Unary, ffi::HMR_UNARY_RECIPROCAL, f32, f32, 0),
                    &[n(3)],
                    R,
                ),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_SUB, f32, f32, 0),
                    &[x(0), n(0)],
                    E,
                ),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_MUL, f32, f32, 0),
                    &[n(5), n(4)],
                    E,
                ),
            ],
            vec![tensor(f32, false)],
            vec![
                (6, tensor(f32, false)),
                (0, tensor(f32, true)),
                (4, tensor(f32, true)),
            ],
            1,
            2,
        );
        let softmax = plan(
            true,
            32,
            4,
            vec![
                node(
                    pw(Kind::Constant, ffi::HMR_BINARY_MUL, f16, f16, 0x3800),
                    &[x(0)],
                    E,
                ),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_ADD, f16, f16, 0),
                    &[n(0), x(1)],
                    E,
                ),
                node(red(RedOp::Softmax { log: false }, f16), &[n(1)], E),
            ],
            vec![tensor(f16, false), tensor(f16, false)],
            vec![(2, tensor(f16, false))],
            2,
            1,
        );
        let extreme = plan(
            false,
            1,
            0,
            vec![
                node(pw(Kind::Unary, ffi::HMR_UNARY_NEG, f64, f64, 0), &[x(0)], E),
                node(red(RedOp::Max, f64), &[n(0)], R),
                node(red(RedOp::Min, f64), &[n(0)], R),
                node(red(RedOp::Prod, f64), &[x(1)], R),
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_SUB, f64, f64, 0),
                    &[n(1), n(2)],
                    R,
                ),
            ],
            vec![tensor(f64, false), tensor(f64, true)],
            vec![(4, tensor(f64, true)), (3, tensor(f64, true))],
            2,
            2,
        );
        let mut split = plan(
            false,
            32,
            0,
            vec![
                node(
                    pw(Kind::Binary, ffi::HMR_BINARY_MUL, f32, f32, 0),
                    &[x(0), x(1)],
                    E,
                ),
                node(red(RedOp::Sum, f32), &[n(0)], R),
                node(
                    pw(
                        Kind::Constant,
                        ffi::HMR_BINARY_MUL,
                        f32,
                        f32,
                        2f32.to_bits() as u64,
                    ),
                    &[n(1)],
                    R,
                ),
            ],
            vec![tensor(f32, false), tensor(f32, true)],
            vec![(0, tensor(f32, false)), (2, tensor(f32, true))],
            1,
            1,
        );
        (split.splits, split.chunk) = (4, 16);
        let dir = std::path::Path::new(&dir);
        // Groups of `m` inputs and `k` element-level stores, whose registers `read_ahead` bounds.
        for (dt, softmax, cache) in [(f16, false, 0), (f32, false, 0), (f64, false, 0)]
            .into_iter()
            .chain(
                [0, 4, 16]
                    .into_iter()
                    .flat_map(|c| [(f16, true, c), (f64, true, c)]),
            )
        {
            for (m, k) in [
                (1, 1),
                (2, 1),
                (2, 3),
                (4, 2),
                (4, 4),
                (4, 8),
                (8, 4),
                (15, 1),
                (12, 15),
            ] {
                for red_nd in [1, 3] {
                    let last = |nodes: &Vec<RNode>| n(nodes.len() as u8 - 1);
                    let binary = |op, a, b| node(pw(Kind::Binary, op, dt, dt, 0), &[a, b], E);
                    let mut nodes = vec![binary(ffi::HMR_BINARY_MUL, x(0), x(0))];
                    for i in 1..m {
                        nodes.push(binary(ffi::HMR_BINARY_ADD, last(&nodes), x(i)));
                    }
                    let level = if softmax { E } else { R };
                    let op = if softmax {
                        RedOp::Softmax { log: false }
                    } else {
                        RedOp::Mean
                    };
                    nodes.push(node(red(op, dt), &[last(&nodes)], level));
                    let first = nodes.len() as u8;
                    for i in 0..k {
                        nodes.push(binary(ffi::HMR_BINARY_MUL, last(&nodes), x(i % m)));
                    }
                    let mut t = tensor(dt, false);
                    t.red = [128, 64, 1, 0, 0, 0];
                    let stores = (first..first + k).map(|p| (p, t.clone())).collect();
                    let wide = plan(
                        softmax,
                        256,
                        cache,
                        nodes,
                        vec![t.clone(); m as usize],
                        stores,
                        2,
                        red_nd,
                    );
                    let name = format!("wide-{dt}-{cache}-{softmax}-{m}x{k}-{red_nd}.hip");
                    std::fs::write(dir.join(name), wide.source()).unwrap();
                }
            }
        }
        for (name, p) in [
            ("rms", rms),
            ("ln", ln),
            ("softmax", softmax),
            ("extreme", extreme),
            ("split", split),
        ] {
            std::fs::write(dir.join(format!("{name}.hip")), p.source()).unwrap();
        }
    }
}
