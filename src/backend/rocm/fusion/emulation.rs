//! Random groups for running the generated kernels without a GPU: each case is a planned
//! group's source, arguments and grids, the initial contents of its buffers and what the group's
//! nodes give when evaluated here one by one, in the folding order of `csrc/reduce.hpp`.
//! `tools/emulate_fused.py` compiles the sources for the host, runs every thread of every block
//! and compares the stored tensors bit for bit; nothing outside them may change.

use std::path::Path;

use half::{bf16, f16};

use super::super::ir::{CompactDesc, GroupId, GroupKind, InlineVec, NodeId};
use super::*;
use crate::ops::{BinaryOp, ReduceOp, UnaryOp};

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

const F16: i32 = ffi::HMR_F16;
const BF16: i32 = ffi::HMR_BF16;
const F32: i32 = ffi::HMR_F32;
const F64: i32 = ffi::HMR_F64;
const BOOL: i32 = ffi::HMR_BOOL;

/// `v` as the stored element of `dt` holds it.
fn rounded(v: f64, dt: i32) -> f64 {
    match dt {
        F16 => f16::from_f32(v as f32).to_f64(),
        BF16 => bf16::from_f32(v as f32).to_f64(),
        F32 => v as f32 as f64,
        _ => v,
    }
}

/// `v` in the type of a register of dtype `dt`: opmath.
fn register(v: f64, dt: i32) -> f64 {
    if dt == F64 { v } else { v as f32 as f64 }
}

fn bytes_of(v: f64, dt: i32) -> Vec<u8> {
    match dt {
        F16 => f16::from_f32(v as f32).to_le_bytes().to_vec(),
        BF16 => bf16::from_f32(v as f32).to_le_bytes().to_vec(),
        F32 => (v as f32).to_le_bytes().to_vec(),
        F64 => v.to_le_bytes().to_vec(),
        BOOL => vec![u8::from(v != 0.0)],
        _ => unreachable!(),
    }
}

/// An op of a node; its operands are earlier values.
#[derive(Clone, Copy, Debug)]
enum TOp {
    Binary(BinaryOp),
    /// `x op c`.
    Constant(BinaryOp, f64),
    Relu,
    Cast,
    Where,
    Affine,
    Reduce(RedOp),
}

/// A value: an external tensor or a node's output, over the full domain or, at row level, over
/// the kept dimensions.
#[derive(Clone, Debug)]
struct Value {
    dtype: i32,
    row: bool,
    layout: PwLayout,
    /// In a register: one per element (or output), row-major.
    data: Vec<f64>,
    /// The elements of its buffer, and where the first one of the value is.
    span: usize,
    node: Option<(TOp, Vec<usize>)>,
    stored: bool,
}

struct Case {
    rng: Rng,
    sizes: Vec<usize>,
    /// The reduced dimensions, and the folding plan (lanes, row, chunks, chunk) of a reduction
    /// group.
    mask: Vec<bool>,
    plan: Option<(usize, usize, usize, usize)>,
    values: Vec<Value>,
}

/// Buffers lie this far apart, where the emulator maps them.
const APART: usize = 1 << 40;

impl Case {
    fn numel(&self, row: bool) -> usize {
        self.dims(row).iter().map(|&d| self.sizes[d]).product()
    }

    /// The dimensions a value ranges over.
    fn dims(&self, row: bool) -> Vec<usize> {
        (0..self.sizes.len())
            .filter(|&d| !row || !self.mask[d])
            .collect()
    }

    /// The output an element belongs to.
    fn output_of(&self, mut i: usize) -> usize {
        let mut coords = vec![0; self.sizes.len()];
        for d in (0..self.sizes.len()).rev() {
            coords[d] = i % self.sizes[d];
            i /= self.sizes[d];
        }
        self.dims(true)
            .into_iter()
            .fold(0, |o, d| o * self.sizes[d] + coords[d])
    }

    /// A new value with a buffer of its own: contiguous, or with gaps between its elements or
    /// after some dimension, and any offset. `skip` are the dimensions it is broadcast along.
    fn place(&mut self, dtype: i32, row: bool, skip: &[usize], gaps: bool) -> (PwLayout, usize) {
        let mut strides = [0i64; MAX_PW_DIMS];
        let between = if gaps && self.rng.chance(40) { 2 } else { 1 };
        let mut acc = between;
        let gap_at = if gaps { self.rng.below(6) } else { 9 };
        let gap = 1 + self.rng.below(3);
        for d in self.dims(row).into_iter().rev() {
            if skip.contains(&d) {
                continue;
            }
            strides[d] = acc as i64;
            acc *= self.sizes[d];
            if d == gap_at {
                acc += gap;
            }
        }
        let offset = if self.rng.chance(50) {
            0
        } else {
            self.rng.below(9)
        };
        let id = self.values.len() + 1;
        let layout = PwLayout {
            id: BufferId::of_test(id as u64),
            offset: offset as i64,
            dtype,
            strides,
            ptr: id * APART,
        };
        (layout, offset + acc + 8)
    }

    fn external(&mut self, dtype: i32, row: bool, skip: &[usize], gaps: bool) -> usize {
        let (layout, span) = self.place(dtype, row, skip, gaps);
        // One value per element of the buffer, seen through the layout.
        let dims = self.dims(row);
        let mut seen = std::collections::HashMap::new();
        let mut data = Vec::new();
        for i in 0..self.numel(row) {
            let (mut rest, mut at) = (i, 0);
            for &d in dims.iter().rev() {
                at += (rest % self.sizes[d]) as i64 * layout.strides[d];
                rest /= self.sizes[d];
            }
            let rng = &mut self.rng;
            data.push(*seen.entry(at).or_insert_with(|| {
                if dtype == BOOL {
                    rng.below(2) as f64
                } else {
                    rounded((rng.below(40001) as f64 - 20000.0) / 7919.0, dtype)
                }
            }));
        }
        self.values.push(Value {
            dtype,
            row,
            layout,
            data,
            span,
            node: None,
            stored: false,
        });
        self.values.len() - 1
    }

    /// Value `v` at element `i` of the domain of a node at level `row`.
    fn at(&self, v: usize, i: usize, row: bool) -> f64 {
        let v = &self.values[v];
        if v.row && !row {
            v.data[self.output_of(i)]
        } else {
            v.data[i]
        }
    }

    fn node(&mut self, op: TOp, args: &[usize], dtype: i32, row: bool) -> usize {
        let data: Vec<f64> = match op {
            TOp::Reduce(op) => self.reduce(op, args[0]),
            _ => (0..self.numel(row))
                .map(|i| {
                    let a: Vec<f64> = args.iter().map(|&v| self.at(v, i, row)).collect();
                    let from = self.values[args[0]].dtype;
                    let binary = |op, x: f64, y: f64| match op {
                        BinaryOp::Add => x + y,
                        BinaryOp::Sub => x - y,
                        BinaryOp::Mul => x * y,
                        BinaryOp::Div => x / y,
                        BinaryOp::LessEqual => f64::from(x <= y),
                        _ => unreachable!(),
                    };
                    // One operation of f32 operands in f64, rounded once more, is the f32
                    // operation.
                    match op {
                        TOp::Binary(op) => register(binary(op, a[0], a[1]), from),
                        TOp::Constant(op, c) => register(binary(op, a[0], c), from),
                        TOp::Relu if a[0] > 0.0 => a[0],
                        TOp::Relu => 0.0,
                        TOp::Cast => rounded(rounded(a[0], from), dtype),
                        TOp::Where if a[0] != 0.0 => a[1],
                        TOp::Where => a[2],
                        TOp::Affine => {
                            let scaled = register(rounded(a[0], from) * a[1], from);
                            rounded(register(scaled + a[2], from), dtype)
                        }
                        TOp::Reduce(_) => unreachable!(),
                    }
                })
                .collect(),
        };
        let gaps = self.rng.chance(20) && !matches!(op, TOp::Reduce(_));
        let (layout, span) = self.place(dtype, row, &[], gaps);
        self.values.push(Value {
            dtype,
            row,
            layout,
            data,
            span,
            node: Some((op, args.to_vec())),
            stored: false,
        });
        self.values.len() - 1
    }

    /// `op` over the reduced dimensions of value `v`, in the order of `fold_lane`,
    /// `group_combine` and `combine_chunks`.
    fn reduce(&self, op: RedOp, v: usize) -> Vec<f64> {
        let (lanes, row, splits, chunk) = self.plan.expect("a reduction group");
        let dt = self.values[v].dtype;
        let mut lines = vec![Vec::new(); self.numel(true)];
        for i in 0..self.numel(false) {
            lines[self.output_of(i)].push(self.at(v, i, false));
        }
        let fold = |line: &[f64], unit: f64, f: &dyn Fn(f64, f64) -> f64| {
            let part = |j0: usize, j1: usize| {
                let mut acc = vec![unit; lanes];
                for (lane, acc) in acc.iter_mut().enumerate() {
                    for q in j0 / row..j1.div_ceil(row) {
                        let lo = j0.max(q * row) - q * row;
                        let hi = (j1 - q * row).min(row);
                        for i in (lo + lane..hi).step_by(lanes) {
                            *acc = f(*acc, line[q * row + i]);
                        }
                    }
                }
                let mut s = lanes / 2;
                while s > 0 {
                    for l in 0..s {
                        acc[l] = f(acc[l], acc[l + s]);
                    }
                    s /= 2;
                }
                acc[0]
            };
            if splits == 1 {
                return part(0, line.len());
            }
            (0..splits).fold(unit, |acc, c| {
                f(acc, part(c * chunk, ((c + 1) * chunk).min(line.len())))
            })
        };
        let add = |a: f64, b: f64| register(a + b, dt);
        lines
            .iter()
            .map(|line| {
                let n = line.len() as f64;
                match op {
                    RedOp::Sum => fold(line, 0.0, &add),
                    RedOp::Mean => register(fold(line, 0.0, &add) / n, dt),
                    RedOp::Max => fold(line, f64::NEG_INFINITY, &f64::max),
                    RedOp::Var { correction, .. } => {
                        let mean = register(fold(line, 0.0, &add) / n, dt);
                        let square = |x: &f64| {
                            let d = register(x - mean, dt);
                            register(d * d, dt)
                        };
                        let squares: Vec<f64> = line.iter().map(square).collect();
                        register(fold(&squares, 0.0, &add) / (n - correction), dt)
                    }
                    _ => unreachable!(),
                }
            })
            .collect()
    }

    /// The group of the case's nodes, their values' indices as node ids.
    fn group(&self) -> Group {
        let domain = |dims: &[usize]| {
            let mut sizes = [0; MAX_PW_DIMS];
            for (s, &d) in sizes.iter_mut().zip(dims) {
                *s = self.sizes[d] as i64;
            }
            Domain {
                ndim: dims.len() as u8,
                sizes,
            }
        };
        let full = domain(&self.dims(false));
        let bits = |b: &[bool]| b.iter().enumerate().map(|(d, &m)| u8::from(m) << d).sum();
        let shape = self.plan.map(|(lanes, row, ..)| RedShape {
            full,
            mask: bits(&self.mask),
            group: lanes as u16,
            row: row as i64,
            split: false,
            softmax: false,
        });
        let kind = match shape {
            Some(s) => GroupKind::Reduction(s),
            None => GroupKind::Pointwise(full),
        };
        // SAFETY: all-zero bytes are a valid description; nothing launches these nodes.
        let none = || CompactDesc::from_ffi(&unsafe { std::mem::zeroed() });
        let mut group: Option<Group> = None;
        for (id, v) in self.values.iter().enumerate() {
            let Some((op, args)) = &v.node else { continue };
            let mut ins = [None; MAX_PW_INPUTS];
            for (slot, &a) in ins.iter_mut().zip(args) {
                *slot = Some(self.values[a].layout);
            }
            let from = self.values[args[0]].dtype;
            let code = |op| match op {
                BinaryOp::Add => ffi::HMR_BINARY_ADD,
                BinaryOp::Sub => ffi::HMR_BINARY_SUB,
                BinaryOp::Mul => ffi::HMR_BINARY_MUL,
                BinaryOp::Div => ffi::HMR_BINARY_DIV,
                _ => ffi::HMR_BINARY_LESS_EQUAL,
            };
            let mut red = None;
            let payload = match *op {
                TOp::Binary(op) => FusibleOp::Binary {
                    op,
                    op_code: code(op),
                    out: none(),
                    a: none(),
                    b: none(),
                },
                TOp::Constant(op, c) => {
                    let mut bits = [0; 8];
                    let b = bytes_of(c, from);
                    bits[..b.len()].copy_from_slice(&b);
                    FusibleOp::BinaryConstant {
                        op,
                        op_code: code(op),
                        out: none(),
                        a: none(),
                        bits: u64::from_le_bytes(bits),
                        constant_first: false,
                    }
                }
                TOp::Relu => FusibleOp::Unary {
                    op: UnaryOp::Relu,
                    op_code: ffi::HMR_UNARY_RELU,
                    out: none(),
                    src: none(),
                },
                TOp::Cast => FusibleOp::CopyCast {
                    dst: none(),
                    src: none(),
                    whole: false,
                },
                TOp::Where => FusibleOp::Where {
                    out: none(),
                    cond: none(),
                    x: none(),
                    y: none(),
                },
                TOp::Affine => FusibleOp::ChannelAffine {
                    out: none(),
                    x: none(),
                    alpha: none(),
                    beta: none(),
                    channels: 1,
                },
                TOp::Reduce(op) => {
                    red = Some(Box::new(RedInfo {
                        shape: shape.expect("a reduction group"),
                        op,
                        splits: 1,
                        chunk: 0,
                        cache: 0,
                    }));
                    FusibleOp::Reduce {
                        op: ReduceOp::Sum,
                        op_code: 0,
                        out: none(),
                        src_kept: none(),
                        src_red: none(),
                        ws: None,
                        ws_bytes: 0,
                    }
                }
            };
            let node = IrNode {
                id: NodeId(id as u64),
                payload: NodePayload::Fusible(payload),
                reads: InlineVec::new(),
                writes: InlineVec::new(),
                outputs: InlineVec::new(),
                pw: Some(PwInfo {
                    domain: full,
                    out: v.layout,
                    ins,
                    concat: None,
                    row: v.row && red.is_none(),
                    red,
                }),
                place: None,
            };
            match &mut group {
                Some(g) => g.push(node),
                None => {
                    let owner = std::thread::current().id();
                    group = Some(Group::new(GroupId(1), owner, kind, node));
                }
            }
        }
        group.expect("a node")
    }

    /// Writes the case: buffers, launches and expected results. `None` when the group isn't one
    /// fused kernel.
    fn write(&self, dir: &Path, name: &str) -> Option<String> {
        let group = self.group();
        let stored = |n: &IrNode| self.values[n.id.0 as usize].stored;
        let mut text = String::new();
        let mut partials = Vec::new();
        let (source, what, words, launches) = match plan_group(&group, stored) {
            Plan::Fused(p) => {
                let grid = [p.grid(), 1, 1];
                let launch = vec![(POINTWISE_KERNEL_NAME, grid)];
                (p.source(), p.describe(), p.arguments(), launch)
            }
            Plan::Reduce(mut p) => {
                let (_, _, splits, chunk) = self.plan.expect("a reduction group");
                let first = self.values.len() + 1;
                p.split_for_test(splits, chunk, |k| ((first + k) * APART) as u64);
                let workspaces = if splits > 1 { MAX_REDUCTIONS } else { 0 };
                for k in 0..workspaces {
                    partials.push((first + k, splits * self.numel(true) * 16));
                }
                let (grid, combine) = p.grids();
                let mut launches = vec![(REDUCE_KERNEL_NAME, grid)];
                if splits > 1 {
                    launches.push((REDUCE_COMBINE_KERNEL_NAME, combine));
                }
                (p.source(), p.describe(), p.arguments(), launches)
            }
            _ => return None,
        };
        let digit = |d: u8| char::from(b"0123456789abcdef"[usize::from(d)]);
        let hex = |b: &[u8]| -> String {
            let digits = b.iter().flat_map(|b| [b >> 4, b & 15]);
            digits.map(digit).collect()
        };
        for (id, v) in self.values.iter().enumerate() {
            let size = elem_bytes(v.dtype) as usize;
            // Poison, and what the emulator must find afterwards.
            let mut before = vec![0xA5u8; v.span * size];
            let mut after = before.clone();
            let dims = self.dims(v.row);
            for i in 0..v.data.len() {
                let (mut rest, mut at) = (i, v.layout.offset);
                for &d in dims.iter().rev() {
                    at += (rest % self.sizes[d]) as i64 * v.layout.strides[d];
                    rest /= self.sizes[d];
                }
                let at = at as usize * size;
                let b = bytes_of(v.data[i], v.dtype);
                if v.node.is_none() {
                    before[at..at + size].copy_from_slice(&b);
                }
                if v.node.is_none() || v.stored {
                    after[at..at + size].copy_from_slice(&b);
                }
            }
            let _ = writeln!(text, "buffer {} {} {}", id + 1, hex(&before), hex(&after));
        }
        for (id, bytes) in partials {
            let _ = writeln!(text, "scratch {id} {bytes}");
        }
        for (kernel, g) in launches {
            let _ = writeln!(text, "launch {kernel} {} {} {}", g[0], g[1], g[2]);
        }
        let words: Vec<String> = words.iter().map(|w| format!("{w:x}")).collect();
        let _ = writeln!(text, "args {}", words.join(" "));
        std::fs::write(dir.join(format!("{name}.hip")), source).unwrap();
        std::fs::write(dir.join(format!("{name}.case")), text).unwrap();
        Some(what)
    }

    /// The values a node at level `row` can read, of dtype `dt`.
    fn readable(&self, dt: i32, row: bool, elements_only: bool) -> Vec<usize> {
        (0..self.values.len())
            .filter(|&v| {
                let v = &self.values[v];
                v.dtype == dt && (!row || v.row) && !(elements_only && v.row && v.node.is_some())
            })
            .collect()
    }

    /// A random elementwise node at level `row`, if its operands exist.
    fn random_node(&mut self, dtypes: &[i32], row: bool, elements_only: bool) {
        let dt = self.rng.pick(dtypes);
        let all = self.readable(dt, row, elements_only);
        // An element-level node reads at least one element-level value here, and a row-level
        // one follows a reduction (it joins a group only by reading a value of it).
        let own: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&v| self.values[v].row == row && (!row || self.values[v].node.is_some()))
            .collect();
        if own.is_empty() {
            return;
        }
        let (a, b) = (self.rng.pick(&own), self.rng.pick(&all));
        match self.rng.below(9) {
            0..=2 => {
                let op = self
                    .rng
                    .pick(&[BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul]);
                let args = if self.rng.chance(50) { [a, b] } else { [b, a] };
                self.node(TOp::Binary(op), &args, dt, row);
            }
            3 => {
                let c = self.rng.pick(&[0.5, -1.5, 3.0]);
                self.node(TOp::Constant(BinaryOp::Mul, c), &[a], dt, row);
            }
            4 => {
                self.node(TOp::Relu, &[a], dt, row);
            }
            5 | 6 => {
                let to = self.rng.pick(dtypes);
                if to != dt {
                    self.node(TOp::Cast, &[a], to, row);
                }
            }
            7 => {
                let op = TOp::Constant(BinaryOp::LessEqual, 0.0);
                let cond = self.node(op, &[a], BOOL, row);
                self.node(TOp::Where, &[cond, b, a], dt, row);
            }
            _ => {
                let c = opmath(dt);
                let coefs = self.readable(c, row, elements_only);
                if !coefs.is_empty() {
                    let (p, q) = (self.rng.pick(&coefs), self.rng.pick(&coefs));
                    self.node(TOp::Affine, &[a, p, q], dt, row);
                }
            }
        }
    }

    fn random_sizes(rng: &mut Rng) -> Vec<usize> {
        let nd = 1 + rng.below(4);
        let mut sizes: Vec<usize> = (0..nd).map(|_| 2 + rng.below(6)).collect();
        sizes[nd - 1] = rng.pick(&[3, 8, 9, 31, 32, 49, 64, 130, 196, 257, 1030, 1500, 2100]);
        // Many small cases say more than a few large ones.
        for d in 0..nd - 1 {
            if sizes.iter().product::<usize>() > 20_000 {
                sizes[d] = 1 + rng.below(2);
            }
        }
        sizes
    }

    fn new(mut rng: Rng, reduction: bool) -> Case {
        let sizes = Case::random_sizes(&mut rng);
        let nd = sizes.len();
        let mut mask = vec![false; nd];
        let mut plan = None;
        if reduction {
            while !mask.contains(&true) {
                mask = (0..nd).map(|_| rng.chance(60)).collect();
            }
            let reduced = || (0..nd).filter(|&d| mask[d]);
            let nred: usize = reduced().map(|d| sizes[d]).product();
            // The fold row: the reduced dimensions after the last kept one, as a contiguous
            // source merges them, or the last alone.
            let last = reduced().next_back().unwrap();
            let run: usize = (0..=last)
                .rev()
                .take_while(|&d| mask[d])
                .map(|d| sizes[d])
                .product();
            let row = if rng.chance(70) { run } else { sizes[last] };
            let lanes = rng.pick(&[1, 32, 256]);
            let mut splits = if rng.chance(60) { 1 + rng.below(12) } else { 1 };
            let chunk = nred.div_ceil(splits);
            splits = nred.div_ceil(chunk);
            plan = Some((lanes, row, splits, chunk));
        }
        Case {
            rng,
            sizes,
            mask,
            plan,
            values: Vec::new(),
        }
    }
}

fn random_case(seed: u64, reduction: bool) -> Case {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..4 {
        rng.next();
    }
    let mut c = Case::new(rng, reduction);
    let half = c.rng.pick(&[F16, BF16]);
    let dtypes = match c.rng.below(4) {
        0 => vec![F32],
        1 => vec![F32, F64],
        _ => vec![half, F32],
    };
    let nd = c.sizes.len();
    let split = c.plan.is_some_and(|p| p.2 > 1);
    for &dt in &dtypes {
        let gaps = c.rng.chance(40);
        c.external(dt, false, &[], gaps);
        for _ in 0..c.rng.below(3) {
            // Broadcast along a random set of dimensions, or along all of them.
            let skip: Vec<usize> = (0..nd).filter(|_| c.rng.chance(60)).collect();
            let gaps = c.rng.chance(20);
            c.external(dt, false, &skip, gaps);
        }
        if reduction && c.mask.contains(&false) {
            c.external(dt, true, &[], false);
        }
    }
    let mut reductions = 0;
    for _ in 0..4 + c.rng.below(10) {
        if reduction && reductions < MAX_REDUCTIONS && c.rng.chance(35) {
            let dt = c.rng.pick(&dtypes);
            let from = c.readable(dt, false, split);
            let from = c.rng.pick(&from);
            let var = RedOp::Var {
                correction: 1.0,
                take_sqrt: false,
            };
            let ops = [RedOp::Sum, RedOp::Mean, RedOp::Max, var];
            let op = ops[c.rng.below(if split { 3 } else { 4 })];
            c.node(TOp::Reduce(op), &[from], dt, true);
            reductions += 1;
        } else {
            let row = reductions > 0 && c.mask.contains(&false) && c.rng.chance(40);
            c.random_node(&dtypes, row, split);
        }
    }
    for v in &mut c.values {
        v.stored = v.node.is_some() && c.rng.chance(45);
    }
    c
}

/// A batch norm's output, the residual's sum and the ReLU: the group step 5 is about.
fn batch_norm_output(sizes: &[usize], dt: i32) -> Case {
    let mut c = Case::new(Rng(7), false);
    c.sizes = sizes.to_vec();
    c.mask = vec![false; sizes.len()];
    let x = c.external(dt, false, &[], false);
    let y = c.external(dt, false, &[], false);
    let others: Vec<usize> = (0..sizes.len()).filter(|&d| d != 1).collect();
    let a = c.external(opmath(dt), false, &others, false);
    let b = c.external(opmath(dt), false, &others, false);
    let out = c.node(TOp::Affine, &[x, a, b], dt, false);
    let sum = c.node(TOp::Binary(BinaryOp::Add), &[out, y], dt, false);
    let relu = c.node(TOp::Relu, &[sum], dt, false);
    c.values[relu].stored = true;
    c
}

/// A batch norm's backward sums after a ReLU's gradient and a sum of two gradients.
fn batch_norm_sums(sizes: &[usize], dt: i32, plan: (usize, usize, usize, usize)) -> Case {
    let mut c = Case::new(Rng(9), false);
    c.sizes = sizes.to_vec();
    c.mask = (0..sizes.len()).map(|d| d != 1).collect();
    c.plan = Some(plan);
    let o = opmath(dt);
    let [x, relu, g0, g1] = [(); 4].map(|_| c.external(dt, false, &[], false));
    let [mean, invstd] = [(); 2].map(|_| c.external(o, true, &[], false));
    let n = c.numel(false) / c.numel(true);
    let sum = c.node(TOp::Binary(BinaryOp::Add), &[g0, g1], dt, false);
    let le = TOp::Constant(BinaryOp::LessEqual, 0.0);
    let cond = c.node(le, &[relu], BOOL, false);
    let g = c.node(TOp::Where, &[cond, relu, sum], dt, false);
    let to = |c: &mut Case, v| match dt == o {
        true => v,
        false => c.node(TOp::Cast, &[v], o, false),
    };
    let g32 = to(&mut c, g);
    let sum = c.node(TOp::Reduce(RedOp::Sum), &[g32], o, true);
    let x32 = to(&mut c, x);
    let centered = c.node(TOp::Binary(BinaryOp::Sub), &[x32, mean], o, false);
    let product = c.node(TOp::Binary(BinaryOp::Mul), &[centered, g32], o, false);
    let dotp = c.node(TOp::Reduce(RedOp::Sum), &[product], o, true);
    let mul = TOp::Binary(BinaryOp::Mul);
    let k = c.node(mul, &[dotp, invstd], o, true);
    let k = c.node(mul, &[k, invstd], o, true);
    let k = c.node(TOp::Constant(BinaryOp::Div, n as f64), &[k], o, true);
    let gm = c.node(TOp::Constant(BinaryOp::Div, n as f64), &[sum], o, true);
    for v in [g, k, gm] {
        c.values[v].stored = true;
    }
    c
}

/// Writes the cases to the directory in `HOMURA_TEST_EMULATE` (nothing to do otherwise).
#[test]
fn write_emulation_cases() {
    let Some(dir) = std::env::var_os("HOMURA_TEST_EMULATE") else {
        return;
    };
    let dir = Path::new(&dir);
    let count = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
    };
    let (first, n) = (
        count("HOMURA_TEST_EMULATE_FIRST", 0),
        count("HOMURA_TEST_EMULATE_CASES", 200),
    );
    let mut index = String::new();
    let mut write = |c: &Case, name: String| {
        if let Some(what) = c.write(dir, &name) {
            let _ = writeln!(index, "{name} {:?} {:?} {what}", c.sizes, c.plan);
        }
    };
    for (i, dt) in [F16, BF16, F32, F64].into_iter().enumerate() {
        write(&batch_norm_output(&[2, 3, 196], dt), format!("bn-{i}-a"));
        write(&batch_norm_output(&[2, 5, 49], dt), format!("bn-{i}-b"));
        write(&batch_norm_output(&[1, 2, 3136], dt), format!("bn-{i}-c"));
        let sums = [
            ([4, 3, 196], (32, 196, 1, 784)),
            ([4, 3, 196], (32, 196, 4, 196)),
            ([3, 2, 1000], (256, 1000, 7, 429)),
            ([5, 70, 49], (32, 49, 3, 82)),
        ];
        for (k, (sizes, plan)) in sums.into_iter().enumerate() {
            write(&batch_norm_sums(&sizes, dt, plan), format!("sums-{i}-{k}"));
        }
    }
    for seed in first..first + n {
        write(&random_case(seed, false), format!("pw-{seed}"));
        write(&random_case(seed, true), format!("red-{seed}"));
    }
    std::fs::write(dir.join("index.txt"), index).unwrap();
}

/// A cached kernel is found by its plan's signature, so plans with one signature must have one
/// source: over the paths, lanes, blocks and splits that rows of many sizes take.
#[test]
fn equal_signatures_have_equal_sources() {
    let mut sources = std::collections::HashMap::new();
    let mut shared = 0;
    let mut check = |c: &Case| {
        let (signature, source) = match plan_group(&c.group(), |n| c.values[n.id.0 as usize].stored)
        {
            Plan::Fused(p) => (p.signature.clone(), p.source()),
            Plan::Reduce(mut p) => {
                let (_, _, splits, chunk) = c.plan.expect("a reduction group");
                p.split_for_test(splits, chunk, |k| (k * APART) as u64);
                (p.signature.clone(), p.source())
            }
            _ => return,
        };
        let what = format!("{:?} {:?}", c.sizes, c.plan);
        match sources.entry(signature) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((source, what));
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                shared += 1;
                assert!(
                    e.get().0 == source,
                    "{} and {what} share a signature",
                    e.get().1
                );
            }
        }
    };
    for dt in [F16, F64] {
        for inner in [7, 8, 9, 31, 32, 49, 64, 196, 1024, 1025, 3000] {
            for sizes in [[2, 1, inner], [1, 3, inner]] {
                check(&batch_norm_output(&sizes, dt));
            }
        }
        for inner in [7usize, 32, 49, 256, 300] {
            let lanes = [1, 32, 256][usize::from(inner >= 32) + usize::from(inner >= 256)];
            for channels in [1, 40] {
                for splits in [1, 2, 5] {
                    let chunk = (2 * inner).div_ceil(splits);
                    let plan = (lanes, inner, (2 * inner).div_ceil(chunk), chunk);
                    check(&batch_norm_sums(&[2, channels, inner], dt, plan));
                }
            }
        }
    }
    for seed in 0..20 {
        check(&random_case(seed, seed % 2 == 0));
    }
    assert!(shared > 40, "{shared}");
}
