//! P1 elementwise fusion (M5 step 3, `review/M5.md` §21): the logical layouts that decide whether
//! a node may join a pointwise group, the plan of a closed group (SSA operands, stores, dead
//! nodes, merged dimensions, specialization), its signature, the hipRTC source it generates and
//! the arguments of a launch.
//!
//! Numerics (§21.2): every node computes on registers in the computation type of its dtype with
//! the formulas of `csrc/elem_ops.hpp`, which the precompiled kernels use too. A value is rounded
//! to its dtype only where it is stored, and where a conversion node (`CopyCast`) reads it. So a
//! group of F32 / F64 / integer / Bool nodes gives the bits the nodes give one by one, and an
//! F16 / BF16 group gives the bits of the same graph computed in F32 and rounded at its stores
//! and conversions.
//!
//! The signature of a plan holds everything its source depends on (ops, dtypes, operand kinds,
//! merged rank, vector path) and nothing that varies with the shape, so a queue can find the
//! compiled kernel of a group without generating its source (§21.4).

use std::ffi::c_void;
use std::fmt::Write as _;

#[cfg(test)]
mod emulation;
mod reduce;

pub(crate) use reduce::{
    COMBINE_KERNEL_NAME as REDUCE_COMBINE_KERNEL_NAME, KERNEL_NAME as REDUCE_KERNEL_NAME, RedPlan,
};

use super::context::Context;
use super::copy::{buffer, dtype_code};
use super::ir::{FusibleOp, Group, IrNode, NodePayload};
use super::jit::{JitKernel, jit_enabled};
use super::memory::BufferId;
use super::{Failure, ffi};
use crate::tensor::TensorData;

/// Non-unit dimensions of a pointwise domain; nodes with more stay single (§21.3).
pub(crate) const MAX_PW_DIMS: usize = 6;
/// Tensor inputs of one pointwise node (`Fused` and `where` read three, `concat` up to four).
pub(crate) const MAX_PW_INPUTS: usize = 4;
/// Parts of a `concat` recorded as one node (§21.5); more go through one copy each.
pub(crate) const MAX_CONCAT_PARTS: usize = MAX_PW_INPUTS;
/// External input tensors of a fused group (§21.3, rule 6).
pub(crate) const MAX_FUSED_INPUTS: usize = 16;
/// Stored outputs of a fused group: one per node, so the store set (which depends on which
/// tensors are still alive) never decides between fusing and node-by-node submission. A cap
/// below the group size would make F16 / BF16 results depend on liveness (§21.2 determinism).
pub(crate) const MAX_FUSED_STORES: usize = super::queue::MAX_GROUP_NODES;
/// 64-bit words of the largest argument struct (count, rows (3), sizes, concat bounds, every tensor
/// strided, two immediates per node); kernel arguments are limited to 4 KiB.
const MAX_ARG_WORDS: usize = 4
    + MAX_PW_DIMS
    + MAX_CONCAT_PARTS
    + (MAX_FUSED_INPUTS + MAX_FUSED_STORES) * (1 + MAX_PW_DIMS)
    + 2 * MAX_FUSED_STORES;
const _: () = assert!(MAX_ARG_WORDS * 8 <= 4096);

const THREADS: u32 = 256;
/// `kMaxBlocks` of `csrc/kernel.hpp`: the grid-stride loops cover any size with this many.
const MAX_BLOCKS: i64 = 65408;
/// Version of the generated source layout, part of every signature.
const SIGNATURE_VERSION: u8 = 2;
/// Elements a vector path reads and writes at once.
const VECTOR: i64 = 4;
/// The shortest rows the row path takes; shorter ones go element by element.
const MIN_ROW: i64 = 2 * VECTOR;

/// The iteration domain of a pointwise node: its output shape without size-1 dimensions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Domain {
    pub(crate) ndim: u8,
    pub(crate) sizes: [i64; MAX_PW_DIMS],
}

impl Domain {
    fn numel(&self) -> i64 {
        self.sizes[..self.ndim as usize].iter().product()
    }
}

/// A tensor operand of a pointwise node over its domain: which buffer, where its element 0 is,
/// its dtype and its strides along the domain's dimensions. Two operands with equal layouts read
/// or write the same elements in the same order, which is what lets a consumer take a producer's
/// value from a register (§21.3, rule 4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct PwLayout {
    pub(crate) id: BufferId,
    pub(crate) offset: i64,
    pub(crate) dtype: i32,
    pub(crate) strides: [i64; MAX_PW_DIMS],
    /// Device address of the buffer (not of element 0).
    pub(crate) ptr: usize,
}

impl PwLayout {
    fn element_ptr(&self) -> u64 {
        (self.ptr as u64).wrapping_add((self.offset as u64).wrapping_mul(elem_bytes(self.dtype)))
    }
}

/// The logical layouts of a pointwise node, recorded alongside the merged descriptions of its
/// precompiled kernel. Inputs are in the order of the node's `reads`.
#[derive(Clone, Debug)]
pub(crate) struct PwInfo {
    pub(crate) domain: Domain,
    pub(crate) out: PwLayout,
    ins: [Option<PwLayout>; MAX_PW_INPUTS],
    /// The parts of a `concat` node (§21.5).
    pub(crate) concat: Option<Box<ConcatInfo>>,
    /// The reduction a reduction or softmax node computes (§24.3).
    pub(crate) red: Option<Box<RedInfo>>,
    /// A row-level node in a reduction group: its layouts, recorded over the group's kept
    /// dimensions, are lifted to the full domain with stride 0 along the reduced dimensions.
    pub(crate) row: bool,
}

/// The shape of a reduction group (§24.3): the full domain (the reduced source's shape without
/// size-1 dimensions), which of its dimensions are reduced, and the parts of the plan of its
/// first reduction that every other one must share (the lanes per output and the fold row), or
/// that restrict what joins (splitting, softmax).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct RedShape {
    pub(crate) full: Domain,
    /// Bit `k`: dimension `k` of `full` is reduced (never 0).
    pub(crate) mask: u8,
    /// Lanes per output: 1, 32 or 256.
    pub(crate) group: u16,
    /// Elements per fold row (the last merged reduced dimension of the source; a softmax's
    /// line length).
    pub(crate) row: i64,
    /// The reduced range is cut into chunks folded by separate blocks.
    pub(crate) split: bool,
    /// The group's reduction is a softmax (its only one).
    pub(crate) softmax: bool,
}

impl RedShape {
    /// The domain of the group's row-level values: the kept dimensions of `full`.
    pub(crate) fn kept(&self) -> Domain {
        let mut d = Domain {
            ndim: 0,
            sizes: [0; MAX_PW_DIMS],
        };
        for k in 0..self.full.ndim as usize {
            if self.mask & (1 << k) == 0 {
                d.sizes[d.ndim as usize] = self.full.sizes[k];
                d.ndim += 1;
            }
        }
        d
    }

    /// Layout `l` over the kept domain, lifted to the full domain (stride 0 where reduced).
    pub(crate) fn lift(&self, l: &PwLayout) -> PwLayout {
        let mut strides = [0i64; MAX_PW_DIMS];
        let mut m = 0;
        for (k, st) in strides.iter_mut().enumerate().take(self.full.ndim as usize) {
            if self.mask & (1 << k) == 0 {
                *st = l.strides[m];
                m += 1;
            }
        }
        PwLayout { strides, ..*l }
    }
}

/// What a reduction node folds (float sources and results only, §24.3).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum RedOp {
    Sum,
    Mean,
    Prod,
    Max,
    Min,
    /// Variance with `correction` subtracted from the count, square-rooted for `std`.
    Var {
        correction: f64,
        take_sqrt: bool,
    },
    Softmax {
        log: bool,
    },
}

/// The reduction of a reduction node: its group shape, op and the rest of the plan the
/// precompiled kernel would use for it (`csrc/reduce.hpp`), which the fused kernel follows.
#[derive(Clone, Debug)]
pub(crate) struct RedInfo {
    pub(crate) shape: RedShape,
    pub(crate) op: RedOp,
    /// Chunks of the reduced range and elements per chunk (1 and the range without a split).
    pub(crate) splits: i64,
    pub(crate) chunk: i64,
    /// A softmax's elements per lane kept in registers (0: none).
    pub(crate) cache: u8,
}

/// Where the parts of a `concat` node lie in its output. Its input `j` is part `j` in the
/// output's domain: element `c` of the output reads part `j` at `c` shifted back by
/// `bounds[j]` along `axis`, for `bounds[j] <= c[axis] < bounds[j + 1]`. The shift is folded
/// into the input's offset, so the layout addresses the part with the output's coordinates.
#[derive(Clone, Debug)]
pub(crate) struct ConcatInfo {
    /// The concatenated dimension among the output domain's dimensions.
    pub(crate) axis: u8,
    pub(crate) parts: u8,
    /// The output's domain.
    pub(crate) domain: Domain,
    /// Start of each part along `axis`, then the output's size there.
    pub(crate) bounds: [i64; MAX_CONCAT_PARTS + 1],
    /// The domain of each part (a group producing exactly part `j` may be absorbed).
    pub(crate) part_domains: [Domain; MAX_CONCAT_PARTS],
    /// For each part and output domain dimension, the part domain's dimension there (`-1`
    /// where the part has size 1: only `axis` can be one).
    maps: [[i8; MAX_PW_DIMS]; MAX_CONCAT_PARTS],
}

impl PwInfo {
    /// The layouts of `out = f(inputs)`, where every input has `out`'s shape (broadcasts are
    /// views with zero strides). `None` when fusion is off, the tensor is empty, or the domain
    /// has more than [`MAX_PW_DIMS`] non-unit dimensions: such a node never joins a group.
    #[track_caller]
    pub(crate) fn new(kernel: &str, out: &TensorData, inputs: &[&TensorData]) -> Option<PwInfo> {
        if !jit_enabled() || inputs.len() > MAX_PW_INPUTS {
            return None;
        }
        let shape = &out.layout.shape;
        let mut keep = [0usize; MAX_PW_DIMS];
        let mut ndim = 0usize;
        for (d, &size) in shape.iter().enumerate() {
            if size == 0 {
                return None;
            }
            if size != 1 {
                if ndim == MAX_PW_DIMS {
                    return None;
                }
                keep[ndim] = d;
                ndim += 1;
            }
        }
        let mut sizes = [0i64; MAX_PW_DIMS];
        for k in 0..ndim {
            sizes[k] = shape[keep[k]] as i64;
        }
        let layout = |t: &TensorData| {
            debug_assert_eq!(&t.layout.shape, shape);
            let b = buffer(kernel, t);
            let mut strides = [0i64; MAX_PW_DIMS];
            for k in 0..ndim {
                strides[k] = t.layout.strides[keep[k]] as i64;
            }
            PwLayout {
                id: b.id(),
                offset: t.layout.offset as i64,
                dtype: dtype_code(t.dtype),
                strides,
                ptr: b.ptr() as usize,
            }
        };
        let mut ins = [None; MAX_PW_INPUTS];
        for (slot, t) in ins.iter_mut().zip(inputs) {
            *slot = Some(layout(t));
        }
        Some(PwInfo {
            domain: Domain {
                ndim: ndim as u8,
                sizes,
            },
            out: layout(out),
            ins,
            concat: None,
            red: None,
            row: false,
        })
    }

    /// The layouts of reduction `out = op(src)` over the dimensions of `src` selected by `mask`,
    /// over the full domain (`src`'s shape without size-1 dimensions): `src` and, for a
    /// reduction, `out` lifted (stride 0 along the reduced dimensions; `out` has the kept
    /// dimensions, with or without the reduced ones as size 1), for a softmax `out` itself.
    /// `plan` is the precompiled kernel's: lanes per output, fold row, chunks, chunk size and
    /// the softmax cache. `None` like [`PwInfo::new`], or when no dimension of size above 1 is
    /// reduced.
    #[track_caller]
    pub(crate) fn new_reduction(
        kernel: &str,
        out: &TensorData,
        src: &TensorData,
        mask: &[bool],
        op: RedOp,
        plan: [i64; 5],
    ) -> Option<PwInfo> {
        let mut info = PwInfo::new(kernel, src, &[src])?;
        let shape = &src.layout.shape;
        let softmax = matches!(op, RedOp::Softmax { .. });
        let mut bits = 0u8;
        let mut k = 0;
        for (d, &size) in shape.iter().enumerate() {
            if size != 1 {
                if mask[d] {
                    bits |= 1 << k;
                }
                k += 1;
            }
        }
        if bits == 0 {
            return None;
        }
        let b = buffer(kernel, out);
        let ol = &out.layout;
        let mut strides = [0i64; MAX_PW_DIMS];
        let keepdim = ol.shape.len() == shape.len();
        let (mut k, mut kept) = (0, 0);
        for (d, &size) in shape.iter().enumerate() {
            let od = if keepdim {
                Some(d)
            } else {
                (!mask[d]).then_some(kept)
            };
            if !mask[d] {
                kept += 1;
            }
            if size == 1 {
                continue;
            }
            if softmax || !mask[d] {
                strides[k] = ol.strides[od.expect("kept dimension")] as i64;
            }
            k += 1;
        }
        info.out = PwLayout {
            id: b.id(),
            offset: ol.offset as i64,
            dtype: dtype_code(out.dtype),
            strides,
            ptr: b.ptr() as usize,
        };
        let [group, row, splits, chunk, cache] = plan;
        info.red = Some(Box::new(RedInfo {
            shape: RedShape {
                full: info.domain,
                mask: bits,
                group: group as u16,
                row,
                split: splits > 1,
                softmax,
            },
            op,
            splits,
            chunk,
            cache: cache as u8,
        }));
        Some(info)
    }

    /// These layouts (of a pointwise node over the kept domain of `s`) lifted to its full
    /// domain, for a row-level node of a reduction group (§24.3 rule 2).
    pub(crate) fn lifted(&self, s: &RedShape) -> PwInfo {
        debug_assert_eq!(self.domain, s.kept());
        debug_assert!(self.concat.is_none() && self.red.is_none());
        let mut ins = [None; MAX_PW_INPUTS];
        for (slot, l) in ins.iter_mut().zip(&self.ins) {
            *slot = l.as_ref().map(|l| s.lift(l));
        }
        PwInfo {
            domain: s.full,
            out: s.lift(&self.out),
            ins,
            concat: None,
            red: None,
            row: true,
        }
    }

    /// The layouts of `out = concat(parts, dim)` (every part of `out`'s dtype, with `out`'s
    /// shape except along `dim`, none empty). `None` like [`PwInfo::new`].
    #[track_caller]
    pub(crate) fn new_concat(
        out: &TensorData,
        parts: &[&TensorData],
        dim: usize,
    ) -> Option<PwInfo> {
        if !(2..=MAX_CONCAT_PARTS).contains(&parts.len()) {
            return None;
        }
        let mut info = PwInfo::new("concat", out, &[])?;
        let shape = &out.layout.shape;
        let keep: Vec<usize> = (0..shape.len()).filter(|&d| shape[d] != 1).collect();
        let axis = keep.iter().position(|&d| d == dim)?;
        let mut concat = ConcatInfo {
            axis: axis as u8,
            parts: parts.len() as u8,
            domain: info.domain,
            bounds: [0; MAX_CONCAT_PARTS + 1],
            part_domains: [info.domain; MAX_CONCAT_PARTS],
            maps: [[-1; MAX_PW_DIMS]; MAX_CONCAT_PARTS],
        };
        let mut lo = 0i64;
        for (j, part) in parts.iter().enumerate() {
            debug_assert_eq!(part.dtype, out.dtype);
            let pshape = &part.layout.shape;
            let len = pshape[dim] as i64;
            let pkeep: Vec<usize> = (0..pshape.len()).filter(|&d| pshape[d] != 1).collect();
            let mut pd = Domain {
                ndim: pkeep.len() as u8,
                sizes: [0; MAX_PW_DIMS],
            };
            for (m, &d) in pkeep.iter().enumerate() {
                pd.sizes[m] = pshape[d] as i64;
            }
            concat.part_domains[j] = pd;
            for (k, &d) in keep.iter().enumerate() {
                concat.maps[j][k] = pkeep.iter().position(|&e| e == d).map_or(-1, |m| m as i8);
            }
            let b = buffer("concat", part);
            let mut strides = [0i64; MAX_PW_DIMS];
            for (k, &d) in keep.iter().enumerate() {
                // A dimension of size 1 in the part has stride 0, as in the part's own domain.
                strides[k] = if pshape[d] == 1 {
                    0
                } else {
                    part.layout.strides[d] as i64
                };
            }
            info.ins[j] = Some(PwLayout {
                id: b.id(),
                offset: part.layout.offset as i64 - lo * strides[axis],
                dtype: dtype_code(part.dtype),
                strides,
                ptr: b.ptr() as usize,
            });
            concat.bounds[j] = lo;
            lo += len;
        }
        concat.bounds[parts.len()] = lo;
        debug_assert_eq!(lo, info.domain.sizes[axis]);
        info.concat = Some(Box::new(concat));
        Some(info)
    }

    /// These layouts (of a node over part `j`'s domain) in the domain of the concat `c`, for a
    /// node absorbed into the concat's group (§21.5).
    pub(crate) fn placed(&self, c: &ConcatInfo, j: usize) -> PwInfo {
        debug_assert_eq!(self.domain, c.part_domains[j]);
        debug_assert!(self.concat.is_none());
        let map = |l: &PwLayout| c.place_layout(j, l);
        let mut ins = [None; MAX_PW_INPUTS];
        for (slot, l) in ins.iter_mut().zip(&self.ins) {
            *slot = l.as_ref().map(map);
        }
        PwInfo {
            domain: c.domain,
            out: map(&self.out),
            ins,
            concat: None,
            red: None,
            row: false,
        }
    }

    pub(crate) fn input(&self, k: usize) -> Option<&PwLayout> {
        self.ins.get(k).and_then(Option::as_ref)
    }

    /// How many tensor inputs the node reads.
    pub(crate) fn input_count(&self) -> usize {
        self.ins.iter().flatten().count()
    }
}

impl ConcatInfo {
    /// Layout `l` over part `j`'s domain in the output's domain (see [`PwInfo::placed`]).
    pub(crate) fn place_layout(&self, j: usize, l: &PwLayout) -> PwLayout {
        let mut strides = [0i64; MAX_PW_DIMS];
        for (k, st) in strides.iter_mut().enumerate() {
            if let Ok(m) = usize::try_from(self.maps[j][k]) {
                *st = l.strides[m];
            }
        }
        PwLayout {
            offset: l.offset - self.bounds[j] * strides[self.axis as usize],
            strides,
            ..*l
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Node classification
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Kind {
    Unary = 1,
    Binary = 2,
    Constant = 3,
    Scalar = 4,
    Fused2 = 5,
    Fused3 = 6,
    Where = 7,
    WhereConstant = 8,
    Cast = 9,
    Fill = 10,
    Concat = 11,
    Triangle = 12,
    /// Stands for the nodes of [`expand`]; no plan has it.
    ChannelAffine = 13,
}

/// What code generation needs of one node: its kind, op code, operand and output dtypes, a flag
/// (constant first, scalar mode, small lerp weight, constant branches) and immediate values.
#[derive(Clone, Copy, Debug)]
struct Op {
    kind: Kind,
    code: i32,
    dt_in: i32,
    dt_out: i32,
    flag: u8,
    imm: [u64; 2],
}

#[track_caller]
pub(crate) fn is_float(dt: i32) -> bool {
    matches!(
        dt,
        ffi::HMR_F16 | ffi::HMR_BF16 | ffi::HMR_F32 | ffi::HMR_F64
    )
}

fn is_int(dt: i32) -> bool {
    matches!(
        dt,
        ffi::HMR_U8 | ffi::HMR_I8 | ffi::HMR_I16 | ffi::HMR_I32 | ffi::HMR_I64
    )
}

pub(super) fn elem_bytes(dt: i32) -> u64 {
    match dt {
        ffi::HMR_BOOL | ffi::HMR_U8 | ffi::HMR_I8 => 1,
        ffi::HMR_I16 | ffi::HMR_F16 | ffi::HMR_BF16 => 2,
        ffi::HMR_I32 | ffi::HMR_F32 => 4,
        _ => 8,
    }
}

/// Whether `csrc/elementwise.hip`'s dispatch accepts a unary op on these dtypes (`unary`).
fn unary_supported(code: i32, dt_in: i32, dt_out: i32) -> bool {
    if code == ffi::HMR_UNARY_LOGICAL_NOT {
        return dt_out == ffi::HMR_BOOL;
    }
    if dt_out != dt_in {
        return false;
    }
    let int_op = matches!(
        code,
        ffi::HMR_UNARY_NEG | ffi::HMR_UNARY_ABS | ffi::HMR_UNARY_RELU | ffi::HMR_UNARY_SIGN
    );
    if dt_in == ffi::HMR_BOOL {
        code == ffi::HMR_UNARY_SIGN
    } else if is_int(dt_in) {
        int_op
    } else {
        is_float(dt_in) && (0..ffi::HMR_UNARY_LOGICAL_NOT).contains(&code)
    }
}

/// Whether `binary_kernel` accepts a binary op with operands of `dt_in` and output `dt_out`.
fn binary_supported(code: i32, dt_in: i32, dt_out: i32) -> bool {
    if (ffi::HMR_BINARY_GREATER..=ffi::HMR_BINARY_NOT_EQUAL).contains(&code) {
        return dt_out == ffi::HMR_BOOL;
    }
    if dt_out != dt_in {
        return false;
    }
    if code == ffi::HMR_BINARY_LOGICAL_AND || code == ffi::HMR_BINARY_LOGICAL_OR {
        return dt_in == ffi::HMR_BOOL;
    }
    if dt_in == ffi::HMR_BOOL {
        return matches!(
            code,
            ffi::HMR_BINARY_ADD
                | ffi::HMR_BINARY_MAXIMUM
                | ffi::HMR_BINARY_MUL
                | ffi::HMR_BINARY_MINIMUM
        );
    }
    if is_int(dt_in) {
        return matches!(
            code,
            ffi::HMR_BINARY_ADD
                | ffi::HMR_BINARY_SUB
                | ffi::HMR_BINARY_MUL
                | ffi::HMR_BINARY_POW
                | ffi::HMR_BINARY_MAXIMUM
                | ffi::HMR_BINARY_MINIMUM
        );
    }
    is_float(dt_in) && (0..ffi::HMR_BINARY_GREATER).contains(&code)
}

/// The fusion view of a node, `None` for a node that can't be part of a fused kernel (not a P1
/// op, or a combination the precompiled kernels reject, which then report it as they do today).
fn classify(node: &IrNode) -> Option<Op> {
    let pw = node.pw.as_ref()?;
    #[allow(irrefutable_let_patterns)] // `TestJit` exists in test builds only.
    let NodePayload::Fusible(op) = &node.payload else {
        return None;
    };
    let dt_out = pw.out.dtype;
    let dt = |k: usize| pw.input(k).map(|l| l.dtype);
    let op = match *op {
        FusibleOp::Unary { op_code, .. } => {
            let dt_in = dt(0)?;
            unary_supported(op_code, dt_in, dt_out).then_some(Op {
                kind: Kind::Unary,
                code: op_code,
                dt_in,
                dt_out,
                flag: 0,
                imm: [0; 2],
            })?
        }
        FusibleOp::Binary { op_code, .. } => {
            let dt_in = dt(0)?;
            (dt(1)? == dt_in && binary_supported(op_code, dt_in, dt_out)).then_some(Op {
                kind: Kind::Binary,
                code: op_code,
                dt_in,
                dt_out,
                flag: 0,
                imm: [0; 2],
            })?
        }
        FusibleOp::BinaryConstant {
            op_code,
            bits,
            constant_first,
            ..
        } => {
            let dt_in = dt(0)?;
            binary_supported(op_code, dt_in, dt_out).then_some(Op {
                kind: Kind::Constant,
                code: op_code,
                dt_in,
                dt_out,
                flag: u8::from(constant_first),
                imm: [bits, 0],
            })?
        }
        FusibleOp::BinaryScalar {
            op_code,
            scalar,
            scalar_first,
            ..
        } => {
            let dt_in = dt(0)?;
            let mode = match op_code {
                ffi::HMR_BINARY_MUL => 0,
                ffi::HMR_BINARY_DIV if scalar_first => 2,
                ffi::HMR_BINARY_DIV => 1,
                _ => return None,
            };
            (is_float(dt_in) && dt_out == dt_in).then_some(Op {
                kind: Kind::Scalar,
                code: op_code,
                dt_in,
                dt_out,
                flag: mode,
                imm: [scalar.to_bits(), 0],
            })?
        }
        FusibleOp::Fused {
            op_code,
            ref c,
            coefficient,
            small,
            ..
        } => {
            let dt_in = dt(0)?;
            let three = matches!(op_code, ffi::HMR_FUSED_ADDCMUL | ffi::HMR_FUSED_ADDCDIV);
            let two = matches!(op_code, ffi::HMR_FUSED_SCALED_ADD | ffi::HMR_FUSED_LERP);
            let same = dt(1)? == dt_in && (!three || dt(2)? == dt_in);
            let ok = is_float(dt_in)
                && dt_out == dt_in
                && same
                && ((three && c.is_some()) || (two && c.is_none()));
            ok.then_some(Op {
                kind: if three { Kind::Fused3 } else { Kind::Fused2 },
                code: op_code,
                dt_in,
                dt_out,
                flag: u8::from(small != 0),
                imm: [coefficient.to_bits(), 0],
            })?
        }
        FusibleOp::Where { .. } => {
            let ok = dt(0)? == ffi::HMR_BOOL && dt(1)? == dt_out && dt(2)? == dt_out;
            ok.then_some(Op {
                kind: Kind::Where,
                code: 0,
                dt_in: dt_out,
                dt_out,
                flag: 0,
                imm: [0; 2],
            })?
        }
        FusibleOp::WhereConstant {
            ref x_desc,
            x_bits,
            ref y_desc,
            y_bits,
            ..
        } => {
            if dt(0)? != ffi::HMR_BOOL {
                return None;
            }
            if let Some(t) = dt(1)
                && t != dt_out
            {
                return None;
            }
            let flag = u8::from(x_desc.is_none()) | (u8::from(y_desc.is_none()) << 1);
            // One tensor branch at most besides the condition (both tensors is `Where`).
            if flag == 0 || (flag == 3) != dt(1).is_none() {
                return None;
            }
            Op {
                kind: Kind::WhereConstant,
                code: 0,
                dt_in: dt_out,
                dt_out,
                flag,
                imm: [x_bits, y_bits],
            }
        }
        FusibleOp::CopyCast { .. } => Op {
            kind: Kind::Cast,
            code: 0,
            dt_in: dt(0)?,
            dt_out,
            flag: 0,
            imm: [0; 2],
        },
        FusibleOp::Fill { bits, .. } => Op {
            kind: Kind::Fill,
            code: 0,
            dt_in: dt_out,
            dt_out,
            flag: 0,
            imm: [bits, 0],
        },
        FusibleOp::Triangle {
            diagonal,
            upper,
            matrix: [rows, cols],
            ..
        } => {
            let dt_in = dt(0)?;
            // The kernel finds the row and column from the element's index (§24.3 rule 6), with
            // both sizes packed in one immediate.
            let fits = rows < 1 << 31 && cols < 1 << 31 && dt_in == dt_out;
            fits.then_some(Op {
                kind: Kind::Triangle,
                code: 0,
                dt_in,
                dt_out,
                flag: u8::from(upper),
                imm: [diagonal as u64, ((rows as u64) << 32) | cols as u64],
            })?
        }
        FusibleOp::Concat { .. } => {
            let c = pw.concat.as_ref()?;
            let ok = (0..c.parts as usize).all(|k| dt(k) == Some(dt_out));
            ok.then_some(Op {
                kind: Kind::Concat,
                code: 0,
                dt_in: dt_out,
                dt_out,
                flag: c.parts,
                imm: [0; 2],
            })?
        }
        FusibleOp::ChannelAffine { .. } => {
            let c = opmath(dt_out);
            let ok = is_float(dt_out) && dt(0)? == dt_out && dt(1)? == c && dt(2)? == c;
            ok.then_some(Op {
                kind: Kind::ChannelAffine,
                code: 0,
                dt_in: dt_out,
                dt_out,
                flag: 0,
                imm: [0; 2],
            })?
        }
        _ => return None,
    };
    Some(op)
}

/// The dtype a float dtype is computed in (its computation type as a dtype).
fn opmath(dt: i32) -> i32 {
    if dt == ffi::HMR_F64 {
        ffi::HMR_F64
    } else {
        ffi::HMR_F32
    }
}

/// The most plan nodes one recorded node stands for ([`expand`]).
const MAX_EXPANSION: usize = 4;
// Plan nodes are numbered in 7 bits (`arg_code`).
const _: () = assert!(super::queue::MAX_GROUP_NODES * MAX_EXPANSION <= 0x80);

/// Calls `push(op, args)` for the plan nodes that the recorded node `op` with operands `args`
/// stands for; the first one gets number `first` in the plan, and the last one is the node's
/// value. Only a `ChannelAffine` is more than one: `x * alpha + beta` in opmath, with the
/// conversions of `x` and of the result for half precision, the nodes that
/// `x.to(opmath).mul(alpha).add(beta).to(dtype)` would record.
fn expand(op: Op, args: &[Arg], first: usize, mut push: impl FnMut(Op, &[Arg])) {
    if op.kind != Kind::ChannelAffine {
        return push(op, args);
    }
    let (dt, c) = (op.dt_in, opmath(op.dt_in));
    let binary = |code| Op {
        kind: Kind::Binary,
        code,
        dt_in: c,
        dt_out: c,
        ..op
    };
    let cast = |dt_in, dt_out| Op {
        kind: Kind::Cast,
        dt_in,
        dt_out,
        ..op
    };
    let node = |k: usize| Arg::Node((first + k) as u8);
    let (mut x, mut n) = (args[0], 0);
    if dt != c {
        push(cast(dt, c), &[x]);
        (x, n) = (node(0), 1);
    }
    push(binary(ffi::HMR_BINARY_MUL), &[x, args[1]]);
    push(binary(ffi::HMR_BINARY_ADD), &[node(n), args[2]]);
    if dt != c {
        push(cast(c, dt), &[node(n + 1)]);
    }
}

/// Whether a recorded node may be part of a pointwise group at all.
#[track_caller]
pub(crate) fn is_pointwise(node: &IrNode) -> bool {
    classify(node).is_some()
}

/// Reductions (counting a variance and a softmax as one) in one reduction group (§24.3 rule 4).
pub(crate) const MAX_REDUCTIONS: usize = 4;

/// Whether evaluating a recorded pointwise node again costs more than storing its value and
/// loading it: F64 divisions, roots and transcendental functions, for which the device has no
/// fast instructions. A reduction leaves a group that computes one per element to the store
/// (`can_reduce_over` in the queue): it would evaluate it in each of its folds and once more
/// for the elements that are stored. `pow(2)` is a product.
#[track_caller]
pub(crate) fn is_costly(node: &IrNode) -> bool {
    let Some(op) = classify(node).filter(|op| op.dt_in == ffi::HMR_F64) else {
        return false;
    };
    match op.kind {
        Kind::Unary => (ffi::HMR_UNARY_EXP..=ffi::HMR_UNARY_GELU_TANH).contains(&op.code),
        Kind::Binary | Kind::Constant | Kind::Scalar => match op.code {
            ffi::HMR_BINARY_DIV => true,
            ffi::HMR_BINARY_POW => op.kind != Kind::Constant || f64::from_bits(op.imm[0]) != 2.0,
            _ => false,
        },
        _ => false,
    }
}

/// Whether a recorded node is a `triu` / `tril`, whose fused code finds the row and column from
/// the element's index in a pointwise domain: it stays out of reduction groups and of the parts
/// a concat absorbs (§24.3 rule 6).
#[track_caller]
pub(crate) fn is_triangle(node: &IrNode) -> bool {
    matches!(
        node.payload,
        NodePayload::Fusible(FusibleOp::Triangle { .. })
    )
}

/// Whether a recorded node is a reduction a reduction group may hold (§24.3): layouts with a
/// reduction recorded by `reduce`, `var` or `softmax`.
#[track_caller]
pub(crate) fn is_reduction(node: &IrNode) -> bool {
    #[allow(irrefutable_let_patterns)] // `TestJit` exists in test builds only.
    let NodePayload::Fusible(op) = &node.payload else {
        return false;
    };
    node.pw.as_ref().is_some_and(|p| p.red.is_some())
        && matches!(
            op,
            FusibleOp::Reduce { .. } | FusibleOp::Var { .. } | FusibleOp::Softmax { .. }
        )
}

// ---------------------------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arg {
    /// The value of plan node `n`.
    Node(u8),
    /// External input slot `k`.
    Ext(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum TensorKind {
    /// Element `i` of the domain is element `i` of the tensor.
    Linear = 0,
    /// Every element is element 0 (all strides zero).
    Uniform = 1,
    /// General strides over the merged dimensions (on the row path: 1 along the last one).
    Strided = 2,
    /// On the row path: one element per row (stride 0 along the last merged dimension).
    Row = 3,
}

impl TensorKind {
    /// Whether the kernel's arguments hold the tensor's strides.
    fn has_strides(self) -> bool {
        matches!(self, TensorKind::Strided | TensorKind::Row)
    }
}

/// The row path of a plan (`review/M5.md` §33.2 A): every tensor has stride 0 or 1 along the
/// last merged dimension, so the threads share out the rows, compute the coordinates of a row
/// once and go through it [`VECTOR`] elements at a time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Rows {
    /// Rows: the product of the other merged dimensions.
    count: i64,
    /// Threads per row: a power of two, 256 when a row takes whole blocks.
    lanes: i64,
    /// Blocks per row (1 when a block holds one row or more).
    blocks: i64,
}

impl Rows {
    /// The division of `count` rows of `len` elements: as many threads per row as it has
    /// vectors, rounded down to a power of two, or whole blocks for longer rows.
    fn new(count: i64, len: i64) -> Rows {
        let threads = i64::from(THREADS);
        let vectors = blocks_of(len, VECTOR);
        let lanes = threads.min(1 << vectors.ilog2());
        Rows {
            count,
            lanes,
            blocks: if lanes == threads {
                blocks_of(vectors, threads)
            } else {
                1
            },
        }
    }

    /// Whether every row index fits 32 bits, whose divisions are much faster.
    fn narrow(&self) -> bool {
        self.count <= i64::from(u32::MAX)
    }
}

#[derive(Clone, Debug)]
struct PlanNode {
    op: Op,
    args: [Arg; MAX_PW_INPUTS],
    nargs: u8,
    /// The concat part whose elements alone compute the node (§21.5).
    place: Option<u8>,
}

#[derive(Clone, Debug)]
struct Tensor {
    dtype: i32,
    kind: TensorKind,
    ptr: u64,
    strides: [i64; MAX_PW_DIMS],
    /// The concat part whose elements alone access the tensor (its pointer is shifted).
    place: Option<u8>,
}

/// The concat parts of a plan: along merged dimension `axis`, part `j` covers coordinates
/// `bounds[j]..bounds[j + 1]`.
#[derive(Clone, Debug)]
struct Regions {
    axis: usize,
    parts: usize,
    bounds: [i64; MAX_CONCAT_PARTS + 1],
}

fn place_code(p: Option<u8>) -> u8 {
    p.unwrap_or(u8::MAX)
}

/// The fused kernel of a closed group: everything needed to look it up, generate it and launch
/// it.
#[derive(Clone, Debug)]
pub(crate) struct FusedPlan {
    nodes: Vec<PlanNode>,
    ext: Vec<Tensor>,
    /// `(plan node, tensor)`.
    stores: Vec<(u8, Tensor)>,
    ndim: usize,
    sizes: [i64; MAX_PW_DIMS],
    numel: i64,
    vec4: bool,
    rows: Option<Rows>,
    regions: Option<Regions>,
    /// The group nodes the kernel computes (one may be several plan nodes, [`expand`]).
    sources: Vec<usize>,
    pub(crate) signature: Box<[u8]>,
}

/// `n / size`, rounded up.
fn blocks_of(n: i64, size: i64) -> i64 {
    (n + size - 1) / size
}

/// How a closed pointwise group is submitted.
#[derive(Debug)]
pub(crate) enum Plan {
    /// Nothing to do: no node is stored or feeds a stored node.
    Empty,
    /// One node is needed: its precompiled kernel (group node index).
    Single(usize),
    /// Every node through its precompiled kernel (the group is outside the fused kernel's
    /// limits).
    PerNode,
    Fused(Box<FusedPlan>),
    /// A reduction group's kernel (§24.4).
    Reduce(Box<RedPlan>),
}

/// The symbol of a pointwise plan's kernel.
pub(crate) const POINTWISE_KERNEL_NAME: &str = "homura_fused_pointwise";

/// Plans the submission of a pointwise group of two or more nodes. `stored_outside(n)` tells
/// whether node `n`'s output is held by user code or autograd, or read by the operation that
/// closes the group (R215).
#[track_caller]
pub(crate) fn plan_group(group: &Group, stored_outside: impl Fn(&IrNode) -> bool) -> Plan {
    if let super::ir::GroupKind::Reduction(_) = group.kind {
        return reduce::plan_reduction(group, stored_outside);
    }
    plan_pointwise(group, stored_outside)
}

/// The elementwise plan of a group: of a pointwise group, or of a reduction group whose
/// reductions are all dead (what is left are nodes over its full domain).
#[track_caller]
fn plan_pointwise(group: &Group, stored_outside: impl Fn(&IrNode) -> bool) -> Plan {
    // Every group of two or more nodes passes here, so the working sets of a group's size are
    // arrays: each allocation avoided is about 1 % of a two-operation chain's host time (R246).
    let nodes = &group.nodes;
    let count = nodes.len();
    if count > MAX_FUSED_STORES {
        debug_assert!(false, "internal error: group over its node limit");
        return Plan::PerNode;
    }
    let mut ops = Vec::with_capacity(count);
    for node in nodes {
        match classify(node) {
            Some(op) => ops.push(Some(op)),
            None if is_reduction(node) => ops.push(None),
            None => return Plan::PerNode,
        }
    }
    let pw = |i: usize| {
        nodes[i]
            .pw
            .as_ref()
            .expect("pointwise node without layouts")
    };
    let domain = pw(0).domain;
    let place = |i: usize| nodes[i].place;
    // The group's concat (at most one, §21.5) and its node.
    let concat_node = (0..count).find(|&i| pw(i).concat.is_some());
    if (0..count).filter(|&i| pw(i).concat.is_some()).count() > 1 {
        debug_assert!(false, "internal error: two concats in one group");
        return Plan::PerNode;
    }
    // Where operand `k` of node `i` is read: a concat reads part `k` in part `k`'s elements.
    let read_place = |i: usize, k: usize| {
        if Some(i) == concat_node {
            Some(k as u8)
        } else {
            place(i)
        }
    };

    // Operands: the latest earlier node that wrote the operand's exact layout over the same
    // elements, else external. The join rules (§21.3) admit no other overlap between a read
    // and an earlier write.
    enum Src {
        Node(usize),
        Ext(PwLayout, Option<u8>),
    }
    let mut srcs: Vec<[Option<Src>; MAX_PW_INPUTS]> = Vec::with_capacity(count);
    for i in 0..count {
        let mut row: [Option<Src>; MAX_PW_INPUTS] = [None, None, None, None];
        for (k, slot) in row.iter_mut().enumerate() {
            let Some(l) = pw(i).input(k) else { continue };
            let at = read_place(i, k);
            let producer = (0..i).rev().find(|&j| pw(j).out == *l && place(j) == at);
            *slot = Some(match producer {
                Some(j) => Src::Node(j),
                None => Src::Ext(*l, at),
            });
        }
        srcs.push(row);
    }

    // Stores: outputs needed after the group, unless a later node overwrites them in place.
    let mut stored = [false; MAX_FUSED_STORES];
    for i in 0..count {
        let out = pw(i).out;
        let superseded = (i + 1..count).any(|j| {
            let o = pw(j).out;
            o.id == out.id
                && nodes[j].writes.iter().any(|w| {
                    nodes[i]
                        .writes
                        .iter()
                        .any(|v| v.range().overlaps(w.range()))
                })
        });
        stored[i] = !superseded && stored_outside(&nodes[i]);
    }
    // Needed nodes: stored ones and everything they read, transitively.
    let mut needed = stored;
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

    let mut index = [u8::MAX; MAX_FUSED_STORES];
    let mut plan_nodes: Vec<PlanNode> = Vec::with_capacity(live.len());
    // External inputs, distinct by layout and by the elements that read them.
    let mut ext_layouts: Vec<(PwLayout, Option<u8>)> = Vec::with_capacity(group.ext.len());
    for &i in &live {
        let Some(op) = ops[i] else {
            debug_assert!(
                false,
                "internal error: live reduction in an elementwise plan"
            );
            return Plan::PerNode;
        };
        let mut args = [Arg::Ext(0); MAX_PW_INPUTS];
        let mut nargs = 0u8;
        for s in srcs[i].iter().flatten() {
            args[nargs as usize] = match *s {
                Src::Node(j) => Arg::Node(index[j]),
                Src::Ext(l, at) => {
                    let k = match ext_layouts.iter().position(|e| *e == (l, at)) {
                        Some(k) => k,
                        None => {
                            ext_layouts.push((l, at));
                            ext_layouts.len() - 1
                        }
                    };
                    Arg::Ext(k as u8)
                }
            };
            nargs += 1;
        }
        expand(op, &args[..nargs as usize], plan_nodes.len(), |op, a| {
            let mut args = [Arg::Ext(0); MAX_PW_INPUTS];
            args[..a.len()].copy_from_slice(a);
            plan_nodes.push(PlanNode {
                op,
                args,
                nargs: a.len() as u8,
                place: place(i),
            });
        });
        index[i] = plan_nodes.len() as u8 - 1;
    }
    // Concat parts, when a live node computes on some of them only.
    let regions = concat_node
        .filter(|&c| live.iter().any(|&i| i == c || place(i).is_some()))
        .map(|c| pw(c).concat.as_deref().expect("concat node"));
    // The join rules keep a group's external inputs (keyed as here) within the limit and a
    // plan's are a subset of its group's, so the store set (which follows liveness) never
    // decides between fusing and node-by-node submission (§21.2, R244).
    debug_assert!(
        ext_layouts.len() <= group.ext.len() && group.ext.len() <= MAX_FUSED_INPUTS,
        "internal error: fused group over its input limit"
    );
    if ext_layouts.len() > MAX_FUSED_INPUTS {
        return Plan::PerNode;
    }

    // The tensors, with the strides of their merged dimensions and their kinds set below.
    let tensor = |l: &PwLayout, at: Option<u8>| Tensor {
        dtype: l.dtype,
        kind: TensorKind::Strided,
        ptr: l.element_ptr(),
        strides: [0; MAX_PW_DIMS],
        place: at,
    };
    let mut ext: Vec<Tensor> = ext_layouts.iter().map(|(l, at)| tensor(l, *at)).collect();
    let store_nodes = || live.iter().copied().filter(|&i| stored[i]);
    let mut stores: Vec<(u8, Tensor)> = Vec::with_capacity(live.len());
    stores.extend(store_nodes().map(|i| (index[i], tensor(&pw(i).out, place(i)))));

    // Merge neighbouring dimensions that are contiguous with each other in every tensor; a
    // concat's dimension stays alone (its coordinate picks the part).
    let nd = domain.ndim as usize;
    let layouts = || (ext_layouts.iter().map(|(l, _)| l)).chain(store_nodes().map(|i| &pw(i).out));
    let axis = regions.map(|c| c.axis as usize);
    let mut maxis = 0usize;
    let mut sizes = [0i64; MAX_PW_DIMS];
    let mut mnd = 0usize;
    for d in 0..nd {
        let size = domain.sizes[d];
        let alone = axis.is_some_and(|a| d == a || d == a + 1);
        if axis == Some(d) {
            maxis = mnd;
        }
        let joins = mnd > 0
            && !alone
            && layouts()
                .zip(ext.iter().chain(stores.iter().map(|(_, t)| t)))
                .all(|(l, t)| l.strides[d].checked_mul(size) == Some(t.strides[mnd - 1]));
        if joins {
            sizes[mnd - 1] *= size;
        } else {
            sizes[mnd] = size;
            mnd += 1;
        }
        for (l, t) in layouts().zip(ext.iter_mut().chain(stores.iter_mut().map(|(_, t)| t))) {
            t.strides[mnd - 1] = l.strides[d];
        }
    }
    let mut contiguous = [0i64; MAX_PW_DIMS];
    let mut acc = 1i64;
    for d in (0..mnd).rev() {
        contiguous[d] = acc;
        acc *= sizes[d];
    }
    let kind_of = |st: &[i64; MAX_PW_DIMS]| {
        if st[..mnd] == contiguous[..mnd] {
            TensorKind::Linear
        } else if st[..mnd].iter().all(|&s| s == 0) {
            TensorKind::Uniform
        } else {
            TensorKind::Strided
        }
    };
    for t in ext.iter_mut().chain(stores.iter_mut().map(|(_, t)| t)) {
        t.kind = kind_of(&t.strides);
    }
    let tensors = || ext.iter().chain(stores.iter().map(|(_, t)| t));
    let strided = tensors().any(|t| t.kind == TensorKind::Strided);
    // No vector path with arithmetic on 8- and 16-bit integers: the device compiler (ROCm 10.2
    // hipRTC, gfx1201) combines the four lanes of `x + x` on I16 into 64-bit shifts and leaves
    // two stray bits of a neighbouring lane in the result (§22, found by the random programs of
    // `tests/rocm_fusion.rs`). Their scalar loop is correct.
    let narrow = |dt: i32| matches!(dt, ffi::HMR_U8 | ffi::HMR_I8 | ffi::HMR_I16);
    let narrow_math = plan_nodes
        .iter()
        .any(|n| narrow(n.op.dt_in) || narrow(n.op.dt_out));
    let vec4 = !strided
        && regions.is_none()
        && !narrow_math
        && tensors()
            .all(|t| t.kind == TensorKind::Uniform || t.ptr % (4 * elem_bytes(t.dtype)) == 0);
    // The row path, for tensors read or written in rows of neighbouring elements, or read once
    // per row (a batch norm's coefficients, a bias over the last dimension). Which path a plan
    // takes changes its speed only.
    let last = mnd.saturating_sub(1);
    let rows = (strided
        && mnd >= 2
        && sizes[last] >= MIN_ROW
        && regions.is_none()
        && !narrow_math
        && ext.iter().all(|t| matches!(t.strides[last], 0 | 1))
        && stores.iter().all(|(_, t)| t.strides[last] == 1))
    .then(|| Rows::new(sizes[..last].iter().product(), sizes[last]));
    if rows.is_some() {
        for t in &mut ext {
            if t.kind == TensorKind::Strided && t.strides[last] == 0 {
                t.kind = TensorKind::Row;
            }
        }
    }
    let mut plan = FusedPlan {
        nodes: plan_nodes,
        ext,
        stores,
        ndim: if strided || regions.is_some() { mnd } else { 0 },
        sizes,
        numel: domain.numel(),
        vec4,
        rows,
        regions: regions.map(|c| Regions {
            axis: maxis,
            parts: c.parts as usize,
            bounds: c.bounds,
        }),
        sources: live,
        signature: Box::new([]),
    };
    plan.signature = plan.encode_signature();
    Plan::Fused(Box::new(plan))
}

fn arg_code(a: Arg) -> u8 {
    match a {
        Arg::Node(n) => n,
        Arg::Ext(k) => 0x80 | k,
    }
}

impl FusedPlan {
    /// Group nodes the kernel computes.
    pub(crate) fn node_count(&self) -> usize {
        self.sources.len()
    }

    /// The path of the kernel, for its signature: 0 element by element, 1 vectors over the whole
    /// domain, from 2 on rows (whether a row takes several blocks and its index 64 bits). The
    /// threads per row are an argument, so that one kernel serves the rows of every length up to
    /// a block's: a model's images of several sizes would each compile their own otherwise.
    fn path_code(&self) -> u8 {
        match self.rows {
            Some(r) => 2 + u8::from(r.blocks > 1) + 2 * u8::from(!r.narrow()),
            None => u8::from(self.vec4),
        }
    }

    fn encode_signature(&self) -> Box<[u8]> {
        // Exact, so that the box takes the buffer as it is.
        let args: usize = self.nodes.iter().map(|n| n.nargs as usize).sum();
        let len = 8 + 3 * self.ext.len() + 4 * self.stores.len() + 7 * self.nodes.len() + args;
        let mut s = Vec::with_capacity(len);
        s.extend_from_slice(&[
            SIGNATURE_VERSION,
            self.path_code(),
            self.ndim as u8,
            self.ext.len() as u8,
            self.stores.len() as u8,
            self.nodes.len() as u8,
        ]);
        match &self.regions {
            Some(r) => s.extend_from_slice(&[r.parts as u8, r.axis as u8]),
            None => s.extend_from_slice(&[0, 0]),
        }
        for t in &self.ext {
            s.extend_from_slice(&[t.dtype as u8, t.kind as u8, place_code(t.place)]);
        }
        for (p, t) in &self.stores {
            s.extend_from_slice(&[*p, t.dtype as u8, t.kind as u8, place_code(t.place)]);
        }
        for n in &self.nodes {
            s.extend_from_slice(&[
                n.op.kind as u8,
                n.op.code as u8,
                n.op.dt_in as u8,
                n.op.dt_out as u8,
                n.op.flag,
                n.nargs,
                place_code(n.place),
            ]);
            for a in &n.args[..n.nargs as usize] {
                s.push(arg_code(*a));
            }
        }
        debug_assert_eq!(s.len(), len);
        s.into_boxed_slice()
    }

    /// One line for `HOMURA_FUSION_LOG=1`.
    pub(crate) fn describe(&self) -> String {
        let mut s = String::new();
        for (p, n) in self.nodes.iter().enumerate() {
            let _ = write!(
                s,
                "{}{:?}#{}",
                if p == 0 { "" } else { "," },
                n.op.kind,
                n.op.code
            );
        }
        let _ = write!(
            s,
            " ext={} stores={} ndim={} vec4={} rows={} parts={} group_nodes={:?}",
            self.ext.len(),
            self.stores.len(),
            self.ndim,
            self.vec4,
            match self.rows {
                Some(r) => format!("{}x{}", r.lanes, r.blocks),
                None => "0".to_string(),
            },
            self.regions.as_ref().map_or(0, |r| r.parts),
            self.sources
        );
        s
    }

    /// The words of the kernel's argument struct, in the order `source` reads them.
    fn arguments(&self) -> Vec<u64> {
        let mut w =
            Vec::with_capacity(8 + 7 * (self.ext.len() + self.stores.len()) + 2 * self.nodes.len());
        w.push(self.numel as u64);
        for &s in &self.sizes[..self.ndim] {
            w.push(s as u64);
        }
        if let Some(r) = &self.rows {
            w.push(r.count as u64);
            w.push(r.blocks as u64);
            w.push(u64::from(r.lanes.trailing_zeros()));
        }
        if let Some(r) = &self.regions {
            for &b in &r.bounds[1..r.parts] {
                w.push(b as u64);
            }
        }
        for t in self.ext.iter().chain(self.stores.iter().map(|(_, t)| t)) {
            w.push(t.ptr);
            if t.kind.has_strides() {
                for &s in &t.strides[..self.ndim] {
                    w.push(s as u64);
                }
            }
        }
        for n in &self.nodes {
            for &v in &n.op.imm[..imm_words(n.op.kind)] {
                w.push(v);
            }
        }
        debug_assert!(w.len() <= MAX_ARG_WORDS);
        w
    }

    /// The blocks of a launch.
    fn grid(&self) -> u32 {
        let threads = i64::from(THREADS);
        let blocks = match self.rows {
            Some(r) if r.blocks > 1 => r.count.saturating_mul(r.blocks),
            Some(r) => blocks_of(r.count, threads / r.lanes),
            None if self.vec4 => blocks_of(blocks_of(self.numel, VECTOR), threads),
            None => blocks_of(self.numel, threads),
        };
        blocks.clamp(1, MAX_BLOCKS) as u32
    }

    /// Launches the fused kernel on `ctx`'s stream (inside `RocmExec`).
    pub(crate) fn launch(&self, ctx: &Context, kernel: &JitKernel) -> Result<(), Failure> {
        let mut words = self.arguments();
        let mut args = [words.as_mut_ptr().cast::<c_void>()];
        // SAFETY: `words` is the argument struct `source` declares (one array of 64-bit words);
        // every pointer in it addresses a buffer the group's nodes keep alive until the kernel
        // is queued, and every element the kernel touches lies inside its tensor's layout.
        unsafe { kernel.launch(ctx, [self.grid(), 1, 1], [THREADS, 1, 1], 0, &mut args) }
    }

    /// The self-contained hipRTC source of this plan's kernel; a function of the signature only.
    pub(crate) fn source(&self) -> String {
        let mut s = String::with_capacity(48 * 1024);
        s.push_str(RTC_PRELUDE);
        for (name, text) in EMBEDDED_HEADERS {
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

    fn emit_kernel(&self, s: &mut String) {
        let nd = self.ndim;
        let nw = self.arguments().len();
        let _ = writeln!(s, "struct Args {{ unsigned long w[{nw}]; }};");
        s.push_str(
            "extern \"C\" __global__ __launch_bounds__(256) void homura_fused_pointwise(Args a) {\n  using namespace hmr;\n",
        );
        let mut w = 0usize;
        let _ = writeln!(s, "  const long n = (long)a.w[{w}];");
        w += 1;
        for d in 0..nd {
            let _ = writeln!(s, "  const long sz{d} = (long)a.w[{w}];");
            w += 1;
        }
        if self.rows.is_some() {
            let _ = writeln!(
                s,
                "  const long rows = (long)a.w[{w}];\n  const long row_blocks = (long)a.w[{}];\n  const int lanes_log2 = (int)a.w[{}];",
                w + 1,
                w + 2
            );
            w += 3;
        }
        if let Some(r) = &self.regions {
            for j in 1..r.parts {
                let _ = writeln!(s, "  const long kb{j} = (long)a.w[{w}];");
                w += 1;
            }
        }
        let tensors: Vec<(&str, usize, &Tensor)> = self
            .ext
            .iter()
            .enumerate()
            .map(|(k, t)| ("p", k, t))
            .chain(
                self.stores
                    .iter()
                    .enumerate()
                    .map(|(k, (_, t))| ("q", k, t)),
            )
            .collect();
        for &(pre, k, t) in &tensors {
            let ty = storage_type(t.dtype);
            let cv = if pre == "p" { "const " } else { "" };
            let _ = writeln!(s, "  {cv}{ty} *{pre}{k} = g_ptr<{cv}{ty}>(a.w[{w}]);");
            w += 1;
            if t.kind.has_strides() {
                for d in 0..nd {
                    let _ = writeln!(s, "  const long {pre}{k}s{d} = (long)a.w[{w}];");
                    w += 1;
                }
            }
        }
        // Immediates, converted once.
        for (j, n) in self.nodes.iter().enumerate() {
            emit_immediates(s, j, &n.op, w);
            w += imm_words(n.op.kind);
        }
        debug_assert_eq!(w, nw);
        // Uniform inputs are read once.
        for (k, t) in self.ext.iter().enumerate() {
            if t.kind == TensorKind::Uniform {
                let _ = writeln!(s, "  const {} u{k} = p{k}[0];", storage_type(t.dtype));
            }
        }
        if let Some(rows) = self.rows {
            self.emit_row_path(s, rows);
            s.push_str("}\n");
            return;
        }
        s.push_str("  const long step = (long)gridDim.x * blockDim.x;\n");
        if self.vec4 {
            s.push_str("  const long groups = (n + 3) / 4;\n");
            s.push_str(
                "  for (long g = (long)blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += step) {\n",
            );
            s.push_str("    const long i0 = 4 * g;\n    if (i0 + 4 <= n) {\n");
            for (k, t) in self.ext.iter().enumerate() {
                if t.kind == TensorKind::Linear {
                    let ty = storage_type(t.dtype);
                    let _ = writeln!(
                        s,
                        "      const V4<{ty}> l{k} = *reinterpret_cast<const V4<{ty}> *>(p{k} + i0);"
                    );
                }
            }
            for (k, (_, t)) in self.stores.iter().enumerate() {
                let _ = writeln!(s, "      V4<{}> o{k};", storage_type(t.dtype));
            }
            s.push_str("#pragma unroll\n      for (int e = 0; e < 4; ++e) {\n");
            if self.nodes.iter().any(|n| n.op.kind == Kind::Triangle) {
                s.push_str("        const long i = i0 + e;\n");
            }
            self.emit_body(s, "        ", |k, t| match t.kind {
                TensorKind::Uniform => format!("u{k}"),
                _ => format!("l{k}.v[e]"),
            });
            for (k, (p, t)) in self.stores.iter().enumerate() {
                let _ = writeln!(s, "        o{k}.v[e] = g_raw<{}>(v{p});", t.dtype);
            }
            s.push_str("      }\n");
            for (k, (_, t)) in self.stores.iter().enumerate() {
                let ty = storage_type(t.dtype);
                // One element of memory, whatever the domain (the value read broadcast): the
                // others lie outside the tensor (R252).
                if t.kind == TensorKind::Uniform {
                    let _ = writeln!(s, "      if (g == 0) q{k}[0] = o{k}.v[0];");
                } else {
                    let _ = writeln!(s, "      *reinterpret_cast<V4<{ty}> *>(q{k} + i0) = o{k};");
                }
            }
            s.push_str("    } else {\n      for (int e = 0; e < 4; ++e) {\n");
            s.push_str("        const long i = i0 + e < n ? i0 + e : n - 1;\n");
            self.emit_body(s, "        ", |k, t| match t.kind {
                TensorKind::Uniform => format!("u{k}"),
                _ => format!("p{k}[i]"),
            });
            for (k, (p, t)) in self.stores.iter().enumerate() {
                let end = if t.kind == TensorKind::Uniform {
                    "1"
                } else {
                    "n"
                };
                let _ = writeln!(
                    s,
                    "        if (i0 + e < {end}) q{k}[i0 + e] = g_raw<{}>(v{p});",
                    t.dtype
                );
            }
            s.push_str("      }\n    }\n  }\n}\n");
            return;
        }
        s.push_str(
            "  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {\n",
        );
        if nd > 0 {
            s.push_str("    long r = i;\n");
            for d in (1..nd).rev() {
                let _ = writeln!(s, "    const long c{d} = r % sz{d};\n    r /= sz{d};");
            }
            s.push_str("    const long c0 = r;\n");
        }
        let index = |pre: &str, k: usize, t: &Tensor| -> String {
            match t.kind {
                TensorKind::Linear => "i".to_string(),
                TensorKind::Uniform => "0".to_string(),
                TensorKind::Strided | TensorKind::Row => {
                    let terms: Vec<String> =
                        (0..nd).map(|d| format!("c{d} * {pre}{k}s{d}")).collect();
                    format!("({})", terms.join(" + "))
                }
            }
        };
        let load = |k: usize, t: &Tensor| match t.kind {
            TensorKind::Uniform => format!("u{k}"),
            _ => format!("p{k}[{}]", index("p", k, t)),
        };
        let stores = |s: &mut String, ind: &str, at: Option<u8>| {
            for (k, (p, t)) in self.stores.iter().enumerate() {
                if t.place == at {
                    let _ = writeln!(
                        s,
                        "{ind}q{k}[{}] = g_raw<{}>(v{p});",
                        index("q", k, t),
                        t.dtype
                    );
                }
            }
        };
        if let Some(r) = &self.regions {
            // The concat's parts (§21.5): each thread computes the nodes of the part its element
            // lies in, then the value of the concat, then the nodes over the whole output.
            let concat = self.nodes.iter().position(|n| n.op.kind == Kind::Concat);
            self.emit_loads(s, "    ", None, load);
            if let Some(c) = concat {
                let _ = writeln!(s, "    {} vc;", reg_type(self.nodes[c].op.dt_out));
            }
            for j in 0..r.parts {
                let cond = if j == 0 {
                    format!("if (c{} < kb1) ", r.axis)
                } else if j + 1 < r.parts {
                    format!("else if (c{} < kb{}) ", r.axis, j + 1)
                } else {
                    "else ".to_string()
                };
                let _ = writeln!(s, "    {cond}{{");
                let at = Some(j as u8);
                self.emit_loads(s, "      ", at, load);
                self.emit_nodes(s, "      ", at);
                stores(s, "      ", at);
                if let Some(c) = concat {
                    let n = &self.nodes[c];
                    let _ = writeln!(
                        s,
                        "      vc = g_reg<{t}>(g_raw<{t}>({}));",
                        arg_expr(n.args[j]),
                        t = n.op.dt_out
                    );
                }
                s.push_str("    }\n");
            }
            self.emit_nodes(s, "    ", None);
        } else {
            self.emit_loads(s, "    ", None, load);
            self.emit_nodes(s, "    ", None);
        }
        stores(s, "    ", None);
        s.push_str("  }\n}\n");
    }

    /// The loops of the row path ([`Rows`]): each thread finds the coordinates of its row, reads
    /// what the row reads once and goes through the vectors `lane, lane + step, ...` of the row;
    /// the elements after the last whole vector go one by one. The start of a row need not be
    /// aligned to a vector (`R4`).
    fn emit_row_path(&self, s: &mut String, rows: Rows) {
        let last = self.ndim - 1;
        let _ = writeln!(s, "  const long vectors = (sz{last} + 3) / 4;");
        if rows.blocks > 1 {
            s.push_str(
                "  const long blocks = rows * row_blocks;\n  for (long b = blockIdx.x; b < blocks; b += gridDim.x) {\n    const long row = b / row_blocks;\n    const long first = (b - row * row_blocks) * 256 + threadIdx.x;\n    const long step = row_blocks * 256;\n",
            );
        } else {
            s.push_str(
                "  const int lanes = 1 << lanes_log2;\n  for (long b = blockIdx.x; (b << (8 - lanes_log2)) < rows; b += gridDim.x) {\n    const long row = (b << (8 - lanes_log2)) + (threadIdx.x >> lanes_log2);\n    if (row >= rows) continue;\n    const long first = threadIdx.x & (lanes - 1);\n    const long step = lanes;\n",
            );
        }
        // The coordinates of the row over the outer dimensions.
        let ty = if rows.narrow() { "unsigned" } else { "long" };
        let _ = writeln!(s, "    {ty} r = ({ty})row;");
        for d in (1..last).rev() {
            let _ = writeln!(
                s,
                "    const long c{d} = r % ({ty})sz{d};\n    r /= ({ty})sz{d};"
            );
        }
        s.push_str("    const long c0 = r;\n");
        // Where the row starts in each tensor.
        let tensors = (self.ext.iter().enumerate().map(|(k, t)| ("p", k, t))).chain(
            self.stores
                .iter()
                .enumerate()
                .map(|(k, (_, t))| ("q", k, t)),
        );
        for (pre, k, t) in tensors {
            let base = match t.kind {
                TensorKind::Linear => format!("row * sz{last}"),
                TensorKind::Uniform => continue,
                TensorKind::Strided | TensorKind::Row => (0..last)
                    .map(|d| format!("c{d} * {pre}{k}s{d}"))
                    .collect::<Vec<_>>()
                    .join(" + "),
            };
            let _ = writeln!(s, "    const long {pre}{k}b = {base};");
            if t.kind == TensorKind::Row {
                let _ = writeln!(s, "    const {} u{k} = p{k}[p{k}b];", storage_type(t.dtype));
            }
        }
        let once = |t: &Tensor| matches!(t.kind, TensorKind::Uniform | TensorKind::Row);
        let triangle = self.nodes.iter().any(|n| n.op.kind == Kind::Triangle);
        s.push_str(
            "    for (long v = first; v < vectors; v += step) {\n      const long j = 4 * v;\n",
        );
        let _ = writeln!(s, "      if (j + 4 <= sz{last}) {{");
        for (k, t) in self.ext.iter().enumerate().filter(|(_, t)| !once(t)) {
            let ty = storage_type(t.dtype);
            let _ = writeln!(
                s,
                "        const R4<{ty}> l{k} = *reinterpret_cast<const R4<{ty}> *>(p{k} + p{k}b + j);"
            );
        }
        for (k, (_, t)) in self.stores.iter().enumerate() {
            let _ = writeln!(s, "        R4<{}> o{k};", storage_type(t.dtype));
        }
        s.push_str("#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n");
        let index = |s: &mut String| {
            if triangle {
                let _ = writeln!(s, "          const long i = row * sz{last} + j + e;");
            }
        };
        index(s);
        self.emit_body(s, "          ", |k, t| match once(t) {
            true => format!("u{k}"),
            false => format!("l{k}.v[e]"),
        });
        for (k, (p, t)) in self.stores.iter().enumerate() {
            let _ = writeln!(s, "          o{k}.v[e] = g_raw<{}>(v{p});", t.dtype);
        }
        s.push_str("        }\n");
        for (k, (_, t)) in self.stores.iter().enumerate() {
            let ty = storage_type(t.dtype);
            let _ = writeln!(
                s,
                "        *reinterpret_cast<R4<{ty}> *>(q{k} + q{k}b + j) = o{k};"
            );
        }
        let _ = writeln!(
            s,
            "      }} else {{\n        for (int e = 0; j + e < sz{last}; ++e) {{"
        );
        index(s);
        self.emit_body(s, "          ", |k, t| match once(t) {
            true => format!("u{k}"),
            false => format!("p{k}[p{k}b + j + e]"),
        });
        for (k, (p, t)) in self.stores.iter().enumerate() {
            let _ = writeln!(
                s,
                "          q{k}[q{k}b + j + e] = g_raw<{}>(v{p});",
                t.dtype
            );
        }
        s.push_str("        }\n      }\n    }\n  }\n");
    }

    /// Loads of the external inputs (`load(k, tensor)` gives the raw element) and the nodes,
    /// for a plan without concat parts.
    fn emit_body(&self, s: &mut String, ind: &str, load: impl Fn(usize, &Tensor) -> String) {
        self.emit_loads(s, ind, None, load);
        self.emit_nodes(s, ind, None);
    }

    /// Loads of the external inputs read in the elements of part `at` (all elements: `None`).
    fn emit_loads(
        &self,
        s: &mut String,
        ind: &str,
        at: Option<u8>,
        load: impl Fn(usize, &Tensor) -> String,
    ) {
        for (k, t) in self.ext.iter().enumerate() {
            if t.place != at {
                continue;
            }
            let _ = writeln!(
                s,
                "{ind}const {} x{k} = g_reg<{}>({});",
                reg_type(t.dtype),
                t.dtype,
                load(k, t)
            );
        }
    }

    /// The nodes computed in the elements of part `at` (all elements: `None`).
    fn emit_nodes(&self, s: &mut String, ind: &str, at: Option<u8>) {
        for (j, n) in self.nodes.iter().enumerate() {
            if n.place != at {
                continue;
            }
            let cast = cast_form(
                &n.op,
                n.args[0],
                j,
                |p| Some(self.nodes[p].op),
                || self.nodes.iter().map(|m| &m.args[..m.nargs as usize]),
            );
            let expr = node_expr(j, &n.op, cast, |i| arg_expr(n.args[i]));
            let _ = writeln!(s, "{ind}const {} v{j} = {expr};", reg_type(n.op.dt_out));
        }
    }
}

/// Declares the immediates of plan node `j` (op `op`), read from argument word `w` on.
fn emit_immediates(s: &mut String, j: usize, op: &Op, w: usize) {
    match op.kind {
        Kind::Constant => {
            let _ = writeln!(
                s,
                "  const {} k{j} = g_reg<{}>(g_bits<{}>(a.w[{w}]));",
                reg_type(op.dt_in),
                op.dt_in,
                op.dt_in
            );
        }
        Kind::Scalar | Kind::Fused2 | Kind::Fused3 => {
            let _ = writeln!(
                s,
                "  const {} k{j} = static_cast<{}>(__longlong_as_double((long long)a.w[{w}]));",
                reg_type(op.dt_in),
                reg_type(op.dt_in)
            );
        }
        Kind::WhereConstant => {
            let t = op.dt_out;
            let _ = writeln!(
                s,
                "  const {r} kx{j} = g_reg<{t}>(g_bits<{t}>(a.w[{w}]));\n  const {r} ky{j} = g_reg<{t}>(g_bits<{t}>(a.w[{}]));",
                w + 1,
                r = reg_type(t)
            );
        }
        Kind::Fill => {
            let t = op.dt_out;
            let _ = writeln!(
                s,
                "  const {} k{j} = g_reg<{t}>(g_bits<{t}>(a.w[{w}]));",
                reg_type(t)
            );
        }
        Kind::Triangle => {
            let _ = writeln!(
                s,
                "  const long kd{j} = (long)a.w[{w}];\n  const long kc{j} = (long)(a.w[{v}] & 0xffffffffUL);\n  const long kr{j} = (long)(a.w[{v}] >> 32);",
                v = w + 1
            );
        }
        _ => {}
    }
}

/// How a conversion is written. The registers of F16 and BF16 values are `float`s that may hold
/// more than the dtype does, so a conversion rounds what it reads and what it gives; the device
/// compiler can't drop a rounding that changes nothing (`f32_to_f16` hides its operand).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CastForm {
    /// Both roundings.
    Full,
    /// To F32 or F64 from a half precision value that its register holds rounded: the register.
    Widen,
    /// From F32 to half precision, read by no node: the stores round it, once.
    Stored,
}

/// The form of plan node `j` (op `op` with first operand `arg`), among nodes with the ops
/// `node_op(p)` (`None` for a reduction) and the operands `operands()`.
fn cast_form<'a, I: Iterator<Item = &'a [Arg]>>(
    op: &Op,
    arg: Arg,
    j: usize,
    node_op: impl Fn(usize) -> Option<Op>,
    operands: impl Fn() -> I,
) -> CastForm {
    let half = |dt: i32| matches!(dt, ffi::HMR_F16 | ffi::HMR_BF16);
    if op.kind != Kind::Cast {
        return CastForm::Full;
    }
    if half(op.dt_in) && matches!(op.dt_out, ffi::HMR_F32 | ffi::HMR_F64) {
        // A loaded element is exact, and so is a conversion's result: another node reads it here.
        let exact = match arg {
            Arg::Ext(_) => true,
            Arg::Node(p) => node_op(p as usize).is_some_and(|o| o.kind == Kind::Cast),
        };
        if exact {
            return CastForm::Widen;
        }
    }
    let read = || {
        operands()
            .flatten()
            .any(|a| matches!(*a, Arg::Node(p) if p as usize == j))
    };
    if op.dt_in == ffi::HMR_F32 && half(op.dt_out) && !read() {
        return CastForm::Stored;
    }
    CastForm::Full
}

/// The expression of plan node `j` (op `op`, a conversion in the form `cast`) over its operands
/// (`a(i)` gives operand `i`).
fn node_expr(j: usize, op: &Op, cast: CastForm, a: impl Fn(usize) -> String) -> String {
    let (dt, c) = (op.dt_in, op.code);
    match op.kind {
        Kind::Unary => format!("g_un<{c}, {dt}>({})", a(0)),
        Kind::Binary => format!("g_bin<{c}, {dt}>({}, {})", a(0), a(1)),
        Kind::Constant if op.flag != 0 => format!("g_bin<{c}, {dt}>(k{j}, {})", a(0)),
        Kind::Constant => format!("g_bin<{c}, {dt}>({}, k{j})", a(0)),
        Kind::Scalar => format!("ScalarOp<{dt}>::f({}, k{j}, {})", a(0), op.flag),
        Kind::Fused2 => format!(
            "Fused2<{c}, {dt}>::f({}, {}, k{j}, {})",
            a(0),
            a(1),
            if op.flag != 0 { "true" } else { "false" }
        ),
        Kind::Fused3 => format!("Fused3<{c}, {dt}>::f({}, {}, {}, k{j})", a(0), a(1), a(2)),
        Kind::Where => format!("({} != 0 ? {} : {})", a(0), a(1), a(2)),
        Kind::WhereConstant => match op.flag {
            1 => format!("({} != 0 ? kx{j} : {})", a(0), a(1)),
            2 => format!("({} != 0 ? {} : ky{j})", a(0), a(1)),
            _ => format!("({} != 0 ? kx{j} : ky{j})", a(0)),
        },
        Kind::Cast if cast != CastForm::Full => {
            format!("static_cast<{}>({})", reg_type(op.dt_out), a(0))
        }
        Kind::Cast => format!(
            "g_reg<{o}>(convert<{o}, {i}>(g_raw<{i}>({})))",
            a(0),
            o = op.dt_out,
            i = op.dt_in
        ),
        Kind::Fill => format!("k{j}"),
        // Row `(i / cols) % rows` and column `i % cols` of element `i` (the domain is
        // the output's shape without size-1 dimensions, in the same order).
        Kind::Triangle => format!(
            "((i % kc{j}) - (i / kc{j}) % kr{j} {} kd{j} ? {} : ({})0)",
            if op.flag != 0 { ">=" } else { "<=" },
            a(0),
            reg_type(op.dt_out)
        ),
        // Computed per part (`emit_kernel`).
        Kind::Concat => "vc".to_string(),
        Kind::ChannelAffine => unreachable!("expanded by the planner"),
    }
}

fn arg_expr(a: Arg) -> String {
    match a {
        Arg::Node(p) => format!("v{p}"),
        Arg::Ext(k) => format!("x{k}"),
    }
}

fn imm_words(kind: Kind) -> usize {
    match kind {
        Kind::Constant | Kind::Scalar | Kind::Fused2 | Kind::Fused3 | Kind::Fill => 1,
        Kind::WhereConstant | Kind::Triangle => 2,
        _ => 0,
    }
}

fn storage_type(dt: i32) -> &'static str {
    match dt {
        ffi::HMR_BOOL | ffi::HMR_U8 => "uint8_t",
        ffi::HMR_I8 => "int8_t",
        ffi::HMR_I16 => "int16_t",
        ffi::HMR_I32 => "int32_t",
        ffi::HMR_I64 => "int64_t",
        ffi::HMR_F16 | ffi::HMR_BF16 => "uint16_t",
        ffi::HMR_F32 => "float",
        _ => "double",
    }
}

/// The type a value of dtype `dt` has in a register: the computation type for floats.
fn reg_type(dt: i32) -> &'static str {
    match dt {
        ffi::HMR_F16 | ffi::HMR_BF16 | ffi::HMR_F32 => "float",
        ffi::HMR_F64 => "double",
        _ => storage_type(dt),
    }
}

/// Declarations hipRTC doesn't provide that `csrc/homura_rocm.h`, `elem.hpp` and `elem_ops.hpp`
/// use under `__HIPCC_RTC__` (their `#include`s are skipped there).
const RTC_PRELUDE: &str = r#"// homura fused elementwise kernel (generated, src/backend/rocm/fusion.rs)
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long uint64_t;
typedef unsigned long uintptr_t;
#define INT64_MAX 0x7fffffffffffffffL
#define INT64_MIN (-INT64_MAX - 1)
#define M_PI 3.14159265358979323846
#define M_2_SQRTPI 1.12837916709551257390
#define M_SQRT1_2 0.70710678118654752440
namespace std {
template <class T> struct make_unsigned { using type = T; };
template <> struct make_unsigned<signed char> { using type = unsigned char; };
template <> struct make_unsigned<short> { using type = unsigned short; };
template <> struct make_unsigned<int> { using type = unsigned int; };
template <> struct make_unsigned<long> { using type = unsigned long; };
template <> struct make_unsigned<long long> { using type = unsigned long long; };
template <class T> using make_unsigned_t = typename make_unsigned<T>::type;
template <class T> inline constexpr bool is_unsigned_v = T(0) < T(-1);
}
"#;

/// The headers every fused kernel embeds, in order.
const EMBEDDED_HEADERS: [(&str, &str); 3] = [
    ("homura_rocm.h", include_str!("../../../csrc/homura_rocm.h")),
    ("elem.hpp", include_str!("../../../csrc/elem.hpp")),
    ("elem_ops.hpp", include_str!("../../../csrc/elem_ops.hpp")),
];

/// Register-level wrappers over `elem_ops.hpp`'s functors, dispatching on the dtype exactly as
/// `csrc/elementwise.hip` does (`unary`, `binary_kernel`).
const RTC_GLUE: &str = r#"
namespace hmr {
namespace {
template <class T>
struct alignas(4 * sizeof(T)) V4 {
    T v[4];
};
// The pointer in an argument word. Through the global address space, or the compiler couldn't know
// that it isn't one to shared or stack memory and would address all of them (flat accesses).
template <class T>
__device__ inline T *g_ptr(unsigned long w) {
    return (T *)(__attribute__((address_space(1))) T *)w;
}
// Four elements at any element's address (these devices load and store unaligned vectors).
template <class T>
struct R4 {
    T v[4];
};
template <int DT>
__device__ inline auto g_reg(typename Elem<DT>::T v) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return up<DT>(v);
    } else {
        return v;
    }
}
template <int DT, class R>
__device__ inline typename Elem<DT>::T g_raw(R r) {
    if constexpr (Elem<DT>::kind == kFloat) {
        return down<DT>(r);
    } else {
        return r;
    }
}
template <int DT>
__device__ inline typename Elem<DT>::T g_bits(unsigned long w) {
    typename Elem<DT>::T t;
    __builtin_memcpy(&t, &w, sizeof t);
    return t;
}
template <int OP, int DT, class R>
__device__ inline auto g_un(R x) {
    if constexpr (OP == HMR_UNARY_LOGICAL_NOT) {
        return static_cast<uint8_t>(!(x != 0));
    } else if constexpr (DT == HMR_BOOL) {
        return x;
    } else if constexpr (Elem<DT>::kind == kInt) {
        return IntUnary<OP, DT>()(x);
    } else {
        return FloatUnary<OP, DT>::f(x);
    }
}
template <int OP, int DT, class R>
__device__ inline auto g_bin(R x, R y) {
    if constexpr (OP >= HMR_BINARY_GREATER && OP <= HMR_BINARY_NOT_EQUAL) {
        return static_cast<uint8_t>(Compare<OP, DT>::cmp(x, y));
    } else if constexpr (OP == HMR_BINARY_LOGICAL_OR) {
        return BoolBinary<true>()(x, y);
    } else if constexpr (OP == HMR_BINARY_LOGICAL_AND) {
        return BoolBinary<false>()(x, y);
    } else if constexpr (DT == HMR_BOOL) {
        if constexpr (OP == HMR_BINARY_ADD || OP == HMR_BINARY_MAXIMUM) {
            return BoolBinary<true>()(x, y);
        } else {
            return BoolBinary<false>()(x, y);
        }
    } else if constexpr (Elem<DT>::kind == kInt) {
        return IntBinary<OP, DT>()(x, y);
    } else {
        return FloatBinary<OP, DT>::f(x, y);
    }
}
}  // namespace
}  // namespace hmr
"#;
