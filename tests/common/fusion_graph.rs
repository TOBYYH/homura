//! Random elementwise programs for the fusion differential test (M5 step 3, §21.8 item 3).
//!
//! A [`Program`] is a list of tensor operations generated from a seed. [`run`] replays it on
//! any device, so the same program can run on the CPU and on the GPU with `HOMURA_JIT=0` or
//! `HOMURA_JIT=1`, and the final tensors are compared by [`digest`].
//!
//! The generator covers what decides grouping: view inputs (transposed, narrowed, broadcast,
//! strided), transposed views of intermediates, in-place writes (also through views), scalars
//! and constants, fills, casts, early drops of intermediates, several independent lanes
//! (more than the per-thread limit of open groups), lanes of one shape that later meet, and
//! operands of another dtype, converted for the operation, broadcast along either dimension.
//!
//! Two modes:
//! - [`Mode::Bits`]: F32 / F64 / integer / Bool lanes on random bit patterns (special values
//!   included). Fusion keeps every such value in its storage type, so `HOMURA_JIT=1` must give
//!   the bits of `HOMURA_JIT=0` (NaN payloads aside). Programs without transcendental functions
//!   must also give the CPU's bits.
//! - [`Mode::Exact`]: F16 / BF16 / F32 / I32 lanes on small integers, with operations whose
//!   results stay integers of magnitude <= 128. Every such value is exact in BF16 and F16, so
//!   rounding points (and so grouping) cannot change a bit, and all three runs must agree.
//!   Rounding semantics proper are tested by the controlled oracles of `tests/rocm_fusion.rs`.

#![allow(dead_code)]

use crate::rocm::{Words, bits, values};
use homura::{DType, Device, Scalar, Tensor};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Bits,
    Exact,
}

/// How an input is laid out on the device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum View {
    Plain,
    /// Built as `[cols, rows]` and transposed.
    Transpose,
    /// Built as `[rows, cols + 3]` and narrowed to columns `1..cols + 1`.
    Narrow,
    /// Built as `[1, cols]` and expanded (stride 0, not writable).
    Broadcast,
    /// Built as `[rows, cols, 2]` and `select(2, 1)` (column stride 2).
    Strided,
}

/// A second operand: a tensor slot or a scalar.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Arg {
    Slot(usize),
    Int(i64),
    Float(f64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Un {
    Neg,
    Abs,
    Relu,
    Sign,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Sin,
    Tanh,
    Sigmoid,
    Silu,
    Erf,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
}

/// A reduction (of floats, or an extremum of integers).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Red {
    Sum,
    Mean,
    /// Over one dimension only.
    Prod,
    /// Over both dimensions only (over one it also returns indices, which never fuses).
    Max,
    Min,
    Var,
    Std,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Ins {
    Input {
        dtype: DType,
        rows: usize,
        cols: usize,
        view: View,
        seed: u64,
    },
    Full {
        dtype: DType,
        rows: usize,
        cols: usize,
        value: Arg,
    },
    Unary(Un, usize),
    Binary(Bin, usize, Arg),
    Greater(usize, Arg),
    Less(usize, Arg),
    And(usize, usize),
    Or(usize, usize),
    Not(usize),
    Where(usize, Arg, Arg),
    Clamp(usize, Arg, Arg),
    Cast(usize, DType),
    Lerp(usize, usize, f64),
    Addcmul(usize, usize, usize, f64),
    Addcdiv(usize, usize, usize, f64),
    /// `slot.<op>_(arg)`: an in-place write (the slot may be a view).
    InPlace(Bin, usize, Arg),
    /// `slot.transpose(0, 1)` of a square slot: a second layout of the same buffer.
    Transpose(usize),
    /// `slot.narrow(dim, start, len)`: a part of a slot (a view).
    Narrow(usize, u8, usize, usize),
    /// `concat(parts[..n], dim)`.
    Concat([usize; 5], u8, u8),
    /// `slot.expand([rows, cols])` of a slot with a dimension of size 1 (a view).
    Expand(usize, usize, usize),
    /// `slot` reduced over its rows (bit 0) and columns (bit 1), kept with size 1.
    Reduce(Red, usize, u8),
    /// `slot.softmax(dim)`, or `log_softmax`.
    Softmax(usize, u8, bool),
    /// Releases the slot's tensor before the end of the program.
    Drop(usize),
}

impl Ins {
    /// Whether the instruction defines a new slot.
    fn defines(&self) -> bool {
        !matches!(self, Ins::InPlace(..) | Ins::Drop(_))
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    pub seed: u64,
    pub mode: Mode,
    pub ins: Vec<Ins>,
    /// Whether the CPU must give the GPU's bits (no transcendental function on any path).
    pub cpu_bitwise: bool,
}

/// What the generator knows about a slot.
#[derive(Clone, Copy)]
struct Meta {
    dtype: DType,
    rows: usize,
    cols: usize,
    lane: usize,
    /// Slots sharing a buffer share a family (the slot that created the buffer).
    family: usize,
    writable: bool,
    alive: bool,
    /// Bound on the magnitude of every element ([`Mode::Exact`]).
    mag: f64,
}

const SHAPES: [(usize, usize); 10] = [
    (1, 1),
    (1, 7),
    (5, 5),
    (3, 17),
    (16, 16),
    (37, 37),
    (8, 64),
    (64, 96),
    (129, 129),
    (256, 320),
];

/// The shapes of programs with reductions: also long rows and long columns, whose sums split.
const REDUCTION_SHAPES: [(usize, usize); 10] = [
    (1, 7),
    (5, 5),
    (3, 17),
    (37, 37),
    (8, 64),
    (64, 96),
    (129, 129),
    (300, 2),
    (8192, 8),
    (2, 20_000),
];

/// The exact-mode magnitude limit: integers up to 256 are exact in BF16.
const EXACT_MAG: f64 = 128.0;

struct Gen {
    w: Words,
    mode: Mode,
    ins: Vec<Ins>,
    meta: Vec<Meta>,
    cpu_bitwise: bool,
    reductions: bool,
}

impl Gen {
    fn below(&mut self, n: usize) -> usize {
        (self.w.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.w.next() % 100 < percent
    }

    fn push(&mut self, ins: Ins, meta: Meta) -> usize {
        debug_assert!(ins.defines());
        self.ins.push(ins);
        self.meta.push(meta);
        self.meta.len() - 1
    }

    fn lane_dtype(&mut self) -> DType {
        let r = self.below(100);
        match self.mode {
            Mode::Bits => match r {
                0..=34 => DType::F32,
                35..=49 => DType::F64,
                50..=64 => DType::I32,
                65..=74 => DType::I64,
                75..=82 => DType::I8,
                83..=89 => DType::U8,
                90..=94 => DType::I16,
                _ => DType::Bool,
            },
            Mode::Exact => match r {
                0..=34 => DType::F16,
                35..=69 => DType::BF16,
                70..=84 => DType::F32,
                _ => DType::I32,
            },
        }
    }

    fn input(&mut self, lane: usize, dtype: DType, rows: usize, cols: usize) -> usize {
        let view = match self.below(10) {
            0..=4 => View::Plain,
            5 => View::Transpose,
            6 => View::Narrow,
            7 => View::Broadcast,
            _ => View::Strided,
        };
        let seed = self.w.next();
        let id = self.meta.len();
        let mag = if dtype == DType::Bool { 1.0 } else { 8.0 };
        self.push(
            Ins::Input {
                dtype,
                rows,
                cols,
                view,
                seed,
            },
            Meta {
                dtype,
                rows,
                cols,
                lane,
                family: id,
                writable: view != View::Broadcast,
                alive: true,
                mag,
            },
        )
    }

    /// Alive slots of `shape`, preferring `lane` (nine times in ten).
    fn pick(
        &mut self,
        lane: usize,
        shape: (usize, usize),
        want: impl Fn(&Meta) -> bool,
    ) -> Option<usize> {
        let fits = |m: &Meta| m.alive && (m.rows, m.cols) == shape && want(m);
        let own: Vec<usize> = (0..self.meta.len())
            .filter(|&i| fits(&self.meta[i]) && self.meta[i].lane == lane)
            .collect();
        let any: Vec<usize> = (0..self.meta.len())
            .filter(|&i| fits(&self.meta[i]))
            .collect();
        let from = if !own.is_empty() && (any.len() == own.len() || !self.chance(10)) {
            own
        } else {
            any
        };
        if from.is_empty() {
            return None;
        }
        // Prefer recent slots so chains get long.
        let n = from.len();
        let k = if self.chance(60) {
            n - 1 - self.below(n.min(3))
        } else {
            self.below(n)
        };
        Some(from[k])
    }

    /// A scalar operand for an operation on `dtype`.
    fn scalar(&mut self, dtype: DType) -> Arg {
        let small = self.below(7) as i64 - 3;
        if dtype.is_floating_point() {
            match self.mode {
                Mode::Exact => Arg::Float(small as f64),
                Mode::Bits => {
                    const F: [f64; 6] = [0.75, -1.5, 3.0, 1e-3, -0.0, 2.5e5];
                    Arg::Float(F[self.below(F.len())])
                }
            }
        } else if dtype == DType::Bool {
            Arg::Int(0)
        } else if dtype == DType::U8 {
            // A negative scalar overflows an unsigned dtype.
            Arg::Int(small.abs())
        } else {
            Arg::Int(small)
        }
    }

    /// `a`'s family members with a layout other than `a`'s (an in-place operand must not be one).
    fn aliases(&self, a: usize, b: usize) -> bool {
        a != b && self.meta[a].family == self.meta[b].family
    }

    fn mag_of(&self, a: Arg) -> f64 {
        match a {
            Arg::Slot(s) => self.meta[s].mag,
            Arg::Int(v) => v.unsigned_abs() as f64,
            Arg::Float(v) => v.abs(),
        }
    }

    /// A `concat` of 2 to 5 parts into a new slot of `shape` (like `rotate_half`): each part a
    /// narrow view of a lane slot (in any order) or a new input, with up to two operations
    /// on it first.
    fn concat_step(&mut self, lane: usize, shape: (usize, usize), dtype: DType) {
        let dims = [shape.0, shape.1];
        let dim = if dims[1] >= 2 && (dims[0] < 2 || self.chance(70)) {
            1
        } else {
            0
        };
        let size = dims[dim];
        if size < 2 {
            return;
        }
        let k = 2 + self.below((size - 1).min(4));
        // Part lengths: k - 1 distinct cut points.
        let mut cuts: Vec<usize> = Vec::new();
        while cuts.len() < k - 1 {
            let c = 1 + self.below(size - 1);
            if !cuts.contains(&c) {
                cuts.push(c);
            }
        }
        cuts.sort_unstable();
        let mut bounds = vec![0];
        bounds.extend(&cuts);
        bounds.push(size);
        let source = self.pick(lane, shape, |m| m.dtype == dtype);
        let mut parts = [0usize; 5];
        let mut mag = 0f64;
        // Narrowed pieces come from the source in reverse order (as `rotate_half` swaps halves).
        let mut from = size;
        let mut previous: Option<usize> = None;
        for j in 0..k {
            let len = bounds[j + 1] - bounds[j];
            let pshape = if dim == 1 {
                (shape.0, len)
            } else {
                (len, shape.1)
            };
            let id = self.meta.len();
            let same_shape =
                previous.is_some_and(|p| (self.meta[p].rows, self.meta[p].cols) == pshape);
            let mut slot = match source {
                // A part computed from the previous one: one group writes both.
                _ if same_shape && dtype != DType::Bool && self.chance(40) => {
                    let p = previous.unwrap();
                    let m = self.meta[p];
                    if source.is_some() {
                        from -= len;
                    }
                    let b = self.scalar(dtype);
                    let mag = m.mag + self.mag_of(b);
                    let out = Meta {
                        family: id,
                        writable: true,
                        mag,
                        ..m
                    };
                    if self.mode == Mode::Exact && mag > EXACT_MAG {
                        self.push(Ins::Unary(Un::Abs, p), Meta { mag: m.mag, ..out })
                    } else {
                        self.push(Ins::Binary(Bin::Add, p, b), out)
                    }
                }
                Some(a) if self.chance(75) => {
                    from -= len;
                    let m = self.meta[a];
                    self.push(
                        Ins::Narrow(a, dim as u8, from, len),
                        Meta {
                            rows: pshape.0,
                            cols: pshape.1,
                            lane,
                            ..m
                        },
                    )
                }
                _ => {
                    if source.is_some() {
                        from -= len;
                    }
                    self.input(lane, dtype, pshape.0, pshape.1)
                }
            };
            debug_assert!(slot >= id);
            for _ in 0..self.below(3) {
                let m = self.meta[slot];
                let id = self.meta.len();
                let out = Meta {
                    family: id,
                    writable: true,
                    ..m
                };
                slot = if dtype == DType::Bool {
                    self.push(Ins::Not(slot), out)
                } else if self.chance(50) {
                    let op = if dtype == DType::U8 { Un::Abs } else { Un::Neg };
                    self.push(Ins::Unary(op, slot), out)
                } else {
                    let b = self.scalar(dtype);
                    let mag = m.mag + self.mag_of(b);
                    if self.mode == Mode::Exact && mag > EXACT_MAG {
                        continue;
                    }
                    self.push(Ins::Binary(Bin::Add, slot, b), Meta { mag, ..out })
                };
            }
            mag = mag.max(self.meta[slot].mag);
            parts[j] = slot;
            previous = Some(slot);
        }
        let id = self.meta.len();
        self.push(
            Ins::Concat(parts, k as u8, dim as u8),
            Meta {
                dtype,
                rows: shape.0,
                cols: shape.1,
                lane,
                family: id,
                writable: true,
                alive: true,
                mag,
            },
        );
        // A part of length 1, broadcast back to the output's shape for later operations: the
        // same elements as the part's place in the concat, but read everywhere.
        if let Some(j) = (0..k).find(|&j| bounds[j + 1] - bounds[j] == 1)
            && self.chance(60)
        {
            let m = self.meta[parts[j]];
            self.push(
                Ins::Expand(parts[j], shape.0, shape.1),
                Meta {
                    rows: shape.0,
                    cols: shape.1,
                    writable: false,
                    ..m
                },
            );
        }
    }

    /// A softmax of a lane slot, or a reduction of one, up to two operations on the reduced
    /// values (row-level work of a reduction group), and usually their broadcast back to the
    /// lane's shape for later operations; the reduced tensor is often dropped then.
    fn reduce_step(&mut self, lane: usize, shape: (usize, usize)) {
        let exact = self.mode == Mode::Exact;
        let Some(a) = self.pick(lane, shape, |m| m.dtype != DType::Bool) else {
            return;
        };
        let m = self.meta[a];
        let is_float = m.dtype.is_floating_point();
        let id = self.meta.len();
        let out = Meta {
            lane,
            family: id,
            writable: true,
            alive: true,
            ..m
        };
        if is_float && !exact && self.chance(25) {
            let (dim, log) = (self.below(2) as u8, self.chance(40));
            self.cpu_bitwise = false;
            self.push(Ins::Softmax(a, dim, log), out);
            return;
        }
        let mut dims = 1 + self.below(3) as u8;
        let extent = |dims: u8| {
            (if dims & 1 != 0 { shape.0 } else { 1 }) * (if dims & 2 != 0 { shape.1 } else { 1 })
        };
        let op = if !is_float || (exact && extent(dims) as f64 * m.mag > EXACT_MAG) {
            [Red::Max, Red::Min][self.below(2)]
        } else if exact {
            Red::Sum
        } else {
            [
                Red::Sum,
                Red::Sum,
                Red::Mean,
                Red::Mean,
                Red::Prod,
                Red::Max,
                Red::Min,
                Red::Var,
                Red::Std,
            ][self.below(9)]
        };
        let mag = match op {
            Red::Max | Red::Min => {
                dims = 3;
                m.mag
            }
            Red::Prod => {
                dims = 1 + self.below(2) as u8;
                f64::INFINITY
            }
            _ => extent(dims) as f64 * m.mag,
        };
        if !matches!(op, Red::Max | Red::Min) {
            self.cpu_bitwise = false;
        }
        let reduced = Meta {
            rows: if dims & 1 != 0 { 1 } else { shape.0 },
            cols: if dims & 2 != 0 { 1 } else { shape.1 },
            mag,
            ..out
        };
        let mut slot = self.push(Ins::Reduce(op, a, dims), reduced);
        for _ in 0..self.below(3) {
            let m = self.meta[slot];
            let next = Meta {
                family: self.meta.len(),
                ..m
            };
            let old = slot;
            slot = if self.chance(50) {
                let op = if m.dtype == DType::U8 {
                    Un::Abs
                } else {
                    Un::Neg
                };
                self.push(Ins::Unary(op, slot), next)
            } else {
                let b = self.scalar(m.dtype);
                let mag = m.mag + self.mag_of(b);
                if exact && mag > EXACT_MAG {
                    continue;
                }
                self.push(Ins::Binary(Bin::Add, slot, b), Meta { mag, ..next })
            };
            if self.chance(50) {
                self.meta[old].alive = false;
                self.ins.push(Ins::Drop(old));
            }
        }
        if self.chance(75) {
            let m = self.meta[slot];
            let wide = self.push(
                Ins::Expand(slot, shape.0, shape.1),
                Meta {
                    rows: shape.0,
                    cols: shape.1,
                    writable: false,
                    ..m
                },
            );
            // The deviations from the reduced values, as a norm computes them.
            if self.chance(50) && (!exact || self.meta[a].mag + m.mag <= EXACT_MAG) {
                let id = self.meta.len();
                let mag = self.meta[a].mag + m.mag;
                self.push(
                    Ins::Binary(Bin::Sub, a, Arg::Slot(wide)),
                    Meta {
                        family: id,
                        mag,
                        ..out
                    },
                );
            }
            if self.chance(60) {
                self.meta[slot].alive = false;
                self.ins.push(Ins::Drop(slot));
            }
        }
    }

    /// An operation, half the time in place, of a lane slot with a new input of a dtype that
    /// promotes to the slot's: usually one with a size-1 dimension, which the operation converts
    /// and broadcasts. The input is dropped, so that half precision ones enter no other operation.
    fn mixed_step(&mut self, lane: usize, shape: (usize, usize)) {
        let exact = self.mode == Mode::Exact;
        let Some(a) = self.pick(lane, shape, |m| m.dtype != DType::Bool) else {
            return;
        };
        let m = self.meta[a];
        let from: &[DType] = match (m.dtype, exact) {
            (DType::F64, _) => &[DType::F32, DType::F16, DType::BF16, DType::I32],
            (DType::F32, _) => &[DType::F16, DType::BF16, DType::I32, DType::U8],
            (DType::F16 | DType::BF16, _) => &[DType::I32],
            (DType::I64, _) => &[DType::I32, DType::I16, DType::I8, DType::U8],
            (DType::I32, _) => &[DType::I16, DType::I8, DType::U8],
            (DType::I16, _) => &[DType::I8, DType::U8],
            _ => return,
        };
        // The values of an exact program are in [-8, 8].
        let from: Vec<DType> = from
            .iter()
            .copied()
            .filter(|&d| !(exact && d == DType::U8))
            .collect();
        let dtype = from[self.below(from.len())];
        let (rows, cols) = [(1, 1), (1, shape.1), (shape.0, 1), shape][self.below(4)];
        let b = self.input(lane, dtype, rows, cols);
        self.meta[b].alive = false;
        let op = [Bin::Add, Bin::Sub, Bin::Mul][self.below(3)];
        let mb = self.meta[b].mag;
        let mag = if op == Bin::Mul {
            m.mag * mb
        } else {
            m.mag + mb
        };
        if !exact || mag <= EXACT_MAG {
            if m.writable && self.chance(50) {
                self.ins.push(Ins::InPlace(op, a, Arg::Slot(b)));
                for x in self.meta.iter_mut().filter(|x| x.family == m.family) {
                    x.mag = x.mag.max(mag);
                }
            } else {
                let family = self.meta.len();
                let out = Meta {
                    lane,
                    family,
                    writable: true,
                    mag,
                    ..m
                };
                self.push(Ins::Binary(op, a, Arg::Slot(b)), out);
            }
        }
        self.ins.push(Ins::Drop(b));
    }

    /// One operation in `lane` (of `shape` and lane dtype `dtype`).
    fn step(&mut self, lane: usize, shape: (usize, usize), dtype: DType) {
        if self.reductions && self.chance(22) {
            self.reduce_step(lane, shape);
            return;
        }
        if self.chance(8) {
            self.concat_step(lane, shape, dtype);
            return;
        }
        if self.chance(6) {
            self.mixed_step(lane, shape);
            return;
        }
        let exact = self.mode == Mode::Exact;
        let Some(a) = self.pick(lane, shape, |_| true) else {
            self.input(lane, dtype, shape.0, shape.1);
            return;
        };
        let m = self.meta[a];
        let id = self.meta.len();
        let out = |dtype: DType, mag: f64| Meta {
            dtype,
            rows: shape.0,
            cols: shape.1,
            lane,
            family: id,
            writable: true,
            alive: true,
            mag,
        };
        let is_float = m.dtype.is_floating_point();
        let is_bool = m.dtype == DType::Bool;
        let r = self.below(100);
        // A second same-dtype operand or a scalar.
        let second = |g: &mut Gen| -> Arg {
            if g.chance(25) {
                g.scalar(m.dtype)
            } else {
                match g.pick(lane, shape, |x| x.dtype == m.dtype) {
                    Some(b) => Arg::Slot(b),
                    None => g.scalar(m.dtype),
                }
            }
        };
        match r {
            // Unary.
            0..=14 if !is_bool => {
                let ops: &[Un] = if !is_float || exact {
                    &[Un::Neg, Un::Abs, Un::Relu, Un::Sign]
                } else {
                    &[
                        Un::Neg,
                        Un::Abs,
                        Un::Relu,
                        Un::Sign,
                        Un::Exp,
                        Un::Log,
                        Un::Sqrt,
                        Un::Rsqrt,
                        Un::Sin,
                        Un::Tanh,
                        Un::Sigmoid,
                        Un::Silu,
                        Un::Erf,
                    ]
                };
                let op = ops[self.below(ops.len())];
                if !matches!(op, Un::Neg | Un::Abs | Un::Relu | Un::Sign) {
                    self.cpu_bitwise = false;
                }
                let neg_unsigned = op == Un::Neg && m.dtype == DType::U8;
                if neg_unsigned && exact {
                    return;
                }
                self.push(Ins::Unary(op, a), out(m.dtype, m.mag));
            }
            // Binary.
            15..=44 if !is_bool => {
                let b = second(self);
                let ops: &[Bin] = if exact {
                    &[Bin::Add, Bin::Sub, Bin::Mul, Bin::Max, Bin::Min]
                } else if is_float {
                    &[
                        Bin::Add,
                        Bin::Sub,
                        Bin::Mul,
                        Bin::Div,
                        Bin::Pow,
                        Bin::Max,
                        Bin::Min,
                    ]
                } else {
                    // Integer `div` is true division (promotes to the default float dtype).
                    &[Bin::Add, Bin::Sub, Bin::Mul, Bin::Div, Bin::Max, Bin::Min]
                };
                let op = ops[self.below(ops.len())];
                if op == Bin::Pow {
                    self.cpu_bitwise = false;
                }
                let (ma, mb) = (m.mag, self.mag_of(b));
                let mag = match op {
                    Bin::Add | Bin::Sub => ma + mb,
                    Bin::Mul => ma * mb,
                    _ => ma.max(mb),
                };
                if exact && mag > EXACT_MAG {
                    self.clamp(a, shape, lane, m);
                    return;
                }
                let dt = if op == Bin::Div && !is_float {
                    DType::F32
                } else {
                    m.dtype
                };
                self.push(Ins::Binary(op, a, b), out(dt, mag));
            }
            // Comparisons and logic.
            45..=54 => {
                if is_bool {
                    match self.pick(lane, shape, |x| x.dtype == DType::Bool) {
                        Some(b) if self.chance(70) => {
                            let ins = if self.chance(50) {
                                Ins::And(a, b)
                            } else {
                                Ins::Or(a, b)
                            };
                            self.push(ins, out(DType::Bool, 1.0));
                        }
                        _ => {
                            self.push(Ins::Not(a), out(DType::Bool, 1.0));
                        }
                    }
                } else {
                    let b = second(self);
                    let ins = if self.chance(50) {
                        Ins::Greater(a, b)
                    } else {
                        Ins::Less(a, b)
                    };
                    self.push(ins, out(DType::Bool, 1.0));
                }
            }
            // Selection (`where`, with constant branches as `masked_fill` uses).
            55..=64 => {
                let Some(c) = self.pick(lane, shape, |x| x.dtype == DType::Bool) else {
                    let b = self.scalar(m.dtype);
                    if !is_bool {
                        self.push(Ins::Greater(a, b), out(DType::Bool, 1.0));
                    }
                    return;
                };
                let y = if is_bool { Arg::Slot(a) } else { second(self) };
                let (x, y) = if self.chance(50) {
                    (Arg::Slot(a), y)
                } else {
                    (y, Arg::Slot(a))
                };
                let mag = self.mag_of(x).max(self.mag_of(y));
                self.push(Ins::Where(c, x, y), out(m.dtype, mag));
            }
            65..=69 if !is_bool => self.clamp(a, shape, lane, m),
            // Casts.
            70..=77 => {
                let to = match self.mode {
                    Mode::Bits => {
                        const D: [DType; 8] = [
                            DType::F32,
                            DType::F64,
                            DType::I32,
                            DType::I64,
                            DType::I8,
                            DType::U8,
                            DType::I16,
                            DType::Bool,
                        ];
                        D[self.below(D.len())]
                    }
                    Mode::Exact => {
                        const D: [DType; 5] =
                            [DType::F16, DType::BF16, DType::F32, DType::I32, DType::I16];
                        D[self.below(D.len())]
                    }
                };
                // A cast to the same dtype returns the tensor itself (same buffer and layout).
                let meta = if to == m.dtype {
                    Meta { lane, ..m }
                } else {
                    out(to, m.mag)
                };
                self.push(Ins::Cast(a, to), meta);
            }
            // Fused operations (floats).
            78..=84 if is_float => {
                let Some(b) = self.pick(lane, shape, |x| x.dtype == m.dtype) else {
                    return;
                };
                let c = self.pick(lane, shape, |x| x.dtype == m.dtype).unwrap_or(b);
                let r = self.below(3);
                if exact {
                    // addcmul with an integer value only.
                    let v: f64 = [1.0, 2.0, -1.0][self.below(3)];
                    let mag = m.mag + v.abs() * self.meta[b].mag * self.meta[c].mag;
                    if mag > EXACT_MAG {
                        self.clamp(a, shape, lane, m);
                        return;
                    }
                    self.push(Ins::Addcmul(a, b, c, v), out(m.dtype, mag));
                    return;
                }
                let ins = match r {
                    0 => Ins::Lerp(a, b, [0.25, 0.75, -0.5, 1.5][self.below(4)]),
                    1 => Ins::Addcmul(a, b, c, [0.5, -2.0, 1e-3][self.below(3)]),
                    _ => Ins::Addcdiv(a, b, c, [0.5, -2.0, 1e-3][self.below(3)]),
                };
                self.push(ins, out(m.dtype, f64::INFINITY));
            }
            // In-place writes.
            85..=92 if !is_bool && m.writable => {
                let b = second(self);
                if let Arg::Slot(b) = b
                    && self.aliases(a, b)
                {
                    return;
                }
                let ops: &[Bin] = if exact || !is_float {
                    &[Bin::Add, Bin::Sub, Bin::Mul, Bin::Max, Bin::Min]
                } else {
                    &[Bin::Add, Bin::Sub, Bin::Mul, Bin::Div]
                };
                // `maximum_` / `minimum_` don't exist; use add / mul for those.
                let op = match ops[self.below(ops.len())] {
                    Bin::Max => Bin::Add,
                    Bin::Min => Bin::Mul,
                    op => op,
                };
                let mag = match op {
                    Bin::Mul => m.mag * self.mag_of(b),
                    _ => m.mag + self.mag_of(b),
                };
                if exact && mag > EXACT_MAG {
                    return;
                }
                self.ins.push(Ins::InPlace(op, a, b));
                let family = m.family;
                for x in self.meta.iter_mut().filter(|x| x.family == family) {
                    x.mag = x.mag.max(mag);
                }
            }
            // A transposed view of a square intermediate.
            93..=95 if shape.0 == shape.1 && shape.0 > 1 => {
                let meta = Meta {
                    family: m.family,
                    lane,
                    ..m
                };
                self.push(Ins::Transpose(a), meta);
            }
            // A fill.
            96..=97 if !is_bool => {
                let value = self.scalar(m.dtype);
                let mag = self.mag_of(value);
                self.push(
                    Ins::Full {
                        dtype: m.dtype,
                        rows: shape.0,
                        cols: shape.1,
                        value,
                    },
                    out(m.dtype, mag),
                );
            }
            // An early drop.
            98..=99 => {
                let inputs = self
                    .ins
                    .iter()
                    .filter(|i| matches!(i, Ins::Input { .. }))
                    .count();
                if self.meta.len() > inputs + 2 {
                    self.meta[a].alive = false;
                    self.ins.push(Ins::Drop(a));
                }
            }
            _ => {}
        }
    }

    fn clamp(&mut self, a: usize, shape: (usize, usize), lane: usize, m: Meta) {
        let (lo, hi) = if m.dtype.is_floating_point() {
            (Arg::Float(-8.0), Arg::Float(8.0))
        } else if m.dtype == DType::U8 {
            (Arg::Int(1), Arg::Int(8))
        } else {
            (Arg::Int(-8), Arg::Int(8))
        };
        let id = self.meta.len();
        self.push(
            Ins::Clamp(a, lo, hi),
            Meta {
                dtype: m.dtype,
                rows: shape.0,
                cols: shape.1,
                lane,
                family: id,
                writable: true,
                alive: true,
                mag: 8.0_f64.min(m.mag),
            },
        );
    }
}

/// The elementwise program of `seed` (deterministic).
pub fn generate(seed: u64, mode: Mode) -> Program {
    generate_with(seed, mode, false)
}

/// The program of `seed` with reductions and softmaxes among its operations (M5 step 4, §24.10
/// item 3).
pub fn generate_reductions(seed: u64, mode: Mode) -> Program {
    generate_with(seed, mode, true)
}

fn generate_with(seed: u64, mode: Mode, reductions: bool) -> Program {
    let mut g = Gen {
        w: Words::new(seed ^ 0x5EED_F051_0000),
        mode,
        ins: Vec::new(),
        meta: Vec::new(),
        cpu_bitwise: true,
        reductions,
    };
    // Lanes: one (60 %), two or three (30 %), or ten interleaved (10 %: more than the eight
    // open groups a thread may have, so capacity closures happen).
    let nlanes = match g.below(10) {
        0..=5 => 1,
        6..=8 => 2 + g.below(2),
        _ => 10,
    };
    let mut lanes = Vec::new();
    for lane in 0..nlanes {
        // Lanes of one shape may meet (an operand from another lane merges their groups).
        let shape = if lane > 0 && g.chance(40) {
            lanes.iter().map(|&(_, s, _)| s).nth(g.below(lane)).unwrap()
        } else if reductions {
            REDUCTION_SHAPES[g.below(REDUCTION_SHAPES.len())]
        } else {
            SHAPES[g.below(SHAPES.len())]
        };
        let dtype = g.lane_dtype();
        let k = 1 + g.below(3);
        for _ in 0..k {
            g.input(lane, dtype, shape.0, shape.1);
        }
        lanes.push((lane, shape, dtype));
    }
    let steps = if nlanes == 10 {
        40 + g.below(40)
    } else {
        4 + g.below(28)
    };
    for s in 0..steps {
        let (lane, shape, dtype) = if nlanes == 10 {
            lanes[s % nlanes]
        } else {
            lanes[g.below(nlanes)]
        };
        g.step(lane, shape, dtype);
    }
    Program {
        seed,
        mode,
        ins: g.ins,
        cpu_bitwise: g.cpu_bitwise,
    }
}

fn scalar(a: Arg) -> Scalar {
    match a {
        Arg::Int(v) => Scalar::from(v),
        Arg::Float(v) => Scalar::from(v),
        Arg::Slot(_) => unreachable!(),
    }
}

fn operand(slots: &[Option<Tensor>], a: Arg) -> homura::Operand {
    match a {
        Arg::Slot(s) => homura::Operand::Tensor(slots[s].clone().expect("slot alive")),
        _ => homura::Operand::Scalar(scalar(a)),
    }
}

/// The input tensor of `seed` on the CPU (base shape `shape`).
fn input_values(mode: Mode, dtype: DType, shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    match mode {
        Mode::Bits => {
            values(dtype, n, seed).reshape(shape.iter().map(|&s| s as i64).collect::<Vec<_>>())
        }
        Mode::Exact => {
            let mut w = Words::new(seed);
            let v: Vec<i64> = (0..n)
                .map(|_| {
                    let r = w.next();
                    if dtype == DType::Bool {
                        (r & 1) as i64
                    } else {
                        (r % 17) as i64 - 8
                    }
                })
                .collect();
            Tensor::from_slice(&v, shape.to_vec()).to(dtype)
        }
    }
}

/// Runs `p` on `device`. `observe` is called between instructions (e.g. to query memory
/// statistics, which must not change results). Returns the tensors alive at the end.
pub fn run(p: &Program, device: Device, mut observe: impl FnMut(usize)) -> Vec<(usize, Tensor)> {
    let mut slots: Vec<Option<Tensor>> = Vec::new();
    for (step, ins) in p.ins.iter().enumerate() {
        observe(step);
        let s = |i: usize| -> &Tensor { slots[i].as_ref().expect("slot alive") };
        let t = match *ins {
            Ins::Input {
                dtype,
                rows,
                cols,
                view,
                seed,
            } => {
                let base: Vec<usize> = match view {
                    View::Plain => vec![rows, cols],
                    View::Transpose => vec![cols, rows],
                    View::Narrow => vec![rows, cols + 3],
                    View::Broadcast => vec![1, cols],
                    View::Strided => vec![rows, cols, 2],
                };
                let t = input_values(p.mode, dtype, &base, seed).to(device);
                Some(match view {
                    View::Plain => t,
                    View::Transpose => t.transpose(0, 1),
                    View::Narrow => t.narrow(1, 1, cols),
                    View::Broadcast => t.expand([rows as i64, cols as i64]),
                    View::Strided => t.select(2, 1),
                })
            }
            Ins::Full {
                dtype,
                rows,
                cols,
                value,
            } => Some(homura::full_with(
                [rows, cols],
                scalar(value),
                (dtype, device),
            )),
            Ins::Unary(op, a) => {
                let a = s(a);
                Some(match op {
                    Un::Neg => a.neg(),
                    Un::Abs => a.abs(),
                    Un::Relu => a.relu(),
                    Un::Sign => a.sign(),
                    Un::Exp => a.exp(),
                    Un::Log => a.log(),
                    Un::Sqrt => a.sqrt(),
                    Un::Rsqrt => a.rsqrt(),
                    Un::Sin => a.sin(),
                    Un::Tanh => a.tanh(),
                    Un::Sigmoid => a.sigmoid(),
                    Un::Silu => a.silu(),
                    Un::Erf => a.erf(),
                })
            }
            Ins::Binary(op, a, b) => {
                let (a, b) = (s(a), operand(&slots, b));
                Some(match op {
                    Bin::Add => a.add(b),
                    Bin::Sub => a.sub(b),
                    Bin::Mul => a.mul(b),
                    Bin::Div => a.div(b),
                    Bin::Pow => a.pow(b),
                    Bin::Max => a.maximum(b),
                    Bin::Min => a.minimum(b),
                })
            }
            Ins::Greater(a, b) => Some(s(a).greater(operand(&slots, b))),
            Ins::Less(a, b) => Some(s(a).less(operand(&slots, b))),
            Ins::And(a, b) => Some(s(a).logical_and(s(b))),
            Ins::Or(a, b) => Some(s(a).logical_or(s(b))),
            Ins::Not(a) => Some(s(a).logical_not()),
            Ins::Where(c, x, y) => {
                Some(homura::where_(s(c), operand(&slots, x), operand(&slots, y)))
            }
            Ins::Clamp(a, lo, hi) => Some(s(a).clamp(operand(&slots, lo), operand(&slots, hi))),
            Ins::Cast(a, dtype) => Some(s(a).to(dtype)),
            Ins::Lerp(a, b, w) => Some(s(a).lerp(s(b), w)),
            Ins::Addcmul(a, b, c, v) => Some(s(a).addcmul(s(b), s(c), v)),
            Ins::Addcdiv(a, b, c, v) => Some(s(a).addcdiv(s(b), s(c), v)),
            Ins::InPlace(op, a, b) => {
                let (a, b) = (s(a), operand(&slots, b));
                match op {
                    Bin::Add => a.add_(b),
                    Bin::Sub => a.sub_(b),
                    Bin::Mul => a.mul_(b),
                    Bin::Div => a.div_(b),
                    _ => unreachable!(),
                };
                None
            }
            Ins::Transpose(a) => Some(s(a).transpose(0, 1)),
            Ins::Narrow(a, dim, start, len) => Some(s(a).narrow(i64::from(dim), start as i64, len)),
            Ins::Expand(a, rows, cols) => Some(s(a).expand([rows as i64, cols as i64])),
            Ins::Concat(parts, n, dim) => {
                let ts: Vec<&Tensor> = parts[..n as usize].iter().map(|&p| s(p)).collect();
                Some(homura::concat(&ts, i64::from(dim)))
            }
            Ins::Reduce(op, a, dims) => {
                let a = s(a);
                let d: Vec<i64> = (0..2).filter(|d| dims & (1 << d) != 0).collect();
                Some(match op {
                    Red::Sum => a.sum_dim(d, true),
                    Red::Mean => a.mean_dim(d, true),
                    Red::Prod => a.prod_dim(d[0], true),
                    Red::Max => a.max().reshape([1, 1]),
                    Red::Min => a.min().reshape([1, 1]),
                    Red::Var => a.var_dim(d, 1, true),
                    Red::Std => a.std_dim(d, 0, true),
                })
            }
            Ins::Softmax(a, dim, false) => Some(s(a).softmax(i64::from(dim))),
            Ins::Softmax(a, dim, true) => Some(s(a).log_softmax(i64::from(dim))),
            Ins::Drop(a) => {
                slots[a] = None;
                None
            }
        };
        if ins.defines() {
            slots.push(t);
        }
    }
    slots
        .into_iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|t| (i, t)))
        .collect()
}

fn is_nan_bits(dtype: DType, b: u64) -> bool {
    match dtype {
        DType::F16 => b & 0x7c00 == 0x7c00 && b & 0x3ff != 0,
        DType::BF16 => b & 0x7f80 == 0x7f80 && b & 0x7f != 0,
        DType::F32 => b & 0x7f80_0000 == 0x7f80_0000 && b & 0x7f_ffff != 0,
        DType::F64 => {
            b & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000 && b & 0xf_ffff_ffff_ffff != 0
        }
        _ => false,
    }
}

/// FNV-1a of the tensor's bits with every NaN made one value (the bitwise class of M4.12: a
/// NaN only has to be a NaN), with its dtype and shape.
pub fn digest(t: &Tensor) -> u64 {
    let dtype = t.dtype();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for byte in v.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(dtype as u64);
    for &d in t.shape().as_slice() {
        eat(d as u64);
    }
    for b in bits(t) {
        eat(if is_nan_bits(dtype, b) { u64::MAX } else { b });
    }
    h
}
