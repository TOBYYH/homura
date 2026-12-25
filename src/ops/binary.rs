//! Elementwise binary and ternary operations, and in-place writes.

use super::{
    BinaryOp, Operand, UnaryOp, cast_and_expand_data, clone_data, common_device, fill_value,
    scalar_data, scalar_value,
};
use crate::backend;
use crate::dtype::ResultType;
use crate::shape::broadcast_shapes;
use crate::tensor::TensorData;
use crate::{DType, Device, Scalar, Shape, Tensor};

/// An operand resolved to its data, or a scalar.
enum Resolved {
    Tensor(TensorData),
    Scalar(Scalar),
}

impl Resolved {
    fn new(o: &Operand) -> Resolved {
        match o {
            Operand::Tensor(t) => Resolved::Tensor(t.data()),
            Operand::Scalar(s) => Resolved::Scalar(*s),
        }
    }

    fn add_to(&self, rt: &mut ResultType) {
        match self {
            Resolved::Tensor(t) => rt.tensor(t.dtype, t.layout.shape.len()),
            Resolved::Scalar(s) => rt.scalar(*s),
        };
    }

    fn is_bool(&self) -> bool {
        match self {
            Resolved::Tensor(t) => t.dtype == DType::Bool,
            Resolved::Scalar(s) => matches!(s, Scalar::Bool(_)),
        }
    }

    fn shape(&self) -> Shape {
        match self {
            Resolved::Tensor(t) => t.layout.shape.clone(),
            Resolved::Scalar(_) => Shape::scalar(),
        }
    }

    fn tensor(&self) -> Option<&TensorData> {
        match self {
            Resolved::Tensor(t) => Some(t),
            Resolved::Scalar(_) => None,
        }
    }

    /// The operand as data of `dtype`, broadcast to `shape`.
    #[track_caller]
    fn materialize(&self, dtype: DType, device: Device, shape: &Shape) -> TensorData {
        match self {
            Resolved::Tensor(t) => cast_and_expand_data(t, dtype, shape),
            Resolved::Scalar(s) => scalar_data(*s, dtype, device).expand_to(shape),
        }
    }

    fn branch(&self) -> backend::Branch<'_> {
        match self {
            Self::Tensor(t) => backend::Branch::Tensor(t),
            Self::Scalar(s) => backend::Branch::Constant(*s),
        }
    }

    #[track_caller]
    fn cast_and_expand(self, dtype: DType, shape: &Shape) -> Self {
        match self {
            Self::Tensor(t) => Self::Tensor(cast_and_expand_data(&t, dtype, shape)),
            scalar => scalar,
        }
    }
}

enum PointwiseOp {
    Binary(BinaryOp, TensorData, TensorData),
    Scalar(BinaryOp, TensorData, Scalar, bool),
    Select(TensorData, Resolved, Resolved),
    Unary(UnaryOp, TensorData),
}

/// The validated shape and resolved operands of an elementwise operation.
pub(super) struct Pointwise {
    pub(super) dtype: DType,
    device: Device,
    shape: Shape,
    op: Option<PointwiseOp>,
}

impl Pointwise {
    #[track_caller]
    fn write(&self, out: &TensorData) -> Result<(), backend::DeviceFailure> {
        match &self.op {
            Some(PointwiseOp::Binary(op, a, b)) => backend::binary(*op, out, a, b),
            Some(PointwiseOp::Scalar(op, a, s, first)) => {
                // Half products and quotients keep the scalar in their F32 computation type.
                if matches!(op, BinaryOp::Mul | BinaryOp::Div)
                    && matches!(a.dtype, DType::F16 | DType::BF16)
                {
                    backend::binary_scalar(*op, out, a, s.to_f64(), *first)
                } else {
                    backend::binary_constant(*op, out, a, *s, *first)
                }
            }
            Some(PointwiseOp::Select(cond, Resolved::Tensor(x), Resolved::Tensor(y))) => {
                backend::where_(out, cond, x, y)
            }
            Some(PointwiseOp::Select(cond, x, y)) => {
                backend::where_constant(out, cond, x.branch(), y.branch())
            }
            Some(PointwiseOp::Unary(op, x)) => backend::unary(*op, out, x),
            None => Ok(()),
        }
    }

    fn can_write_into(&self, dst: &TensorData) -> bool {
        if !matches!(dst.device(), Device::Rocm(_))
            || dst.device() != self.device
            || dst.dtype != self.dtype
            || dst.layout.shape != self.shape
            || dst.layout.may_overlap_internally()
        {
            return false;
        }
        let inputs = match &self.op {
            Some(PointwiseOp::Binary(_, a, b)) => [Some(a), Some(b), None],
            Some(PointwiseOp::Scalar(_, a, _, _) | PointwiseOp::Unary(_, a)) => {
                [Some(a), None, None]
            }
            Some(PointwiseOp::Select(cond, x, y)) => [Some(cond), x.tensor(), y.tensor()],
            None => return false,
        };
        if inputs.iter().flatten().any(|t| dst.partially_overlaps(t)) {
            return false;
        }
        #[cfg(feature = "rocm")]
        return backend::rocm::pointwise_layout_supported(dst, inputs);
        #[cfg(not(feature = "rocm"))]
        false
    }

    #[track_caller]
    pub(super) fn to_tensor(&self) -> Tensor {
        let out = Tensor::uninit_on(self.shape.clone(), self.dtype, self.device);
        if let Err(f) = self.write(&out.data()) {
            f.raise();
        }
        out
    }
}

#[track_caller]
fn device_of(operands: &[&Resolved]) -> Device {
    common_device(operands.iter().filter_map(|o| o.tensor()))
}

/// `op(lhs, rhs)` with broadcasting and type promotion. At least one operand must be a tensor.
#[track_caller]
pub(crate) fn binary_op(op: BinaryOp, lhs: Operand, rhs: Operand) -> Tensor {
    let out = prepare_binary(op, &lhs, &rhs).to_tensor();
    crate::autograd::formulas::binary(op, &lhs, &rhs, &out);
    out
}

#[track_caller]
pub(super) fn prepare_binary(op: BinaryOp, lhs: &Operand, rhs: &Operand) -> Pointwise {
    use BinaryOp::*;
    let (a, b) = (Resolved::new(lhs), Resolved::new(rhs));
    let device = device_of(&[&a, &b]);
    let mut rt = ResultType::new();
    a.add_to(&mut rt);
    b.add_to(&mut rt);
    let common = rt.result();
    let compute = match op {
        // True division: integers are divided as floats.
        Div if !common.is_floating_point() => crate::default_dtype(),
        LogicalAnd | LogicalOr => DType::Bool,
        _ => common,
    };
    // As in PyTorch, a bool operand is rejected before type promotion, also a single one
    // (`[2, 3] - [true, false]`) and a bool scalar.
    if op == Sub {
        match (a.is_bool(), b.is_bool()) {
            (true, true) => panic!(
                "Subtraction, the `-` operator, with two bool tensors is not supported. Use \
                 `not_equal()` (logical xor) instead."
            ),
            (true, false) | (false, true) => panic!(
                "Subtraction, the `-` operator, with a bool tensor is not supported. If you are \
                 trying to invert a mask, use `logical_not()` instead."
            ),
            (false, false) => {}
        }
    }
    if compute == DType::Bool && op == Pow {
        panic!("pow is not supported for bool tensors");
    }
    if compute.is_integral()
        && op == Pow
        && let Resolved::Scalar(s) = b
        && s.to_i64() < 0
    {
        panic!("Integers to negative integer powers are not allowed.");
    }
    let out_dtype = match op {
        Greater | GreaterEqual | Less | LessEqual | Equal | NotEqual | LogicalAnd | LogicalOr => {
            DType::Bool
        }
        _ => compute,
    };
    let shape = broadcast_shapes(&a.shape(), &b.shape());
    let op = if device == Device::Meta {
        None
    } else {
        Some(match (&a, &b) {
            (Resolved::Tensor(_), Resolved::Scalar(s)) => {
                PointwiseOp::Scalar(op, a.materialize(compute, device, &shape), *s, false)
            }
            (Resolved::Scalar(s), Resolved::Tensor(_)) => {
                PointwiseOp::Scalar(op, b.materialize(compute, device, &shape), *s, true)
            }
            _ => PointwiseOp::Binary(
                op,
                a.materialize(compute, device, &shape),
                b.materialize(compute, device, &shape),
            ),
        })
    };
    Pointwise {
        dtype: out_dtype,
        device,
        shape,
        op,
    }
}

/// `op(x)` in the dtype of `x`, for the in-place form of `op`.
#[track_caller]
pub(super) fn prepare_unary(op: UnaryOp, x: &Tensor) -> Pointwise {
    let x = x.data();
    if x.dtype == DType::Bool {
        panic!("{op:?} is not supported for bool tensors");
    }
    Pointwise {
        dtype: x.dtype,
        device: x.device(),
        shape: x.layout.shape.clone(),
        op: (x.device() != Device::Meta).then_some(PointwiseOp::Unary(op, x)),
    }
}

/// The tensor of an operand, `None` for a scalar.
fn tensor_of(o: &Operand) -> Option<&Tensor> {
    match o {
        Operand::Tensor(t) => Some(t),
        Operand::Scalar(_) => None,
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use super::*;

    #[test]
    fn pointwise_write_rejects_cross_element_aliases() {
        crate::storage::fake_rocm::with(|| {
            let x = Tensor::uninit_on(Shape::new(&[8]), DType::F32, Device::Rocm(0));
            let dst = x.narrow(0, 1, 3);
            let dst_data = dst.data();
            let lhs = Operand::Tensor(dst);
            for (rhs, eligible) in [
                (x.narrow(0, 1, 3), true),
                (x.narrow(0, 5, 3), true),
                (x.narrow(0, 0, 3), false),
                (x.narrow(0, 1, 1), false),
            ] {
                let op = prepare_binary(BinaryOp::Add, &lhs, &rhs.into());
                assert_eq!(op.can_write_into(&dst_data), eligible);
            }
        });
    }
}

/// Selects elements from `x` where `condition` is true and from `y` elsewhere (`torch.where`).
/// All three are broadcast together; `x` and `y` may be scalars.
///
/// # Panics
///
/// Panics if `condition` is not a `Bool` tensor.
#[track_caller]
pub fn where_(condition: &Tensor, x: impl Into<Operand>, y: impl Into<Operand>) -> Tensor {
    let cond = condition.data();
    if cond.dtype != DType::Bool {
        panic!(
            "where expected condition to be a boolean tensor, but got a tensor with dtype {}",
            cond.dtype
        );
    }
    let (x, y) = (x.into(), y.into());
    let out = prepare_where(condition, &x, &y).to_tensor();
    crate::autograd::formulas::where_(condition, &x, &y, &out);
    out
}

#[track_caller]
pub(super) fn prepare_where(condition: &Tensor, x: &Operand, y: &Operand) -> Pointwise {
    let mut rt = ResultType::new();
    Resolved::new(x).add_to(&mut rt);
    Resolved::new(y).add_to(&mut rt);
    prepare_select(condition, x, y, rt.result())
}

/// [`where_`] with the result's dtype given (`masked_fill` keeps the dtype of `self`): a tensor
/// operand is converted to it, a scalar one is passed to the kernel as a constant of it, without
/// a tensor of its own.
#[track_caller]
fn prepare_select(condition: &Tensor, x: &Operand, y: &Operand, dtype: DType) -> Pointwise {
    let cond = condition.data();
    let (x, y) = (Resolved::new(x), Resolved::new(y));
    let mut devices = vec![&cond];
    devices.extend(x.tensor());
    devices.extend(y.tensor());
    let device = common_device(devices);
    let shape = broadcast_shapes(
        &broadcast_shapes(&cond.layout.shape, &x.shape()),
        &y.shape(),
    );
    let op = if device == Device::Meta {
        None
    } else {
        Some(PointwiseOp::Select(
            cond.expand_to(&shape),
            x.cast_and_expand(dtype, &shape),
            y.cast_and_expand(dtype, &shape),
        ))
    };
    Pointwise {
        dtype,
        device,
        shape,
        op,
    }
}

impl Tensor {
    #[track_caller]
    fn binary(&self, op: BinaryOp, other: impl Into<Operand>) -> Tensor {
        binary_op(op, Operand::Tensor(self.clone()), other.into())
    }

    #[track_caller]
    fn binary_(&self, op: BinaryOp, other: impl Into<Operand>) -> &Self {
        let other = other.into();
        let other_tensor = tensor_of(&other);
        // Products and quotients save `self` for the gradient of a tensor `other`, powers always.
        let saves_self = match op {
            BinaryOp::Mul | BinaryOp::Div => other_tensor.is_some_and(Tensor::requires_grad),
            BinaryOp::Pow => true,
            _ => false,
        };
        let begun = self.begin_in_place(&[other_tensor]);
        let computed = prepare_binary(op, &Operand::Tensor(self.clone()), &other);
        self.finish_pointwise(begun, computed, saves_self, |original| {
            let lhs = Operand::Tensor(original.clone());
            crate::autograd::formulas::binary(op, &lhs, &other, self)
        })
    }

    /// Use the original write-and-record transaction with a direct kernel write when its
    /// target is also a valid, non-overlapping output of the computation.
    #[track_caller]
    pub(super) fn finish_pointwise(
        &self,
        begun: super::InPlace,
        computed: Pointwise,
        saves_self: bool,
        record: impl FnOnce(&Tensor),
    ) -> &Self {
        let dst = self.data();
        if (begun.recorded && saves_self) || !computed.can_write_into(&dst) {
            let result = computed.to_tensor();
            // Before the write below, whose copy may submit pending work: operands converted for
            // the computation alone need not be stored then.
            drop(computed);
            return self.finish_in_place(begun, (result, ()), saves_self, |t, ()| {
                record(t);
            });
        }
        let super::InPlace { recorded, _no_grad } = begun;
        drop(_no_grad);
        self.write_in_place(
            recorded,
            move || {
                #[cfg(feature = "rocm")]
                if matches!(dst.device(), Device::Rocm(_)) {
                    return backend::rocm::record_with_bump(dst.storage.as_ref(), 1, || {
                        computed.write(&dst)
                    });
                }
                backend::exec(&dst, None, || {
                    computed.write(&dst)?;
                    dst.storage.bump_version();
                    Ok(())
                })
            },
            || record(self),
        );
        self
    }

    /// `self + other`, with broadcasting and type promotion.
    #[track_caller]
    pub fn add(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Add, other)
    }

    /// `self - other`.
    ///
    /// # Panics
    ///
    /// Panics if either operand is a bool tensor or scalar, as PyTorch does (for meta tensors
    /// too, where PyTorch skips the check); [`logical_not`](Tensor::logical_not) inverts a mask.
    #[track_caller]
    pub fn sub(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Sub, other)
    }

    /// `self * other`.
    #[track_caller]
    pub fn mul(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Mul, other)
    }

    /// `self / other`. Always true division: integer inputs give the default float dtype.
    #[track_caller]
    pub fn div(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Div, other)
    }

    /// `self` raised to the power `exponent` (a tensor or a scalar).
    #[track_caller]
    pub fn pow(&self, exponent: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Pow, exponent)
    }

    /// Elementwise maximum. NaN propagates.
    #[track_caller]
    pub fn maximum(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Maximum, other)
    }

    /// Elementwise minimum. NaN propagates.
    #[track_caller]
    pub fn minimum(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Minimum, other)
    }

    /// `self > other` as a `Bool` tensor.
    #[track_caller]
    pub fn greater(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Greater, other)
    }

    /// `self >= other` as a `Bool` tensor.
    #[track_caller]
    pub fn greater_equal(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::GreaterEqual, other)
    }

    /// `self < other` as a `Bool` tensor.
    #[track_caller]
    pub fn less(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Less, other)
    }

    /// `self <= other` as a `Bool` tensor.
    #[track_caller]
    pub fn less_equal(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::LessEqual, other)
    }

    /// `self == other` elementwise, as a `Bool` tensor. Use `x.equal(&y).all()` to compare whole
    /// tensors.
    #[track_caller]
    pub fn equal(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::Equal, other)
    }

    /// `self != other` elementwise, as a `Bool` tensor.
    #[track_caller]
    pub fn not_equal(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::NotEqual, other)
    }

    /// Elementwise logical and; nonzero values count as true.
    #[track_caller]
    pub fn logical_and(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::LogicalAnd, other)
    }

    /// Elementwise logical or; nonzero values count as true.
    #[track_caller]
    pub fn logical_or(&self, other: impl Into<Operand>) -> Tensor {
        self.binary(BinaryOp::LogicalOr, other)
    }

    /// In-place [`add`](Tensor::add).
    #[track_caller]
    pub fn add_(&self, other: impl Into<Operand>) -> &Self {
        self.binary_(BinaryOp::Add, other)
    }

    /// In-place [`sub`](Tensor::sub).
    #[track_caller]
    pub fn sub_(&self, other: impl Into<Operand>) -> &Self {
        self.binary_(BinaryOp::Sub, other)
    }

    /// In-place [`mul`](Tensor::mul).
    #[track_caller]
    pub fn mul_(&self, other: impl Into<Operand>) -> &Self {
        self.binary_(BinaryOp::Mul, other)
    }

    /// In-place [`div`](Tensor::div).
    #[track_caller]
    pub fn div_(&self, other: impl Into<Operand>) -> &Self {
        self.binary_(BinaryOp::Div, other)
    }

    /// In-place [`pow`](Tensor::pow).
    #[track_caller]
    pub fn pow_(&self, exponent: impl Into<Operand>) -> &Self {
        self.binary_(BinaryOp::Pow, exponent)
    }

    /// Clamps every element into `[min, max]`; the bounds may be tensors or scalars. Equivalent
    /// to `self.maximum(min).minimum(max)`, so NaN propagates and `min > max` gives `max`.
    /// Scalar bounds have zero gradients at equality; tensor bounds split ordinary ties.
    /// Unlike PyTorch, one bound may be a scalar and the other a tensor; its gradient follows
    /// the tensor-bound rule with the scalar rounded as in the corresponding forward step.
    #[track_caller]
    pub fn clamp(&self, min: impl Into<Operand>, max: impl Into<Operand>) -> Tensor {
        let (min, max) = (min.into(), max.into());
        // Computed without recording the two steps: clamp gets a node of its own.
        let (out, dtypes) = {
            let _no_grad = crate::no_grad();
            self.clamp_values(&min, &max)
        };
        crate::autograd::formulas::clamp(self, Some(&min), Some(&max), dtypes, &out);
        out
    }

    /// `self.maximum(min).minimum(max)` and the dtypes the two steps compute in, which the
    /// gradient of mixed scalar and tensor bounds depends on.
    #[track_caller]
    fn clamp_values(&self, min: &Operand, max: &Operand) -> (Tensor, [DType; 2]) {
        let lower = self.maximum(min.clone());
        let out = lower.minimum(max.clone());
        let dtypes = [lower.dtype(), out.dtype()];
        (out, dtypes)
    }

    /// Clamps every element to at least `min`.
    #[track_caller]
    pub fn clamp_min(&self, min: impl Into<Operand>) -> Tensor {
        let min = min.into();
        let out = {
            let _no_grad = crate::no_grad();
            self.maximum(min.clone())
        };
        crate::autograd::formulas::clamp(self, Some(&min), None, [out.dtype(); 2], &out);
        out
    }

    /// Clamps every element to at most `max`.
    #[track_caller]
    pub fn clamp_max(&self, max: impl Into<Operand>) -> Tensor {
        let max = max.into();
        let out = {
            let _no_grad = crate::no_grad();
            self.minimum(max.clone())
        };
        crate::autograd::formulas::clamp(self, None, Some(&max), [out.dtype(); 2], &out);
        out
    }

    /// In-place [`clamp`](Tensor::clamp).
    #[track_caller]
    pub fn clamp_(&self, min: impl Into<Operand>, max: impl Into<Operand>) -> &Self {
        let (min, max) = (min.into(), max.into());
        // The formula computes in the dtypes of the computation, not in the dtype of `self`.
        let begun = self.begin_in_place(&[tensor_of(&min), tensor_of(&max)]);
        let lower = self.maximum(min.clone());
        let lower_dtype = lower.dtype();
        let computed = prepare_binary(BinaryOp::Minimum, &Operand::Tensor(lower), &max);
        let dtypes = [lower_dtype, computed.dtype];
        self.finish_pointwise(begun, computed, true, |original| {
            crate::autograd::formulas::clamp(original, Some(&min), Some(&max), dtypes, self)
        })
    }

    /// A copy of `self` with `value` written where `mask` is true. `value` must be a scalar or a
    /// zero-dimensional tensor; the result keeps the dtype of `self`. A tensor `value` gets the
    /// gradient of the positions it fills.
    ///
    /// # Panics
    ///
    /// Panics if `mask` isn't a bool tensor, if a tensor `value` has dimensions, or if `value`
    /// overflows the dtype of `self` (see [`fill_`](Tensor::fill_)), whether it is a scalar or a
    /// tensor, before anything is computed. Meta tensors take any value; PyTorch's meta
    /// `masked_fill` rejects infinities and NaN for integer dtypes.
    #[track_caller]
    pub fn masked_fill(&self, mask: &Tensor, value: impl Into<Operand>) -> Tensor {
        let value = self.masked_fill_value(mask, value.into());
        let input = Operand::Tensor(self.clone());
        let out = prepare_select(mask, &value, &input, self.dtype()).to_tensor();
        crate::autograd::formulas::where_(mask, &value, &input, &out);
        out
    }

    /// Checks the arguments of [`masked_fill`](Tensor::masked_fill) and returns `value` for the
    /// dtype of `self`: a scalar converted to it (a constant of the kernel), or a
    /// zero-dimensional tensor converted with a recorded `to`.
    #[track_caller]
    fn masked_fill_value(&self, mask: &Tensor, value: Operand) -> Operand {
        let m = mask.dtype();
        if m != DType::Bool {
            panic!("masked_fill only supports boolean masks, but got mask with dtype {m}");
        }
        match value {
            Operand::Scalar(s) => Operand::Scalar(fill_value(s, self.dtype(), self.device())),
            Operand::Tensor(t) => {
                if t.num_dims() != 0 {
                    panic!(
                        "masked_fill only supports a 0-dimensional value tensor, but got tensor \
                         with {} dimension(s).",
                        t.num_dims()
                    );
                }
                // The value must fit the dtype like a scalar value (PyTorch reads it as one); it
                // is still converted with a recorded `to`, so that it gets its gradient. A value
                // of the same dtype always fits: it isn't read (on a GPU, a read waits for it).
                if t.device() != Device::Meta && t.dtype() != self.dtype() {
                    fill_value(scalar_value(&t), self.dtype(), self.device());
                }
                Operand::Tensor(t.to(self.dtype()))
            }
        }
    }

    /// In-place [`masked_fill`](Tensor::masked_fill).
    #[track_caller]
    pub fn masked_fill_(&self, mask: &Tensor, value: impl Into<Operand>) -> &Self {
        let value = value.into();
        let begun = self.begin_in_place(&[Some(mask), tensor_of(&value)]);
        let checked = self.masked_fill_value(mask, value.clone());
        let computed = prepare_select(mask, &checked, &Operand::Tensor(self.clone()), self.dtype());
        self.finish_pointwise(begun, computed, false, |original| {
            let value = self.masked_fill_value(mask, value.clone());
            let original = Operand::Tensor(original.clone());
            crate::autograd::formulas::where_(mask, &value, &original, self)
        })
    }

    /// Copies the elements of `src` into `self`, broadcasting `src` and converting its dtype.
    ///
    /// In grad mode, a copy into a floating point tensor is recorded when `self` or `src`
    /// requires grad (PyTorch's `CopyBackwards`): the old value of `self` gets a zero gradient
    /// and `src` the gradient of `self`, converted to its dtype and summed to its shape.
    ///
    /// # Panics
    ///
    /// Panics if the copy would have to be recorded into a leaf that requires grad or into a
    /// view (see [the in-place rules](crate::autograd#in-place-operations)), if `src` can't be
    /// broadcast to the shape of `self`, if the elements of `self` can't be proven to occupy
    /// distinct memory (an expanded tensor, for example), or if `src` is a meta tensor and
    /// `self` is not.
    #[track_caller]
    pub fn copy_(&self, src: &Tensor) -> &Self {
        let recorded = crate::autograd::check_in_place(self, &[Some(src)]);
        let (dst, s) = self.check_copy(src);
        let s = Tensor::from_data(copy_source(&dst, s));
        let target = self.clone();
        self.write_in_place(
            recorded,
            move || target.write_copy(&s),
            || crate::autograd::formulas::copy(self, src),
        );
        self
    }

    /// Sets every element to `value`.
    ///
    /// In grad mode, the write into a floating point tensor that requires grad is recorded
    /// (`FillBackward2`), giving the old value a zero gradient.
    ///
    /// # Panics
    ///
    /// Besides the [in-place rules](crate::autograd#in-place-operations), panics if `value`
    /// overflows the dtype of `self`, before anything is written, as PyTorch does: a finite value
    /// beyond the largest finite value of a floating point dtype, or a value outside an integer
    /// dtype's range (floats are truncated toward zero, and `U8` also takes negative integers
    /// down to `-255`, which wrap around). Meta tensors take any value. This holds for any number
    /// of elements; PyTorch skips the check for a single `F16` or `BF16` element, which it fills
    /// with the rounded value (`65505` becomes `65504`, `1e6` infinity).
    #[track_caller]
    pub fn fill_(&self, value: impl Into<Scalar>) -> &Self {
        self.overwrite_(value.into(), "FillBackward2")
    }

    /// Sets every element to zero. Recorded like [`fill_`](Tensor::fill_), as `ZeroBackward0`.
    #[track_caller]
    pub fn zero_(&self) -> &Self {
        self.overwrite_(0.into(), "ZeroBackward0")
    }

    /// `fill_` recorded as node `name`.
    #[track_caller]
    fn overwrite_(&self, value: Scalar, name: &'static str) -> &Self {
        let recorded = crate::autograd::check_in_place(self, &[]);
        check_writable(&self.data());
        let value = fill_value(value, self.dtype(), self.device());
        let target = self.clone();
        self.write_in_place(
            recorded,
            move || target.write_fill(value),
            || crate::autograd::formulas::overwrite(self, name),
        );
        self
    }

    /// The data half of [`copy_`](Tensor::copy_), with the same checks: writes `src` into `self`
    /// and bumps the version exactly once, without touching autograd state. `src` is on the
    /// device of `self` (or `self` is a meta tensor) and doesn't partially overlap it
    /// ([`copy_source`] prepares it so). It runs as the closure of
    /// [`write_in_place`](Tensor::write_in_place), so it returns the device's failure instead of
    /// panicking for it (review round 124, R149); nothing is written then.
    ///
    /// In-place operations use this to copy a prepared result, or submit a fill or direct
    /// pointwise write through the same transaction.
    #[track_caller]
    pub(crate) fn write_copy(&self, src: &Tensor) -> Result<(), backend::DeviceFailure> {
        let (dst, s) = self.check_copy(src);
        if dst.device() == Device::Meta {
            dst.storage.bump_version();
            return Ok(());
        }
        assert!(
            s.device() == dst.device() && !dst.partially_overlaps(&s),
            "internal error: an unprepared source of an in-place write"
        );
        // The version changes in the same critical section as the data, and only if the data
        // was written (on ROCm, atomically inside the non-reentrant coordinator; R224).
        backend::copy_unreported_in_place(&dst, &s)
    }

    /// The checks of [`write_copy`](Tensor::write_copy), which can't fail once they pass:
    /// `self` is writable, `src` broadcasts to it, and the devices allow the copy. These are
    /// not the checks of the other in-place operations' results: any dtype may be copied.
    /// Returns the data of `self` and of `src`.
    #[track_caller]
    fn check_copy(&self, src: &Tensor) -> (TensorData, TensorData) {
        let dst = self.data();
        let s = src.data();
        check_writable(&dst);
        // Checks that `src` broadcasts to `self`.
        s.layout.expand_to(&dst.layout.shape);
        if let Some(e) = copy_device_error(&dst, &s) {
            panic!("{e}");
        }
        (dst, s)
    }

    /// The data half of [`fill_`](Tensor::fill_), see [`write_copy`](Tensor::write_copy).
    #[track_caller]
    pub(crate) fn write_fill(&self, value: Scalar) -> Result<(), backend::DeviceFailure> {
        let dst = self.data();
        check_writable(&dst);
        if dst.device() == Device::Meta {
            dst.storage.bump_version();
            return Ok(());
        }
        backend::fill_unreported_in_place(&dst, value)
    }
}

/// The source that `copy_` writes into `dst` from `src`: `src` moved to the device (and dtype)
/// of `dst` if it is on another one, or a copy of it if it partially overlaps `dst`. Prepared
/// before the write, where `#[track_caller]` still names the caller of `copy_` for the failures
/// of the conversion (review round 124, R149), and outside the target's execution lock, so that
/// the locks of both devices are taken in their order (`backend::locks`).
#[track_caller]
fn copy_source(dst: &TensorData, src: TensorData) -> TensorData {
    if dst.device() == Device::Meta {
        src
    } else if src.device() != dst.device() {
        crate::tensor::convert_data(&src, dst.dtype, dst.device())
    } else if dst.partially_overlaps(&src) {
        clone_data(&src)
    } else {
        src
    }
}

/// Why `copy_` from a tensor with the same shape as the target `dst` would fail, or `None` if
/// it works: the checks of `copy_` other than broadcasting, for callers that check many copies
/// before doing any (`Module::load_state_dict`).
pub(crate) fn copy_error(dst: &TensorData, src: &TensorData) -> Option<String> {
    writable_error(dst)
        .map(String::from)
        .or_else(|| copy_device_error(dst, src))
}

/// Why `copy_` from `src` into `dst` is impossible for their devices: only copying data out of
/// a meta tensor into a tensor with data is.
fn copy_device_error(dst: &TensorData, src: &TensorData) -> Option<String> {
    match (dst.device(), src.device()) {
        (Device::Meta, _) => None,
        (_, Device::Meta) => Some("Cannot copy out of meta tensor; no data!".into()),
        _ => None,
    }
}

/// Panics unless the elements of `dst` are proven to be distinct memory locations (see
/// `Layout::may_overlap_internally`), so that no location is written more than once.
#[track_caller]
pub(crate) fn check_writable(dst: &TensorData) {
    if let Some(e) = writable_error(dst) {
        panic!("{e}");
    }
}

/// Panics if `dst`, a tensor about to be written, may share memory with one of `others`, the
/// tensors the write reads or that must keep their values (see
/// [`TensorData::may_share_memory`]).
#[track_caller]
pub(crate) fn check_no_overlap(dst: &TensorData, others: impl IntoIterator<Item = TensorData>) {
    for t in others {
        if dst.may_share_memory(&t) {
            panic!(
                "unsupported operation: some elements of the input tensor and the written-to \
                 tensor refer to a single memory location. Please deep_clone() the tensor before \
                 performing the operation."
            );
        }
    }
}

fn writable_error(dst: &TensorData) -> Option<&'static str> {
    dst.layout.may_overlap_internally().then_some(
        "unsupported operation: more than one element of the written-to tensor may refer to a \
         single memory location. Please deep_clone() the tensor before performing the operation.",
    )
}
