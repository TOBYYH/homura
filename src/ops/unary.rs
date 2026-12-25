//! Elementwise unary operations.

use super::binary::prepare_unary;
use super::{UnaryOp, cast_data};
use crate::backend;
use crate::{DType, Device, Tensor};

/// Which formula [`Tensor::gelu`] uses (PyTorch's `approximate` argument).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum GeluApproximate {
    /// The exact form `x * Φ(x)`, using the error function.
    #[default]
    None,
    /// The tanh approximation.
    Tanh,
}

#[track_caller]
fn unary_op(op: UnaryOp, x: &Tensor) -> Tensor {
    use UnaryOp::*;
    let src = x.data();
    let dtype = src.dtype;
    let compute = match op {
        LogicalNot => dtype,
        Neg if dtype == DType::Bool => panic!(
            "Negation, the `-` operator, on a bool tensor is not supported. If you are trying to \
             invert a mask, use `logical_not()` instead."
        ),
        Neg | Abs | Relu => {
            if dtype == DType::Bool {
                panic!("{op:?} is not supported for bool tensors");
            }
            dtype
        }
        // Like PyTorch, the sign keeps integer and bool dtypes.
        Sign => dtype,
        Silu | Gelu | GeluTanh | LogSigmoid => {
            if !dtype.is_floating_point() {
                panic!("{op:?} is not implemented for {dtype} tensors");
            }
            dtype
        }
        // Math functions promote integer inputs to the default float dtype.
        _ if dtype.is_floating_point() => dtype,
        _ => crate::default_dtype(),
    };
    let out_dtype = if op == LogicalNot {
        DType::Bool
    } else {
        compute
    };
    let out = Tensor::uninit_on(src.layout.shape.clone(), out_dtype, src.device());
    if src.device() != Device::Meta
        && let Err(f) = backend::unary(op, &out.data(), &cast_data(&src, compute))
    {
        f.raise();
    }
    crate::autograd::formulas::unary(op, x, &out);
    out
}

impl Tensor {
    /// `-self`.
    #[track_caller]
    pub fn neg(&self) -> Tensor {
        unary_op(UnaryOp::Neg, self)
    }

    /// Absolute value.
    #[track_caller]
    pub fn abs(&self) -> Tensor {
        unary_op(UnaryOp::Abs, self)
    }

    /// The sign of each element: `-1`, `0` or `1` in the dtype of `self`. As in PyTorch, NaN and
    /// `-0.0` give `0.0`, and bool tensors are copied unchanged.
    #[track_caller]
    pub fn sign(&self) -> Tensor {
        unary_op(UnaryOp::Sign, self)
    }

    /// `e^x`.
    #[track_caller]
    pub fn exp(&self) -> Tensor {
        unary_op(UnaryOp::Exp, self)
    }

    /// Natural logarithm.
    #[track_caller]
    pub fn log(&self) -> Tensor {
        unary_op(UnaryOp::Log, self)
    }

    /// Square root.
    #[track_caller]
    pub fn sqrt(&self) -> Tensor {
        unary_op(UnaryOp::Sqrt, self)
    }

    /// `1 / sqrt(x)`.
    #[track_caller]
    pub fn rsqrt(&self) -> Tensor {
        unary_op(UnaryOp::Rsqrt, self)
    }

    /// `1 / x`.
    #[track_caller]
    pub fn reciprocal(&self) -> Tensor {
        unary_op(UnaryOp::Reciprocal, self)
    }

    /// Sine.
    #[track_caller]
    pub fn sin(&self) -> Tensor {
        unary_op(UnaryOp::Sin, self)
    }

    /// Cosine.
    #[track_caller]
    pub fn cos(&self) -> Tensor {
        unary_op(UnaryOp::Cos, self)
    }

    /// The error function `erf(x) = 2/√π ∫₀ˣ e^(−t²) dt`.
    #[track_caller]
    pub fn erf(&self) -> Tensor {
        unary_op(UnaryOp::Erf, self)
    }

    /// Hyperbolic tangent.
    #[track_caller]
    pub fn tanh(&self) -> Tensor {
        unary_op(UnaryOp::Tanh, self)
    }

    /// `1 / (1 + e^-x)`.
    #[track_caller]
    pub fn sigmoid(&self) -> Tensor {
        unary_op(UnaryOp::Sigmoid, self)
    }

    /// `log(sigmoid(x))`, computed stably as `min(x, 0) - log(1 + e^-|x|)` like PyTorch's CPU
    /// kernel (`F.logsigmoid`), so that it is accurate for large `|x|`: the result for `x = 40`
    /// is `-4.25e-18`, not zero.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not floating point, as in PyTorch.
    #[track_caller]
    pub fn log_sigmoid(&self) -> Tensor {
        unary_op(UnaryOp::LogSigmoid, self)
    }

    /// `max(x, 0)`.
    #[track_caller]
    pub fn relu(&self) -> Tensor {
        unary_op(UnaryOp::Relu, self)
    }

    /// In-place [`relu`](Tensor::relu). Its gradient needs the result only, so nothing of `self`
    /// is kept for it.
    ///
    /// # Panics
    ///
    /// Panics if `self` is a bool tensor, or if autograd doesn't allow the write (`self` is a
    /// leaf that requires grad, or a view that does).
    #[track_caller]
    pub fn relu_(&self) -> &Self {
        let begun = self.begin_in_place(&[]);
        let computed = prepare_unary(UnaryOp::Relu, self);
        self.finish_pointwise(begun, computed, false, |original| {
            crate::autograd::formulas::unary(UnaryOp::Relu, original, self)
        })
    }

    /// `x * sigmoid(x)` (also known as swish).
    #[track_caller]
    pub fn silu(&self) -> Tensor {
        unary_op(UnaryOp::Silu, self)
    }

    /// The Gaussian error linear unit, exact or with the tanh approximation.
    #[track_caller]
    pub fn gelu(&self, approximate: GeluApproximate) -> Tensor {
        match approximate {
            GeluApproximate::None => unary_op(UnaryOp::Gelu, self),
            GeluApproximate::Tanh => unary_op(UnaryOp::GeluTanh, self),
        }
    }

    /// Elementwise logical not as a `Bool` tensor; nonzero values count as true.
    #[track_caller]
    pub fn logical_not(&self) -> Tensor {
        unary_op(UnaryOp::LogicalNot, self)
    }
}
