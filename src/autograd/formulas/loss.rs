//! The losses whose reference is a single node. Their results are computed by the loss
//! functions in `nn::functional`; the nodes compute PyTorch's gradient formulas in its order of
//! operations.

use super::only;
use crate::autograd::is_grad_enabled;
use crate::autograd::node::{ApplyContext, Node};
use crate::autograd::record::record;
use crate::autograd::saved::SavedId;
use crate::backend::{self, Bounds};
use crate::nn::functional::Reduction;
use crate::{DType, Device, Tensor, where_};

/// Records `out = mse_loss(input, target)` for an `input` and `target` of the same shape.
#[track_caller]
pub(crate) fn mse_loss(input: &Tensor, target: &Tensor, reduction: Reduction, out: &Tensor) {
    record(&[Some(input), Some(target)], &[out], |b| MseLossBackward0 {
        input: b.save(input),
        target: b.save(target),
        reduction,
    });
}

/// `mse_loss`: PyTorch's `mse_loss_backward`, `norm * (input - target) * g` with `norm` 2, or
/// `2 / n` for the mean of `n` elements; the target's gradient swaps the two.
struct MseLossBackward0 {
    input: SavedId,
    target: SavedId,
    reduction: Reduction,
}

impl Node for MseLossBackward0 {
    fn name(&self) -> &'static str {
        "MseLossBackward0"
    }

    fn apply(&self, ctx: &ApplyContext<'_>, grads: Vec<Option<Tensor>>) -> Vec<Option<Tensor>> {
        let g = only(grads);
        let (input, target) = (ctx.unpack(self.input), ctx.unpack(self.target));
        let norm = match self.reduction {
            Reduction::Mean => 2.0 / input.num_elements() as f64,
            _ => 2.0,
        };
        let grad = |a: &Tensor, b: &Tensor| a.sub(b).mul(norm).mul(&g);
        vec![
            ctx.needs_input_grad(0).then(|| grad(&input, &target)),
            ctx.needs_input_grad(1).then(|| grad(&target, &input)),
        ]
    }
}

/// What the gradient of `nll_loss` needs besides the saved tensors.
pub(crate) struct NllLoss {
    pub reduction: Reduction,
    /// The dimension of the classes, 0 for a 1-D input and 1 otherwise.
    pub class_dim: usize,
    /// Whether the input has more than two dimensions, which PyTorch computes with
    /// `nll_loss2d` (`NllLoss2DBackward0`).
    pub spatial: bool,
    /// The target whose positions are left out.
    pub ignore_index: i64,
}

impl NllLoss {
    /// Whether a kernel computes the loss of `input`, or its gradient: on ROCm, unless there is
    /// nothing to compute.
    pub fn has_kernel(&self, input: &Tensor) -> bool {
        matches!(input.device(), Device::Rocm(_)) && input.num_elements() > 0
    }
}

/// What the forward pass of `nll_loss` computed for its gradient.
pub(crate) struct NllSaved {
    /// The divisor of the mean, of the input's dtype, or of its computation type if the loss has a
    /// kernel, which only computes it for the mean.
    pub total_weight: Option<Tensor>,
    /// The class of each position (0 for the ignored ones), from a private copy of the target, and
    /// whether the position counts; `None` if the loss has a kernel.
    pub positions: Option<(Tensor, Tensor)>,
}

/// Records `out = nll_loss(input, target)`. `weight` has one element per class, in any shape
/// (saved as the caller's tensor, so that its version is checked), and the input's dtype.
#[track_caller]
pub(crate) fn nll_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    saved: NllSaved,
    args: NllLoss,
    out: &Tensor,
) {
    record(&[Some(input)], &[out], |b| NllLossBackward0 {
        input: b.save(input),
        target: b.save(target),
        positions: saved
            .positions
            .map(|(index, valid)| (b.save(&index), b.save(&valid))),
        weight: weight.map(|w| b.save(w)),
        total_weight: saved.total_weight.map(|t| b.save(&t)),
        args,
    });
}

/// `nll_loss`: PyTorch's `nll_loss_backward`. Each position's input at its target class gets
/// `-w * g`, with `g / total_weight` for the mean; the other inputs, and all inputs of a position
/// whose target is `ignore_index`, get zero, even where `g` is infinite or NaN. The gradient is
/// linear in `g`, through a scatter into zeros. As in PyTorch, it depends on the input with a zero
/// derivative, instead of not at all.
///
/// On ROCm one kernel computes all of it, without the zeros and the scatter; with `create_graph`
/// the general operations do, which record how the gradient depends on `g`.
struct NllLossBackward0 {
    input: SavedId,
    target: SavedId,
    positions: Option<(SavedId, SavedId)>,
    weight: Option<SavedId>,
    total_weight: Option<SavedId>,
    args: NllLoss,
}

impl NllLossBackward0 {
    /// The gradient of the input for `g`, from the ROCm kernel: with the classes innermost in
    /// memory if they are in the input, otherwise contiguous.
    fn kernel_gradient(&self, ctx: &ApplyContext<'_>, g: &Tensor) -> Tensor {
        // Not read, but its version is checked, as PyTorch's node does.
        let input = ctx.unpack(self.input);
        let target = ctx.unpack(self.target).data();
        let weight = self.weight.map(|w| ctx.unpack(w).reshape([-1]).data());
        let total = self.total_weight.map(|t| ctx.unpack(t).data());
        let (class_dim, last) = (self.args.class_dim, input.num_dims() - 1);
        let in_order = input.layout().is_innermost(class_dim);
        let (shape, dtype, device) = (input.shape(), input.dtype(), input.device());
        // The kernel writes a contiguous gradient, whose classes may be its last dimension.
        let (out, lines, class_dim) = if in_order {
            let out = Tensor::uninit_with_innermost(shape, class_dim, dtype, device);
            let lines = out.with_dim_moved(class_dim, last);
            (out, lines, last)
        } else {
            let out = Tensor::uninit_on(shape, dtype, device);
            (out.clone(), out, class_dim)
        };
        backend::nll_loss_backward(
            &lines.data(),
            &g.data(),
            total.as_ref(),
            &target,
            weight.as_ref(),
            &NllLoss {
                class_dim,
                ..self.args
            },
        );
        out
    }
}

impl Node for NllLossBackward0 {
    fn name(&self) -> &'static str {
        if self.args.spatial {
            "NllLoss2DBackward0"
        } else {
            "NllLossBackward0"
        }
    }

    fn apply(&self, ctx: &ApplyContext<'_>, grads: Vec<Option<Tensor>>) -> Vec<Option<Tensor>> {
        let g = only(grads);
        let NllLoss {
            reduction,
            class_dim,
            ignore_index,
            ..
        } = self.args;
        if self.positions.is_none() && !is_grad_enabled() {
            return vec![Some(self.kernel_gradient(ctx, &g))];
        }
        // Zeros that depend on the input with a zero derivative, PyTorch's
        // `self: zeros_like(grad)` for `nll_loss_backward`; never NaN, even where the input is.
        let input = ctx.unpack(self.input);
        let never = crate::full_with([], false, input.device());
        let zeros = where_(&never, &input, 0.0);
        // Preserve the version check for the caller's target. The values below are owned by
        // this node and come from the forward pass that checked the bounds.
        let target = ctx.unpack(self.target);
        let weight = self.weight.map(|w| ctx.unpack(w));
        // The gradient of each position, before the weight.
        let grad = match reduction {
            Reduction::Mean => {
                let total = ctx.unpack(self.total_weight.expect("the mean's total weight"));
                g.to(total.dtype()).div(&total).neg().to(g.dtype())
            }
            _ => g.neg(),
        };
        if input.shape()[class_dim] == 0 {
            // No classes: every target is ignored and nothing is scattered. The gradient is still
            // added, expanded to the empty input, so that it depends on `g` like PyTorch's (its
            // derivative with respect to `g` is the loss of `g`: zeros, or NaN for the mean, whose
            // total weight is zero).
            // Unreduced losses of a batch have a gradient per position, without the class
            // dimension; the others are 0-D.
            let grad = if reduction == Reduction::None && class_dim == 1 {
                grad.unsqueeze(1)
            } else {
                grad
            };
            return vec![Some(zeros.add(grad.expand(input.shape())))];
        }
        let (index, valid, bounds) = match self.positions {
            Some((index, valid)) => (ctx.unpack(index), ctx.unpack(valid), Bounds::Valid),
            None => {
                // From the caller's target, which another thread might be writing.
                let target = target.to(DType::I64);
                let valid = target.not_equal(ignore_index);
                (where_(&valid, &target, 0i64), valid, Bounds::NonNegative)
            }
        };
        let grad = match weight {
            Some(w) => w
                .reshape([-1])
                .gather_with_bounds(0, &index.reshape([-1]), bounds)
                .reshape(index.shape())
                .mul(&grad),
            None => grad.expand(index.shape()),
        };
        let grad = where_(&valid, &grad, 0.0);
        let (index, grad) = if class_dim == 0 {
            (index.reshape([1]), grad.reshape([1]))
        } else {
            (index.unsqueeze(1), grad.unsqueeze(1))
        };
        vec![Some(zeros.scatter_add_with_bounds(
            class_dim as i64,
            &index,
            &grad,
            bounds,
        ))]
    }
}

/// Records `out = binary_cross_entropy_with_logits(input, target)`; `weight` and `pos_weight`
/// broadcast to the input's shape.
#[track_caller]
pub(crate) fn binary_cross_entropy_with_logits(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: Reduction,
    out: &Tensor,
) {
    record(&[Some(input), Some(target)], &[out], |b| {
        BinaryCrossEntropyWithLogitsBackward0 {
            input: b.save(input),
            target: b.save(target),
            weight: weight.map(|w| b.save(w)),
            pos_weight: pos_weight.map(|p| b.save(p)),
            reduction,
        }
    });
}

/// `binary_cross_entropy_with_logits`: PyTorch's `binary_cross_entropy_with_logits_backward` and
/// `binary_cross_entropy_with_logits_target_backward`. With `t = pos_weight * target`, the
/// input gets `((t + 1 - target) * σ(input) - t) * g`, or `(σ(input) - target) * g` without
/// `pos_weight`; the target gets `(log σ(-input) - log σ(input) * pos_weight) * g`, or
/// `-input * g`. Both are then multiplied by the weight and, for the mean, divided by the number
/// of elements.
struct BinaryCrossEntropyWithLogitsBackward0 {
    input: SavedId,
    target: SavedId,
    weight: Option<SavedId>,
    pos_weight: Option<SavedId>,
    reduction: Reduction,
}

impl Node for BinaryCrossEntropyWithLogitsBackward0 {
    fn name(&self) -> &'static str {
        "BinaryCrossEntropyWithLogitsBackward0"
    }

    fn apply(&self, ctx: &ApplyContext<'_>, grads: Vec<Option<Tensor>>) -> Vec<Option<Tensor>> {
        let g = only(grads);
        let (input, target) = (ctx.unpack(self.input), ctx.unpack(self.target));
        let weight = self.weight.map(|w| ctx.unpack(w));
        let pos_weight = self.pos_weight.map(|p| ctx.unpack(p));
        let finish = |grad: Tensor| {
            let grad = match &weight {
                Some(w) => grad.mul(w),
                None => grad,
            };
            match self.reduction {
                Reduction::Mean => grad.div(input.num_elements() as i64),
                _ => grad,
            }
        };
        let grad_input = ctx.needs_input_grad(0).then(|| {
            let grad = match &pos_weight {
                Some(p) => {
                    let t = p.mul(&target);
                    t.add(1.0).sub(&target).mul(input.sigmoid()).sub(&t)
                }
                None => input.sigmoid().sub(&target),
            };
            finish(grad.mul(&g))
        });
        let grad_target = ctx.needs_input_grad(1).then(|| {
            let grad = match &pos_weight {
                Some(p) => input
                    .neg()
                    .log_sigmoid()
                    .sub(input.log_sigmoid().mul(p))
                    .mul(&g),
                None => input.neg().mul(&g),
            };
            finish(grad)
        });
        vec![grad_input, grad_target]
    }
}
