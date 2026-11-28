//! The convolution, recorded as one node like PyTorch's `ConvolutionBackward0`, and its
//! gradients, recorded as `ConvolutionBackwardBackward0`. Both nodes save their tensor inputs, so
//! that modifying one in place fails the backward pass as in PyTorch.
//!
//! With `F`, `D` and `W` the forward pass and the gradients of the input and of the weight (see
//! `ops::conv`), `y = F(x, w) + b` has the gradients `D(gy, w)`, `W(x, gy)` and the sum of `gy`;
//! and the gradients `(gx, gw, gb)` of `gy`, `x` and `w`, for upstream gradients
//! `(ggx, ggw, ggb)`, are `F(ggx, w) + F(x, ggw) + ggb`, `D(gy, ggw)` and `W(ggx, gy)`.

use super::only;
use crate::Tensor;
use crate::autograd::node::{ApplyContext, Node};
use crate::autograd::record::record;
use crate::autograd::saved::SavedId;
use crate::ops::{Conv2dGeometry, convolution as forward, convolution_backward as backward};

/// Records the backward node of `out = convolution(x, w, bias)`.
#[track_caller]
pub(crate) fn convolution(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
    geometry: Conv2dGeometry,
) {
    record(&[Some(x), Some(w), bias], &[out], |b| {
        ConvolutionBackward0 {
            input: b.save(x),
            weight: b.save(w),
            geometry,
        }
    });
}

/// Records the backward node of the gradients `grads` (those computed, in the order of input,
/// weight and bias) of a convolution of `x` and `w` for the output gradient `grad`.
#[track_caller]
pub(crate) fn convolution_backward(
    grad: &Tensor,
    x: &Tensor,
    w: &Tensor,
    grads: &[Option<Tensor>; 3],
    geometry: Conv2dGeometry,
) {
    let outputs: Vec<&Tensor> = grads.iter().flatten().collect();
    if outputs.is_empty() {
        return;
    }
    let computed = [grads[0].is_some(), grads[1].is_some(), grads[2].is_some()];
    record(&[Some(grad), Some(x), Some(w)], &outputs, |b| {
        ConvolutionBackwardBackward0 {
            grad_output: b.save(grad),
            // `x` is only used by `gw = W(x, gy)` and `w` only by `gx = D(gy, w)`.
            input: computed[1].then(|| b.save(x)),
            weight: computed[0].then(|| b.save(w)),
            geometry,
            computed,
        }
    });
}

/// `convolution(x, w, bias)`: the gradients of the inputs that need one, see
/// `ops::convolution_backward`.
struct ConvolutionBackward0 {
    input: SavedId,
    weight: SavedId,
    geometry: Conv2dGeometry,
}

impl Node for ConvolutionBackward0 {
    fn name(&self) -> &'static str {
        "ConvolutionBackward0"
    }

    fn apply(&self, ctx: &ApplyContext<'_>, grads: Vec<Option<Tensor>>) -> Vec<Option<Tensor>> {
        // Both unpacked whichever gradients are needed, so that modifying either in place fails
        // like in PyTorch.
        let (x, w) = (ctx.unpack(self.input), ctx.unpack(self.weight));
        let mask = [0, 1, 2].map(|i| ctx.needs_input_grad(i));
        backward(&only(grads), &x, &w, self.geometry, mask).into()
    }
}

/// `convolution_backward(grad, x, w)`: bilinear in `(grad, w)` for the input's gradient, in
/// `(x, grad)` for the weight's and linear in `grad` for the bias's.
struct ConvolutionBackwardBackward0 {
    grad_output: SavedId,
    /// Saved only when `computed[1]` (`gw`) was computed.
    input: Option<SavedId>,
    /// Saved only when `computed[0]` (`gx`) was computed.
    weight: Option<SavedId>,
    geometry: Conv2dGeometry,
    /// Which of the gradients of the input, the weight and the bias are the outputs, in order.
    computed: [bool; 3],
}

impl Node for ConvolutionBackwardBackward0 {
    fn name(&self) -> &'static str {
        "ConvolutionBackwardBackward0"
    }

    fn apply(&self, ctx: &ApplyContext<'_>, grads: Vec<Option<Tensor>>) -> Vec<Option<Tensor>> {
        let mut upstream = grads.into_iter();
        let [ggx, ggw, ggb] = self
            .computed
            .map(|c| if c { upstream.next().flatten() } else { None });
        let gy = ctx.unpack(self.grad_output);
        let x = self.input.map(|id| ctx.unpack(id));
        let w = self.weight.map(|id| ctx.unpack(id));
        let g = self.geometry;
        let dgrad = ctx.needs_input_grad(0).then(|| {
            let mut terms = vec![];
            if let Some(ggx) = &ggx {
                let w = w.as_ref().expect("weight saved for gx");
                terms.push(forward(ggx, w, None, g));
            }
            if let Some(ggw) = &ggw {
                let x = x.as_ref().expect("input saved for gw");
                terms.push(forward(x, ggw, None, g));
            }
            let sum = terms.into_iter().reduce(|a, b| a.add(&b));
            let bias = ggb.as_ref().map(|b| b.view([1, -1, 1, 1]));
            match (sum, bias) {
                (Some(s), Some(b)) => s.add(&b),
                (Some(s), None) => s,
                (None, Some(b)) => b.expand(gy.shape()),
                (None, None) => unreachable!("nodes run with at least one gradient"),
            }
        });
        let dinput = match &ggw {
            Some(ggw) if ctx.needs_input_grad(1) => {
                // `D(gy, ggw)` uses only `x`'s shape; pass it detached so `dinput` doesn't attach
                // an unused edge to `x` or save `x` for version checks (review round 149, R177).
                let x = x.as_ref().expect("input saved for gw");
                let [d, _, _] = backward(&gy, &x.detach(), ggw, g, [true, false, false]);
                d
            }
            _ => None,
        };
        let dweight = match &ggx {
            Some(ggx) if ctx.needs_input_grad(2) => {
                // `W(ggx, gy)` uses only `w`'s shape; pass it detached for the same reason.
                let w = w.as_ref().expect("weight saved for gx");
                let [_, d, _] = backward(&gy, ggx, &w.detach(), g, [false, true, false]);
                d
            }
            _ => None,
        };
        vec![dgrad, dinput, dweight]
    }
}
