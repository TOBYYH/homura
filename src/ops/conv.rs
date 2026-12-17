//! The 2-D convolution of `nn::functional::conv2d` on ROCm and its gradients, recorded as nodes
//! with PyTorch's names: `ConvolutionBackward0` for the convolution and
//! `ConvolutionBackwardBackward0` for its gradients. They take checked 4-D arguments of one dtype;
//! `conv2d` checks them.
//!
//! The forward pass `F(x, w)`, the gradient of the input `D(dy, w)` and that of the weight
//! `W(x, dy)` are the partial derivatives of one trilinear form, `<F(x, w), dy> = <x, D(dy, w)> =
//! <w, W(x, dy)>`, with the same geometry. So the gradients of the gradients are made of the same
//! three operations again, and derivatives of every order follow.

use crate::autograd::formulas::conv as formulas;
use crate::backend;
use crate::{Device, Shape, Tensor};

/// The geometry of a 2-D convolution: the stride, the zeros before and after each spatial
/// dimension, the dilation (each for the height and then the width) and the number of groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Conv2dGeometry {
    pub stride: [usize; 2],
    pub padding: [[usize; 2]; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Conv2dGeometry {
    /// The output's height and width for an input of `input` and a kernel of `kernel`, which
    /// fits into the padded input.
    pub fn output(&self, input: [usize; 2], kernel: [usize; 2]) -> [usize; 2] {
        let size = |d: usize| {
            let padded = input[d] + self.padding[d][0] + self.padding[d][1];
            (padded - self.dilation[d] * (kernel[d] - 1) - 1) / self.stride[d] + 1
        };
        [size(0), size(1)]
    }
}

/// `F(x, w) + bias`, the convolution of `x`, `[N, C, H, W]`, with `w`, `[O, C / groups, kh,
/// kw]`, plus `bias`, `[O]`: PyTorch's `convolution`. Recorded as `ConvolutionBackward0`, which
/// saves `x` and `w`.
#[track_caller]
pub(crate) fn convolution(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    geometry: Conv2dGeometry,
) -> Tensor {
    let (xd, wd) = (x.data(), w.data());
    let (xs, ws) = (&xd.layout.shape, &wd.layout.shape);
    let [oh, ow] = geometry.output([xs[2], xs[3]], [ws[2], ws[3]]);
    let out = Tensor::uninit_on(Shape::new(&[xs[0], ws[0], oh, ow]), xd.dtype, xd.device());
    if xd.device() != Device::Meta {
        let bd = bias.map(|b| b.data());
        backend::conv2d(&out.data(), &xd, &wd, bd.as_ref(), &geometry);
    }
    formulas::convolution(x, w, bias, &out, geometry);
    out
}

/// The gradients of [`convolution`] of `x` and `w` for the output gradient `grad`, PyTorch's
/// `convolution_backward`: `[D(grad, w), W(x, grad), sum of grad over (N, H, W)]`, each only
/// where `mask` asks for it. `x` gives only its shape when the weight's gradient isn't asked
/// for. Recorded as `ConvolutionBackwardBackward0`, with an output for each gradient computed,
/// which saves `grad`, `x` and `w`.
#[track_caller]
pub(crate) fn convolution_backward(
    grad: &Tensor,
    x: &Tensor,
    w: &Tensor,
    geometry: Conv2dGeometry,
    mask: [bool; 3],
) -> [Option<Tensor>; 3] {
    let gd = grad.data();
    let (dtype, device) = (gd.dtype, gd.device());
    let mut grads = [None, None, None];
    if mask[0] {
        let gx = Tensor::uninit_on(x.shape(), dtype, device);
        if device != Device::Meta {
            backend::conv2d_backward_input(&gx.data(), &gd, &w.data(), &geometry);
        }
        grads[0] = Some(gx);
    }
    if mask[1] {
        let gw = if x.size(0) == 0 {
            let _no_grad = crate::autograd::no_grad();
            crate::zeros_with(w.shape(), (dtype, device))
        } else {
            let gw = Tensor::uninit_on(w.shape(), dtype, device);
            if device != Device::Meta {
                backend::conv2d_backward_weight(&gw.data(), &x.data(), &gd, &geometry);
            }
            gw
        };
        grads[1] = Some(gw);
    }
    if mask[2] {
        grads[2] = Some(bias_gradient(grad));
    }
    formulas::convolution_backward(grad, x, w, &grads, geometry);
    grads
}

/// The gradient of the bias for the output gradient `grad`: its sum over the batch and the
/// positions, as the CPU's convolution computes it (the backward pass of adding the bias). The
/// sums of floats accumulate in F64 on the CPU (in F32, or F64 for F64, on a GPU) and round
/// through F32, so half precision gets the F32 sum rounded once more, the CPU's steps (decision
/// 6-4). Not recorded: the node of
/// [`convolution_backward`] covers it.
#[track_caller]
fn bias_gradient(grad: &Tensor) -> Tensor {
    let _no_grad = crate::autograd::no_grad();
    let channels = grad.size(1);
    grad.sum_to_size([1, channels, 1, 1])
        .view([channels as i64])
}
