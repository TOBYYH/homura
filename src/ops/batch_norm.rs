//! Batch normalization with the kernels of the backends that have them (ROCm; `csrc/norm.hip`):
//! the forward pass of `nn::functional::batch_norm` and the backward pass of its node
//! (`NativeBatchNormBackward0`) without `create_graph`, after their checks. Each result has the
//! bits of the composite implementation those two run elsewhere (review/M4.md, step 7, decision
//! 7-2), given the same statistics (the kernels take a training pass's variance from one pass
//! over the input, and round it differently; review/M5.md, step 5): the kernels compute each
//! value with the same operations, and their sums take the plans of the reductions that
//! implementation runs, which depend on the layouts reduced. So:
//! - the batch mean is that of `input.to(opmath)`: the input itself for F32 and F64 (reduced by
//!   a plain mean when it isn't contiguous), a contiguous copy for half precision;
//! - the squared deviations (in two passes), and the backward pass's sums of `(x - mean)·g`,
//!   are those of new (contiguous) tensors; the sum of `g` is that of `g.to(opmath)`, likewise.
//!
//! The kernels reduce contiguous tensors: other layouts are copied into contiguous memory first.
//!
//! With fusion on (`HOMURA_JIT=1`) the output joins the elementwise operations that follow it in
//! one kernel (`backend::batch_norm_apply`); the bits stay. The backward pass's sums don't join
//! the operations that give `g`: one kernel for both was slower than the two (ResNet-50 training
//! 31 instead of 27 ms per step) and needed more memory (review/M5.md, step 5).

use crate::autograd::formulas::norm::BatchNorm;
use crate::backend::{self, BatchNormKernel};
use crate::ops::{ReduceOp, clone_data};
use crate::tensor::TensorData;
use crate::{Device, Tensor};

/// Whether batch norms of `input` run the kernels: on ROCm (unless a test forced the composite
/// implementation), with elements and channels.
pub(crate) fn uses_kernels(input: &Tensor) -> bool {
    backend::batch_norm_kernels(input.device())
        && BatchNorm::count(input) > 0
        && input.shape()[1] > 0
}

/// `data`, or a contiguous copy of it on its device.
fn packed(data: &TensorData) -> TensorData {
    if data.layout.is_contiguous() {
        data.clone()
    } else {
        clone_data(data)
    }
}

/// A new per-channel tensor of `dtype` (`C` elements) on `device`.
fn per_channel(channels: usize, dtype: crate::DType, device: Device) -> TensorData {
    Tensor::uninit_on(crate::Shape::new(&[channels]), dtype, device).data()
}

/// The reduced dimensions of `data` (all but the channels).
fn mask(data: &TensorData) -> Vec<bool> {
    (0..data.layout.shape.len()).map(|d| d != 1).collect()
}

/// The `op` (mean or sum) of each channel of `data`, of the dtype `opmath`, as `mean_dim` and
/// `sum_dim` compute it on `data`'s own layout.
fn reduce_channels(op: ReduceOp, data: &TensorData) -> TensorData {
    let out = per_channel(data.layout.shape[1], data.dtype, data.device());
    backend::reduce(op, &out, data, &mask(data));
    out
}

/// The tensors a batch norm's kernels read for the parameters: contiguous copies where needed.
fn parameters(weight: Option<&Tensor>, bias: Option<&Tensor>) -> [Option<TensorData>; 2] {
    [weight, bias].map(|t| t.map(|t| packed(&t.data())))
}

/// The training forward pass, which updates `update` (the running statistics) if given. Returns
/// the output and the saved statistics (the mean and invstd of each channel, in opmath, rounded
/// to `param_dtype` and back), which the backward pass uses.
#[track_caller]
pub(crate) fn train(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    update: Option<(&Tensor, &Tensor)>,
    momentum: f64,
    args: &BatchNorm,
) -> (Tensor, [Tensor; 2]) {
    let x = input.data();
    let (channels, device) = (x.layout.shape[1], x.device());
    let given = (args.opmath == args.dtype && !x.layout.is_contiguous())
        .then(|| reduce_channels(ReduceOp::Mean, &x));
    let source = packed(&x);
    let [w, b] = parameters(weight, bias);
    let running = update.map(|(m, v)| (m.data(), v.data()));
    let saved = [(); 2].map(|_| per_channel(channels, args.opmath, device));
    let coef = [(); 2].map(|_| per_channel(channels, args.opmath, device));
    let mut k = BatchNormKernel::new(args.param_dtype, true, args.eps, momentum);
    k.weight = w.as_ref();
    k.bias = b.as_ref();
    k.running = running.as_ref().map(|(m, v)| (m, v));
    k.mean = given.as_ref();
    k.saved = Some([&saved[0], &saved[1]]);
    k.coef = Some([&coef[0], &coef[1]]);
    backend::batch_norm_stats(&source, &k);
    let out = apply(&source, &coef);
    (out, saved.map(Tensor::from_data))
}

/// The evaluation forward pass, with the running statistics `running_mean` and `running_var`.
#[track_caller]
pub(crate) fn eval(
    input: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    args: &BatchNorm,
) -> Tensor {
    let x = input.data();
    let (channels, device) = (x.layout.shape[1], x.device());
    let [w, b] = parameters(weight, bias);
    let running = (running_mean.data(), running_var.data());
    let coef = [(); 2].map(|_| per_channel(channels, args.opmath, device));
    let mut k = BatchNormKernel::new(args.param_dtype, false, args.eps, 0.0);
    k.weight = w.as_ref();
    k.bias = b.as_ref();
    k.running = Some((&running.0, &running.1));
    k.coef = Some([&coef[0], &coef[1]]);
    backend::batch_norm_eval_stats(&x, &k, false);
    apply(&x, &coef)
}

/// `x·alpha + beta` per channel, into a new tensor of `x`'s shape and dtype.
#[track_caller]
fn apply(x: &TensorData, coef: &[TensorData; 2]) -> Tensor {
    let out = Tensor::uninit_on(x.layout.shape.clone(), x.dtype, x.device());
    backend::batch_norm_apply(&out.data(), x, &coef[0], &coef[1]);
    out
}

/// The statistics a backward pass normalizes with.
pub(crate) enum Stats<'a> {
    /// Training: the saved mean and invstd of the forward pass.
    Saved(&'a Tensor, &'a Tensor),
    /// Evaluation: the running mean and variance.
    Running(&'a Tensor, &'a Tensor),
}

/// The gradients `[input, weight, bias]` for the output gradient `g`, each where `needs` asks
/// for it, of the shapes of `input`, `weight` and `bias_shape` (C elements). At least the
/// input's or the weight's gradient is needed.
#[track_caller]
pub(crate) fn backward(
    g: &Tensor,
    input: &Tensor,
    weight: Option<&Tensor>,
    bias_shape: Option<&crate::Shape>,
    stats: Stats<'_>,
    needs: [bool; 3],
    args: &BatchNorm,
) -> Vec<Option<Tensor>> {
    let (x, gd) = (input.data(), g.data());
    let (channels, device) = (x.layout.shape[1], x.device());
    let [w, _] = parameters(weight, None);
    let mut k = BatchNormKernel::new(args.param_dtype, args.training, args.eps, 0.0);
    k.weight = w.as_ref();
    // The mean and invstd per channel, in opmath.
    let [mean, invstd] = match stats {
        Stats::Saved(mean, invstd) => [mean, invstd].map(|t| packed(&t.data())),
        Stats::Running(running_mean, running_var) => {
            let running = (running_mean.data(), running_var.data());
            let s = [(); 2].map(|_| per_channel(channels, args.opmath, device));
            let mut e = BatchNormKernel::new(args.param_dtype, false, args.eps, 0.0);
            e.running = Some((&running.0, &running.1));
            e.saved = Some([&s[0], &s[1]]);
            backend::batch_norm_eval_stats(&x, &e, true);
            s
        }
    };
    k.mean = Some(&mean);
    k.invstd = Some(&invstd);
    let [needs_input, needs_weight, needs_bias] = needs;
    let coefficients = args.training && needs_input;
    let grad_weight = needs_weight.then(|| per_channel(channels, args.param_dtype, device));
    let mut grad_bias = None;
    // k and grad_mean, written by the sums in training and read by the input's gradient.
    let coef = coefficients.then(|| [(); 2].map(|_| per_channel(channels, args.opmath, device)));
    k.coef = coef.as_ref().map(|[a, b]| [a, b]);
    let mut packed_x = None;
    let mut packed_g = None;
    let given_sum;
    if needs_weight || coefficients {
        grad_bias = needs_bias.then(|| per_channel(channels, args.param_dtype, device));
        // Σ g of `g.to(opmath)`: g itself for F32 and F64.
        given_sum = (args.opmath == args.dtype
            && !gd.layout.is_contiguous()
            && (needs_bias || coefficients))
            .then(|| reduce_channels(ReduceOp::Sum, &gd));
        k.sum = given_sum.as_ref();
        k.grad_weight = grad_weight.as_ref();
        k.grad_bias = grad_bias.as_ref();
        let px = packed(&x);
        let pg = packed(&gd);
        backend::batch_norm_backward_reduce(&px, &pg, &k, coefficients);
        packed_x = Some(px);
        packed_g = Some(pg);
    } else if needs_bias {
        // Evaluation mode needing grad_input and grad_bias (not grad_weight): sum g only,
        // without reading or packing x.
        let sum = g
            .to(args.opmath)
            .sum_dim(BatchNorm::axes(g.num_dims()), false)
            .to(args.param_dtype);
        grad_bias = Some(sum.data());
    }
    let grad_input = needs_input.then(|| {
        let out = Tensor::uninit_on(x.layout.shape.clone(), args.dtype, device);
        let gx = packed_g.as_ref().unwrap_or(&gd);
        let xx = packed_x.as_ref().unwrap_or(&x);
        backend::batch_norm_backward_input(&out.data(), gx, xx, &k);
        out
    });
    let shaped = |t: Option<TensorData>, shape: Option<&crate::Shape>| {
        t.map(|t| Tensor::from_data(t).reshape(shape.unwrap()))
    };
    let weight_shape = weight.map(|w| w.shape());
    vec![
        grad_input,
        shaped(grad_weight, weight_shape.as_ref()),
        shaped(grad_bias, bias_shape),
    ]
}
