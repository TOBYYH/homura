//! The models and optimizers of the M2 training tests (`tests/m2_training.rs`,
//! `tests/m2_cnn_training.rs`), shared with their ROCm versions (`tests/rocm_m2_training.rs`,
//! `tests/rocm_m2_cnn_training.rs`). Test files include it with `#[path = "common/m2.rs"]`.

#![allow(dead_code)]

use homura::nn::functional::{MaxPool2dOptions, max_pool2d_with_indices};
use homura::nn::{
    AdaptiveAvgPool2d, BatchNorm2d, Conv2d, Flatten, Linear, MaxPool2d, Module, Parameter, Relu,
    Sequential, StateDict,
};
use homura::optim::{AdamOptions, AdamW, Optimizer, ParamGroup, Sgd, TypedOptimizer};
use homura::{DType, Tensor};

use crate::common::Case;

pub const STEPS: usize = 10;

/// The parameters of the MLP, in PyTorch's order.
pub const MLP_KEYS: [&str; 4] = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"];

/// The model of `m2_training.safetensors`, PyTorch's `Mlp` of `gen_m2_training.py`.
#[derive(Module)]
pub struct Mlp {
    pub fc1: Linear,
    pub act: Relu,
    pub fc2: Linear,
}

impl Mlp {
    pub fn new() -> Mlp {
        Mlp {
            fc1: Linear::new(8, 32),
            act: Relu,
            fc2: Linear::new(32, 4),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.fc2.forward(&self.act.forward(&self.fc1.forward(x)))
    }
}

/// The MLP's initial weights from the case `data`, rounded to `dtype`.
pub fn mlp_initial_state(data: &Case, dtype: DType) -> StateDict {
    MLP_KEYS
        .iter()
        .map(|k| (k.to_string(), data.input(&format!("init.{k}")).to(dtype)))
        .collect()
}

/// The optimizer of a case, driven through `dyn Optimizer`, with its state read through the
/// concrete type.
pub trait CaseOptimizer: Optimizer {
    /// The state tensors of `p`, by PyTorch's names.
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)>;
}

impl CaseOptimizer for Sgd {
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)> {
        Sgd::state(self, p)
            .map(|s| vec![("momentum_buffer", s.momentum_buffer().clone())])
            .unwrap_or_default()
    }
}

impl CaseOptimizer for AdamW {
    fn state(&self, p: &Parameter) -> Vec<(&'static str, Tensor)> {
        AdamW::state(self, p)
            .map(|s| {
                assert!(s.max_exp_avg_sq().is_none());
                vec![
                    ("step", s.step().clone()),
                    ("exp_avg", s.exp_avg().clone()),
                    ("exp_avg_sq", s.exp_avg_sq().clone()),
                ]
            })
            .unwrap_or_default()
    }
}

/// The MLP's optimizer of a case, with its options from the file.
pub fn mlp_optimizer(kind: &str, case: &Case, model: &Mlp) -> Box<dyn CaseOptimizer> {
    let opt = |name: &str| case.input(&format!("opt.{name}")).item::<f64>();
    match kind {
        "sgd" => Box::new(
            Sgd::new(model.parameters(), opt("lr"))
                .momentum(opt("momentum"))
                .weight_decay(opt("weight_decay")),
        ),
        "adamw" => {
            let weights = vec![model.fc1.weight.clone(), model.fc2.weight.clone()];
            let bias = |l: &Linear| l.bias.clone().unwrap();
            let biases = vec![bias(&model.fc1), bias(&model.fc2)];
            let mut o = AdamW::new(weights, opt("lr")).weight_decay(opt("weight_decay"));
            let options = AdamOptions {
                weight_decay: opt("bias_weight_decay"),
                ..*o.defaults()
            };
            o.add_param_group(ParamGroup::new(biases, options));
            Box::new(o)
        }
        _ => unreachable!("{kind}"),
    }
}

/// The parameters of the CNN, in PyTorch's order.
pub const CNN_KEYS: [&str; 8] = [
    "0.weight", "0.bias", "1.weight", "1.bias", "4.weight", "4.bias", "7.weight", "7.bias",
];
pub const CNN_BUFFERS: [&str; 3] = ["1.running_mean", "1.running_var", "1.num_batches_tracked"];
/// The parameters of AdamW's first group, with weight decay; the others are in the second.
const CNN_WEIGHTS: [&str; 3] = ["0.weight", "4.weight", "7.weight"];
/// The bias of the first convolution doesn't require grad: the batch norm after it subtracts the
/// mean of each channel, so its gradient is zero and its computed value rounding noise (see
/// `gen_m2_cnn_training.py`). The optimizers hold it and skip it.
pub const CNN_FROZEN: &str = "0.bias";

/// The model of `m2_cnn_training.safetensors`, PyTorch's `cnn` of `gen_m2_cnn_training.py`.
pub fn cnn() -> Sequential {
    Sequential::new()
        .append(Conv2d::new(3, 8, 3).padding(1))
        .append(BatchNorm2d::new(8))
        .append(Relu)
        .append(MaxPool2d::new(2))
        .append(Conv2d::new(8, 16, 3).padding(1))
        .append(AdaptiveAvgPool2d::new(1))
        .append(Flatten::default())
        .append(Linear::new(16, 4))
}

/// The output of `model` for `x`, layer by layer like `Sequential::forward`, with the batch
/// norm output and the indices of the max pooling of the ReLU output.
pub fn cnn_forward(model: &Sequential, x: &Tensor) -> (Tensor, Tensor, Tensor) {
    let (mut h, mut pre, mut indices) = (x.clone(), None, None);
    for (i, layer) in model.iter().enumerate() {
        h = layer.forward(&h);
        match i {
            1 => pre = Some(h.clone()),
            2 => indices = Some(max_pool2d_with_indices(&h, MaxPool2dOptions::new([2, 2])).1),
            _ => {}
        }
    }
    (h, pre.unwrap(), indices.unwrap())
}

/// The CNN's optimizer of a case, with its options from the file.
pub fn cnn_optimizer(
    kind: &str,
    case: &Case,
    params: &[(String, Parameter)],
) -> Box<dyn CaseOptimizer> {
    let opt = |name: &str| case.input(&format!("opt.{name}")).item::<f64>();
    let all = || params.iter().map(|(_, p)| p.clone());
    match kind {
        "sgd" => Box::new(
            Sgd::new(all(), opt("lr"))
                .momentum(opt("momentum"))
                .weight_decay(opt("weight_decay")),
        ),
        "adamw" => {
            let (weights, others): (Vec<_>, Vec<_>) = params
                .iter()
                .partition(|(k, _)| CNN_WEIGHTS.contains(&k.as_str()));
            let parameters = |group: Vec<&(String, Parameter)>| {
                group
                    .into_iter()
                    .map(|(_, p)| p.clone())
                    .collect::<Vec<_>>()
            };
            let mut o =
                AdamW::new(parameters(weights), opt("lr")).weight_decay(opt("weight_decay"));
            let options = AdamOptions {
                weight_decay: opt("other_weight_decay"),
                ..*o.defaults()
            };
            o.add_param_group(ParamGroup::new(parameters(others), options));
            Box::new(o)
        }
        _ => unreachable!("{kind}"),
    }
}

/// The CNN's entries of the case `data` named `init.<key>`, rounded to `dtype` (the count stays
/// I64).
pub fn cnn_initial_state(data: &Case, dtype: DType) -> StateDict {
    CNN_KEYS
        .iter()
        .chain(&CNN_BUFFERS)
        .map(|k| {
            let t = data.input(&format!("init.{k}"));
            let t = if t.is_floating_point() {
                t.to(dtype)
            } else {
                t
            };
            (k.to_string(), t)
        })
        .collect()
}
