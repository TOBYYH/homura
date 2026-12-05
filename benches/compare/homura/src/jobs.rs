//! The models and operations of the cases.

use std::collections::HashMap;
use std::rc::Rc;

use homura::nn::functional::{
    Conv2dOptions, Conv2dPadding, CrossEntropyOptions, Reduction, conv2d, cross_entropy, linear,
    mse_loss, rms_norm,
};
use homura::nn::{
    AdaptiveAvgPool2d, BatchNorm2d, Conv2d, Flatten, Linear, MaxPool2d, Module, Parameter, Relu,
    Sequential, StateDict,
};
use homura::optim::{AdamW, Optimizer, Sgd};
use homura::{DType, Device, Tensor};
use homura_models::resnet::{ResNetConfig, ResNetForImageClassification, ResNetLayerType};

use crate::{GPU, Job};

const HIDDEN: usize = 4096;
const HEADS: usize = 32;
const HEAD_DIM: usize = HIDDEN / HEADS;
const EPS: f64 = 1e-5;

/// The safetensors files of `gen_data.py`, loaded on the CPU when first used.
pub struct Data {
    dir: String,
    files: HashMap<String, HashMap<String, Tensor>>,
}

impl Data {
    pub fn new(dir: &str) -> Data {
        Data {
            dir: dir.to_owned(),
            files: HashMap::new(),
        }
    }

    fn load(&mut self, name: &str) -> &HashMap<String, Tensor> {
        let dir = &self.dir;
        self.files.entry(name.to_owned()).or_insert_with(|| {
            homura::load_safetensors(format!("{dir}/{name}.safetensors"))
                .expect("can't load the data (run gen_data.py)")
                .into_iter()
                .collect()
        })
    }

    fn pool(&mut self, offset: usize, shape: &[usize], dtype: DType) -> Tensor {
        let n = shape.iter().product();
        self.load("pool")["pool"]
            .narrow(0, offset as i64, n)
            .reshape(shape)
            .to((dtype, GPU))
    }
}

fn dtype(s: &str) -> DType {
    match s {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => panic!("unknown dtype {s}"),
    }
}

fn number(s: &str) -> usize {
    s.trim_start_matches(|c: char| c.is_ascii_alphabetic())
        .parse()
        .unwrap_or_else(|_| panic!("not a number: {s}"))
}

fn first(x: &Tensor, dim: i64, len: usize, options: (DType, Device)) -> Tensor {
    x.narrow(dim, 0, len).contiguous().to(options)
}

fn job(run: impl FnMut() -> Tensor + 'static) -> Job {
    Job {
        run: Box::new(run),
        train: false,
        cold: false,
        shapes: Vec::new(),
    }
}

/// torchvision's name of a ResNet entry to homura-models' (transformers').
fn resnet_key(key: &str) -> String {
    let parts: Vec<&str> = key.split('.').collect();
    let layer = |conv: &str, field: &str| {
        let part = if conv == "conv" || conv == "0" {
            "convolution"
        } else {
            "normalization"
        };
        format!("{part}.{field}")
    };
    match parts.as_slice() {
        ["conv1", field] => format!("resnet.embedder.embedder.convolution.{field}"),
        ["bn1", field] => format!("resnet.embedder.embedder.normalization.{field}"),
        ["fc", field] => format!("classifier.1.{field}"),
        [stage, block, "downsample", i, field] => format!(
            "resnet.encoder.stages.{}.layers.{block}.shortcut.{}",
            number(stage) - 1,
            layer(i, field)
        ),
        [stage, block, name, field] => {
            let (kind, index) = name.split_at(name.len() - 1);
            let kind = if kind == "conv" {
                "convolution"
            } else {
                "normalization"
            };
            format!(
                "resnet.encoder.stages.{}.layers.{block}.layer.{}.{kind}.{field}",
                number(stage) - 1,
                number(index) - 1
            )
        }
        _ => panic!("unknown ResNet entry {key}"),
    }
}

fn state_dict(data: &HashMap<String, Tensor>, rename: impl Fn(&str) -> String) -> StateDict {
    data.iter()
        .filter(|(k, _)| *k != "input" && *k != "target")
        .map(|(k, v)| (rename(k), v.clone()))
        .collect()
}

type Forward = Box<dyn Fn(&Tensor) -> Tensor>;

/// A model with its forward pass, the input and the target.
struct Vision {
    model: Rc<dyn Module>,
    forward: Forward,
    x: Tensor,
    target: Tensor,
}

fn vision(data: &mut Data, name: &str, dtype: DType, batch: usize) -> Vision {
    let data = data.load(name);
    let x = first(&data["input"], 0, batch, (dtype, GPU));
    // The inference files hold targets too; they are only used for training.
    let target = data["target"].narrow(0, 0, batch).contiguous().to(GPU);
    let (model, forward): (Rc<dyn Module>, Forward) = if name.starts_with("resnet") {
        let mut config = ResNetConfig::default();
        if name == "resnet18" {
            config = config
                .hidden_sizes([64, 128, 256, 512])
                .depths([2, 2, 2, 2])
                .layer_type(ResNetLayerType::Basic);
        }
        config.common.id2label = (0..1000).map(|i| (i, format!("LABEL_{i}"))).collect();
        let model = Rc::new(ResNetForImageClassification::new(&config));
        model
            .load_state_dict(&state_dict(data, resnet_key))
            .expect("can't load the ResNet weights");
        model.to((dtype, GPU));
        let m = model.clone();
        (model, Box::new(move |x| m.forward(x)))
    } else {
        let model = Rc::new(small_model(name));
        model
            .load_state_dict(&state_dict(data, str::to_owned))
            .expect("can't load the weights");
        model.to((dtype, GPU));
        let m = model.clone();
        (model, Box::new(move |x| m.forward(x)))
    };
    Vision {
        model,
        forward,
        x,
        target,
    }
}

fn small_model(name: &str) -> Sequential {
    if name == "mlp" {
        Sequential::new()
            .append(Linear::new(784, 512))
            .append(Relu)
            .append(Linear::new(512, 512))
            .append(Relu)
            .append(Linear::new(512, 10))
    } else {
        Sequential::new()
            .append(Conv2d::new(3, 32, 3).padding(1))
            .append(BatchNorm2d::new(32))
            .append(Relu)
            .append(MaxPool2d::new(2))
            .append(Conv2d::new(32, 64, 3).padding(1))
            .append(BatchNorm2d::new(64))
            .append(Relu)
            .append(MaxPool2d::new(2))
            .append(AdaptiveAvgPool2d::new(1))
            .append(Flatten::default())
            .append(Linear::new(64, 10))
    }
}

fn optimizer(kind: &str, params: Vec<Parameter>, dtype: DType) -> Box<dyn Optimizer> {
    match kind {
        "sgd" => Box::new(Sgd::new(params, 0.01).momentum(0.9)),
        "adamw" => {
            let eps = if dtype == DType::F32 { 1e-8 } else { 1e-4 };
            Box::new(
                AdamW::new(params, 1e-3)
                    .betas((0.9, 0.999))
                    .eps(eps)
                    .weight_decay(0.01),
            )
        }
        _ => panic!("unknown optimizer {kind}"),
    }
}

/// One training step: `zero_grad`, forward, loss, backward, `step`.
fn train_job(mut opt: Box<dyn Optimizer>, loss: impl Fn() -> Tensor + 'static) -> Job {
    let mut out = job(move || {
        opt.zero_grad();
        let loss = loss();
        loss.backward();
        opt.step();
        loss
    });
    out.train = true;
    out
}

fn inference(forward: impl Fn(&Tensor) -> Tensor + 'static, x: Tensor) -> Job {
    job(move || homura::with_no_grad(|| forward(&x)))
}

/// One pre-norm decoder layer with rotary embedding and SwiGLU, without a KV cache.
struct Llama {
    /// q, k, v, o, gate, up, down, norm1, norm2
    weights: Vec<Parameter>,
    cos: Tensor,
    sin: Tensor,
}

impl Llama {
    fn new(data: &mut Data, dtype: DType) -> Llama {
        let data = data.load("llama");
        let to = |name: &str| data[name].to((dtype, GPU));
        Llama {
            weights: ["q", "k", "v", "o", "gate", "up", "down", "norm1", "norm2"]
                .iter()
                .map(|n| Parameter::new(to(&format!("{n}.weight"))))
                .collect(),
            cos: to("cos"),
            sin: to("sin"),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let [q, k, v, o, gate, up, down, norm1, norm2] = &self.weights[..] else {
            unreachable!()
        };
        let (b, s) = (x.shape()[0], x.shape()[1]);
        let h = rms_norm(x, [HIDDEN], Some(norm1), Some(EPS));
        let project = |w: &Tensor| {
            linear(&h, w, None)
                .view([b, s, HEADS, HEAD_DIM])
                .transpose(1, 2)
        };
        let (q, k, v) = (project(q), project(k), project(v));
        let cos = self.cos.narrow(0, 0, s);
        let sin = self.sin.narrow(0, 0, s);
        let half = HEAD_DIM / 2;
        let rotate = |t: &Tensor| {
            let turned = homura::concat(
                &[
                    &t.narrow(-1, half as i64, half).neg(),
                    &t.narrow(-1, 0, half),
                ],
                -1,
            );
            t * &cos + &turned * &sin
        };
        let (q, k) = (rotate(&q), rotate(&k));
        let mut scores = q.matmul(&k.transpose(-1, -2)) * (1.0 / (HEAD_DIM as f64).sqrt());
        if s > 1 {
            let mask = homura::full_with([s, s], f64::NEG_INFINITY, (x.dtype(), GPU));
            scores = &scores + &mask.triu(1);
        }
        let a = scores.softmax(-1).matmul(&v);
        let x = x + &linear(&a.transpose(1, 2).reshape([b, s, HIDDEN]), o, None);
        let h = rms_norm(&x, [HIDDEN], Some(norm2), Some(EPS));
        let mlp = linear(&h, gate, None).silu() * linear(&h, up, None);
        &x + &linear(&mlp, down, None)
    }
}

fn newshape(data: &mut Data, model: &str, dtype: DType) -> Job {
    let mut runs: Vec<Box<dyn FnMut() -> Tensor>> = Vec::new();
    if model == "resnet18" {
        let Vision {
            model, forward, x, ..
        } = vision(data, "resnet18", dtype, 32);
        model.eval();
        let forward = Rc::new(forward);
        for b in [8, 1, 2, 3, 5, 7, 12, 16] {
            let x = x.narrow(0, 0, b).contiguous();
            runs.push(
                inference(
                    {
                        let f = forward.clone();
                        move |x| f(x)
                    },
                    x,
                )
                .run,
            );
        }
    } else {
        let model = Rc::new(Llama::new(data, dtype));
        let x = data.load("llama")["input"].to((dtype, GPU));
        for s in [128, 1, 17, 64, 129, 200, 256, 384] {
            let x = x.narrow(1, 0, s).contiguous();
            let m = model.clone();
            runs.push(inference(move |x| m.forward(x), x).run);
        }
    }
    let first = runs.remove(0);
    let mut out = job(first);
    out.shapes = runs;
    out
}

pub fn build(data: &mut Data, case: &str) -> Job {
    let parts: Vec<&str> = case.split('_').collect();
    match parts.as_slice() {
        [name, "infer", t, b] if name.starts_with("resnet") => {
            let v = vision(data, name, dtype(t), number(b));
            v.model.eval();
            inference(v.forward, v.x)
        }
        [name @ ("resnet50" | "mlp" | "cnn"), "train", opt, t, b] => {
            let t = dtype(t);
            let Vision {
                model,
                forward,
                x,
                target,
            } = vision(data, name, t, number(b));
            model.train();
            let opt = optimizer(opt, model.parameters(), t);
            train_job(opt, move || {
                cross_entropy(&forward(&x), &target, CrossEntropyOptions::default())
            })
        }
        ["llama", phase, t, s] => {
            let t = dtype(t);
            let model = Llama::new(data, t);
            let x = first(&data.load("llama")["input"], 1, number(s), (t, GPU));
            if *phase == "infer" {
                return inference(move |x| model.forward(x), x);
            }
            let target = first(&data.load("llama")["target"], 1, number(s), (t, GPU));
            let opt = optimizer("adamw", model.weights.clone(), t);
            // Summed over the features, averaged over the positions (see README.md).
            train_job(opt, move || {
                mse_loss(&model.forward(&x), &target, Reduction::Mean) * HIDDEN as f64
            })
        }
        ["newshape", model, t] => newshape(data, model, dtype(t)),
        ["gemm", t, trans, shape, rest @ ..] => {
            let t = dtype(t);
            let &[m, n, k] = shape.split('x').map(number).collect::<Vec<_>>().as_slice() else {
                panic!("bad shape {shape}")
            };
            let batch: Vec<usize> = rest.iter().map(|b| number(b)).collect();
            let trans = trans.as_bytes();
            let (ta, tb) = (trans[0] == b't', trans[1] == b't');
            let matrix = |rows, cols| [batch.as_slice(), &[rows, cols]].concat();
            let a = data.pool(0, &if ta { matrix(k, m) } else { matrix(m, k) }, t);
            let b = data.pool(7919, &if tb { matrix(n, k) } else { matrix(k, n) }, t);
            let a = if ta { a.transpose(-1, -2) } else { a };
            let b = if tb { b.transpose(-1, -2) } else { b };
            let mut out = job(move || a.matmul(&b));
            out.cold = true;
            out
        }
        ["conv", t, rest @ ..] => {
            let t = dtype(t);
            let &[i, o, k, s, p, g, h, b] = rest
                .iter()
                .map(|v| number(v))
                .collect::<Vec<_>>()
                .as_slice()
            else {
                panic!("bad convolution {case}")
            };
            let x = data.pool(0, &[b, i, h, h], t);
            let w = data.pool(7919, &[o, i / g, k, k], t);
            let options = Conv2dOptions {
                stride: [s, s],
                padding: Conv2dPadding::Explicit([p, p]),
                groups: g,
                ..Conv2dOptions::default()
            };
            job(move || conv2d(&x, &w, None, options))
        }
        _ => panic!("unknown case {case}"),
    }
}
