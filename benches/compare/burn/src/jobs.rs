//! The models and operations of the cases.

use std::collections::HashMap;

use burn::module::{Module, Param, RunningState};
use burn::nn::conv::Conv2d;
use burn::nn::loss::{CrossEntropyLossConfig, MseLoss, Reduction};
use burn::nn::{BatchNorm, Linear, PaddingConfig2d, RmsNorm};
use burn::optim::momentum::MomentumConfig;
use burn::optim::{AdamWConfig, GradientsParams, SgdConfig};
use burn::tensor::module::{adaptive_avg_pool2d, attention, conv2d, max_pool2d};
use burn::tensor::ops::{AttentionModuleOptions, ConvOptions, MaxPoolOptions};
use burn::tensor::{DType, Device, Int, Tensor, TensorData, activation};
use safetensors::SafeTensors;

use crate::{Job, Run};

const HIDDEN: usize = 4096;
const FFN: usize = 11008;
const HEADS: usize = 32;
const HEAD_DIM: usize = HIDDEN / HEADS;

pub enum Output {
    D1(Tensor<1>),
    D2(Tensor<2>),
    D3(Tensor<3>),
    D4(Tensor<4>),
}

impl Output {
    fn flat(&self) -> Vec<f32> {
        let data = match self {
            Output::D1(t) => t.clone().into_data(),
            Output::D2(t) => t.clone().into_data(),
            Output::D3(t) => t.clone().into_data(),
            Output::D4(t) => t.clone().into_data(),
        };
        data.convert::<f32>().try_to_vec::<f32>().unwrap()
    }

    pub fn first_value(&self) -> f32 {
        self.flat()[0]
    }

    /// 64 evenly spaced elements, in logical order.
    pub fn sample(&self) -> Vec<f32> {
        let values = self.flat();
        let n = values.len();
        (0..64).map(|i| values[i * (n - 1) / 63]).collect()
    }
}

/// The safetensors files of `gen_data.py`, read when first used.
pub struct Data {
    dir: String,
    files: HashMap<String, Vec<u8>>,
}

impl Data {
    pub fn new(dir: &str) -> Data {
        Data {
            dir: dir.to_owned(),
            files: HashMap::new(),
        }
    }

    fn file(&mut self, name: &str) -> File<'_> {
        let dir = &self.dir;
        let bytes = self.files.entry(name.to_owned()).or_insert_with(|| {
            std::fs::read(format!("{dir}/{name}.safetensors"))
                .expect("can't load the data (run gen_data.py)")
        });
        File(SafeTensors::deserialize(bytes).expect("bad safetensors file"))
    }
}

struct File<'a>(SafeTensors<'a>);

impl File<'_> {
    /// The F32 elements `[start, start + len)` of an entry, and its shape.
    fn floats(&self, name: &str, start: usize, len: Option<usize>) -> (Vec<f32>, Vec<usize>) {
        let view = self.0.tensor(name).unwrap_or_else(|_| panic!("no {name}"));
        assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
        let bytes = &view.data()[4 * start..];
        let len = len.unwrap_or(bytes.len() / 4);
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(len)
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        (values, view.shape().to_vec())
    }

    /// The tensor of `shape` from the elements that start at `start`.
    fn slice<const D: usize>(
        &self,
        name: &str,
        start: usize,
        shape: [usize; D],
        device: &Device,
        dtype: DType,
    ) -> Tensor<D> {
        let (values, _) = self.floats(name, start, Some(shape.iter().product()));
        Tensor::<D>::from_data(TensorData::new(values, shape), device).cast(dtype)
    }

    fn tensor<const D: usize>(&self, name: &str, device: &Device, dtype: DType) -> Tensor<D> {
        let (values, shape) = self.floats(name, 0, None);
        let shape: [usize; D] = shape.try_into().expect("wrong rank");
        Tensor::<D>::from_data(TensorData::new(values, shape), device).cast(dtype)
    }

    fn param<const D: usize>(&self, name: &str, device: &Device, dtype: DType) -> Param<Tensor<D>> {
        Param::from_tensor(self.tensor(name, device, dtype))
    }

    fn targets(&self, batch: usize, device: &Device) -> Tensor<1, Int> {
        let view = self.0.tensor("target").unwrap();
        assert_eq!(view.dtype(), safetensors::Dtype::I64);
        let values: Vec<i64> = view
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .take(batch)
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        Tensor::from_data(TensorData::new(values, [batch]), device)
    }

    fn linear(&self, name: &str, bias: bool, device: &Device, dtype: DType) -> Linear {
        // PyTorch's weights are [out, in]; Burn's are contiguous [in, out]. Transpose on the host
        // and construct the module directly so no unused GPU RNG init runs.
        let (values, shape) = self.floats(&format!("{name}.weight"), 0, None);
        let [output, input]: [usize; 2] = shape.try_into().expect("linear weight must be 2D");
        let mut transposed = vec![0.0_f32; values.len()];
        for o in 0..output {
            let row = &values[o * input..(o + 1) * input];
            for (i, &v) in row.iter().enumerate() {
                transposed[i * output + o] = v;
            }
        }
        let weight = Tensor::<2>::from_data(TensorData::new(transposed, [input, output]), device)
            .cast(dtype);
        Linear {
            weight: Param::from_tensor(weight),
            bias: bias.then(|| self.param(&format!("{name}.bias"), device, dtype)),
        }
    }

    fn conv_bn(
        &self,
        conv: &str,
        bn: &str,
        stride: usize,
        conv_bias: bool,
        device: &Device,
        dtype: DType,
    ) -> ConvBn {
        let weight: Tensor<4> = self.tensor(&format!("{conv}.weight"), device, dtype);
        let [_, _, kernel, _] = weight.dims();
        let padding = kernel / 2;
        let convolution = Conv2d {
            weight: Param::from_tensor(weight),
            bias: conv_bias.then(|| self.param(&format!("{conv}.bias"), device, dtype)),
            stride: [stride, stride],
            kernel_size: [kernel, kernel],
            dilation: [1, 1],
            groups: 1,
            padding: PaddingConfig2d::Explicit(padding, padding, padding, padding),
        };
        let norm = BatchNorm {
            gamma: self.param(&format!("{bn}.weight"), device, dtype),
            beta: self.param(&format!("{bn}.bias"), device, dtype),
            training: Param::from_bool(true),
            running_mean: RunningState::new(self.tensor(
                &format!("{bn}.running_mean"),
                device,
                dtype,
            )),
            running_var: RunningState::new(self.tensor(
                &format!("{bn}.running_var"),
                device,
                dtype,
            )),
            momentum: 0.1,
            epsilon: 1e-5,
        };
        ConvBn {
            conv: convolution,
            bn: norm,
        }
    }
}

#[derive(Module, Debug)]
struct ConvBn {
    conv: Conv2d,
    bn: BatchNorm,
}

impl ConvBn {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.bn.forward(self.conv.forward(x))
    }
}

#[derive(Module, Debug)]
struct Block {
    layers: Vec<ConvBn>,
    downsample: Option<ConvBn>,
}

#[derive(Module, Debug)]
struct ResNet {
    stem: ConvBn,
    blocks: Vec<Block>,
    fc: Linear,
}

fn max_pool(x: Tensor<4>, kernel: usize, stride: usize, padding: usize) -> Tensor<4> {
    max_pool2d(
        x,
        MaxPoolOptions::new([kernel, kernel])
            .with_stride([stride, stride])
            .with_padding([padding, padding]),
    )
}

fn pooled(x: Tensor<4>) -> Tensor<2> {
    adaptive_avg_pool2d(x, [1, 1]).flatten(1, 3)
}

impl ResNet {
    fn load(file: &File<'_>, depth: usize, device: &Device, dtype: DType) -> ResNet {
        let (counts, convs): ([usize; 4], usize) = match depth {
            18 => ([2, 2, 2, 2], 2),
            50 => ([3, 4, 6, 3], 3),
            _ => panic!("unknown depth {depth}"),
        };
        let mut blocks = Vec::new();
        for (stage, count) in counts.into_iter().enumerate() {
            for index in 0..count {
                let prefix = format!("layer{}.{index}", stage + 1);
                let stride = if index == 0 && stage > 0 { 2 } else { 1 };
                // The stride is on the first 3x3 convolution.
                let strided = if convs == 2 { 1 } else { 2 };
                let layers = (1..=convs)
                    .map(|k| {
                        file.conv_bn(
                            &format!("{prefix}.conv{k}"),
                            &format!("{prefix}.bn{k}"),
                            if k == strided { stride } else { 1 },
                            false,
                            device,
                            dtype,
                        )
                    })
                    .collect();
                let has_downsample = index == 0 && (stage > 0 || convs == 3);
                let downsample = has_downsample.then(|| {
                    file.conv_bn(
                        &format!("{prefix}.downsample.0"),
                        &format!("{prefix}.downsample.1"),
                        stride,
                        false,
                        device,
                        dtype,
                    )
                });
                blocks.push(Block { layers, downsample });
            }
        }
        ResNet {
            stem: file.conv_bn("conv1", "bn1", 2, false, device, dtype),
            blocks,
            fc: file.linear("fc", true, device, dtype),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = activation::relu(self.stem.forward(x));
        let mut x = max_pool(x, 3, 2, 1);
        for block in &self.blocks {
            let mut out = x.clone();
            for (i, layer) in block.layers.iter().enumerate() {
                out = layer.forward(out);
                if i + 1 < block.layers.len() {
                    out = activation::relu(out);
                }
            }
            let identity = match &block.downsample {
                Some(down) => down.forward(x),
                None => x,
            };
            x = activation::relu(out + identity);
        }
        self.fc.forward(pooled(x))
    }
}

#[derive(Module, Debug)]
struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i + 1 < self.layers.len() {
                x = activation::relu(x);
            }
        }
        x
    }
}

#[derive(Module, Debug)]
struct Cnn {
    blocks: Vec<ConvBn>,
    fc: Linear,
}

impl Cnn {
    fn forward(&self, mut x: Tensor<4>) -> Tensor<2> {
        for block in &self.blocks {
            x = max_pool(activation::relu(block.forward(x)), 2, 2, 0);
        }
        self.fc.forward(pooled(x))
    }
}

#[derive(Module, Debug)]
struct Llama {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    norm1: RmsNorm,
    norm2: RmsNorm,
}

#[derive(Clone)]
struct Rotary {
    cos: Tensor<2>,
    sin: Tensor<2>,
    sdpa: bool,
}

impl Llama {
    fn load(file: &File<'_>, device: &Device, dtype: DType) -> Llama {
        let linear = |name| file.linear(name, false, device, dtype);
        let norm = |name: &str| RmsNorm {
            gamma: file.param(&format!("{name}.weight"), device, dtype),
            epsilon: 1e-5,
        };
        let out = Llama {
            q: linear("q"),
            k: linear("k"),
            v: linear("v"),
            o: linear("o"),
            gate: linear("gate"),
            up: linear("up"),
            down: linear("down"),
            norm1: norm("norm1"),
            norm2: norm("norm2"),
        };
        assert_eq!(out.gate.weight.dims(), [HIDDEN, FFN]);
        out
    }

    fn forward(&self, x: Tensor<3>, r: &Rotary) -> Tensor<3> {
        let [b, s, _] = x.dims();
        let device = x.device();
        let dtype = x.dtype();
        let h = self.norm1.forward(x.clone());
        let split = |t: Tensor<3>| t.reshape([b, s, HEADS, HEAD_DIM]).swap_dims(1, 2);
        let q = split(self.q.forward(h.clone()));
        let k = split(self.k.forward(h.clone()));
        let v = split(self.v.forward(h));
        let cos: Tensor<4> = r.cos.clone().narrow(0, 0, s).reshape([1, 1, s, HEAD_DIM]);
        let sin: Tensor<4> = r.sin.clone().narrow(0, 0, s).reshape([1, 1, s, HEAD_DIM]);
        let half = HEAD_DIM / 2;
        let rotate = |t: Tensor<4>| {
            let turned = Tensor::cat(
                vec![
                    t.clone().narrow(3, half, half).neg(),
                    t.clone().narrow(3, 0, half),
                ],
                3,
            );
            t * cos.clone() + turned * sin.clone()
        };
        let (q, k) = (rotate(q), rotate(k));
        let a = if r.sdpa {
            let options = AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal: s > 1,
            };
            attention(q, k, v, None, None, options)
        } else {
            let mut scores = q
                .matmul(k.swap_dims(2, 3))
                .mul_scalar(1.0 / (HEAD_DIM as f64).sqrt());
            if s > 1 {
                let mask = Tensor::<2>::full([s, s], f32::NEG_INFINITY, &device)
                    .cast(dtype)
                    .triu(1);
                scores = scores + mask.reshape([1, 1, s, s]);
            }
            activation::softmax(scores, 3).matmul(v)
        };
        let x = x + self.o.forward(a.swap_dims(1, 2).reshape([b, s, HIDDEN]));
        let h = self.norm2.forward(x.clone());
        let mlp = activation::silu(self.gate.forward(h.clone())) * self.up.forward(h);
        x + self.down.forward(mlp)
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

fn job(run: impl FnMut() -> Output + 'static) -> Job {
    Job {
        run: Box::new(run),
        train: false,
        cold: false,
        shapes: Vec::new(),
    }
}

/// One training step: forward, loss, backward, optimizer step. Burn's gradients are new at
/// every backward, so there is no `zero_grad`.
macro_rules! train_job {
    ($kind:expr, $dtype:expr, $model:expr, $loss:expr) => {{
        let loss_of = $loss;
        let mut model = Some($model);
        let mut out: Job = match $kind {
            "sgd" => {
                let mut opt = SgdConfig::new()
                    .with_momentum(Some(MomentumConfig {
                        momentum: 0.9,
                        dampening: 0.0,
                        nesterov: false,
                    }))
                    .init();
                job(move || {
                    let m = model.take().unwrap();
                    let loss: Tensor<1> = loss_of(&m);
                    let grads = GradientsParams::from_grads(loss.backward(), &m);
                    model = Some(opt.step(0.01, m, grads));
                    Output::D1(loss)
                })
            }
            "adamw" => {
                let eps: f32 = if $dtype == DType::F32 { 1e-8 } else { 1e-4 };
                let mut opt = AdamWConfig::new()
                    .with_beta_1(0.9)
                    .with_beta_2(0.999)
                    .with_epsilon(eps)
                    .with_weight_decay(0.01)
                    .init();
                job(move || {
                    let m = model.take().unwrap();
                    let loss: Tensor<1> = loss_of(&m);
                    let grads = GradientsParams::from_grads(loss.backward(), &m);
                    model = Some(opt.step(1e-3, m, grads));
                    Output::D1(loss)
                })
            }
            kind => panic!("unknown optimizer {kind}"),
        };
        out.train = true;
        out
    }};
}

// One value at a time, moved into its training job: boxing would only add indirection.
#[allow(clippy::large_enum_variant)]
enum Vision {
    ResNet(ResNet),
    Mlp(Mlp),
    Cnn(Cnn),
}

fn vision(file: &File<'_>, name: &str, device: &Device, dtype: DType) -> Vision {
    match name {
        "resnet18" => Vision::ResNet(ResNet::load(file, 18, device, dtype)),
        "resnet50" => Vision::ResNet(ResNet::load(file, 50, device, dtype)),
        "mlp" => Vision::Mlp(Mlp {
            layers: ["0", "2", "4"]
                .iter()
                .map(|n| file.linear(n, true, device, dtype))
                .collect(),
        }),
        "cnn" => Vision::Cnn(Cnn {
            blocks: vec![
                file.conv_bn("0", "1", 1, true, device, dtype),
                file.conv_bn("4", "5", 1, true, device, dtype),
            ],
            fc: file.linear("10", true, device, dtype),
        }),
        _ => panic!("unknown model {name}"),
    }
}

fn newshape(data: &mut Data, device: &Device, model: &str, t: DType, sdpa: bool) -> Job {
    let mut runs: Vec<Run> = Vec::new();
    if model == "resnet18" {
        let file = data.file("resnet18");
        let net = ResNet::load(&file, 18, device, t);
        let x: Tensor<4> = file.tensor("input", device, t);
        for b in [8, 1, 2, 3, 5, 7, 12, 16] {
            let (net, x) = (net.clone(), x.clone().narrow(0, 0, b));
            runs.push(Box::new(move || Output::D2(net.forward(x.clone()))));
        }
    } else {
        let file = data.file("llama");
        let net = Llama::load(&file, device, t);
        let r = rotary(&file, device, t, sdpa);
        let x: Tensor<3> = file.tensor("input", device, t);
        for s in [128, 1, 17, 64, 129, 200, 256, 384] {
            let (net, r, x) = (net.clone(), r.clone(), x.clone().narrow(1, 0, s));
            runs.push(Box::new(move || Output::D3(net.forward(x.clone(), &r))));
        }
    }
    let first = runs.remove(0);
    let mut out = job(first);
    out.shapes = runs;
    out
}

fn rotary(file: &File<'_>, device: &Device, dtype: DType, sdpa: bool) -> Rotary {
    Rotary {
        cos: file.tensor("cos", device, dtype),
        sin: file.tensor("sin", device, dtype),
        sdpa,
    }
}

pub fn build(data: &mut Data, device: &Device, case: &str, sdpa: bool) -> Job {
    let parts: Vec<&str> = case.split('_').collect();
    match parts.as_slice() {
        [name, "infer", t, b] if name.starts_with("resnet") => {
            let (t, b) = (dtype(t), number(b));
            let file = data.file(name);
            let net = ResNet::load(&file, number(name), device, t);
            let x: Tensor<4> = file.slice("input", 0, [b, 3, 224, 224], device, t);
            job(move || Output::D2(net.forward(x.clone())))
        }
        [name @ ("resnet50" | "mlp" | "cnn"), "train", opt, t, b] => {
            let (t, b) = (dtype(t), number(b));
            let device = device.clone().autodiff();
            let file = data.file(name);
            let targets = file.targets(b, &device);
            let criterion = CrossEntropyLossConfig::new().init(&device);
            match vision(&file, name, &device, t) {
                Vision::ResNet(net) => {
                    let x: Tensor<4> = file.slice("input", 0, [b, 3, 224, 224], &device, t);
                    train_job!(*opt, t, net, move |m: &ResNet| criterion
                        .forward(m.forward(x.clone()), targets.clone()))
                }
                Vision::Mlp(net) => {
                    let x: Tensor<2> = file.slice("input", 0, [b, 784], &device, t);
                    train_job!(*opt, t, net, move |m: &Mlp| criterion
                        .forward(m.forward(x.clone()), targets.clone()))
                }
                Vision::Cnn(net) => {
                    let x: Tensor<4> = file.slice("input", 0, [b, 3, 32, 32], &device, t);
                    train_job!(*opt, t, net, move |m: &Cnn| criterion
                        .forward(m.forward(x.clone()), targets.clone()))
                }
            }
        }
        ["llama", phase, t, s] => {
            let (t, s) = (dtype(t), number(s));
            let device = if *phase == "train" {
                device.clone().autodiff()
            } else {
                device.clone()
            };
            let file = data.file("llama");
            let net = Llama::load(&file, &device, t);
            let r = rotary(&file, &device, t, sdpa);
            // The input is [1, 512, HIDDEN]: its first s positions are its first elements.
            let x: Tensor<3> = file.slice("input", 0, [1, s, HIDDEN], &device, t);
            if *phase == "infer" {
                return job(move || Output::D3(net.forward(x.clone(), &r)));
            }
            let target: Tensor<3> = file.slice("target", 0, [1, s, HIDDEN], &device, t);
            // Summed over the features, averaged over the positions (see README.md).
            train_job!("adamw", t, net, move |m: &Llama| MseLoss::new()
                .forward(m.forward(x.clone(), &r), target.clone(), Reduction::Mean)
                .mul_scalar(HIDDEN as f64))
        }
        ["newshape", model, t] => newshape(data, device, model, dtype(t), sdpa),
        ["gemm", t, trans, shape, rest @ ..] => {
            let t = dtype(t);
            let &[m, n, k] = shape.split('x').map(number).collect::<Vec<_>>().as_slice() else {
                panic!("bad shape {shape}")
            };
            let file = data.file("pool");
            let trans = trans.as_bytes();
            let (ta, tb) = (trans[0] == b't', trans[1] == b't');
            let (ar, ac) = if ta { (k, m) } else { (m, k) };
            let (br, bc) = if tb { (n, k) } else { (k, n) };
            // Set up the transposed views once so the timed loop measures only the matmul.
            let mut out = if let Some(batch) = rest.first() {
                let batch = number(batch);
                let a: Tensor<3> = file.slice("pool", 0, [batch, ar, ac], device, t);
                let b: Tensor<3> = file.slice("pool", 7919, [batch, br, bc], device, t);
                let a = if ta { a.swap_dims(1, 2) } else { a };
                let b = if tb { b.swap_dims(1, 2) } else { b };
                job(move || Output::D3(a.clone().matmul(b.clone())))
            } else {
                let a: Tensor<2> = file.slice("pool", 0, [ar, ac], device, t);
                let b: Tensor<2> = file.slice("pool", 7919, [br, bc], device, t);
                let a = if ta { a.transpose() } else { a };
                let b = if tb { b.transpose() } else { b };
                job(move || Output::D2(a.clone().matmul(b.clone())))
            };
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
            let file = data.file("pool");
            let x: Tensor<4> = file.slice("pool", 0, [b, i, h, h], device, t);
            let w: Tensor<4> = file.slice("pool", 7919, [o, i / g, k, k], device, t);
            let options = ConvOptions::new([s, s], [p, p], [1, 1], g);
            job(move || Output::D4(conv2d(x.clone(), w.clone(), None, options.clone())))
        }
        _ => panic!("unknown case {case}"),
    }
}
