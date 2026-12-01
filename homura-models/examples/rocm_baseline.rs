//! The performance baseline of M4 (homura's M4 step 12, M4.11 item 4) for comparisons in M5:
//! end-to-end timings through the public API on a ROCm GPU, so that dispatch and path selection
//! are part of every number.
//!
//! ```text
//! cargo run --release -p homura-models --features rocm --example rocm_baseline -- \
//!     [--json FILE] [--only CASE[,CASE...]] [--iters N] [--warmup N]
//! ```
//!
//! `--only` takes case names, or prefixes of names that end with `*` (`gemm_f16_*`).
//!
//! Every case is timed three ways:
//! - `first`: its first run in the process, synchronized before and after (code object loading
//!   and the caching allocator's first allocations included; the context is created before);
//! - `latency`: the median (and quartiles) of single runs, each one started after a
//!   synchronization and ended by one;
//! - `pipelined`: `iters` runs submitted back to back, ended by one synchronization, divided
//!   by `iters`.
//!
//! GEMM cases also have `cold`: single runs after reading a 256 MiB buffer (a clean eviction of
//! the caches, no dirty lines left behind).
//!
//! Absolute numbers drift by 3–6 % between sessions; compare two builds only by ratios of runs
//! alternated in one session, and read differences below 3 % as equal. Measurements are taken
//! at the 240 W power cap of the development machine. No single dispatch here takes more than a
//! few tens of milliseconds.

use std::io::Write;
use std::time::{Duration, Instant};

use homura::autograd::{self, BackwardOptions};
use homura::nn::functional::{CrossEntropyOptions, cross_entropy};
use homura::nn::{
    AdaptiveAvgPool2d, BatchNorm2d, Conv2d, Flatten, Linear, MaxPool2d, Module, Relu, Sequential,
};
use homura::optim::{AdamW, Optimizer, Sgd};
use homura::{DType, Device, Tensor};
use homura_models::resnet::{ResNetConfig, ResNetForImageClassification};

#[path = "../../src/autograd/test_support/llama.rs"]
mod llama;

const GPU: Device = Device::Rocm(0);

struct Options {
    json: Option<std::fs::File>,
    only: Option<Vec<String>>,
    iters: usize,
    warmup: usize,
}

/// Whether the `--only` pattern `o` selects the case `name`: equal, or a prefix ending with `*`.
fn selects(o: &str, name: &str) -> bool {
    match o.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => name == o,
    }
}

struct Stats {
    median: f64,
    p25: f64,
    p75: f64,
}

/// Quartiles of `samples`, in milliseconds.
fn stats(mut samples: Vec<Duration>) -> Stats {
    samples.sort();
    let ms = |i: usize| samples[i].as_secs_f64() * 1e3;
    let n = samples.len();
    Stats {
        median: ms(n / 2),
        p25: ms(n / 4),
        p75: ms(3 * n / 4),
    }
}

/// One measured case: `run` does one unit of work (a forward pass, a training step, a matrix
/// product); `flops`, if known, gives TFLOP/s.
struct Case<'a> {
    name: String,
    flops: Option<f64>,
    cold: bool,
    run: Box<dyn FnMut() + 'a>,
}

fn timed(f: &mut dyn FnMut()) -> Duration {
    GPU.synchronize();
    let start = Instant::now();
    f();
    GPU.synchronize();
    start.elapsed()
}

fn measure(case: Case, options: &mut Options, evict: &Tensor) {
    let Case {
        name,
        flops,
        cold,
        mut run,
    } = case;
    if let Some(only) = &options.only
        && !only.iter().any(|o| selects(o, &name))
    {
        return;
    }
    let first = timed(&mut run);
    for _ in 0..options.warmup {
        run();
    }
    let latency = stats((0..options.iters).map(|_| timed(&mut run)).collect());
    GPU.synchronize();
    let start = Instant::now();
    for _ in 0..options.iters {
        run();
    }
    GPU.synchronize();
    let pipelined = start.elapsed().as_secs_f64() * 1e3 / options.iters as f64;
    let cold = cold.then(|| {
        stats(
            (0..options.iters)
                .map(|_| {
                    let _ = evict.sum();
                    timed(&mut run)
                })
                .collect(),
        )
    });
    let tflops = |ms: f64| flops.map(|f| f / (ms * 1e-3) / 1e12);
    let mut line = format!(
        "{name:<44} first {:>9.3} ms  latency {:>9.4} ms [{:.4}, {:.4}]  pipelined {:>9.4} ms",
        first.as_secs_f64() * 1e3,
        latency.median,
        latency.p25,
        latency.p75,
        pipelined
    );
    if let Some(c) = &cold {
        line += &format!("  cold {:>9.4} ms", c.median);
    }
    if let Some(t) = tflops(latency.median) {
        line += &format!("  {t:.2} TFLOP/s");
    }
    println!("{line}");
    if let Some(file) = &mut options.json {
        let opt = |v: Option<f64>| v.map_or("null".to_string(), |v| format!("{v:e}"));
        writeln!(
            file,
            r#"{{"case": "{name}", "first_ms": {:e}, "latency_ms": {:e}, "p25_ms": {:e}, "p75_ms": {:e}, "pipelined_ms": {pipelined:e}, "cold_ms": {}, "tflops": {}, "iters": {}}}"#,
            first.as_secs_f64() * 1e3,
            latency.median,
            latency.p25,
            latency.p75,
            opt(cold.map(|c| c.median)),
            opt(tflops(latency.median)),
            options.iters
        )
        .unwrap();
    }
}

/// ResNet-50 with 1000 labels (transformers' default structure, random weights).
fn resnet50() -> ResNetForImageClassification {
    let mut config = ResNetConfig::default();
    config.common.id2label = (0..1000).map(|i| (i, format!("LABEL_{i}"))).collect();
    ResNetForImageClassification::new(&config)
}

/// The MLP of M2 step 4b (8 → 32 → 4).
#[derive(Module)]
struct Mlp {
    fc1: Linear,
    act: Relu,
    fc2: Linear,
}

/// The small CNN of M2 step 9b.
fn cnn() -> Sequential {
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

/// The matrix products of the GEMM baseline of M4 step 5a, `(M, N, K)`: decoding and prefill
/// shapes of a 7B transformer, square sizes, and the implicit GEMMs of ResNet-50's
/// convolutions at batch 32.
const GEMMS: [(usize, usize, usize); 19] = [
    (1, 4096, 4096),
    (1, 11008, 4096),
    (1, 4096, 11008),
    (16, 4096, 4096),
    (16, 11008, 4096),
    (16, 4096, 11008),
    (128, 4096, 4096),
    (128, 11008, 4096),
    (128, 4096, 11008),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (100352, 256, 64),
    (100352, 64, 256),
    (100352, 64, 576),
    (25088, 128, 1152),
    (6272, 256, 2304),
    (1568, 512, 4608),
    (401408, 64, 147),
];

fn cases(options: &mut Options, evict: &Tensor) {
    homura::manual_seed(0);

    // ResNet-50 inference.
    for (dtype, tag) in [(DType::F32, "f32"), (DType::F16, "f16")] {
        let model = resnet50();
        model.to((dtype, GPU));
        model.eval();
        for batch in [1, 32] {
            let x = homura::randn_with([batch, 3, 224, 224], GPU).to(dtype);
            measure(
                Case {
                    name: format!("resnet50_infer_{tag}_b{batch}"),
                    flops: Some(2.0 * 4.09e9 * batch as f64),
                    cold: false,
                    run: Box::new(|| {
                        let _ = homura::with_no_grad(|| model.forward(&x));
                    }),
                },
                options,
                evict,
            );
        }
    }

    // Training steps of M2's models: forward, backward and the optimizer, F32.
    for kind in ["sgd", "adamw"] {
        let make = |params: Vec<homura::nn::Parameter>| -> Box<dyn Optimizer> {
            match kind {
                "sgd" => Box::new(Sgd::new(params, 0.01).momentum(0.9)),
                _ => Box::new(AdamW::new(params, 1e-3)),
            }
        };
        let mlp = Mlp {
            fc1: Linear::new(8, 32),
            act: Relu,
            fc2: Linear::new(32, 4),
        };
        mlp.to(GPU);
        let mut opt = make(mlp.parameters());
        let x = homura::randn_with([16, 8], GPU);
        let target = homura::randint_with(0, 4, [16], GPU);
        measure(
            Case {
                name: format!("mlp_train_step_{kind}"),
                flops: None,
                cold: false,
                run: Box::new(|| {
                    opt.zero_grad();
                    let h = mlp.fc2.forward(&mlp.act.forward(&mlp.fc1.forward(&x)));
                    cross_entropy(&h, &target, CrossEntropyOptions::default()).backward();
                    opt.step();
                }),
            },
            options,
            evict,
        );
        let model = cnn();
        model.to(GPU);
        let mut opt = make(model.parameters());
        let x = homura::randn_with([4, 3, 8, 8], GPU);
        let target = homura::randint_with(0, 4, [4], GPU);
        measure(
            Case {
                name: format!("cnn_train_step_{kind}"),
                flops: None,
                cold: false,
                run: Box::new(|| {
                    opt.zero_grad();
                    let h = model.forward(&x);
                    cross_entropy(&h, &target, CrossEntropyOptions::default()).backward();
                    opt.step();
                }),
            },
            options,
            evict,
        );
    }

    // The Llama decoder layer of M0 / M1: forward and backward, F32.
    let layer = llama::Layer::deterministic().map(|w| {
        let w = w.to(GPU).detach();
        w.requires_grad_(true);
        w
    });
    let x = homura::randn_with([llama::BATCH, llama::SEQ, llama::HIDDEN], GPU);
    x.requires_grad_(true);
    let upstream = homura::ones_with([llama::BATCH, llama::SEQ, llama::HIDDEN], GPU);
    measure(
        Case {
            name: "llama_layer_forward".into(),
            flops: None,
            cold: false,
            run: Box::new(|| {
                let _ = homura::with_no_grad(|| layer.forward(&x));
            }),
        },
        options,
        evict,
    );
    measure(
        Case {
            name: "llama_layer_forward_backward".into(),
            flops: None,
            cold: false,
            run: Box::new(|| {
                let f = layer.forward(&x);
                autograd::backward(&[&f.out], &[Some(&upstream)], BackwardOptions::default());
            }),
        },
        options,
        evict,
    );

    // Matrix products, row-major NN.
    for (dtype, tag) in [
        (DType::F32, "f32"),
        (DType::F16, "f16"),
        (DType::BF16, "bf16"),
    ] {
        for (m, n, k) in GEMMS {
            let name = format!("gemm_{tag}_{m}x{n}x{k}");
            if let Some(only) = &options.only
                && !only.iter().any(|o| selects(o, &name))
            {
                continue;
            }
            let a = homura::randn_with([m, k], GPU).to(dtype);
            let b = homura::randn_with([k, n], GPU).to(dtype);
            measure(
                Case {
                    name,
                    flops: Some(2.0 * (m * n * k) as f64),
                    cold: true,
                    run: Box::new(|| {
                        let _ = a.matmul(&b);
                    }),
                },
                options,
                evict,
            );
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut options = Options {
        json: None,
        only: None,
        iters: 20,
        warmup: 3,
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--json" => {
                options.json = Some(
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(value())
                        .expect("can't open the JSON file"),
                )
            }
            "--only" => options.only = Some(value().split(',').map(str::to_owned).collect()),
            "--iters" => options.iters = value().parse().expect("--iters N"),
            "--warmup" => options.warmup = value().parse().expect("--warmup N"),
            _ => panic!("unknown argument {arg}"),
        }
    }
    assert!(options.iters > 0, "--iters must be positive");

    // The context: the first use of the device in this process.
    let start = Instant::now();
    GPU.synchronize();
    println!(
        "{:<44} {:.3} ms",
        "context_init",
        start.elapsed().as_secs_f64() * 1e3
    );
    if let Some(file) = &mut options.json {
        writeln!(
            file,
            r#"{{"case": "context_init", "first_ms": {:e}}}"#,
            start.elapsed().as_secs_f64() * 1e3
        )
        .unwrap();
    }
    let evict = homura::zeros_with([64 << 20], GPU);
    cases(&mut options, &evict);
}
