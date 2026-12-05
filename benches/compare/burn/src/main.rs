//! The Burn program of the comparison; the arguments and the output are those of
//! `torch_bench.py`. Variants: `default` and `sdpa` (Burn's attention in the Llama layer).
//!
//! Burn's fusion may skip work whose result is dropped before it is synchronized, so every
//! result stays alive until the synchronization that ends its timing.

mod jobs;

use std::collections::BTreeSet;
use std::time::Instant;

use burn::tensor::{DType, Device};
use serde_json::{Value, json};

pub use jobs::Output;

pub struct Args {
    pub data: String,
    pub cases: Vec<String>,
    pub sdpa: bool,
    pub warmup: usize,
    pub iters: usize,
    pub first_only: bool,
}

fn args() -> Args {
    let mut out = Args {
        data: String::new(),
        cases: Vec::new(),
        sdpa: false,
        warmup: 5,
        iters: 30,
        first_only: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--data" => out.data = value(),
            "--variant" => {
                out.sdpa = match value().as_str() {
                    "default" => false,
                    "sdpa" => true,
                    v => panic!("unknown variant {v}"),
                }
            }
            "--cases" => out.cases = value().split(',').map(str::to_owned).collect(),
            "--warmup" => out.warmup = value().parse().expect("--warmup N"),
            "--iters" => out.iters = value().parse().expect("--iters N"),
            "--first-only" => out.first_only = true,
            _ => panic!("unknown argument {arg}"),
        }
    }
    assert!(
        out.warmup >= 2,
        "the losses of three steps are recorded: --warmup 2 or more"
    );
    out
}

pub type Run = Box<dyn FnMut() -> Output>;

/// One case: `run` does one unit of work and returns its result.
pub struct Job {
    pub run: Run,
    pub train: bool,
    pub cold: bool,
    /// The inputs of new shapes, each timed once after the warm-up.
    pub shapes: Vec<Run>,
}

fn timed(device: &Device, run: &mut Run) -> (f64, Output) {
    device.sync().unwrap();
    let start = Instant::now();
    let result = run();
    device.sync().unwrap();
    (start.elapsed().as_secs_f64() * 1e3, result)
}

fn summary(mut samples: Vec<f64>) -> Value {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median = (samples[(n - 1) / 2] + samples[n / 2]) / 2.0;
    json!({"median": median, "p25": samples[n / 4], "p75": samples[3 * n / 4],
           "min": samples[0], "max": samples[n - 1]})
}

fn measure(
    device: &Device,
    job: &mut Job,
    args: &Args,
    evict: Option<&burn::tensor::Tensor<1>>,
    out: &mut Value,
) {
    let (first_ms, result) = timed(device, &mut job.run);
    println!("FIRST_RESULT");
    out["first_ms"] = json!(first_ms);
    let mut losses = Vec::new();
    if job.train {
        losses.push(result.first_value());
        out["losses"] = json!(losses);
    } else {
        out["check"] = json!(result.sample());
    }
    drop(result);
    if args.first_only {
        return;
    }
    if !job.shapes.is_empty() {
        for _ in 0..args.warmup {
            let result = (job.run)();
            device.sync().unwrap();
            drop(result);
        }
        let times: Vec<f64> = job.shapes.iter_mut().map(|s| timed(device, s).0).collect();
        out["new_shape_ms"] = json!(times);
        return;
    }
    for _ in 0..args.warmup {
        let result = (job.run)();
        if job.train && losses.len() < 3 {
            losses.push(result.first_value());
        }
        device.sync().unwrap();
        drop(result);
    }
    if job.train {
        out["losses"] = json!(losses);
    }
    out["latency_ms"] = summary(
        (0..args.iters)
            .map(|_| timed(device, &mut job.run).0)
            .collect(),
    );
    let burst = args.iters.div_ceil(3);
    // An untimed burst first: fusion compiles new kernels for work that spans iterations.
    let warm: Vec<Output> = (0..burst).map(|_| (job.run)()).collect();
    device.sync().unwrap();
    drop(warm);
    let mut bursts = Vec::with_capacity(3);
    let mut last_loss = None;
    for _ in 0..3 {
        let start = Instant::now();
        let results: Vec<Output> = (0..burst).map(|_| (job.run)()).collect();
        device.sync().unwrap();
        bursts.push(start.elapsed().as_secs_f64() * 1e3 / burst as f64);
        if job.train {
            last_loss = Some(
                results
                    .last()
                    .expect("--iters must be positive")
                    .first_value(),
            );
        }
        drop(results);
    }
    bursts.sort_by(f64::total_cmp);
    out["pipelined_ms"] = json!(bursts[1]);
    if let Some(loss) = last_loss {
        out["final_loss"] = json!(loss);
    }
    if let Some(evict) = evict {
        let cold = (0..args.iters)
            .map(|_| {
                let sum = evict.clone().sum();
                device.sync().unwrap();
                drop(sum);
                timed(device, &mut job.run).0
            })
            .collect();
        out["cold_ms"] = summary(cold);
    }
}

fn libraries() -> Vec<String> {
    std::fs::read_to_string("/proc/self/maps")
        .expect("can't read /proc/self/maps")
        .lines()
        .filter_map(|line| line.split_whitespace().last())
        .filter(|path| path.contains(".so"))
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn main() {
    let args = args();
    assert!(args.iters > 0, "--iters must be positive");
    let device = Device::rocm(0);
    device.sync().unwrap();
    let mut data = jobs::Data::new(&args.data);
    let mut evict: Option<burn::tensor::Tensor<1>> = None;
    for case in &args.cases {
        let variant = if args.sdpa { "sdpa" } else { "default" };
        let mut out = json!({"framework": "burn", "variant": variant, "case": case});
        // A panic is recorded as the case's result; the following cases still run.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut job = jobs::build(&mut data, &device, case, args.sdpa);
            let evict_ref =
                if job.cold {
                    Some(&*evict.get_or_insert_with(|| {
                        burn::tensor::Tensor::<1>::zeros([64 << 20], &device)
                    }))
                } else {
                    None
                };
            device.sync().unwrap();
            measure(&device, &mut job, &args, evict_ref, &mut out);
            // Burn reports no peak: these are the pool's figures while the case is alive.
            if let Some(usage) = device.memory_pool_usage() {
                out["memory"] = json!({"allocated_end": usage.bytes_in_use,
                                       "reserved_end": usage.bytes_reserved});
            }
        }));
        match result {
            Ok(()) => {
                out["status"] = json!("ok");
            }
            Err(error) => {
                out["status"] = json!("error");
                out["error"] = json!(
                    error
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| error.downcast_ref::<&str>().copied())
                        .unwrap_or("panic")
                );
            }
        }
        out["config"] = json!({
            "burn": "0.22.1",
            "features": if cfg!(feature = "fusion") { "rocm,fusion,autotune" } else { "rocm,autotune" },
            "autotune": "default",
            "sdpa": args.sdpa,
            "default_float": format!("{:?}", DType::F32),
            "hip_bindings": "7.14 (CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850)",
        });
        out["libraries"] = json!(libraries());
        println!("RESULT {out}");
    }
}
