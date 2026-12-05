//! The homura program of the comparison; the arguments and the output are those of
//! `torch_bench.py`.

mod jobs;

use std::collections::BTreeSet;
use std::time::Instant;

use homura::{DType, Device, Tensor};
use serde_json::{Value, json};

pub const GPU: Device = Device::Rocm(0);

pub struct Args {
    pub data: String,
    pub cases: Vec<String>,
    pub warmup: usize,
    pub iters: usize,
    pub first_only: bool,
}

fn args() -> Args {
    let mut out = Args {
        data: String::new(),
        cases: Vec::new(),
        warmup: 5,
        iters: 30,
        first_only: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--data" => out.data = value(),
            "--variant" => assert_eq!(value(), "default", "homura has no variants"),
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

/// One case: `run` does one unit of work and returns its result.
pub struct Job {
    pub run: Box<dyn FnMut() -> Tensor>,
    pub train: bool,
    pub cold: bool,
    /// The inputs of new shapes, each timed once after the warm-up.
    pub shapes: Vec<Box<dyn FnMut() -> Tensor>>,
}

/// 64 evenly spaced elements, in logical order.
fn sample(t: &Tensor) -> Vec<f32> {
    let values = t
        .detach()
        .to((DType::F32, Device::Cpu))
        .contiguous()
        .to_vec::<f32>();
    let n = values.len();
    (0..64).map(|i| values[i * (n - 1) / 63]).collect()
}

fn loss_value(t: &Tensor) -> f32 {
    t.detach().to((DType::F32, Device::Cpu)).item::<f32>()
}

fn timed(run: &mut dyn FnMut() -> Tensor) -> (f64, Tensor) {
    GPU.synchronize();
    let start = Instant::now();
    let result = run();
    GPU.synchronize();
    (start.elapsed().as_secs_f64() * 1e3, result)
}

fn summary(mut samples: Vec<f64>) -> Value {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median = (samples[(n - 1) / 2] + samples[n / 2]) / 2.0;
    json!({"median": median, "p25": samples[n / 4], "p75": samples[3 * n / 4],
           "min": samples[0], "max": samples[n - 1]})
}

fn measure(job: &mut Job, args: &Args, evict: Option<&Tensor>, out: &mut Value) {
    let (first_ms, result) = timed(&mut job.run);
    println!("FIRST_RESULT");
    out["first_ms"] = json!(first_ms);
    let mut losses = Vec::new();
    if job.train {
        losses.push(loss_value(&result));
        out["losses"] = json!(losses);
    } else {
        out["check"] = json!(sample(&result));
    }
    drop(result);
    if args.first_only {
        return;
    }
    if !job.shapes.is_empty() {
        for _ in 0..args.warmup {
            (job.run)();
        }
        let times: Vec<f64> = job.shapes.iter_mut().map(|s| timed(s).0).collect();
        out["new_shape_ms"] = json!(times);
        return;
    }
    for _ in 0..args.warmup {
        let result = (job.run)();
        if job.train && losses.len() < 3 {
            losses.push(loss_value(&result));
        }
    }
    if job.train {
        out["losses"] = json!(losses);
    }
    out["latency_ms"] = summary((0..args.iters).map(|_| timed(&mut job.run).0).collect());
    let burst = args.iters.div_ceil(3);
    // An untimed burst first: back-to-back submission reaches states that single runs don't.
    let mut result = None;
    for _ in 0..burst {
        result = Some((job.run)());
    }
    GPU.synchronize();
    let mut bursts = Vec::with_capacity(3);
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..burst {
            result = Some((job.run)());
        }
        GPU.synchronize();
        bursts.push(start.elapsed().as_secs_f64() * 1e3 / burst as f64);
    }
    bursts.sort_by(f64::total_cmp);
    out["pipelined_ms"] = json!(bursts[1]);
    if let Some(evict) = evict {
        let cold = (0..args.iters)
            .map(|_| {
                let sum = evict.sum();
                let ms = timed(&mut job.run).0;
                drop(sum);
                ms
            })
            .collect();
        out["cold_ms"] = summary(cold);
    }
    if job.train {
        out["final_loss"] = json!(loss_value(&result.expect("--iters must be positive")));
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
    GPU.synchronize();
    let mut data = jobs::Data::new(&args.data);
    let mut evict = None;
    for case in &args.cases {
        let mut out = json!({"framework": "homura", "variant": "default", "case": case});
        // A panic is recorded as the case's result; the following cases still run.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut job = jobs::build(&mut data, case);
            let evict_ref = if job.cold {
                Some(&*evict.get_or_insert_with(|| homura::zeros_with([64 << 20], GPU)))
            } else {
                None
            };
            GPU.reset_peak_memory_stats();
            GPU.synchronize();
            measure(&mut job, &args, evict_ref, &mut out);
            // homura reports no peak of the reserved bytes: capture it while the case is alive.
            let stats = GPU.memory_stats();
            out["memory"] = json!({"allocated_peak": stats.peak, "reserved_end": stats.reserved});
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
        let properties = GPU.properties();
        out["config"] = json!({
            "homura": env!("HOMURA_VERSION"),
            "device": properties.map(|p| format!("{p:?}")),
        });
        out["libraries"] = json!(libraries());
        println!("RESULT {out}");
    }
}
