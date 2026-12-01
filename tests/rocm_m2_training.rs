//! M4 step 12 (M4.11 item 1): the MLP training of M2 step 4b (`tests/m2_training.rs`) on a ROCm
//! GPU against the same training on the CPU. Both start from the golden file's weights and get
//! the same data; after every one of the ten steps the loss, every gradient, every parameter and
//! the optimizer state must agree within the bounds of the plan (`review/M4.md` step 12 plan,
//! section 2). With `HOMURA_TOLERANCE_LOG` set, the errors against the CPU and against PyTorch's
//! values are written there.
#![cfg(feature = "rocm")]

#[path = "common/acceptance.rs"]
mod acceptance;
mod common;
#[path = "common/m2.rs"]
mod m2;
#[path = "common/rocm.rs"]
mod rocm;

use acceptance::{check_gpu, log_reference};
use common::{Case, Golden};
use homura::nn::Module;
use homura::nn::functional::{CrossEntropyOptions, cross_entropy};
use homura::{DType, Device, Tensor};
use m2::{MLP_KEYS, Mlp, STEPS, mlp_initial_state, mlp_optimizer};
use rocm::GPU;

/// `(rtol, atol)` of the GPU against the CPU (M4.11 item 1: the initial values; the upper limits
/// are `(1e-4, 1e-5)` in F32). F64 accumulates in F64 on both devices.
fn tolerance(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F64 => (1e-10, 1e-12),
        DType::F32 => (1e-5, 1e-6),
        _ => unreachable!(),
    }
}

/// The model of a case on `device`, with the golden file's initial weights.
fn model(data: &Case, dtype: DType, device: Device) -> Mlp {
    let model = Mlp::new();
    model.to(dtype);
    model
        .load_state_dict(&mlp_initial_state(data, dtype))
        .unwrap();
    model.to(device);
    model
}

/// The names of an optimizer state.
fn names(state: &[(&'static str, Tensor)]) -> Vec<&'static str> {
    state.iter().map(|(n, _)| *n).collect()
}

#[test]
fn mlp_training_on_rocm_matches_the_cpu() {
    let golden = Golden::load("m2_training.safetensors");
    let data = Case::new(&golden, "data");
    for kind in ["sgd", "adamw"] {
        for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
            let name = format!("{kind}_{tag}");
            let c = Case::new(&golden, &name);
            let label = format!("mlp/{name}");
            let tol = tolerance(dtype);
            let check = |key: &str, gpu: &Tensor, cpu: &Tensor| {
                check_gpu(GPU, gpu, cpu, tol, &label, key);
                log_reference(gpu, &golden.get(&format!("{name}/{key}")), &label, key);
            };

            let (cpu, gpu) = (model(&data, dtype, Device::Cpu), model(&data, dtype, GPU));
            let (cpu_params, gpu_params) = (cpu.named_parameters(), gpu.named_parameters());
            for (k, p) in &gpu_params {
                assert_eq!(p.device(), GPU, "{name}: {k}");
            }
            let keys: Vec<&str> = gpu_params.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, MLP_KEYS);
            let mut cpu_opt = mlp_optimizer(kind, &c, &cpu);
            let mut gpu_opt = mlp_optimizer(kind, &c, &gpu);

            for t in 0..STEPS {
                cpu_opt.zero_grad();
                gpu_opt.zero_grad();
                let x = data.input(&format!("x{t}")).to(dtype);
                let target = data.input(&format!("target{t}"));
                let loss = |m: &Mlp, device: Device| {
                    cross_entropy(
                        &m.forward(&x.to(device)),
                        &target.to(device),
                        CrossEntropyOptions::default(),
                    )
                };
                let (cpu_loss, gpu_loss) = (loss(&cpu, Device::Cpu), loss(&gpu, GPU));
                check(&format!("loss{t}"), &gpu_loss, &cpu_loss);
                cpu_loss.backward();
                gpu_loss.backward();
                for ((k, cp), (_, gp)) in cpu_params.iter().zip(&gpu_params) {
                    check(
                        &format!("grad{t}.{k}"),
                        &gp.grad().unwrap(),
                        &cp.grad().unwrap(),
                    );
                }

                cpu_opt.step();
                gpu_opt.step();
                for ((k, cp), (_, gp)) in cpu_params.iter().zip(&gpu_params) {
                    check(&format!("after{t}.{k}"), gp, cp);
                    let (cs, gs) = (cpu_opt.state(cp), gpu_opt.state(gp));
                    assert_eq!(names(&gs), names(&cs), "{name}: the state of {k}");
                    for ((s, cv), (_, gv)) in cs.iter().zip(&gs) {
                        let key = format!("after{t}.{k}.{s}");
                        if *s == "step" {
                            // The step count stays on the CPU, as in PyTorch without
                            // `capturable`.
                            assert_eq!(gv.device(), Device::Cpu, "{name}/{key}");
                            check_gpu(Device::Cpu, gv, cv, (0.0, 0.0), &label, &key);
                        } else {
                            check(&key, gv, cv);
                        }
                    }
                }
            }
        }
    }
}

/// The message of the panic of `f`, which must panic.
fn panic_message(f: impl FnOnce()) -> String {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("no panic");
    match e.downcast::<String>() {
        Ok(s) => *s,
        Err(e) => e.downcast_ref::<&str>().unwrap().to_string(),
    }
}

/// The comparison of the end-to-end tests (`common/acceptance.rs`) accepts errors within
/// `rtol·|cpu| + atol·m` and refuses larger ones, NaNs in other places, results on the wrong
/// device and integers that differ.
#[test]
fn the_acceptance_comparison_refuses_wrong_results() {
    let tol = (1e-5, 1e-6);
    let cpu = Tensor::from_slice(&[100.0f64, -1e-3, 0.0, 2.5], [4]);
    // m = 100: an element may move by 1e-5·|e| + 1e-4.
    let within = Tensor::from_slice(&[100.0f64 + 1.09e-3, -1e-3 - 0.99e-4, 0.99e-4, 2.5], [4]);
    let used = check_gpu(GPU, &within.to(GPU), &cpu, tol, "self-test", "within");
    assert!(used > 0.98 && used <= 1.0, "{used}");
    let cases = [
        ("relative", [100.0 + 1.2e-3, -1e-3, 0.0, 2.5]),
        ("near zero", [100.0, -1e-3, 1.01e-4, 2.5]),
        ("NaN", [100.0, -1e-3, f64::NAN, 2.5]),
        ("infinity", [100.0, f64::INFINITY, 0.0, 2.5]),
    ];
    for (what, values) in cases {
        let gpu = Tensor::from_slice(&values, [4]).to(GPU);
        let message = panic_message(|| {
            check_gpu(GPU, &gpu, &cpu, tol, "self-test", what);
        });
        assert!(message.starts_with("self-test/"), "{what}: {message}");
    }
    // Both NaN in the same place, and equal infinities, pass.
    let special = Tensor::from_slice(&[f64::NAN, f64::INFINITY], [2]);
    check_gpu(GPU, &special.to(GPU), &special, tol, "self-test", "special");
    // An infinity of the CPU's result doesn't widen the bound of the finite elements (R193): m
    // is 100 here, as above, and the infinity must be matched with its sign.
    let with_inf = Tensor::from_slice(&[f64::INFINITY, 100.0, -1e-3, 0.0], [4]);
    let used = check_gpu(
        GPU,
        &Tensor::from_slice(&[f64::INFINITY, 100.0 + 1.09e-3, -1e-3, 0.99e-4], [4]).to(GPU),
        &with_inf,
        tol,
        "self-test",
        "matching infinity",
    );
    assert!(used > 0.98 && used <= 1.0, "{used}");
    let cases = [
        ("expected infinity", [0.0, 100.0, -1e-3, 0.0]),
        (
            "infinity of the other sign",
            [f64::NEG_INFINITY, 100.0, -1e-3, 0.0],
        ),
        (
            "finite error next to an infinity",
            [f64::INFINITY, 991.0, -1e-3, 0.0],
        ),
        ("extra infinity", [f64::INFINITY, f64::INFINITY, -1e-3, 0.0]),
        ("NaN for an infinity", [f64::NAN, 100.0, -1e-3, 0.0]),
    ];
    for (what, values) in cases {
        let gpu = Tensor::from_slice(&values, [4]).to(GPU);
        let message = panic_message(|| {
            check_gpu(GPU, &gpu, &with_inf, tol, "self-test", what);
        });
        assert!(message.starts_with("self-test/"), "{what}: {message}");
    }
    // The log stays valid JSON for non-finite errors.
    assert_eq!(
        acceptance::log_line("c", "t", "k", f64::INFINITY, f64::NAN, Some(f64::INFINITY)),
        r#"{"case": "c", "tensor": "t", "kind": "k", "abs": null, "norm": null, "used": null}"#
    );
    assert_eq!(
        acceptance::log_line("c", "t", "k", 2.5e-7, 1e-9, None),
        r#"{"case": "c", "tensor": "t", "kind": "k", "abs": 2.5e-7, "norm": 1e-9, "used": null}"#
    );
    // The GPU result must be on the GPU, the CPU's on the CPU.
    let message = panic_message(|| {
        check_gpu(GPU, &cpu, &cpu, tol, "self-test", "device");
    });
    assert!(message.contains("device"), "{message}");
    let ints = Tensor::from_slice(&[1i64, 2], [2]);
    let message = panic_message(|| {
        let other = Tensor::from_slice(&[1i64, 3], [2]).to(GPU);
        check_gpu(GPU, &other, &ints, tol, "self-test", "ints");
    });
    assert!(message.contains("integer values"), "{message}");
}
